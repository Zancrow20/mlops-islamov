"""FastAPI-сервис инференса модели оттока клиентов."""

from __future__ import annotations

import threading
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from src.config import feature_columns, load_params
from src.logging_setup import request_id_var, setup_logging
from src.service.model_loader import holder
from src.service.schemas import (
    BatchPrediction,
    BatchRequest,
    Customer,
    Explanation,
    FeatureContribution,
    HealthResponse,
    ModelInfoResponse,
    Prediction,
    ReloadResponse,
)

log = setup_logging()
_reload_lock = threading.Lock()

REQUESTS = Counter(
    "prediction_requests_total",
    "Число запросов предсказания",
    ["endpoint", "status"],
)
LATENCY = Histogram(
    "prediction_latency_seconds",
    "Время обработки запроса предсказания",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.3, 0.5, 1.0, 2.5),
)
PROBA = Histogram(
    "prediction_probability",
    "Распределение предсказанных вероятностей оттока",
    buckets=[i / 10 for i in range(11)],
)
MODEL_LOADED = Gauge("model_loaded", "1 — модель загружена, 0 — нет")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Модель грузится ОДИН раз на старте, а не на каждый запрос.
    if not holder.loaded:
        try:
            holder.load()
        except Exception as exc:
            log.error("Не удалось загрузить модель на старте: %s", exc)

        MODEL_LOADED.set(1 if holder.loaded else 0)
    yield


app = FastAPI(
    title="Churn Prediction Service",
    version="1.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_id_and_access_log(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    token = request_id_var.set(req_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        log.info(
            "%s %s -> %s за %.1f мс",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response
    finally:
        request_id_var.reset(token)


def _require_model() -> None:
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Жив ли процесс и загружена ли модель."""

    MODEL_LOADED.set(1 if holder.loaded else 0)

    return HealthResponse(
        status="ok" if holder.loaded else "degraded",
        model_loaded=holder.loaded,
        model_version=holder.version,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["service"])
def model_info() -> ModelInfoResponse:
    """Возвращает подробные метаданные активной модели (версия, git_sha, дата регистрации)."""
    return ModelInfoResponse(**holder.version_details())


@app.post("/predict", response_model=Prediction, tags=["inference"])
def predict(customer: Customer) -> Prediction:
    start = time.perf_counter()
    try:
        _require_model()
        params = load_params()
        threshold = float(params["evaluate"]["threshold"])
        cols = feature_columns(params)

        df = pd.DataFrame([customer.model_dump()])[cols]
        proba = float(holder.model.predict_proba(df)[0, 1])
        PROBA.observe(proba)
        REQUESTS.labels("predict", "ok").inc()
        log.info("Предсказание /predict: proba=%.4f version=%s", proba, holder.version)
        return Prediction(
            churn_probability=round(proba, 6),
            churn=int(proba >= threshold),
            threshold=threshold,
            model_version=holder.version,
        )
    except Exception:
        REQUESTS.labels("predict", "error").inc()
        raise
    finally:
        LATENCY.labels("predict").observe(time.perf_counter() - start)


@app.post("/predict/batch", response_model=BatchPrediction, tags=["inference"])
def predict_batch(batch: BatchRequest) -> BatchPrediction:
    start = time.perf_counter()
    try:
        _require_model()
        params = load_params()
        threshold = float(params["evaluate"]["threshold"])
        cols = feature_columns(params)

        rows = [item.model_dump() for item in batch.items]
        df = pd.DataFrame(rows)[cols]
        probas = holder.model.predict_proba(df)[:, 1]

        predictions = [
            Prediction(
                churn_probability=round(float(p), 6),
                churn=int(float(p) >= threshold),
                threshold=threshold,
                model_version=holder.version,
            )
            for p in probas
        ]
        for p in probas:
            PROBA.observe(float(p))
        REQUESTS.labels("predict_batch", "ok").inc()
        log.info("Предсказание /predict/batch: count=%d version=%s", len(predictions), holder.version)
        return BatchPrediction(predictions=predictions, count=len(predictions))
    except Exception:
        REQUESTS.labels("predict_batch", "error").inc()
        raise
    finally:
        LATENCY.labels("predict_batch").observe(time.perf_counter() - start)


@app.post("/explain", response_model=Explanation, tags=["inference"])
def explain(customer: Customer) -> Explanation:
    """Возвращает топ-5 признаков с наибольшим вкладом в предсказание."""
    _require_model()
    params = load_params()
    threshold = float(params["evaluate"]["threshold"])
    cols = feature_columns(params)

    df = pd.DataFrame([customer.model_dump()])[cols]
    proba = float(holder.model.predict_proba(df)[0, 1])

    preprocess = holder.model.named_steps["preprocess"]
    estimator = holder.model.named_steps["model"]

    x_transformed = np.asarray(preprocess.transform(df))[0]
    feature_names = list(preprocess.get_feature_names_out())

    if hasattr(estimator, "coef_"):
        raw_values = np.asarray(estimator.coef_[0]) * x_transformed
        method = "linear_contribution"
    elif hasattr(estimator, "feature_importances_"):
        raw_values = np.asarray(estimator.feature_importances_)
        method = "global_importance"
    else:
        raise HTTPException(
            status_code=501,
            detail=f"Объяснение не поддерживается для модели {type(estimator).__name__}",
        )

    pairs = sorted(
        zip(feature_names, raw_values),
        key=lambda item: abs(float(item[1])),
        reverse=True,
    )[:5]

    return Explanation(
        churn_probability=round(proba, 6),
        churn=int(proba >= threshold),
        threshold=threshold,
        model_version=holder.version,
        method=method,
        top_features=[
            FeatureContribution(feature=name, contribution=round(float(val), 6)) for name, val in pairs
        ],
    )


@app.post("/reload", response_model=ReloadResponse, tags=["service"])
def reload_model() -> ReloadResponse:
    """Перезагружает модель из MLflow Registry (или локального файла) без рестарта сервиса."""
    previous_version = holder.version
    with _reload_lock:
        try:
            holder.load()
        except Exception as exc:
            log.error("Не удалось перезагрузить модель: %s", exc)
            raise HTTPException(status_code=500, detail=f"Не удалось перезагрузить модель: {exc}") from exc

        MODEL_LOADED.set(1 if holder.loaded else 0)

    log.info("Модель перезагружена: %s -> %s", previous_version, holder.version)
    return ReloadResponse(
        status="reloaded",
        previous_version=previous_version,
        model_version=holder.version,
    )


@app.get("/metrics", tags=["service"])
def metrics() -> Response:
    """Экспорт метрик сервиса и модели в формате Prometheus."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
