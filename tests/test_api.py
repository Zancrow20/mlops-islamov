"""Контрактные тесты HTTP API (FastAPI + Pydantic)."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from src.service import app as app_module

VALID: dict[str, Any] = {
    "tenure_months": 3,
    "monthly_charges": 89.4,
    "total_charges": 268.2,
    "contract_type": "month-to-month",
    "internet_service": "fiber",
    "payment_method": "electronic_check",
    "num_support_calls": 4,
    "has_tech_support": 0,
    "is_senior": 0,
    "avg_monthly_gb": 61.3,
}


@pytest.fixture(scope="module")
def client(trained_pipeline: Pipeline) -> Generator[TestClient, None, None]:
    """Подсовываем модель из session-фикстуры и отключаем holder.load() в lifespan,
    чтобы тесты не зависели от диска (models/model.joblib) и MLflow Registry."""
    prev_model, prev_version = app_module.holder.model, app_module.holder.version
    app_module.holder.model = trained_pipeline
    app_module.holder.version = "test:fixture"
    try:
        with patch.object(app_module.holder, "load"), TestClient(app_module.app) as c:
            yield c
    finally:
        app_module.holder.model = prev_model
        app_module.holder.version = prev_version


def test_health_returns_ok(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "test:fixture"


def test_predict_returns_valid_probability(client: TestClient) -> None:
    resp = client.post("/predict", json=VALID)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn"] in (0, 1)
    assert body["model_version"] == "test:fixture"


def test_predict_handles_null_total_charges(client: TestClient) -> None:
    """Опциональный total_charges=None должен обрабатываться импутером (200, не 500)."""
    payload = {**VALID, "total_charges": None}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert 0.0 <= resp.json()["churn_probability"] <= 1.0


def test_missing_field_returns_422(client: TestClient) -> None:
    payload = {k: v for k, v in VALID.items() if k != "tenure_months"}
    assert client.post("/predict", json=payload).status_code == 422


def test_out_of_range_returns_422(client: TestClient) -> None:
    assert client.post("/predict", json={**VALID, "tenure_months": -5}).status_code == 422


def test_unknown_category_returns_422(client: TestClient) -> None:
    assert client.post("/predict", json={**VALID, "contract_type": "lifetime"}).status_code == 422


def test_batch_predict_returns_all_items(client: TestClient) -> None:
    resp = client.post("/predict/batch", json={"items": [VALID, VALID, VALID]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 3
    assert len(body["predictions"]) == 3


def test_empty_batch_returns_422(client: TestClient) -> None:
    assert client.post("/predict/batch", json={"items": []}).status_code == 422


def test_explain_returns_top_5_features(client: TestClient) -> None:
    resp = client.post("/explain", json=VALID)
    assert resp.status_code == 200
    body = resp.json()
    assert body["method"] == "linear_contribution"
    assert len(body["top_features"]) == 5
    contribs = [abs(item["contribution"]) for item in body["top_features"]]
    assert contribs == sorted(contribs, reverse=True)


def test_request_id_generated_and_propagated(client: TestClient) -> None:
    """Без заголовка сервис генерирует UUID, с заголовком — пробрасывает клиентский X-Request-ID."""
    r1 = client.get("/health")
    assert r1.headers.get("X-Request-ID")

    custom_id = "trace-from-gateway-42"
    r2 = client.get("/health", headers={"X-Request-ID": custom_id})
    assert r2.headers.get("X-Request-ID") == custom_id


def test_predict_returns_503_when_model_not_loaded(client: TestClient) -> None:
    """Если модель не загружена, /health -> degraded, а /predict -> 503 (не 500)."""
    saved_model = app_module.holder.model
    app_module.holder.model = None
    try:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False

        resp = client.post("/predict", json=VALID)
        assert resp.status_code == 503
    finally:
        app_module.holder.model = saved_model


def test_reload_updates_model_version(client: TestClient) -> None:
    def _fake_load() -> None:
        app_module.holder.version = "test:reloaded-v2"

    prev_version = app_module.holder.version
    try:
        with patch.object(app_module.holder, "load", side_effect=_fake_load):
            resp = client.post("/reload")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "reloaded"
        assert body["previous_version"] == prev_version
        assert body["model_version"] == "test:reloaded-v2"
    finally:
        app_module.holder.version = prev_version


def test_reload_failure_returns_500_and_keeps_old_model(client: TestClient) -> None:
    with patch.object(app_module.holder, "load", side_effect=RuntimeError("registry error")):
        resp = client.post("/reload")
    assert resp.status_code == 500
    assert client.get("/health").json()["model_loaded"] is True


def test_model_info_returns_metadata(client: TestClient) -> None:
    fake_details = {
        "source": "registry",
        "name": "churn-classifier",
        "alias": "champion",
        "version": "3",
        "registered_at": "2026-12-24 12:00:00 UTC",
        "git_sha": "6111258",
        "run_id": "abc123",
    }
    with patch.object(app_module.holder, "version_details", return_value=fake_details):
        resp = client.get("/model/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "registry"
    assert body["version"] == "3"
    assert body["git_sha"] == "6111258"


def test_metrics_endpoint_exposes_prometheus_metrics(client: TestClient) -> None:
    client.post("/predict", json=VALID)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.text
    assert "prediction_requests_total" in body
    assert "prediction_latency_seconds_bucket" in body
    assert 'le="0.3"' in body
    assert "prediction_probability_bucket" in body
    assert "model_loaded" in body
