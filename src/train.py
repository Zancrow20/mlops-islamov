"""Стадия train.

Обязательно:
  * никаких абсолютных путей — только src.config.resolve();
  * никаких магических чисел — только params.yaml;
  * зафиксированный seed;
  * модель сохраняется в models/model.joblib вместе с препроцессором;
  * метрики пишутся в reports/train_metrics.json.

Запуск: python -m src.train
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import TARGET, feature_columns, load_params, mlflow_tracking_uri, resolve
from src.features import build_preprocessor
from src.logging_setup import setup_logging

log = setup_logging()


def log_to_mlflow(
    params: dict[str, Any],
    pipe: Pipeline,
    metrics: dict[str, Any],
    input_example: pd.DataFrame,
    y_val: pd.Series,
    proba: np.ndarray,
    pred: np.ndarray,
) -> None:
    """Логирует параметры, метрики, конфиг, графики и модель в MLflow."""
    import matplotlib

    matplotlib.use("Agg")  # без этого упадёт в среде без дисплея (CI/Docker)

    import matplotlib.pyplot as plt
    import mlflow
    import mlflow.sklearn
    from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

    mlflow_cfg = params["mlflow"]
    mlflow.set_tracking_uri(mlflow_tracking_uri(params))
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    name = params["train"]["model"]
    numeric_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}

    with mlflow.start_run():
        mlflow.log_params({"model": name, "seed": params["seed"]})
        mlflow.log_params({f"{name}.{k}": v for k, v in params["train"][name].items()})
        mlflow.log_metrics(numeric_metrics)

        mlflow.set_tag("git_sha", git_sha())
        mlflow.set_tag("data_md5", data_md5())

        mlflow.log_artifact(str(resolve("params.yaml")))

        roc_path = resolve("reports/roc_curve.png")
        fig, ax = plt.subplots(figsize=(5, 5))
        RocCurveDisplay.from_predictions(y_val, proba, ax=ax)
        fig.savefig(roc_path, dpi=100, bbox_inches="tight")
        mlflow.log_artifact(str(roc_path))
        plt.close(fig)

        cm_path = resolve("reports/confusion_matrix.png")
        fig, ax = plt.subplots(figsize=(5, 5))
        ConfusionMatrixDisplay.from_predictions(y_val, pred, ax=ax)
        fig.savefig(cm_path, dpi=100, bbox_inches="tight")
        mlflow.log_artifact(str(cm_path))
        plt.close(fig)

        mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            input_example=input_example,
            registered_model_name=mlflow_cfg["registered_model_name"],
        )


def data_md5(path: str = "data/raw/churn.csv") -> str:
    """Хеш сырых данных из dvc.lock (или 'unknown', если файл недоступен)."""
    try:
        with open(resolve("dvc.lock"), encoding="utf-8") as file:
            lock = yaml.safe_load(file)
        for out in lock["stages"]["generate"]["outs"]:
            if out["path"] == path:
                return str(out["md5"])
    except Exception:
        pass
    return "unknown"


def git_sha() -> str:
    """Короткий хеш текущего коммита. В копии без .git обучение падать не должно"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def build_model(params: dict[str, Any]):
    """Возвращает модель по имени из params['train']['model']."""
    seed = params["seed"]
    train_cfg = params["train"]
    model_name = train_cfg["model"]
    model_params = dict(train_cfg.get(model_name, {}) or {})
    if model_name == "logreg":
        return LogisticRegression(random_state=seed, **model_params)
    if model_name == "random_forest":
        return RandomForestClassifier(random_state=seed, **model_params)
    if model_name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed, **model_params)
    raise ValueError(f"Неизвестная модель: {model_name}")


def build_pipeline(params: dict[str, Any]) -> Pipeline:
    """Собирает единый Pipeline: препроцессор + модель из params.yaml."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(params)),
            ("model", build_model(params)),
        ]
    )


def main() -> None:
    # 0. Парсим аргумент --no-mlflow
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="обучить без логирования в MLflow",
    )
    args = parser.parse_args()

    params = load_params()
    data = params["data"]
    evaluate = params["evaluate"]
    train = params["train"]
    np.random.seed(params["seed"])

    # 1. Загрузить данные train.csv и val.csv из data/processed/
    data_dir = resolve(data["processed_dir"])
    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    # 2. Подготовить X, y для обучения и валидации
    cols = feature_columns(params)
    X_train, y_train = train_df[cols], train_df[TARGET]
    X_val, y_val = val_df[cols], val_df[TARGET]

    # 3. Создать Pipeline(препроцессор + RandomForestClassifier)
    pipe = build_pipeline(params)

    # 4. Обучить модель на train
    pipe.fit(X_train, y_train)

    # 5. Предсказать на val
    proba = pipe.predict_proba(X_val)[:, 1]
    pred = (proba >= evaluate["threshold"]).astype(int)

    # 6. Посчитать метрики (roc_auc, f1, pr_auc)
    metrics = {
        "model": train["model"],
        "roc_auc": float(roc_auc_score(y_val, proba)),
        "pr_auc": float(average_precision_score(y_val, proba)),
        "f1": float(f1_score(y_val, pred)),
    }

    # 7. Сохранить модель в models/model.joblib
    model_path = resolve("models/model.joblib")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)

    # 8. Сохранить метрики в reports/train_metrics.json
    metrics_path = resolve("reports/train_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, mode="w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
        file.write("\n")

    # 9. Сохранить связь модели и метрик в виде метаданных
    metadata = {
        "model_name": train["model"],
        "commit_sha": git_sha(),
        "python_version": platform.python_version(),
        "features": cols,
        "val_metrics": metrics,
    }

    metadata_path = resolve("models/model_meta.json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, mode="w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")

    # 10. Логгирование
    log.info("Модель сохранена: %s", model_path)
    log.info("Метрики на val: %s", metrics)

    if not args.no_mlflow and params["mlflow"]["enabled"]:
        log_to_mlflow(params, pipe, metrics, X_train.head(5), y_val, proba, pred)


if __name__ == "__main__":
    main()
