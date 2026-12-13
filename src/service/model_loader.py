"""Загрузка модели из MLflow Model Registry (по алиасу) с фолбэком на локальный файл."""

from __future__ import annotations

import json
from typing import Any

import joblib

from src.config import feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


class SignatureMismatchError(RuntimeError):
    """Сигнатура загруженной модели не совпадает с признаками в params.yaml."""


class ModelHolder:
    def __init__(self) -> None:
        self.model: Any = None
        self.version: str = "not-loaded"

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        params = load_params()
        if params["mlflow"]["enabled"] and self._try_registry(params):
            return
        self._load_local(params)

    def check_signature(self, model_uri: str, params: dict[str, Any]) -> None:
        import mlflow

        signature = mlflow.models.get_model_info(model_uri).signature
        if signature is None:
            log.warning("У модели %s нет сигнатуры — обучите с input_example", model_uri)
            return

        expected = set(feature_columns(params))
        actual = {col.name for col in signature.inputs.inputs}
        if actual != expected:
            raise SignatureMismatchError(
                f"Сигнатура модели разошлась с params.yaml: "
                f"лишние={sorted(actual - expected)}, недостающие={sorted(expected - actual)}"
            )

    def _try_registry(self, params: dict[str, Any]) -> bool:
        try:
            import mlflow
            import mlflow.sklearn
            from mlflow import MlflowClient

            mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
            name = params["mlflow"]["registered_model_name"]
            alias = params["service"]["model_alias"]
            model_uri = f"models:/{name}@{alias}"

            self.check_signature(model_uri, params)

            mv = MlflowClient().get_model_version_by_alias(name, alias)
            self.model = mlflow.sklearn.load_model(model_uri)
            self.version = f"registry:{name}@{alias} (v{mv.version})"
            log.info("Модель загружена из MLflow Registry: %s", self.version)
            return True
        except SignatureMismatchError:
            raise
        except Exception as exc:
            log.warning("MLflow Registry недоступен (%s), берём локальный файл", exc)
            return False

    def _load_local(self, params: dict[str, Any]) -> None:
        model_path = resolve(params["service"]["model_path"])
        self.model = joblib.load(model_path)

        meta_path = resolve("models/model_meta.json")
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as file:
                meta = json.load(file)
            model_name = meta.get("model_name", "unknown")
            commit_sha = meta.get("commit_sha", "unknown")
            self.version = f"local:{model_name}@{commit_sha}"
        else:
            self.version = "local:unknown"

        log.info("Модель загружена локально: %s", self.version)


holder = ModelHolder()
