"""Загрузка модели из MLflow Model Registry (по алиасу) с фолбэком на локальный файл."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import joblib

from src.config import feature_columns, load_params, mlflow_tracking_uri, resolve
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

    def version_details(self) -> dict[str, Any]:
        """Возвращает номер версии, дату регистрации и git_sha текущего чемпиона."""
        params = load_params()
        if params["mlflow"]["enabled"]:
            try:
                import mlflow
                from mlflow import MlflowClient

                mlflow.set_tracking_uri(mlflow_tracking_uri(params))
                client = MlflowClient()
                name = params["mlflow"]["registered_model_name"]
                alias = params["service"]["model_alias"]

                # 1. Берём запись версии модели по алиасу @champion (не deprecated get_latest_versions)
                model_version = client.get_model_version_by_alias(name, alias)

                # 2. По run_id находим исходный прогон, чтобы вытащить тег git_sha
                run = client.get_run(model_version.run_id)
                registered_at = datetime.fromtimestamp(
                    model_version.creation_timestamp / 1000, tz=timezone.utc
                ).strftime("%Y-%m-%d %H:%M:%S UTC")

                return {
                    "source": "registry",
                    "name": name,
                    "alias": alias,
                    "version": model_version.version,
                    "registered_at": registered_at,
                    "git_sha": run.data.tags.get("git_sha", "unknown"),
                    "run_id": model_version.run_id,
                }
            except Exception as exc:
                log.warning("Не удалось получить детали версии из MLflow (%s)", exc)

        meta = self._read_local_meta()
        if meta is not None:
            return {
                "source": "local",
                "version": meta.get("model_name", "unknown"),
                "registered_at": None,
                "git_sha": meta.get("commit_sha", "unknown"),
            }

        return {
            "source": "local",
            "version": "unknown",
            "registered_at": None,
            "git_sha": "unknown",
        }

    def _try_registry(self, params: dict[str, Any]) -> bool:
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
        try:
            import mlflow
            import mlflow.sklearn
            from mlflow import MlflowClient

            mlflow.set_tracking_uri(mlflow_tracking_uri(params))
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

    @staticmethod
    def _read_local_meta() -> dict[str, Any] | None:
        meta_path = resolve("models/model_meta.json")
        if not meta_path.exists():
            return None
        with open(meta_path, encoding="utf-8") as file:
            return json.load(file)

    def _load_local(self, params: dict[str, Any]) -> None:
        model_path = resolve(params["service"]["model_path"])
        self.model = joblib.load(model_path)

        meta = self._read_local_meta()
        if meta is not None:
            model_name = meta.get("model_name", "unknown")
            commit_sha = meta.get("commit_sha", "unknown")
            self.version = f"local:{model_name}@{commit_sha}"
        else:
            self.version = "local:unknown"

        log.info("Модель загружена локально: %s", self.version)


holder = ModelHolder()
