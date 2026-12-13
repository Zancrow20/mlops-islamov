"""Сравнивает кандидата с текущим @champion на test.csv и промоутит при приросте >= min_delta."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TARGET, feature_columns, load_params, resolve  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402

log = setup_logging()


def eval_roc_auc(model_uri: str, x_test: pd.DataFrame, y_test: pd.Series) -> float:
    model = mlflow.sklearn.load_model(model_uri)
    proba = model.predict_proba(x_test)[:, 1]
    return float(roc_auc_score(y_test, proba))


def get_mlflow_model_uri(model_name: str, ref: str) -> str:
    """Возвращает MLflow URI: с '/' для номера версии и с '@' для алиаса."""
    sep = "/" if ref.isdigit() else "@"
    return f"models:/{model_name}{sep}{ref}"


def main() -> None:
    params = load_params()
    mlflow_cfg = params["mlflow"]
    service_cfg = params["service"]

    parser = argparse.ArgumentParser(description="Сравнить кандидата с @champion и выполнить промоут")
    parser.add_argument(
        "--candidate",
        default="challenger",
        help="Алиас кандидата (по умолчанию 'challenger') или номер версии (например, '3')",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=float(service_cfg["min_roc_auc_delta"]),
        help="Минимальный прирост ROC-AUC для перевода в Production",
    )
    args = parser.parse_args()

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    client = MlflowClient()
    model_name = mlflow_cfg["registered_model_name"]
    champ_alias = service_cfg["model_alias"]

    # 1. Находим текущего чемпиона и кандидата в реестре
    champ_mv = client.get_model_version_by_alias(model_name, champ_alias)
    champ_uri = get_mlflow_model_uri(model_name, champ_alias)

    if args.candidate.isdigit():
        cand_mv = client.get_model_version(model_name, args.candidate)
        cand_uri = get_mlflow_model_uri(model_name, args.candidate)
    else:
        cand_mv = client.get_model_version_by_alias(model_name, args.candidate)
        cand_uri = get_mlflow_model_uri(model_name, args.candidate)

    if cand_mv.version == champ_mv.version:
        log.info("Кандидат v%s уже является @%s — промоут не требуется.", cand_mv.version, champ_alias)
        return

    # 2. Загружаем отложенную тестовую выборку
    test_path = resolve(params["data"]["processed_dir"]) / "test.csv"
    test_df = pd.read_csv(test_path)
    x_test = test_df[feature_columns(params)]
    y_test = test_df[TARGET]

    # 3. Считаем ROC-AUC обеих моделей на одних и тех же данных
    champ_auc = eval_roc_auc(champ_uri, x_test, y_test)
    cand_auc = eval_roc_auc(cand_uri, x_test, y_test)
    delta = cand_auc - champ_auc

    log.info("Текущий @%s (v%s): ROC-AUC = %.4f", champ_alias, champ_mv.version, champ_auc)
    log.info("Кандидат (v%s): ROC-AUC = %.4f", cand_mv.version, cand_auc)
    log.info("Прирост (delta): %+.4f (порог: +%.4f)", delta, args.min_delta)

    # 4. Принимаем решение о промоуте
    if delta >= args.min_delta:
        client.set_registered_model_alias(model_name, champ_alias, cand_mv.version)
        client.transition_model_version_stage(model_name, champ_mv.version, "Archived")
        client.transition_model_version_stage(model_name, cand_mv.version, "Production")
        log.info(
            "PROMOTED: v%s переведена в @%s и Production (v%s -> Archived)",
            cand_mv.version,
            champ_alias,
            champ_mv.version,
        )
    else:
        log.warning(
            "REJECTED: прирост %+.4f меньше порога +%.4f, @%s остаётся v%s",
            delta,
            args.min_delta,
            champ_alias,
            champ_mv.version,
        )


if __name__ == "__main__":
    main()
