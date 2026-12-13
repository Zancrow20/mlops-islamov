"""Собирает таблицу топ-5 прогонов из MLflow в reports/LEADERBOARD.md."""

from __future__ import annotations

import sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_params, resolve  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402

log = setup_logging()


def get_champion_run_id(client: MlflowClient, model_name: str, alias: str, stage: str) -> str | None:
    """Возвращает run_id текущего чемпиона из Model Registry (если он уже есть)."""
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
        return mv.run_id
    except Exception:
        pass
    try:
        versions = client.get_latest_versions(model_name, stages=[stage])
        if versions:
            return versions[0].run_id
    except Exception:
        pass
    return None


def format_params(row: pd.Series, model: str) -> str:
    prefix = f"params.{model}."
    items = []
    for col in sorted(row.index):
        if col.startswith(prefix) and pd.notna(row[col]):
            key = col.removeprefix(prefix)
            items.append(f"{key}={row[col]}")
    return ", ".join(items) if items else "—"


def format_metric(row: pd.Series, key: str) -> str:
    col = f"metrics.{key}"
    if col in row.index and pd.notna(row[col]):
        return f"{float(row[col]):.4f}"
    return "—"


def main() -> None:
    params = load_params()
    mlflow_cfg = params["mlflow"]
    service_cfg = params["service"]

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    client = MlflowClient()
    champion_run_id = get_champion_run_id(
        client,
        mlflow_cfg["registered_model_name"],
        service_cfg["model_alias"],
        service_cfg["model_stage"],
    )

    runs = mlflow.search_runs(
        experiment_names=[mlflow_cfg["experiment_name"]],
        order_by=["metrics.roc_auc DESC"],
        max_results=5,
    )

    lines = [
        "# Таблица лидеров MLflow (Топ-5 по ROC-AUC)",
        "",
        f"Эксперимент: `{mlflow_cfg['experiment_name']}`",
        "",
        "| Чемпион | Модель | Ключевые параметры | ROC-AUC | PR-AUC | F1 | `git_sha` | Дата (UTC) |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]

    if runs.empty:
        lines.append("| — | — | Прогонов пока нет | — | — | — | — | — |")
    else:
        for idx, (_, row) in enumerate(runs.iterrows()):
            run_id = row["run_id"]

            # До регистрации модели в реестре (Занятие 7) чемпионом отмечаем топ-1 по ROC-AUC
            is_champ = run_id == champion_run_id if champion_run_id is not None else idx == 0

            champ_mark = "🏆" if is_champ else ""
            model = (
                str(row["params.model"])
                if "params.model" in row.index and pd.notna(row["params.model"])
                else "—"
            )
            hp = format_params(row, model) if model != "—" else "—"
            roc_auc = format_metric(row, "roc_auc")
            pr_auc = format_metric(row, "pr_auc")
            f1 = format_metric(row, "f1")

            raw_sha = row.get("tags.git_sha")
            sha = f"`{raw_sha}`" if pd.notna(raw_sha) and str(raw_sha).strip() else "—"

            start_time = row.get("start_time")
            date_str = pd.Timestamp(start_time).strftime("%Y-%m-%d %H:%M") if pd.notna(start_time) else "—"

            lines.append(
                f"| {champ_mark} | `{model}` | `{hp}` | {roc_auc} | {pr_auc} | {f1} | {sha} | {date_str} |"
            )

    out_path = resolve("reports/LEADERBOARD.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Лидерборд сохранён в %s (%d прогонов)", out_path, len(runs))


if __name__ == "__main__":
    main()
