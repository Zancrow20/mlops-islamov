"""Собирает таблицу топ-5 прогонов из MLflow в reports/LEADERBOARD.md."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]


def load_params() -> dict[str, Any]:
    with open(ROOT / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_champion_run_id(client: MlflowClient, model_name: str) -> str | None:
    """Возвращает run_id текущего чемпиона из Model Registry (если он уже есть)."""
    try:
        mv = client.get_model_version_by_alias(model_name, "champion")
        return mv.run_id
    except Exception:
        pass
    try:
        versions = client.get_latest_versions(model_name, stages=["Production"])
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

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    client = MlflowClient()
    champion_run_id = get_champion_run_id(client, mlflow_cfg["registered_model_name"])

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

    out_path = ROOT / "reports" / "LEADERBOARD.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Лидерборд сохранён в {out_path} ({len(runs)} прогонов)")


if __name__ == "__main__":
    main()
