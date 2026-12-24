"""Мониторинг дрейфа данных и модели на базе Evidently.

Формирует два артефакта:
  * HTML-отчёт (`reports/drift.html`) — визуальный разбор для человека;
  * JSON-сводку (`reports/drift.json`) — машиночитаемый контракт для автоматизации.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import TARGET, feature_columns, load_params, resolve
from src.logging_setup import setup_logging

if TYPE_CHECKING:
    from evidently import ColumnMapping
    from evidently.report import Report

log = setup_logging()


def build_column_mapping(params: dict[str, Any], df_columns: list[str]) -> ColumnMapping:
    """Явно задаёт числовые, категориальные/бинарные признаки и таргет для Evidently."""
    from evidently import ColumnMapping

    features = params["features"]
    col_set = set(df_columns)
    numeric = [c for c in features["numeric"] if c in col_set]
    categorical = [c for c in list(features["categorical"]) + list(features["binary"]) if c in col_set]
    target = TARGET if TARGET in col_set else None
    return ColumnMapping(
        target=target,
        numerical_features=numeric,
        categorical_features=categorical,
    )


def build_report(reference: pd.DataFrame, current: pd.DataFrame, params: dict[str, Any]) -> Report:
    """Строит отчёт Evidently (DataDriftPreset + TargetDriftPreset при наличии таргета)."""
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
    from evidently.report import Report

    drift_share = float(params.get("monitoring", {}).get("drift_share", 0.3))
    presets: list[Any] = [DataDriftPreset(drift_share=drift_share)]
    if TARGET in reference.columns and TARGET in current.columns:
        presets.append(TargetDriftPreset())

    cols = feature_columns(params)
    keep = [c for c in cols + [TARGET] if c in reference.columns and c in current.columns]
    column_mapping = build_column_mapping(params, keep)

    report = Report(metrics=presets)
    report.run(
        reference_data=reference[keep],
        current_data=current[keep],
        column_mapping=column_mapping,
    )
    return report


def summarize(report: Report) -> dict[str, Any]:
    """Извлекает компактную JSON-сводку дрейфа из отчёта Evidently."""
    payload = report.as_dict()
    metrics = payload.get("metrics", [])

    # В evidently==0.4.40 drift_by_columns лежит в DataDriftTable (metrics[1]),
    # тогда как DatasetDriftMetric (metrics[0]) хранит только агрегированные числа.
    table_result: dict[str, Any] = {}
    dataset_result: dict[str, Any] = {}
    target_drift: dict[str, Any] | None = None

    for item in metrics:
        metric_name = item.get("metric")
        result = item.get("result", {})
        if metric_name == "DataDriftTable":
            table_result = result
        elif metric_name == "DatasetDriftMetric":
            dataset_result = result
        elif metric_name == "ColumnDriftMetric" and result.get("column_name") == TARGET:
            target_drift = {
                "detected": bool(result.get("drift_detected", False)),
                "stattest_name": str(result.get("stattest_name", "")),
                "score": float(result.get("drift_score", 0.0)),
            }

    # DatasetDriftMetric уважает переданный drift_share из DataDriftPreset,
    # а DataDriftTable хранит поколоночный drift_by_columns.
    agg = dataset_result or table_result
    by_column = table_result.get("drift_by_columns", {})
    drifted_columns = sorted(name for name, info in by_column.items() if info.get("drift_detected"))

    drift_by_column = {
        name: {
            "drift_detected": bool(info.get("drift_detected", False)),
            "stattest_name": str(info.get("stattest_name", "")),
            "drift_score": float(info.get("drift_score", 0.0)),
        }
        for name, info in sorted(by_column.items())
    }

    return {
        "dataset_drift": bool(agg.get("dataset_drift", False)),
        "share_of_drifted_columns": float(agg.get("share_of_drifted_columns", 0.0)),
        "n_drifted_columns": int(agg.get("number_of_drifted_columns", 0)),
        "n_columns": int(agg.get("number_of_columns", len(by_column))),
        "drifted_columns": drifted_columns,
        "target_drift": target_drift,
        "drift_by_column": drift_by_column,
    }


def evaluate_drift_impact(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    params: dict[str, Any],
    model_path: Path | None = None,
    use_eval_metrics: bool = True,
) -> dict[str, Any]:
    """Оценивает влияние дрейфа на прогнозы и качество текущей модели."""
    impact: dict[str, Any] = {
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
    }

    if TARGET in reference.columns:
        impact["reference_churn_rate"] = float(reference[TARGET].mean())
    if TARGET in current.columns:
        impact["current_churn_rate"] = float(current[TARGET].mean())

    resolved_model = model_path or resolve(params["service"]["model_path"])
    if not resolved_model.exists():
        log.warning("Модель %s не найдена — пропускаем оценку ROC-AUC на текущих данных", resolved_model)
        return impact

    pipe = joblib.load(resolved_model)
    cols = feature_columns(params)
    ref_proba = pipe.predict_proba(reference[cols])[:, 1]
    cur_proba = pipe.predict_proba(current[cols])[:, 1]

    impact["median_probability_reference"] = float(np.median(ref_proba))
    impact["median_probability_current"] = float(np.median(cur_proba))

    eval_metrics_path = resolve("reports/eval_metrics.json")
    ref_auc: float | None = None
    if use_eval_metrics and eval_metrics_path.exists():
        with open(eval_metrics_path, encoding="utf-8") as f:
            ref_auc = float(json.load(f)["roc_auc"])
    elif TARGET in reference.columns and reference[TARGET].nunique() >= 2:
        ref_auc = float(roc_auc_score(reference[TARGET], ref_proba))

    if ref_auc is not None:
        impact["reference_roc_auc"] = ref_auc

    if TARGET in current.columns and current[TARGET].nunique() >= 2:
        cur_auc = float(roc_auc_score(current[TARGET], cur_proba))
        impact["current_roc_auc"] = cur_auc
        if ref_auc is not None:
            impact["roc_auc_delta"] = cur_auc - ref_auc

    return impact


def main() -> None:
    parser = argparse.ArgumentParser(description="Построить отчёт о дрейфе данных (Evidently)")
    parser.add_argument("--reference", default=None, help="путь к reference CSV (по умолчанию train.csv)")
    parser.add_argument("--current", required=True, help="путь к current CSV для проверки дрейфа")
    parser.add_argument("--html-out", default=None, help="куда сохранить HTML-отчёт")
    parser.add_argument("--json-out", default=None, help="куда сохранить JSON-сводку")
    parser.add_argument("--segment-col", default=None, help="опциональная колонка для фильтрации среза")
    parser.add_argument("--segment-value", default=None, help="значение колонки среза")
    args = parser.parse_args()

    params = load_params()
    mon = params.get("monitoring", {})

    ref_path = resolve(args.reference or mon.get("reference_path", "data/processed/train.csv"))
    cur_path = resolve(args.current)
    html_path = resolve(args.html_out or mon.get("drift_html_path", "reports/drift.html"))
    json_path = resolve(args.json_out or mon.get("drift_json_path", "reports/drift.json"))

    reference = pd.read_csv(ref_path)
    current = pd.read_csv(cur_path)

    segment_meta: dict[str, str] | None = None
    if args.segment_col and args.segment_value is not None:
        reference = reference[reference[args.segment_col].astype(str) == args.segment_value].copy()
        current = current[current[args.segment_col].astype(str) == args.segment_value].copy()
        segment_meta = {"column": args.segment_col, "value": args.segment_value}
        log.info(
            "Фильтрация по срезу %s=%s: reference=%d, current=%d",
            args.segment_col,
            args.segment_value,
            len(reference),
            len(current),
        )

    report = build_report(reference, current, params)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(html_path))

    summary = summarize(report)
    summary["drift_share_threshold"] = float(mon.get("drift_share", 0.3))
    summary["segment"] = segment_meta
    summary["model_impact"] = evaluate_drift_impact(
        reference,
        current,
        params,
        use_eval_metrics=(segment_meta is None),
    )

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    impact = summary["model_impact"]
    log.info("HTML-отчёт сохранён: %s", html_path)
    log.info("JSON-сводка сохранена: %s", json_path)
    log.info(
        "Дрейф датасета: %s (%d/%d колонок = %.1f%%, порог %.0f%%) | дрейфуют: %s",
        summary["dataset_drift"],
        summary["n_drifted_columns"],
        summary["n_columns"],
        summary["share_of_drifted_columns"] * 100,
        summary["drift_share_threshold"] * 100,
        ", ".join(summary["drifted_columns"]) or "нет",
    )
    if "current_roc_auc" in impact and "reference_roc_auc" in impact:
        log.info(
            "Качество модели: ROC-AUC %.4f -> %.4f (delta %+.4f) | медиана proba: %.4f -> %.4f",
            impact["reference_roc_auc"],
            impact["current_roc_auc"],
            impact["roc_auc_delta"],
            impact["median_probability_reference"],
            impact["median_probability_current"],
        )


if __name__ == "__main__":
    main()
