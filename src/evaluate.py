"""
Скрипт evaluate.py:
1. загружает models/model.joblib;
2. считает общие метрики на data/processed/test.csv и пишет reports/eval_metrics.json, reports/roc.json;
3. проверяет общий порог качества (evaluate.min_roc_auc);
4. считает качество по сегментам (contract_type, internet_service, tenure_group),
   пишет reports/SEGMENTS.md и проверяет сегментный quality gate (evaluate.min_roc_auc_segment).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from src.config import TARGET, feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()

TENURE_BINS = [0, 12, 36, 1000]
TENURE_LABELS = ["0-12m (новички)", "13-36m (середина)", "37+m (старожилы)"]
SEGMENT_DIMENSIONS = ("contract_type", "internet_service", "tenure_group")


def add_tenure_group(df: pd.DataFrame) -> pd.Series:
    """Разбивает стаж клиента на три корзины для сегментного анализа."""
    return pd.cut(
        df["tenure_months"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
        include_lowest=True,
    )


def evaluate_segments(
    df: pd.DataFrame,
    proba: np.ndarray,
    overall_auc: float,
    min_segment_size: int = 200,
    min_roc_auc_segment: float = 0.70,
) -> list[dict[str, Any]]:
    """Считает ROC-AUC и статус сегментного quality gate по трём разбиениям."""
    work = df.copy()
    work["tenure_group"] = add_tenure_group(work)
    work["_proba"] = proba

    rows: list[dict[str, Any]] = []
    for dim in SEGMENT_DIMENSIONS:
        for segment, group in work.groupby(dim, observed=False):
            if group[TARGET].nunique() < 2:
                continue  # в срезе один класс — ROC-AUC не определён
            size = int(len(group))
            auc = float(roc_auc_score(group[TARGET], group["_proba"]))
            checked = size > min_segment_size
            passed = (not checked) or (auc >= min_roc_auc_segment)
            rows.append(
                {
                    "dimension": dim,
                    "segment": str(segment),
                    "size": size,
                    "roc_auc": auc,
                    "delta": auc - overall_auc,
                    "checked": checked,
                    "passed": passed,
                }
            )
    return rows


def check_segment_gates(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Возвращает список сегментов, нарушивших сегментный quality gate."""
    return [seg for seg in segments if not seg["passed"]]


def write_segments_report(
    segments: list[dict[str, Any]],
    overall_auc: float,
    min_segment_size: int,
    min_roc_auc_segment: float,
    path: Path,
) -> None:
    """Сохраняет Markdown-отчёт по качеству в сегментах (`reports/SEGMENTS.md`)."""
    lines = [
        "# Качество модели по сегментам (`test.csv`)",
        "",
        f"- **Общий ROC-AUC:** `{overall_auc:.4f}`",
        f"- **Сегментный quality gate:** `ROC-AUC >= {min_roc_auc_segment:.2f}` "
        f"для сегментов размером `> {min_segment_size}` объектов",
        "",
        "| Разбиение | Сегмент | Размер | ROC-AUC | Отклонение от общего | Gate |",
        "| --- | --- | ---: | ---: | ---: | :---: |",
    ]
    for seg in segments:
        if not seg["checked"]:
            gate_status = f"skip (n <= {min_segment_size})"
        elif seg["passed"]:
            gate_status = "PASS"
        else:
            gate_status = "FAIL"
        lines.append(
            f"| `{seg['dimension']}` | `{seg['segment']}` | {seg['size']} | "
            f"{seg['roc_auc']:.4f} | {seg['delta']:+.4f} | {gate_status} |"
        )

    if segments:
        weakest = min(segments, key=lambda s: s["roc_auc"])
        lines.extend(
            [
                "",
                "## Выводы",
                "",
                f"- **Самый слабый сегмент:** `{weakest['dimension']} = {weakest['segment']}` "
                f"(размер `{weakest['size']}`, `ROC-AUC = {weakest['roc_auc']:.4f}`, "
                f"отклонение `{weakest['delta']:+.4f}` от общего).",
                "- Малые сегменты (`<= 200` объектов) выводятся в отчёт для контроля, но исключены из gate "
                "из-за высокой статистической дисперсии ROC-AUC на малой выборке.",
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    params = load_params()
    data = params["data"]
    evaluate = params["evaluate"]

    # 1. Загрузить models/model.joblib.
    model_path = resolve("models/model.joblib")
    pipe = joblib.load(model_path)

    # 2. Посчитать метрики на data/processed/test.csv.
    test_path = resolve(data["processed_dir"]) / "test.csv"
    test_df = pd.read_csv(test_path)

    cols = feature_columns(params)
    X_test, y_test = test_df[cols], test_df[TARGET]

    threshold = evaluate["threshold"]
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)

    # 3. Записать reports/eval_metrics.json.
    overall_auc = float(roc_auc_score(y_test, proba))
    eval_metrics = {
        "model": params["train"]["model"],
        "threshold": threshold,
        "roc_auc": overall_auc,
        "pr_auc": float(average_precision_score(y_test, proba)),
        "f1": float(f1_score(y_test, pred)),
    }

    eval_path = resolve("reports/eval_metrics.json")
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    with open(eval_path, mode="w", encoding="utf-8") as file:
        json.dump(eval_metrics, file, indent=2)
        file.write("\n")

    log.info("Eval metrics written to %s", eval_path)

    # 4. Сохранить точки ROC-кривой для DVC plots.
    fpr, tpr, _ = roc_curve(y_test, proba)
    step = max(1, len(fpr) // 200)
    points = [{"fpr": float(a), "tpr": float(b)} for a, b in zip(fpr[::step], tpr[::step])]

    roc_path = resolve("reports/roc.json")
    with open(roc_path, "w", encoding="utf-8") as file:
        json.dump(points, file, indent=2)
        file.write("\n")

    log.info("ROC curve written to %s", roc_path)

    # 5. Посчитать качество по сегментам и записать reports/SEGMENTS.md.
    min_segment_size = int(evaluate.get("min_segment_size", 200))
    min_roc_auc_segment = float(evaluate.get("min_roc_auc_segment", 0.70))
    segments = evaluate_segments(
        test_df,
        proba,
        overall_auc=overall_auc,
        min_segment_size=min_segment_size,
        min_roc_auc_segment=min_roc_auc_segment,
    )
    segments_path = resolve("reports/SEGMENTS.md")
    write_segments_report(
        segments,
        overall_auc=overall_auc,
        min_segment_size=min_segment_size,
        min_roc_auc_segment=min_roc_auc_segment,
        path=segments_path,
    )
    log.info("Segments report written to %s", segments_path)

    # 6. Общий quality gate.
    gate = float(evaluate["min_roc_auc"])
    if overall_auc < gate:
        log.error("ROC-AUC %.4f ниже порога %.4f", overall_auc, gate)
        sys.exit(1)

    # 7. Сегментный quality gate.
    failed_segments = check_segment_gates(segments)
    if failed_segments:
        for seg in failed_segments:
            log.error(
                "Сегментный gate провален: %s=%s (n=%d) ROC-AUC %.4f < %.4f",
                seg["dimension"],
                seg["segment"],
                seg["size"],
                seg["roc_auc"],
                min_roc_auc_segment,
            )
        sys.exit(1)

    checked_count = sum(1 for seg in segments if seg["checked"])
    log.info(
        "Quality gate пройден: общий ROC-AUC %.4f >= %.4f, проверено сегментов: %d (порог >= %.4f)",
        overall_auc,
        gate,
        checked_count,
        min_roc_auc_segment,
    )


if __name__ == "__main__":
    main()
