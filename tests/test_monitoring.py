"""Тесты мониторинга дрейфа (Evidently) и сегментного quality gate."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import TARGET
from src.data.generate import generate
from src.evaluate import check_segment_gates, evaluate_segments
from src.monitoring.drift import build_report, summarize

SplitDfs = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]


def test_segment_gate_passes_on_clean_model(
    trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str], params: dict[str, Any]
) -> None:
    """На здоровой модели все крупные сегменты по 3 разбиениям проходят gate."""
    _, _, test_df = split_dfs
    proba = trained_pipeline.predict_proba(test_df[cols])[:, 1]
    overall_auc = float(roc_auc_score(test_df[TARGET], proba))

    segments = evaluate_segments(
        test_df,
        proba,
        overall_auc=overall_auc,
        min_segment_size=int(params["evaluate"]["min_segment_size"]),
        min_roc_auc_segment=float(params["evaluate"]["min_roc_auc_segment"]),
    )

    dimensions = {seg["dimension"] for seg in segments}
    assert dimensions == {"contract_type", "internet_service", "tenure_group"}
    assert check_segment_gates(segments) == []


def test_segment_gate_catches_single_segment_degradation(params: dict[str, Any]) -> None:
    """Если деградирует один крупный сегмент, общий ROC-AUC может остаться >= 0.75,
    но сегментный gate обязан поймать просадку."""
    df = generate(n=2500, seed=123, drift=False)
    rng = np.random.default_rng(0)

    # Хорошие вероятности по всему датасету (сильная корреляция с таргетом)
    proba = np.where(df[TARGET].to_numpy() == 1, 0.80, 0.20) + rng.normal(0.0, 0.12, size=len(df))
    proba = np.clip(proba, 0.01, 0.99)

    # Ломаем прогнозы только в одном крупном сегменте (internet_service == "none", ~400 строк)
    broken_mask = (df["internet_service"] == "none").to_numpy()
    assert int(broken_mask.sum()) > 200
    proba[broken_mask] = rng.uniform(0.05, 0.95, size=int(broken_mask.sum()))

    overall_auc = float(roc_auc_score(df[TARGET], proba))
    assert overall_auc >= float(params["evaluate"]["min_roc_auc"]), (
        f"общий ROC-AUC должен остаться выше общего gate, получено {overall_auc:.4f}"
    )

    segments = evaluate_segments(
        df,
        proba,
        overall_auc=overall_auc,
        min_segment_size=200,
        min_roc_auc_segment=0.70,
    )
    failed = check_segment_gates(segments)
    failed_pairs = {(s["dimension"], s["segment"]) for s in failed}
    assert ("internet_service", "none") in failed_pairs


def test_segment_gate_skips_small_segments() -> None:
    """Сегменты размером <= min_segment_size не должны ронять gate из-за шума малой выборки."""
    df = generate(n=400, seed=99, drift=False)
    rng = np.random.default_rng(7)
    proba = rng.uniform(0.05, 0.95, size=len(df))  # случайные прогнозы (ROC-AUC ~ 0.5)

    segments = evaluate_segments(
        df,
        proba,
        overall_auc=0.5,
        min_segment_size=500,
        min_roc_auc_segment=0.70,
    )
    assert len(segments) > 0
    assert all(not seg["checked"] for seg in segments)
    assert check_segment_gates(segments) == []


def test_drift_report_detects_shifted_data(params: dict[str, Any]) -> None:
    """Evidently обнаруживает дрейф на синтетических данных следующего квартала (--drift)."""
    ref = generate(n=1500, seed=42, drift=False)
    cur = generate(n=1500, seed=1042, drift=True)

    report = build_report(ref, cur, params)
    summary = summarize(report)

    assert summary["dataset_drift"] is True
    assert summary["n_drifted_columns"] >= 3
    assert "monthly_charges" in summary["drifted_columns"]
    assert "num_support_calls" in summary["drifted_columns"]


def test_drift_report_no_drift_on_same_distribution(params: dict[str, Any]) -> None:
    """Две независимые выборки из одного распределения не должны срабатывать как дрейф."""
    ref = generate(n=1500, seed=42, drift=False)
    cur = generate(n=1500, seed=99, drift=False)

    report = build_report(ref, cur, params)
    summary = summarize(report)

    assert summary["dataset_drift"] is False
    assert summary["n_drifted_columns"] == 0
    assert summary["drifted_columns"] == []
