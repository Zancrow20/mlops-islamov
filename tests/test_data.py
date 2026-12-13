"""Тесты сырых данных, очистки и разбиения на выборки."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import TARGET, feature_columns
from src.data.generate import generate
from src.data.prepare import clean, split


def test_schema_is_complete(raw_df: pd.DataFrame, params: dict[str, Any]) -> None:
    """Все колонки из params.yaml и таргет присутствуют в датасете."""
    missing = set(feature_columns(params) + [TARGET]) - set(raw_df.columns)
    assert not missing, f"в датасете нет колонок: {missing}"


def test_target_is_not_degenerate(raw_df: pd.DataFrame, params: dict[str, Any]) -> None:
    """Защита от 'все нули' или 'все единицы': пороги берём из params.yaml."""
    low, high = params["validate"]["target_rate"]
    rate = float(raw_df[TARGET].mean())
    assert low < rate < high, f"подозрительный churn rate: {rate:.3f}"


def test_generation_is_reproducible() -> None:
    """Одинаковый seed гарантирует побитово одинаковый датасет."""
    a, b = generate(n=500, seed=123), generate(n=500, seed=123)
    pd.testing.assert_frame_equal(a, b)


def test_value_ranges_are_sane(raw_df: pd.DataFrame) -> None:
    """Числовые признаки лежат в физически осмысленных границах."""
    assert raw_df["tenure_months"].between(1, 120).all(), "некорректный стаж"
    assert raw_df["monthly_charges"].between(1.0, 500.0).all(), "некорректный тариф"
    assert (raw_df["num_support_calls"] >= 0).all(), "отрицательное число обращений"


def test_clean_removes_missing_without_dropping_rows(raw_df: pd.DataFrame) -> None:
    """clean() заполняет пропуски в total_charges, не удаляя строки (не dropna)."""
    assert raw_df["total_charges"].isna().any(), "в сырых данных ожидались пропуски для проверки"
    cleaned = clean(raw_df)
    assert int(cleaned.isna().sum().sum()) == 0
    assert len(cleaned) == len(raw_df)


def test_split_is_deterministic(raw_df: pd.DataFrame, params: dict[str, Any]) -> None:
    """Два вызова split() на одних данных дают идентичные train/val/test без потери строк."""
    cleaned = clean(raw_df)
    train_a, val_a, test_a = split(cleaned, params)
    train_b, val_b, test_b = split(cleaned, params)

    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(val_a, val_b)
    pd.testing.assert_frame_equal(test_a, test_b)
    assert len(train_a) + len(val_a) + len(test_a) == len(cleaned)


def test_no_duplicate_customers(
    raw_df: pd.DataFrame,
    split_dfs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Нет дублей customer_id в сырых данных и пересечений клиентов между train/val/test."""
    assert raw_df["customer_id"].is_unique, "обнаружены дубликаты customer_id"

    train_df, val_df, test_df = split_dfs
    train_ids = set(train_df["customer_id"])
    val_ids = set(val_df["customer_id"])
    test_ids = set(test_df["customer_id"])

    assert train_ids.isdisjoint(val_ids), "пересечение клиентов между train и val"
    assert train_ids.isdisjoint(test_ids), "пересечение клиентов между train и test"
    assert val_ids.isdisjoint(test_ids), "пересечение клиентов между val и test"
