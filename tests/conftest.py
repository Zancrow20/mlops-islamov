"""Общие фикстуры для тестов.

Главный принцип: тесты самодостаточны и не зависят от того,
запускал ли разработчик пайплайн (dvc repro / make train) до pytest.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.config import TARGET, feature_columns, load_params
from src.data.generate import generate
from src.data.prepare import clean, split
from src.train import build_pipeline


@pytest.fixture(scope="session")
def params() -> dict[str, Any]:
    return load_params()


@pytest.fixture(scope="session")
def cols(params: dict[str, Any]) -> list[str]:
    return feature_columns(params)


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    """Синтетический датасет в памяти (2000 строк — достаточно для обучения и быстро)."""
    return generate(n=2000, seed=7)


@pytest.fixture(scope="session")
def split_dfs(
    raw_df: pd.DataFrame, params: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Очищенные train/val/test, чтобы модель тестировалась на отложенной выборке."""
    return split(clean(raw_df), params)


@pytest.fixture(scope="session")
def trained_pipeline(
    params: dict[str, Any],
    split_dfs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    cols: list[str],
) -> Pipeline:
    """scope='session' обязателен: модель обучается один раз на весь прогон pytest."""
    train_df, _, _ = split_dfs
    pipe = build_pipeline(params)
    pipe.fit(train_df[cols], train_df[TARGET])
    return pipe
