"""Тесты препроцессора признаков (ColumnTransformer)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.prepare import clean
from src.features import build_preprocessor


def test_unknown_category_does_not_crash(
    params: dict[str, Any], raw_df: pd.DataFrame, cols: list[str]
) -> None:
    """На проде придёт категория, которой не было в обучении.
    Сервис обязан вернуть предсказание, а не 500-ю ошибку."""
    df = clean(raw_df)[cols]
    pre = build_preprocessor(params).fit(df)

    unseen = df.head(1).copy()
    unseen.loc[:, "contract_type"] = "lifetime"

    transformed = pre.transform(unseen)
    assert transformed.shape[0] == 1
    assert not np.isnan(transformed).any()


def test_column_order_does_not_matter(params: dict[str, Any], raw_df: pd.DataFrame, cols: list[str]) -> None:
    """ColumnTransformer выбирает колонки по имени, а не по позиции:
    клиент, приславший JSON-поля в другом порядке, получит тот же вектор."""
    df = clean(raw_df)[cols]
    pre = build_preprocessor(params).fit(df)

    sample = df.head(10)
    shuffled = sample[list(reversed(cols))]
    np.testing.assert_allclose(pre.transform(sample), pre.transform(shuffled))
