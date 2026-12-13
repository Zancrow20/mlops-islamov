"""Поведенческие, метаморфные и нагрузочные тесты обученной модели."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import TARGET
from src.train import build_pipeline

SplitDfs = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]


def test_more_support_calls_increase_churn_risk(
    trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str]
) -> None:
    """Направленный тест: больше обращений в поддержку -> выше средний риск ухода.
    Падение означает перепутанные признаки, знак коэффициента или сдвинутый таргет."""
    _, _, test_df = split_dfs
    base = test_df[cols].head(200).copy()
    calm, angry = base.copy(), base.copy()
    calm.loc[:, "num_support_calls"] = 0
    angry.loc[:, "num_support_calls"] = 8

    assert (
        trained_pipeline.predict_proba(angry)[:, 1].mean() > trained_pipeline.predict_proba(calm)[:, 1].mean()
    )


def test_longer_contract_decreases_churn_risk(
    trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str]
) -> None:
    """Направленный тест: двухлетний контракт даёт меньший риск оттока, чем помесячный."""
    _, _, test_df = split_dfs
    base = test_df[cols].head(200).copy()
    monthly, two_year = base.copy(), base.copy()
    monthly.loc[:, "contract_type"] = "month-to-month"
    two_year.loc[:, "contract_type"] = "two_year"

    assert (
        trained_pipeline.predict_proba(two_year)[:, 1].mean()
        < trained_pipeline.predict_proba(monthly)[:, 1].mean()
    )


def test_probabilities_are_valid(trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str]) -> None:
    """Вероятности лежат в [0, 1] и не схлопываются в константу."""
    _, _, test_df = split_dfs
    proba = trained_pipeline.predict_proba(test_df[cols])[:, 1]
    assert ((proba >= 0.0) & (proba <= 1.0)).all()
    assert float(proba.std()) > 0.01, "модель выдаёт почти константу — признак сломанного обучения"


def test_prediction_is_row_independent(
    trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str]
) -> None:
    """Ответ для одного клиента не зависит от соседей в батче
    (иначе /predict и /predict/batch разойдутся)."""
    _, _, test_df = split_dfs
    X = test_df[cols]
    single = float(trained_pipeline.predict_proba(X.head(1))[:, 1][0])
    in_batch = float(trained_pipeline.predict_proba(X.head(50))[:, 1][0])
    assert abs(single - in_batch) < 1e-9


def test_model_passes_quality_threshold(
    trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str]
) -> None:
    """Качество на отложенной выборке (holdout) заметно выше случайного угадывания (0.5).
    Порог 0.70 взят с запасом ниже реальных ~0.80, чтобы тест ловил катастрофу, а не шум."""
    _, _, test_df = split_dfs
    proba = trained_pipeline.predict_proba(test_df[cols])[:, 1]
    auc = float(roc_auc_score(test_df[TARGET], proba))
    assert auc > 0.70, f"ROC-AUC слишком низкий: {auc:.4f}"


@pytest.mark.slow
def test_retraining_is_deterministic(params: dict[str, Any], split_dfs: SplitDfs, cols: list[str]) -> None:
    """Два независимых обучения на одних данных с тем же конфигом дают одинаковые прогнозы."""
    train_df, _, test_df = split_dfs
    pipe_a = build_pipeline(params).fit(train_df[cols], train_df[TARGET])
    pipe_b = build_pipeline(params).fit(train_df[cols], train_df[TARGET])

    proba_a = pipe_a.predict_proba(test_df[cols])[:, 1]
    proba_b = pipe_b.predict_proba(test_df[cols])[:, 1]
    np.testing.assert_allclose(proba_a, proba_b, atol=1e-12)


def test_target_and_id_not_in_features(cols: list[str]) -> None:
    """Целевая переменная и идентификатор клиента не должны попадать в список признаков."""
    assert TARGET not in cols
    assert "customer_id" not in cols


# --- Метаморфные тесты (преобразование входа без смены смысла не меняет ответ) ---


def test_duplicate_row_does_not_change_prediction(
    trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str]
) -> None:
    """Один и тот же клиент, поданный дважды, получает одинаковый ответ."""
    _, _, test_df = split_dfs
    row = test_df[cols].head(1)
    doubled = pd.concat([row, row], ignore_index=True)
    proba = trained_pipeline.predict_proba(doubled)[:, 1]
    assert abs(float(proba[0]) - float(proba[1])) < 1e-12


def test_row_permutation_preserves_predictions(
    trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str]
) -> None:
    """Свой метаморфный тест: перестановка строк в батче переставляет ответы ровно так же.
    Нарушение означает утечку статистики между строками батча при инференсе."""
    _, _, test_df = split_dfs
    batch = test_df[cols].head(50).reset_index(drop=True)
    perm = np.random.default_rng(42).permutation(len(batch))

    proba_orig = trained_pipeline.predict_proba(batch)[:, 1]
    proba_perm = trained_pipeline.predict_proba(batch.iloc[perm])[:, 1]
    np.testing.assert_allclose(proba_perm, proba_orig[perm], atol=1e-12)


# --- Тест производительности инференса ---


@pytest.mark.slow
def test_batch_inference_is_fast_enough(
    trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str]
) -> None:
    """1000 строк должны считаться быстрее 1 секунды.
    Порог с ~100x запасом: ловит регрессию (например, fit вместо transform), а не слабый CI."""
    _, _, test_df = split_dfs
    batch = test_df[cols].sample(1000, replace=True, random_state=0)
    start = time.perf_counter()
    trained_pipeline.predict_proba(batch)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"инференс 1000 строк занял {elapsed:.2f} с"


def test_no_target_leakage_in_features(
    trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str]
) -> None:
    """Проверяет отсутствие прямой и статистической утечки таргета в признаки:
    1) TARGET отсутствует в feature_names_in_ и выходных колонках препроцессора;
    2) ни один числовой/бинарный признак не коррелирует с таргетом подозрительно сильно (|r| >= 0.90)."""
    train_df, _, _ = split_dfs

    input_features = list(trained_pipeline.feature_names_in_)
    assert TARGET not in input_features
    assert "customer_id" not in input_features

    out_features = list(trained_pipeline.named_steps["preprocess"].get_feature_names_out())
    assert all(TARGET not in name for name in out_features)

    numeric_df = train_df[cols].select_dtypes(include="number")
    corrs = numeric_df.corrwith(train_df[TARGET]).abs()
    leaked = corrs[corrs >= 0.90]
    assert leaked.empty, f"подозрение на утечку таргета в признаках: {leaked.to_dict()}"


def test_single_row_prediction(trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str]) -> None:
    """Модель корректно предсказывает на датафрейме из ровно одной строки (как /predict в API)."""
    _, _, test_df = split_dfs
    single = test_df[cols].iloc[[0]]

    proba = trained_pipeline.predict_proba(single)
    pred = trained_pipeline.predict(single)

    assert proba.shape == (1, 2)
    assert np.isclose(float(proba.sum()), 1.0)
    assert 0.0 <= float(proba[0, 1]) <= 1.0
    assert pred.shape == (1,)
    assert int(pred[0]) in (0, 1)


def test_longer_tenure_decreases_churn_risk(
    trained_pipeline: Pipeline, split_dfs: SplitDfs, cols: list[str]
) -> None:
    """Свой поведенческий тест: давний клиент (60 мес.) имеет ниже риск ухода, чем новый (1 мес.).

    Ловит поломки числового пайплайна (StandardScaler / SimpleImputer в num_pipe),
    потерю или обнуление признака tenure_months, инверсию знака коэффициентов
    и смещение таргета относительно признаков.
    """
    _, _, test_df = split_dfs
    base = test_df[cols].head(200).copy()
    newcomer, loyal = base.copy(), base.copy()

    newcomer.loc[:, "tenure_months"] = 1
    newcomer.loc[:, "total_charges"] = newcomer["monthly_charges"] * 1

    loyal.loc[:, "tenure_months"] = 60
    loyal.loc[:, "total_charges"] = loyal["monthly_charges"] * 60

    assert (
        trained_pipeline.predict_proba(loyal)[:, 1].mean()
        < trained_pipeline.predict_proba(newcomer)[:, 1].mean()
    )
