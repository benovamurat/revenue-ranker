"""Tests for the LightGBM and XGBoost rankers."""

from __future__ import annotations

import numpy as np
import pytest

from revenue_ranker import (
    LightGBMRanker,
    XGBoostRanker,
    build_relevance_labels,
    generate_search_logs,
)
from revenue_ranker.data import to_xy, train_test_split_by_query
from revenue_ranker.evaluation import mean_ndcg_at_k


@pytest.fixture(scope="module")
def split():
    df = generate_search_logs(n_queries=120, docs_per_query=15, seed=3)
    df = df.copy()
    df["label"] = build_relevance_labels(df, revenue_weight=0.0)
    train, test = train_test_split_by_query(df, test_frac=0.3, seed=3)
    X_tr, y_tr, g_tr = to_xy(train)
    X_te, y_te, g_te = to_xy(test)
    return X_tr, y_tr, g_tr, X_te, y_te, g_te


def test_lightgbm_fits_and_predicts_numeric(split) -> None:
    X_tr, y_tr, g_tr, X_te, y_te, g_te = split
    model = LightGBMRanker(n_estimators=60, learning_rate=0.1, verbose=-1)
    model.fit(X_tr, y_tr, g_tr)
    preds = model.predict(X_te)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == (X_te.shape[0],)
    assert np.isfinite(preds).all()


def test_xgboost_fits_and_predicts_numeric(split) -> None:
    X_tr, y_tr, g_tr, X_te, y_te, g_te = split
    model = XGBoostRanker(n_estimators=60, learning_rate=0.1)
    model.fit(X_tr, y_tr, g_tr)
    preds = model.predict(X_te)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == (X_te.shape[0],)
    assert np.isfinite(preds).all()


def test_lightgbm_beats_random_baseline(split) -> None:
    """A trained ranker should beat random scoring by a clear margin."""
    X_tr, y_tr, g_tr, X_te, y_te, g_te = split
    model = LightGBMRanker(n_estimators=100, learning_rate=0.1, verbose=-1)
    model.fit(X_tr, y_tr, g_tr)
    trained_ndcg = mean_ndcg_at_k(y_te, model.predict(X_te), g_te, k=10)

    rng = np.random.default_rng(0)
    rand_scores = rng.normal(size=X_te.shape[0])
    rand_ndcg = mean_ndcg_at_k(y_te, rand_scores, g_te, k=10)

    assert trained_ndcg > rand_ndcg + 0.05


def test_xgboost_beats_random_baseline(split) -> None:
    X_tr, y_tr, g_tr, X_te, y_te, g_te = split
    model = XGBoostRanker(n_estimators=100, learning_rate=0.1)
    model.fit(X_tr, y_tr, g_tr)
    trained_ndcg = mean_ndcg_at_k(y_te, model.predict(X_te), g_te, k=10)

    rng = np.random.default_rng(1)
    rand_scores = rng.normal(size=X_te.shape[0])
    rand_ndcg = mean_ndcg_at_k(y_te, rand_scores, g_te, k=10)

    assert trained_ndcg > rand_ndcg + 0.05


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError):
        LightGBMRanker().predict(np.zeros((2, 2)))
    with pytest.raises(RuntimeError):
        XGBoostRanker().predict(np.zeros((2, 2)))


def test_score_returns_mean_ndcg(split) -> None:
    X_tr, y_tr, g_tr, X_te, y_te, g_te = split
    model = LightGBMRanker(n_estimators=50, verbose=-1).fit(X_tr, y_tr, g_tr)
    s = model.score(X_te, y_te, g_te, k=10)
    assert 0.0 <= s <= 1.0 + 1e-9
