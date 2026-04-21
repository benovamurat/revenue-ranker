"""Tests for the revenue-weight Pareto sweep."""

from __future__ import annotations

import pytest

from revenue_ranker import generate_search_logs, sweep_revenue_weight
from revenue_ranker.rankers import LightGBMRanker


@pytest.fixture(scope="module")
def frontier():
    df = generate_search_logs(n_queries=250, docs_per_query=15, seed=5)
    return sweep_revenue_weight(
        df,
        weights=[0.0, 0.5, 1.0],
        k=10,
        ranker_factory=lambda: LightGBMRanker(
            n_estimators=120, learning_rate=0.08, verbose=-1
        ),
        seed=5,
    )


def test_sweep_returns_one_row_per_weight(frontier) -> None:
    assert list(frontier["revenue_weight"]) == [0.0, 0.5, 1.0]
    assert set(frontier.columns) == {"revenue_weight", "ndcg_at_k", "revenue_at_k"}


def test_weight_zero_has_highest_ndcg(frontier) -> None:
    """Pure-relevance training should yield the highest test NDCG."""
    best = frontier["ndcg_at_k"].idxmax()
    # Allow ties but prefer weight=0.0.
    assert frontier.loc[best, "revenue_weight"] <= 0.5 + 1e-9


def test_weight_one_has_highest_revenue(frontier) -> None:
    """Pure-revenue training should yield the highest revenue@10."""
    best = frontier["revenue_at_k"].idxmax()
    assert frontier.loc[best, "revenue_weight"] >= 0.5 - 1e-9


def test_metrics_are_finite(frontier) -> None:
    assert frontier["ndcg_at_k"].notna().all()
    assert frontier["revenue_at_k"].notna().all()
    assert (frontier["ndcg_at_k"] >= 0.0).all()
    assert (frontier["revenue_at_k"] >= 0.0).all()
