"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from revenue_ranker.evaluation import (
    coverage,
    mean_ndcg_at_k,
    mean_reciprocal_rank,
    mean_revenue_at_k,
    ndcg_at_k,
    revenue_at_k,
)


def test_ndcg_perfect_ranking_is_one() -> None:
    y_true = [4, 3, 2, 1, 0]
    y_score = [5.0, 4.0, 3.0, 2.0, 1.0]  # same order as y_true
    assert ndcg_at_k(y_true, y_score, k=5) == pytest.approx(1.0)


def test_ndcg_reverse_ranking_is_less_than_one() -> None:
    y_true = [4, 3, 2, 1, 0]
    y_score = [1.0, 2.0, 3.0, 4.0, 5.0]  # reverse order
    # IDCG is the same; DCG of the reversed order is lower.
    assert ndcg_at_k(y_true, y_score, k=5) < 0.7


def test_ndcg_zero_relevance_returns_zero() -> None:
    # IDCG = 0 when no items are relevant -> convention: return 0.0.
    assert ndcg_at_k([0, 0, 0], [1.0, 2.0, 3.0], k=3) == 0.0


def test_ndcg_is_bounded() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        y_true = rng.integers(0, 5, size=15).astype(float)
        y_score = rng.normal(size=15)
        v = ndcg_at_k(y_true, y_score, k=10)
        assert 0.0 <= v <= 1.0 + 1e-9


def test_revenue_at_k_matches_sum_when_undiscounted() -> None:
    revenues = [5.0, 3.0, 10.0, 2.0]
    y_score = [0.1, 0.2, 0.9, 0.4]  # top-2 are items 2 (rev=10), 3 (rev=2) ...
    # top-2 by score: indexes sorted desc = [2, 3, 1, 0] -> [10, 2]
    assert revenue_at_k(revenues, y_score, k=2, discount=False) == pytest.approx(12.0)


def test_revenue_at_k_discount_is_at_most_undiscounted() -> None:
    revenues = [5.0, 3.0, 10.0, 2.0]
    y_score = [0.1, 0.2, 0.9, 0.4]
    disc = revenue_at_k(revenues, y_score, k=4, discount=True)
    flat = revenue_at_k(revenues, y_score, k=4, discount=False)
    assert disc <= flat + 1e-9


def test_mrr_finds_first_relevant() -> None:
    y_true = [0, 0, 1, 0, 1]
    y_score = [0.1, 0.2, 0.4, 0.8, 0.9]  # order: 4,3,2,1,0
    # rank 1 is idx 4 (relevant) -> 1/1 = 1.0.
    assert mean_reciprocal_rank(y_true, y_score) == pytest.approx(1.0)


def test_mrr_returns_zero_when_nothing_relevant() -> None:
    y_true = [0, 0, 0]
    y_score = [0.5, 0.3, 0.9]
    assert mean_reciprocal_rank(y_true, y_score) == 0.0


def test_coverage_bounds() -> None:
    assert coverage([1, 2, 3], catalog_size=10) == pytest.approx(0.3)
    assert coverage([1, 1, 1], catalog_size=10) == pytest.approx(0.1)
    assert coverage([], catalog_size=10) == 0.0
    with pytest.raises(ValueError):
        coverage([1], catalog_size=0)


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        ndcg_at_k([1, 2], [1.0, 2.0, 3.0], k=2)


def test_mean_ndcg_averages_groups() -> None:
    # Two queries of size 3, both ranked optimally -> mean NDCG = 1.0.
    y_true = [2, 1, 0, 3, 2, 1]
    y_score = [3.0, 2.0, 1.0, 3.0, 2.0, 1.0]
    groups = [3, 3]
    assert mean_ndcg_at_k(y_true, y_score, groups, k=3) == pytest.approx(1.0)


def test_mean_revenue_averages_groups() -> None:
    revenues = [1.0, 0.0, 0.0, 5.0, 5.0, 0.0]
    y_score = [1.0, 0.5, 0.25, 0.9, 0.8, 0.1]
    groups = [3, 3]
    val = mean_revenue_at_k(revenues, y_score, groups, k=2, discount=False)
    # Q1: top-2 of [1,0,0] by score [1,.5,.25] -> [1,0] -> sum 1
    # Q2: top-2 of [5,5,0] by score [.9,.8,.1] -> [5,5] -> sum 10
    # Mean = (1 + 10) / 2 = 5.5
    assert val == pytest.approx(5.5)
