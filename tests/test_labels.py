"""Tests for label construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from revenue_ranker.labels import build_relevance_labels


def _make_df(n: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "click": rng.binomial(1, 0.30, size=n),
            "cart": rng.binomial(1, 0.10, size=n),
            "purchase": rng.binomial(1, 0.04, size=n),
            "revenue": rng.uniform(0.0, 50.0, size=n),
        }
    )


def test_labels_are_bounded() -> None:
    df = _make_df()
    y = build_relevance_labels(df, revenue_weight=0.5)
    assert (y >= 0.0).all()
    assert (y <= 4.0 + 1e-9).all()


def test_pure_relevance_ignores_revenue() -> None:
    """At revenue_weight=0, changing the revenue column must not change labels."""
    df = _make_df(seed=1)
    y1 = build_relevance_labels(df, revenue_weight=0.0)

    df2 = df.copy()
    df2["revenue"] = df2["revenue"] * 10.0 + 100.0
    y2 = build_relevance_labels(df2, revenue_weight=0.0)

    np.testing.assert_allclose(y1.values, y2.values)


def test_monotone_in_behavior_weights() -> None:
    """Heavier purchase weight must push labels for purchased items up."""
    df = pd.DataFrame(
        {
            "click": [1, 1, 1, 1],
            "cart": [0, 1, 0, 1],
            "purchase": [0, 0, 1, 1],
            "revenue": [1.0, 1.0, 1.0, 1.0],
        }
    )
    # Use continuous labels here so rounding doesn't mask the relative
    # effect of weight changes.
    low = build_relevance_labels(
        df,
        weights={"click": 1, "cart": 2, "purchase": 3},
        revenue_weight=0.0,
        integer_labels=False,
    )
    high = build_relevance_labels(
        df,
        weights={"click": 1, "cart": 5, "purchase": 30},
        revenue_weight=0.0,
        integer_labels=False,
    )
    # The purchase-only row should rise relative to the click-only row under
    # heavier purchase weights (relative ordering, not absolute).
    assert (high.iloc[3] - high.iloc[0]) > (low.iloc[3] - low.iloc[0])


def test_revenue_tilts_labels_toward_high_revenue_items() -> None:
    """At revenue_weight=1, high-revenue items outrank peers with same behavior."""
    df = pd.DataFrame(
        {
            "click": [1, 1, 1, 1],
            "cart": [1, 1, 1, 1],
            "purchase": [1, 1, 1, 1],
            "revenue": [1.0, 2.0, 5.0, 10.0],
        }
    )
    y = build_relevance_labels(df, revenue_weight=1.0, integer_labels=False)
    # Monotone in revenue when all behavior is identical.
    assert np.all(np.diff(y.values) >= -1e-9)


def test_invalid_revenue_weight_raises() -> None:
    df = _make_df()
    with pytest.raises(ValueError):
        build_relevance_labels(df, revenue_weight=1.5)
    with pytest.raises(ValueError):
        build_relevance_labels(df, revenue_weight=-0.01)


def test_missing_column_raises() -> None:
    df = pd.DataFrame({"click": [1], "cart": [0], "purchase": [0]})  # no revenue
    with pytest.raises(KeyError):
        build_relevance_labels(df)
