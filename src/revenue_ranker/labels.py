"""Relevance label construction from e-commerce interaction signals.

The core idea: a click is weak evidence of relevance, a cart-add is stronger,
a purchase is the strongest. We compose a graded label (0..4) by combining
these behavioral weights with a revenue term (price * margin).

The ``revenue_weight`` parameter controls the tension between pure relevance
(weight = 0.0, behavior only) and pure revenue (weight = 1.0, behavior
scaled entirely by expected margin contribution).
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

DEFAULT_WEIGHTS: Mapping[str, float] = {
    "impression": 0.0,
    "click": 1.0,
    "cart": 5.0,
    "purchase": 20.0,
}

# Standard LETOR-style graded labels go 0..4. We keep the same range so the
# output plugs into lightgbm/xgboost rankers without surprising anyone.
MAX_GRADE = 4.0


def build_relevance_labels(
    interactions_df: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    revenue_weight: float = 0.7,
    max_grade: float = MAX_GRADE,
    integer_labels: bool = True,
) -> pd.Series:
    """Construct graded relevance labels from interaction + revenue signals.

    Parameters
    ----------
    interactions_df : DataFrame
        Must contain columns ``click``, ``cart``, ``purchase`` (0/1 indicators)
        and ``revenue`` (expected or realized revenue per impression, in any
        currency unit; only relative scale matters).
    weights : mapping of action -> numeric weight
        Weights for each action type. Defaults: click=1, cart=5, purchase=20.
        Intuition: one purchase is worth 20 clicks of weak evidence.
    revenue_weight : float in [0, 1]
        The regularization knob. 0.0 ignores revenue; 1.0 weights behavior
        entirely by relative revenue. Intermediate values interpolate.
    max_grade : float
        Cap on the final label. Five-grade (0..4) is the LETOR convention.
    integer_labels : bool
        If True (default), round to integer grades -- required by LightGBM's
        ranking objective. If False, return continuous scores in [0, max_grade].

    Returns
    -------
    Series of labels with the same index as ``interactions_df``. Dtype is
    int when ``integer_labels`` is True, float otherwise.
    """
    if not 0.0 <= revenue_weight <= 1.0:
        raise ValueError("revenue_weight must be in [0, 1]")

    w = dict(DEFAULT_WEIGHTS)
    if weights is not None:
        w.update(weights)

    for col in ("click", "cart", "purchase", "revenue"):
        if col not in interactions_df.columns:
            raise KeyError(f"interactions_df missing column: {col}")

    click = interactions_df["click"].astype(float).to_numpy()
    cart = interactions_df["cart"].astype(float).to_numpy()
    purchase = interactions_df["purchase"].astype(float).to_numpy()
    revenue = interactions_df["revenue"].astype(float).to_numpy()

    # Raw behavioral score before any revenue term.
    behavior = (
        w["click"] * click
        + w["cart"] * cart
        + w["purchase"] * purchase
    )

    # Normalize revenue against its own mean so the regularizer is
    # scale-invariant. Items with above-average revenue get a multiplier > 1.
    mean_rev = float(revenue.mean())
    if mean_rev <= 0:
        rev_multiplier = np.ones_like(revenue)
    else:
        rev_multiplier = revenue / mean_rev

    # Convex combination: at revenue_weight=0 we recover pure behavior,
    # at 1.0 we fully weight by relative revenue.
    combined = behavior * ((1.0 - revenue_weight) + revenue_weight * rev_multiplier)

    # Map continuous score to graded labels via a top-heavy squash.
    # log1p keeps the scale readable across catalogues with different volumes.
    squashed = np.log1p(combined)
    max_observed = squashed.max()
    if max_observed > 0:
        scaled = squashed / max_observed * max_grade
    else:
        scaled = np.zeros_like(squashed)

    if integer_labels:
        # Round to integer grades (0..max_grade). Required by LightGBM
        # ranking; XGBoost accepts the same integer labels cleanly.
        rounded = np.clip(np.rint(scaled), 0, int(max_grade)).astype(int)
        return pd.Series(rounded, index=interactions_df.index, name="label")

    return pd.Series(scaled, index=interactions_df.index, name="label")
