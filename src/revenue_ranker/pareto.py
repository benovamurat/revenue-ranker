"""Pareto sweep over the revenue-regularization weight.

We vary ``revenue_weight`` (alpha in the article) across a grid, retrain
the ranker, and record NDCG@k and revenue@k on a held-out split. The
resulting DataFrame is the Pareto frontier of the NDCG-vs-revenue
trade-off: the lowest weight gives the best NDCG and worst revenue,
the highest weight gives the opposite.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from revenue_ranker.data import (
    FEATURE_COLUMNS,
    RELEVANCE_ONLY_FEATURES,
    to_xy,
    train_test_split_by_query,
)
from revenue_ranker.evaluation import mean_ndcg_at_k, mean_revenue_at_k
from revenue_ranker.labels import build_relevance_labels
from revenue_ranker.rankers import LightGBMRanker, XGBoostRanker

RankerFactory = Callable[[], object]


@dataclass
class SweepResult:
    weight: float
    ndcg_at_k: float
    revenue_at_k: float


def _default_factory() -> LightGBMRanker:
    return LightGBMRanker(n_estimators=200, learning_rate=0.08, verbose=-1)


def sweep_revenue_weight(
    data: pd.DataFrame,
    weights: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    k: int = 10,
    ranker_factory: RankerFactory | None = None,
    test_frac: float = 0.25,
    seed: int | None = 42,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Train a ranker at each revenue_weight and return NDCG/revenue@k.

    Parameters
    ----------
    data : pandas.DataFrame
        Output of ``generate_search_logs`` (or a compatible schema).
    weights : iterable of float
        Values of ``revenue_weight`` to sweep.
    k : int
        Truncation for both metrics.
    ranker_factory : callable returning a fresh ranker per iteration
        Default: ``LightGBMRanker(n_estimators=200, learning_rate=0.08)``.
    test_frac : float
        Fraction of query_ids held out for evaluation.
    seed : int | None
        RNG seed for the train/test split.
    feature_cols : list of str
        Columns to use as features. Defaults to
        ``revenue_ranker.data.FEATURE_COLUMNS``.

    Returns
    -------
    DataFrame with columns ``revenue_weight``, ``ndcg_at_k``,
    ``revenue_at_k``. The relationship is (approximately) monotone at
    the endpoints even if noisy in between.
    """
    factory = ranker_factory or _default_factory
    # Default to the relevance-only feature set so the label *actually*
    # drives the NDCG/revenue trade-off. Users with a realistic feature
    # set should pass ``feature_cols=FEATURE_COLUMNS`` or their own list.
    feats = feature_cols or RELEVANCE_ONLY_FEATURES

    train_df, test_df = train_test_split_by_query(
        data, test_frac=test_frac, seed=seed
    )

    # NDCG on the held-out split is evaluated against the ground-truth
    # relevance grade (``relevance_grade``) that the synthetic generator
    # records for each row. Revenue@k is evaluated against the dense
    # ``expected_revenue`` signal (price * margin * CVR * (1 - 0.5 * return
    # rate)) -- production offline dashboards use the expected-revenue
    # proxy because realized revenue is too sparse for stable evaluation.
    # Both test-side metrics are weight-invariant; only the *training*
    # label changes across the sweep.
    test_sorted = test_df.sort_values("query_id", kind="stable").reset_index(drop=True)
    grades_te = test_sorted["relevance_grade"].to_numpy(dtype=float)
    revenues_te = test_sorted["expected_revenue"].to_numpy(dtype=float)

    rows = []
    for w in weights:
        train_labeled = train_df.copy()
        train_labeled["label"] = build_relevance_labels(
            train_labeled, revenue_weight=float(w)
        )
        X_tr, y_tr, g_tr = to_xy(train_labeled, label_col="label", feature_cols=feats)
        # For prediction we just need a sorted feature matrix + group sizes.
        X_te, _, g_te = to_xy(
            test_sorted.assign(label=0), label_col="label", feature_cols=feats
        )

        model = factory()
        model.fit(X_tr, y_tr, g_tr)
        scores = np.asarray(model.predict(X_te), dtype=float)

        ndcg = mean_ndcg_at_k(grades_te, scores, g_te, k=k)
        rev = mean_revenue_at_k(revenues_te, scores, g_te, k=k, discount=True)

        rows.append(
            {
                "revenue_weight": float(w),
                "ndcg_at_k": float(ndcg),
                "revenue_at_k": float(rev),
            }
        )

    return pd.DataFrame(rows).sort_values("revenue_weight").reset_index(drop=True)


# Re-export the ranker classes so ``from revenue_ranker.pareto import ...``
# gives a single entry point for the sweep API.
__all__ = [
    "sweep_revenue_weight",
    "LightGBMRanker",
    "XGBoostRanker",
    "SweepResult",
]
