"""Quickstart: synthesize a search log, build revenue-weighted labels,
train LambdaMART via LightGBM, then evaluate NDCG@10 and revenue@10.

Run from the repo root after ``pip install -e .``:

    python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np

from revenue_ranker import (
    LightGBMRanker,
    XGBoostRanker,
    build_relevance_labels,
    generate_search_logs,
)
from revenue_ranker.data import (  # noqa: F401
    FEATURE_COLUMNS,
    RELEVANCE_ONLY_FEATURES,
    to_xy,
    train_test_split_by_query,
)
from revenue_ranker.evaluation import mean_ndcg_at_k, mean_revenue_at_k


def main() -> None:
    print("Generating synthetic search logs...")
    logs = generate_search_logs(n_queries=400, docs_per_query=20, seed=11)

    train_df, test_df = train_test_split_by_query(logs, test_frac=0.25, seed=11)
    train_df = train_df.copy()
    test_df = test_df.copy()

    # To make the label weight *binding*, restrict the model's feature set
    # to relevance signals (BM25, semantic sim, category match, freshness,
    # position). Without price/margin/CVR, the label is the only channel
    # through which revenue information enters the model.
    features = RELEVANCE_ONLY_FEATURES

    # Two training label sets: pure relevance (weight=0) and
    # revenue-regularized (weight=0.7). Both are derived from the same
    # click/cart/purchase signal; only the revenue tilt differs.
    train_df["label_rel"] = build_relevance_labels(train_df, revenue_weight=0.0)
    train_df["label_rev"] = build_relevance_labels(train_df, revenue_weight=0.7)

    X_tr_rel, y_tr_rel, g_tr = to_xy(train_df, label_col="label_rel", feature_cols=features)
    X_tr_rev, y_tr_rev, _ = to_xy(train_df, label_col="label_rev", feature_cols=features)

    # Evaluate NDCG against the ground-truth relevance grade the generator
    # records, and revenue@k against the realized revenue. This decouples
    # the two axes cleanly.
    test_sorted = test_df.sort_values("query_id", kind="stable").reset_index(drop=True)
    X_te = test_sorted[features].to_numpy(dtype=float)
    grades_te = test_sorted["relevance_grade"].to_numpy(dtype=float)
    # Use the dense expected-revenue signal rather than realized revenue
    # so the metric is stable across training seeds.
    revenues_te = test_sorted["expected_revenue"].to_numpy(dtype=float)
    g_te = test_sorted.groupby("query_id", sort=False).size().to_numpy(dtype=int)

    print("\nTraining LambdaMART (LightGBM) on pure-relevance labels...")
    rel_model = LightGBMRanker(n_estimators=250, learning_rate=0.08)
    rel_model.fit(X_tr_rel, y_tr_rel, g_tr)

    print("Training LambdaMART (LightGBM) on revenue-regularized labels...")
    rev_model = LightGBMRanker(n_estimators=250, learning_rate=0.08)
    rev_model.fit(X_tr_rev, y_tr_rev, g_tr)

    # Optional: a second family for comparison.
    print("Training XGBoost pairwise ranker on revenue-regularized labels...")
    xgb_model = XGBoostRanker(n_estimators=250, learning_rate=0.08)
    xgb_model.fit(X_tr_rev, y_tr_rev, g_tr)

    print("\nEvaluating on held-out queries (k=10)...")
    print("NDCG is measured against ground-truth relevance grades;")
    print("revenue is measured against expected revenue per impression")
    print("(price * margin * CVR * (1 - 0.5 * return_rate)).\n")
    for name, model in [
        ("LightGBM + pure relevance labels  ", rel_model),
        ("LightGBM + revenue-weighted (0.7) ", rev_model),
        ("XGBoost  + revenue-weighted (0.7) ", xgb_model),
    ]:
        scores = np.asarray(model.predict(X_te), dtype=float)
        ndcg = mean_ndcg_at_k(grades_te, scores, g_te, k=10)
        rev = mean_revenue_at_k(revenues_te, scores, g_te, k=10, discount=True)
        print(f"  {name} | NDCG@10 = {ndcg:.4f} | revenue@10 = {rev:7.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
