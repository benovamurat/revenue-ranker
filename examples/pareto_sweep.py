"""Sweep the revenue-regularization weight and plot the Pareto frontier.

The sweep produces (NDCG@10, revenue@10) pairs across weights in
[0, 0.25, 0.5, 0.75, 1.0]. The lowest weight maximizes NDCG; the
highest maximizes revenue. Intermediate weights give the typical
"5 percent NDCG for 20 percent rev" kind of trade that motivates
business-objective regularization in production LambdaMART.

Run:

    python examples/pareto_sweep.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from revenue_ranker import generate_search_logs, sweep_revenue_weight  # noqa: E402


def main() -> None:
    print("Generating synthetic search logs...")
    logs = generate_search_logs(n_queries=600, docs_per_query=20, seed=7)

    weights = [0.0, 0.25, 0.5, 0.75, 1.0]
    print(f"Sweeping revenue_weight over {weights}...")
    frontier = sweep_revenue_weight(logs, weights=weights, k=10, seed=7)

    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print("\nPareto frontier:")
    print(frontier.to_string(index=False))

    baseline_ndcg = float(frontier.loc[0, "ndcg_at_k"])
    baseline_rev = float(frontier.loc[0, "revenue_at_k"])
    print("\nRelative to the pure-relevance baseline (revenue_weight=0.0):")
    for _, row in frontier.iterrows():
        d_ndcg = (row["ndcg_at_k"] - baseline_ndcg) / baseline_ndcg * 100.0
        d_rev = (row["revenue_at_k"] - baseline_rev) / max(baseline_rev, 1e-9) * 100.0
        print(
            f"  weight={row['revenue_weight']:.2f} | "
            f"dNDCG={d_ndcg:+5.2f}% | dRev={d_rev:+6.2f}%"
        )

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(
        frontier["ndcg_at_k"],
        frontier["revenue_at_k"],
        marker="o",
        color="#1e3a5f",
        linewidth=1.6,
    )
    for _, row in frontier.iterrows():
        ax.annotate(
            f" w={row['revenue_weight']:.2f}",
            (row["ndcg_at_k"], row["revenue_at_k"]),
            fontsize=8,
            color="#333333",
        )
    ax.set_xlabel("NDCG@10 (higher = more relevant ordering)")
    ax.set_ylabel("Revenue@10 (higher = more captured revenue)")
    ax.set_title("Pareto frontier: NDCG vs revenue across regularization weights")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = "pareto_frontier.png"
    fig.savefig(out_path, dpi=140)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    main()
