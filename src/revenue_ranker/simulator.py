"""Small search-session simulator for A/B-style offline experiments.

The simulator maintains a known-optimal ranking per query so a model can
be graded against ground truth. It also supports pair-wise comparison of
two rankers with per-query revenue, NDCG, and click deltas -- the
ingredients of an offline "A/B estimate" before committing to a live
experiment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from revenue_ranker.data import generate_search_logs
from revenue_ranker.evaluation import ndcg_at_k, revenue_at_k


@dataclass
class SessionResult:
    query_id: int
    ndcg: float
    revenue: float
    clicks: int

    def asdict(self) -> dict[str, float]:
        return {
            "query_id": self.query_id,
            "ndcg": self.ndcg,
            "revenue": self.revenue,
            "clicks": self.clicks,
        }


@dataclass
class SearchSessionSimulator:
    """Reproducible synthetic search sessions with a known optimal ranking.

    Parameters
    ----------
    n_queries, n_docs : int
        Number of queries and documents-per-query.
    seed : int | None
        RNG seed for reproducibility.
    k : int
        Evaluation truncation.
    """

    n_queries: int = 200
    n_docs: int = 20
    seed: int | None = 7
    k: int = 10

    logs: pd.DataFrame = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.logs = generate_search_logs(
            n_queries=self.n_queries,
            docs_per_query=self.n_docs,
            seed=self.seed,
        )

    # -- Access helpers -----------------------------------------------------
    def queries(self) -> np.ndarray:
        return self.logs["query_id"].unique()

    def query_slice(self, qid: int) -> pd.DataFrame:
        return self.logs[self.logs["query_id"] == qid]

    def optimal_ranking(self, qid: int) -> np.ndarray:
        """Doc ids in descending order of latent true_quality."""
        q = self.query_slice(qid)
        order = np.argsort(-q["true_quality"].to_numpy())
        return q["doc_id"].to_numpy()[order]

    # -- Scoring ------------------------------------------------------------
    def score_ranker(
        self,
        predict_fn,
        labels: pd.Series | np.ndarray | None = None,
    ) -> list[SessionResult]:
        """Run every query through ``predict_fn`` and return per-query metrics.

        ``predict_fn`` takes a feature DataFrame (the query-slice) and returns
        a 1-D array of scores (higher = better).

        If ``labels`` is omitted, we fall back to ``true_quality`` so the
        simulator can be run without first constructing explicit labels.
        """
        if labels is None:
            y = self.logs["true_quality"].to_numpy()
        else:
            y = np.asarray(labels, dtype=float)

        results = []
        for qid in self.queries():
            mask = self.logs["query_id"].to_numpy() == qid
            q = self.logs[mask]
            scores = np.asarray(predict_fn(q), dtype=float)
            y_q = y[mask]
            rev_q = q["revenue"].to_numpy()

            ndcg = ndcg_at_k(y_q, scores, k=self.k)
            rev = revenue_at_k(rev_q, scores, k=self.k, discount=True)

            # Simulated click count under position bias: a click happens if
            # historical click fires and the item lands in the top-k.
            order = np.argsort(-scores, kind="stable")[: self.k]
            clicks = int(q["click"].to_numpy()[order].sum())

            results.append(
                SessionResult(query_id=int(qid), ndcg=ndcg, revenue=rev, clicks=clicks)
            )
        return results

    # -- A/B comparison -----------------------------------------------------
    def ab_compare(
        self,
        predict_a,
        predict_b,
        labels: pd.Series | np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Pair-wise offline A/B estimate across the query set.

        Returns a DataFrame with per-query deltas plus aggregate means.
        Use this as a sanity check before a live experiment: large positive
        deltas with low variance are a reasonable pre-condition for shipping
        traffic to the challenger.
        """
        a = self.score_ranker(predict_a, labels=labels)
        b = self.score_ranker(predict_b, labels=labels)
        rows = []
        for ra, rb in zip(a, b):
            rows.append(
                {
                    "query_id": ra.query_id,
                    "ndcg_a": ra.ndcg,
                    "ndcg_b": rb.ndcg,
                    "delta_ndcg": rb.ndcg - ra.ndcg,
                    "revenue_a": ra.revenue,
                    "revenue_b": rb.revenue,
                    "delta_revenue": rb.revenue - ra.revenue,
                    "clicks_a": ra.clicks,
                    "clicks_b": rb.clicks,
                    "delta_clicks": rb.clicks - ra.clicks,
                }
            )
        df = pd.DataFrame(rows)

        summary = pd.DataFrame(
            [
                {
                    "query_id": "MEAN",
                    "ndcg_a": df["ndcg_a"].mean(),
                    "ndcg_b": df["ndcg_b"].mean(),
                    "delta_ndcg": df["delta_ndcg"].mean(),
                    "revenue_a": df["revenue_a"].mean(),
                    "revenue_b": df["revenue_b"].mean(),
                    "delta_revenue": df["delta_revenue"].mean(),
                    "clicks_a": df["clicks_a"].mean(),
                    "clicks_b": df["clicks_b"].mean(),
                    "delta_clicks": df["delta_clicks"].mean(),
                }
            ]
        )
        return pd.concat([df, summary], ignore_index=True)
