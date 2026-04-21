"""Revenue Ranker: revenue-regularized Learning-to-Rank for search.

A companion implementation to
https://productphilosophy.com/articles/search-ranking-revenue-optimization-l2r
"""

from revenue_ranker.data import generate_search_logs
from revenue_ranker.evaluation import (
    coverage,
    mean_reciprocal_rank,
    ndcg_at_k,
    revenue_at_k,
)
from revenue_ranker.labels import build_relevance_labels
from revenue_ranker.pareto import sweep_revenue_weight
from revenue_ranker.rankers import LightGBMRanker, XGBoostRanker
from revenue_ranker.simulator import SearchSessionSimulator

__version__ = "0.1.0"

__all__ = [
    "build_relevance_labels",
    "LightGBMRanker",
    "XGBoostRanker",
    "ndcg_at_k",
    "revenue_at_k",
    "mean_reciprocal_rank",
    "coverage",
    "sweep_revenue_weight",
    "SearchSessionSimulator",
    "generate_search_logs",
]
