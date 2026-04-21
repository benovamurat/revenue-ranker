"""Offline evaluation metrics: NDCG@k, revenue@k, MRR, coverage.

All metrics operate on a single ranked list. To aggregate across queries,
call the metric once per query and average (see ``_by_group``).
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def _check_equal_length(a: Sequence, b: Sequence) -> None:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")


def _top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    if k <= 0:
        return np.array([], dtype=int)
    # argpartition is O(n); we then sort the top-k slice for a stable order.
    part = np.argpartition(-scores, kth=k - 1)[:k]
    order = np.argsort(-scores[part], kind="stable")
    return part[order]


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Discounted Cumulative Gain at k with the 2^rel - 1 gain formulation."""
    rel = np.asarray(list(relevances)[:k], dtype=float)
    if rel.size == 0:
        return 0.0
    gains = np.power(2.0, rel) - 1.0
    # Positions are 1-indexed: i=1 -> log2(2) = 1.
    discounts = 1.0 / np.log2(np.arange(1, rel.size + 1) + 1.0)
    return float(np.sum(gains * discounts))


def ndcg_at_k(
    y_true: Sequence[float],
    y_score: Sequence[float],
    k: int = 10,
) -> float:
    """Normalized DCG at k. Returns 0.0 for all-zero relevance (IDCG = 0)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_score_arr = np.asarray(y_score, dtype=float)
    _check_equal_length(y_true_arr, y_score_arr)

    if y_true_arr.size == 0:
        return 0.0

    top = _top_k_indices(y_score_arr, k)
    dcg = dcg_at_k(y_true_arr[top], k)
    ideal = np.sort(y_true_arr)[::-1]
    idcg = dcg_at_k(ideal, k)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def revenue_at_k(
    revenues: Sequence[float],
    y_score: Sequence[float],
    k: int = 10,
    discount: bool = True,
) -> float:
    """Revenue captured in the top-k ranking.

    Parameters
    ----------
    revenues : per-item expected or realized revenue in catalogue units
    y_score : predicted ranking scores
    k : truncation depth
    discount : if True, apply a log2 position discount (revDCG style);
        if False, return the raw sum of revenue in the top-k.

    The default is the discounted variant because it corresponds to
    position-weighted expected revenue per impression.
    """
    rev = np.asarray(revenues, dtype=float)
    scr = np.asarray(y_score, dtype=float)
    _check_equal_length(rev, scr)

    top = _top_k_indices(scr, k)
    captured = rev[top]
    if not discount:
        return float(captured.sum())
    discounts = 1.0 / np.log2(np.arange(1, captured.size + 1) + 1.0)
    return float(np.sum(captured * discounts))


def mean_reciprocal_rank(
    y_true: Sequence[float],
    y_score: Sequence[float],
    threshold: float = 1.0,
) -> float:
    """MRR treating any item with ``y_true >= threshold`` as a relevant hit."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_score_arr = np.asarray(y_score, dtype=float)
    _check_equal_length(y_true_arr, y_score_arr)
    if y_true_arr.size == 0:
        return 0.0

    order = np.argsort(-y_score_arr, kind="stable")
    for rank, idx in enumerate(order, start=1):
        if y_true_arr[idx] >= threshold:
            return 1.0 / rank
    return 0.0


def coverage(
    ranked_item_ids: Iterable[int], catalog_size: int
) -> float:
    """Fraction of the catalogue that appears in any top-k ranking seen.

    Useful as a diversity / long-tail diagnostic: a ranker that always
    surfaces the same items has low coverage, which is a leading indicator
    of marketplace concentration (see the fairness discussion).
    """
    if catalog_size <= 0:
        raise ValueError("catalog_size must be > 0")
    seen = set()
    for item_id in ranked_item_ids:
        seen.add(int(item_id))
    return len(seen) / float(catalog_size)


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------


def _by_group(
    values: np.ndarray,
    y_score: np.ndarray,
    groups: Sequence[int],
    metric,
    **kwargs,
) -> np.ndarray:
    offset = 0
    out = []
    for gsize in groups:
        s = slice(offset, offset + gsize)
        out.append(metric(values[s], y_score[s], **kwargs))
        offset += gsize
    return np.asarray(out, dtype=float)


def mean_ndcg_at_k(
    y_true: Sequence[float],
    y_score: Sequence[float],
    groups: Sequence[int],
    k: int = 10,
) -> float:
    """Mean NDCG@k across query groups (standard IR aggregation)."""
    scores = _by_group(
        np.asarray(y_true, dtype=float),
        np.asarray(y_score, dtype=float),
        groups,
        ndcg_at_k,
        k=k,
    )
    return float(scores.mean()) if scores.size else 0.0


def mean_revenue_at_k(
    revenues: Sequence[float],
    y_score: Sequence[float],
    groups: Sequence[int],
    k: int = 10,
    discount: bool = True,
) -> float:
    """Mean discounted revenue@k across query groups."""
    scores = _by_group(
        np.asarray(revenues, dtype=float),
        np.asarray(y_score, dtype=float),
        groups,
        revenue_at_k,
        k=k,
        discount=discount,
    )
    return float(scores.mean()) if scores.size else 0.0
