"""Learning-to-Rank wrappers with a shared fit / predict / score API.

Both rankers accept the same inputs so you can swap them in experiments:

    ranker.fit(X, y, groups)
    ranker.predict(X)
    ranker.score(X, y, groups)           # mean NDCG across queries

``groups`` is a 1-D array of query-level counts (LightGBM/XGBoost convention):
for three queries of sizes 10, 8, 12 you pass ``[10, 8, 12]``. The rows of
``X`` must already be sorted so that each contiguous block corresponds to
one query.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover - import error surfaced at runtime
    raise ImportError(
        "lightgbm>=4 is required. Install with: pip install lightgbm>=4"
    ) from exc

try:
    import xgboost as xgb
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "xgboost>=2 is required. Install with: pip install xgboost>=2"
    ) from exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ArrayLike = np.ndarray | pd.DataFrame | Sequence[Sequence[float]]


def _as_matrix(X: ArrayLike) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=float)
    return np.asarray(X, dtype=float)


def _as_vector(y: Any) -> np.ndarray:
    if isinstance(y, pd.Series):
        return y.to_numpy(dtype=float)
    return np.asarray(y, dtype=float)


def _as_groups(groups: Any) -> np.ndarray:
    arr = np.asarray(groups, dtype=int)
    if arr.ndim != 1:
        raise ValueError("groups must be a 1-D array of query sizes")
    return arr


def _mean_ndcg(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    k: int = 10,
) -> float:
    # Imported here to avoid a circular import at module load time.
    from revenue_ranker.evaluation import ndcg_at_k

    offset = 0
    scores = []
    for gsize in groups:
        block_true = y_true[offset : offset + gsize]
        block_pred = y_pred[offset : offset + gsize]
        scores.append(ndcg_at_k(block_true, block_pred, k=k))
        offset += gsize
    return float(np.mean(scores)) if scores else 0.0


# ---------------------------------------------------------------------------
# LightGBM (LambdaMART)
# ---------------------------------------------------------------------------


@dataclass
class LightGBMRanker:
    """Thin wrapper around ``lightgbm.LGBMRanker`` with LambdaMART defaults.

    The defaults (rank_xendcg objective, NDCG eval, shallow trees) track the
    setup described in Burges 2010 well enough to ship as a baseline.
    """

    n_estimators: int = 300
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = -1
    min_child_samples: int = 5
    reg_alpha: float = 0.0
    reg_lambda: float = 0.0
    random_state: int = 42
    verbose: int = -1

    model_: Any = field(default=None, init=False, repr=False)

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        groups: Sequence[int],
    ) -> "LightGBMRanker":
        Xm = _as_matrix(X)
        yv = _as_vector(y).astype(int)
        g = _as_groups(groups)

        self.model_ = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            verbose=self.verbose,
        )
        self.model_.fit(Xm, yv, group=g)
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("LightGBMRanker.fit must be called before predict")
        return self.model_.predict(_as_matrix(X))

    def score(
        self,
        X: ArrayLike,
        y: ArrayLike,
        groups: Sequence[int],
        k: int = 10,
    ) -> float:
        return _mean_ndcg(_as_vector(y), self.predict(X), _as_groups(groups), k=k)

    @property
    def feature_importances_(self) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("LightGBMRanker.fit must be called first")
        return self.model_.feature_importances_


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------


@dataclass
class XGBoostRanker:
    """Wrapper around ``xgboost.XGBRanker`` with pairwise defaults.

    XGBoost's ``rank:pairwise`` objective is a strong pairwise baseline
    (RankNet-style). For listwise gradients use ``rank:ndcg`` via the
    ``objective`` argument.
    """

    n_estimators: int = 300
    learning_rate: float = 0.1
    max_depth: int = 6
    min_child_weight: float = 1.0
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    objective: str = "rank:pairwise"
    random_state: int = 42
    tree_method: str = "hist"

    model_: Any = field(default=None, init=False, repr=False)

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        groups: Sequence[int],
    ) -> "XGBoostRanker":
        Xm = _as_matrix(X)
        yv = _as_vector(y)
        g = _as_groups(groups)

        self.model_ = xgb.XGBRanker(
            objective=self.objective,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            tree_method=self.tree_method,
        )
        self.model_.fit(Xm, yv, group=g)
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("XGBoostRanker.fit must be called before predict")
        return self.model_.predict(_as_matrix(X))

    def score(
        self,
        X: ArrayLike,
        y: ArrayLike,
        groups: Sequence[int],
        k: int = 10,
    ) -> float:
        return _mean_ndcg(_as_vector(y), self.predict(X), _as_groups(groups), k=k)

    @property
    def feature_importances_(self) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("XGBoostRanker.fit must be called first")
        return self.model_.feature_importances_
