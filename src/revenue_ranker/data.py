"""Synthetic e-commerce search log generator.

Each query draws ``docs_per_query`` candidate products from a synthetic
catalogue. Products have structured features (text relevance, price,
margin, conversion rate, return rate, ...) and a latent "true quality"
signal that partially drives interactions. The generator is deliberately
noisy: relevance and revenue are correlated but not identical, which is
the precondition for the NDCG-vs-revenue tension to be non-trivial.

Schema returned (pandas.DataFrame, one row per query-doc pair):

- query_id : int
- doc_id : int
- bm25 : float, text relevance proxy in [0, 5]
- semantic_sim : float in [0, 1]
- category_match : float in {0, 1}
- price : float, item price in currency units
- margin_pct : float in [0.02, 0.45]
- cvr_30d : float, historical click-through-to-purchase rate
- return_rate : float in [0, 0.30]
- promo : float in {0, 1}
- freshness_days : int, days since listing
- position : int, original position in historical ranking (1-indexed)
- click : int in {0, 1}
- cart : int in {0, 1}
- purchase : int in {0, 1}
- revenue : float, price * margin * purchase - expected_return_cost
- true_quality : float, latent signal used by the generator (not a feature)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Default feature set for LTR training. Note: ``cvr_30d``, ``margin_pct``,
# and ``return_rate`` are *economic* features -- a pure-NDCG model does not
# need them and in some shops they are intentionally excluded. We keep them
# in the default set because excluding them is a stronger statement than
# this library should make; users who want the "relevance-only features
# vs revenue-labels" ablation can pass a custom ``feature_cols``.
FEATURE_COLUMNS: list[str] = [
    "bm25",
    "semantic_sim",
    "category_match",
    "price",
    "margin_pct",
    "cvr_30d",
    "return_rate",
    "promo",
    "freshness_days",
    "position",
]

# Subset restricted to text/intent features. Useful for the classic
# "can the label alone shift revenue?" demonstration.
RELEVANCE_ONLY_FEATURES: list[str] = [
    "bm25",
    "semantic_sim",
    "category_match",
    "freshness_days",
    "position",
]


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def generate_search_logs(
    n_queries: int = 500,
    docs_per_query: int = 20,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Generate a synthetic search log suitable for LTR experiments.

    The generator uses a latent "true_quality" per doc (mixing relevance and
    revenue) to drive click, cart, and purchase events. Position bias is
    applied so that historically higher positions get inflated click rates.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for qid in range(n_queries):
        # Query-level intent: broad (high tolerance for revenue opt) vs.
        # narrow (low tolerance). Broadness controls how much the latent
        # quality is driven by revenue vs. relevance.
        broadness = float(rng.beta(2.0, 3.0))

        bm25 = rng.uniform(0.5, 5.0, size=docs_per_query)
        semantic = rng.uniform(0.2, 1.0, size=docs_per_query)
        category_match = rng.binomial(1, 0.75, size=docs_per_query).astype(float)

        price = rng.lognormal(mean=3.6, sigma=0.6, size=docs_per_query)
        price = np.clip(price, 5.0, 500.0)
        margin_pct = rng.beta(2.0, 5.0, size=docs_per_query) * 0.5 + 0.03
        margin_pct = np.clip(margin_pct, 0.02, 0.45)

        cvr_30d = rng.beta(1.2, 30.0, size=docs_per_query)  # ~0.03 mean
        return_rate = rng.beta(2.0, 20.0, size=docs_per_query)  # ~0.09 mean
        promo = rng.binomial(1, 0.18, size=docs_per_query).astype(float)
        freshness = rng.integers(0, 365, size=docs_per_query).astype(int)

        # Latent "relevance quality" -- the signal a human rater would grade.
        # This is the axis NDCG is meant to measure.
        relevance_signal = (
            0.45 * (bm25 / 5.0)
            + 0.35 * semantic
            + 0.20 * category_match
        )

        # Expected revenue per impression = price * margin * P(purchase),
        # with P(purchase) from the observed 30-day CVR. This is the
        # revenue axis. The two axes are DELIBERATELY decorrelated: some
        # items are highly relevant but low-margin (cheap generic matches);
        # some are moderately relevant but high-margin (premium alternatives).
        expected_rev_per_click = price * margin_pct * cvr_30d
        rev_signal = expected_rev_per_click / (expected_rev_per_click.max() + 1e-9)

        # The latent "user click-through quality" blends relevance (strong)
        # and revenue (weak, via promo pull). This drives the click/cart/
        # purchase events below. Crucially: the click signal is NOT the
        # same thing as pure relevance -- it is closer to the ranking
        # the existing system would produce, which is a mixture of the
        # two axes we care about.
        true_quality = (
            0.70 * relevance_signal
            + 0.20 * rev_signal
            + 0.10 * promo
            - 0.05 * (freshness / 365.0)
            + 0.05 * broadness * (rev_signal - relevance_signal)
        )
        noise = rng.normal(0.0, 0.04, size=docs_per_query)
        true_quality = true_quality + noise

        # Historical ranking = argsort of quality (descending). Position bias
        # is applied to the observed click rates.
        position = np.argsort(-true_quality).argsort() + 1  # 1-indexed

        # Position-biased click rate: higher positions get higher P(click|rel).
        pos_factor = 1.0 / np.log2(position + 1.0)
        base_click_prob = _sigmoid(4.0 * (true_quality - 0.5))
        click_prob = np.clip(base_click_prob * pos_factor, 0.0, 1.0)
        click = rng.binomial(1, click_prob)

        # Conditional on click: cart rate depends on intrinsic cvr_30d,
        # semantic match, and promo. Boosted so there is enough purchase
        # signal in the log for learning; real sites are sparser.
        cart_prob = np.where(
            click == 1,
            np.clip(5.0 * cvr_30d + 0.20 * semantic + 0.10 * promo, 0.0, 0.75),
            0.0,
        )
        cart = rng.binomial(1, cart_prob)

        purchase_prob = np.where(
            cart == 1,
            np.clip(6.0 * cvr_30d + 0.10 * category_match + 0.05 * promo, 0.0, 0.80),
            0.0,
        )
        purchase = rng.binomial(1, purchase_prob)

        # Realized revenue per impression (sparse: ~0 unless purchase=1).
        # Net of expected return cost: a return costs ~50% of margin
        # (restocking + logistics).
        gross = price * margin_pct * purchase
        expected_return_cost = price * margin_pct * 0.50 * return_rate * purchase
        revenue = gross - expected_return_cost

        # Dense expected-revenue-per-impression signal. This is the quantity
        # production offline-evaluation dashboards actually track: it is
        # low-variance (no purchase sparsity) and still penalizes low-margin
        # or low-CVR items. Pass this column as the ``revenues`` argument
        # to ``revenue_at_k`` for a stable Pareto frontier.
        expected_revenue = (
            price * margin_pct * cvr_30d * (1.0 - 0.5 * return_rate)
        )

        # Ground-truth pure-relevance grade on a 0..4 scale, derived from
        # ``relevance_signal`` alone. This is the label a perfect human
        # rater would assign -- independent of any revenue consideration.
        rel_min, rel_max = relevance_signal.min(), relevance_signal.max()
        if rel_max > rel_min:
            rel_norm = (relevance_signal - rel_min) / (rel_max - rel_min)
        else:
            rel_norm = np.zeros_like(relevance_signal)
        relevance_grade = np.clip(np.rint(rel_norm * 4.0), 0, 4).astype(int)

        for i in range(docs_per_query):
            rows.append(
                {
                    "query_id": qid,
                    "doc_id": qid * docs_per_query + i,
                    "bm25": bm25[i],
                    "semantic_sim": semantic[i],
                    "category_match": category_match[i],
                    "price": price[i],
                    "margin_pct": margin_pct[i],
                    "cvr_30d": cvr_30d[i],
                    "return_rate": return_rate[i],
                    "promo": promo[i],
                    "freshness_days": int(freshness[i]),
                    "position": int(position[i]),
                    "click": int(click[i]),
                    "cart": int(cart[i]),
                    "purchase": int(purchase[i]),
                    "revenue": float(revenue[i]),
                    "expected_revenue": float(expected_revenue[i]),
                    "true_quality": float(true_quality[i]),
                    "relevance_grade": int(relevance_grade[i]),
                    "relevance_signal": float(relevance_signal[i]),
                }
            )

    df = pd.DataFrame(rows)
    return df


def train_test_split_by_query(
    df: pd.DataFrame,
    test_frac: float = 0.25,
    seed: int | None = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split on query_id so a whole query stays in one side of the split."""
    rng = np.random.default_rng(seed)
    qids = df["query_id"].unique()
    rng.shuffle(qids)
    cut = int(len(qids) * (1.0 - test_frac))
    train_qids = set(qids[:cut])
    train = df[df["query_id"].isin(train_qids)].copy()
    test = df[~df["query_id"].isin(train_qids)].copy()
    return train, test


def to_xy(
    df: pd.DataFrame,
    label_col: str = "label",
    feature_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a query-sorted DataFrame to (X, y, groups) for LTR training."""
    feats = feature_cols or FEATURE_COLUMNS
    df_sorted = df.sort_values("query_id", kind="stable").reset_index(drop=True)
    X = df_sorted[feats].to_numpy(dtype=float)
    y = df_sorted[label_col].to_numpy(dtype=float)
    groups = df_sorted.groupby("query_id", sort=False).size().to_numpy(dtype=int)
    return X, y, groups
