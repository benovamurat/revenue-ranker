# Revenue Ranker

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![LightGBM](https://img.shields.io/badge/lightgbm-%3E%3D4.0-orange.svg)](https://lightgbm.readthedocs.io)
[![XGBoost](https://img.shields.io/badge/xgboost-%3E%3D2.0-red.svg)](https://xgboost.readthedocs.io)
[![Tests](https://img.shields.io/badge/tests-28%20passing-brightgreen.svg)](tests/)

## What is this

`revenue-ranker` is an open-source Python library for revenue-regularized Learning-to-Rank in e-commerce search. It implements LambdaMART-style rankers whose training label blends behavioral relevance signals (click, cart, purchase) with realized revenue, so the ranker optimizes for expected revenue per impression while preserving relevance as a floor.

Everything runs on synthetic data out of the box. No proprietary dataset required.

## Why this exists

Companion code for [Search Ranking for Revenue, Not NDCG](https://productphilosophy.com/articles/search-ranking-revenue-optimization-l2r). The article argues that e-commerce search is a constrained revenue optimization problem, not an information retrieval problem. A ranker that hits 0.93 NDCG on a set of low-margin items leaves money on the search results page. This library makes the trade-off explicit.

The core lever is a single scalar `revenue_weight in [0, 1]` that appears in the label-construction function:

- `revenue_weight = 0.0` -> pure behavioral labels. Reproduces LambdaMART-on-clicks.
- `revenue_weight = 1.0` -> pure revenue labels. Ranks items by expected margin contribution.
- `revenue_weight in (0, 1)` -> convex combination. Produces the Pareto frontier.

## Install

```bash
pip install -e .
# or
pip install numpy pandas scipy scikit-learn "lightgbm>=4" "xgboost>=2" matplotlib
pip install -e .
```

Requires Python 3.10+.

## Quickstart

```python
from revenue_ranker import (
    LightGBMRanker,
    build_relevance_labels,
    generate_search_logs,
)
from revenue_ranker.data import RELEVANCE_ONLY_FEATURES, to_xy, train_test_split_by_query
from revenue_ranker.evaluation import mean_ndcg_at_k, mean_revenue_at_k

# 1. Synthesize search logs: 400 queries x 20 candidates per query.
logs = generate_search_logs(n_queries=400, docs_per_query=20, seed=11)
train, test = train_test_split_by_query(logs, test_frac=0.25, seed=11)

# 2. Build revenue-weighted labels on the training split.
train = train.copy()
train["label"] = build_relevance_labels(train, revenue_weight=0.7)

# 3. Train LambdaMART via LightGBM on relevance-only features so the
#    label weight actually binds (no price/margin/CVR in X).
features = RELEVANCE_ONLY_FEATURES
X_tr, y_tr, g_tr = to_xy(train, label_col="label", feature_cols=features)

ranker = LightGBMRanker(n_estimators=250, learning_rate=0.08)
ranker.fit(X_tr, y_tr, g_tr)

# 4. Evaluate NDCG@10 against ground-truth relevance grades and
#    expected-revenue@10 against the dense revenue signal.
test = test.sort_values("query_id").reset_index(drop=True)
X_te = test[features].to_numpy()
g_te = test.groupby("query_id", sort=False).size().to_numpy()
scores = ranker.predict(X_te)

ndcg = mean_ndcg_at_k(test["relevance_grade"].to_numpy(), scores, g_te, k=10)
rev = mean_revenue_at_k(test["expected_revenue"].to_numpy(), scores, g_te, k=10)
print(f"NDCG@10 = {ndcg:.4f} | expected revenue@10 = {rev:.3f}")
```

Full runnable version: [`examples/quickstart.py`](examples/quickstart.py).

## Method

### Label construction

`build_relevance_labels(df, weights, revenue_weight)` builds a graded 0..4 label per (query, document) row:

1. Compute a behavioral score: `w_click * click + w_cart * cart + w_purchase * purchase`. Defaults are 1 / 5 / 20.
2. Compute a revenue multiplier: `revenue_i / mean(revenue)`, scale-invariant.
3. Convex combination: `score = behavior * ((1 - a) + a * rev_multiplier)` where `a = revenue_weight`.
4. `log1p` squash, min-max scale to 0..4, round to integer grades (required by LightGBM ranking).

At `a = 0` the label is insensitive to revenue. At `a = 1` it is fully tilted toward above-average-revenue items. Every value in between is on the Pareto frontier.

### Pairwise / listwise rankers

Two backends with a shared `fit(X, y, groups) / predict(X) / score(X, y, groups)` API.

- `LightGBMRanker` wraps `lightgbm.LGBMRanker(objective="lambdarank", metric="ndcg")`. This is LambdaMART in the Burges 2010 sense: pairwise cross-entropy weighted by the NDCG delta of swapping two items.
- `XGBoostRanker` wraps `xgboost.XGBRanker(objective="rank:pairwise")`. A RankNet-style pairwise baseline. Pass `objective="rank:ndcg"` for listwise gradients.

`groups` is a 1-D array of query-level counts (LightGBM/XGBoost convention). For three queries of sizes 10, 8, 12 you pass `[10, 8, 12]` and the rows of `X` must already be query-sorted. `to_xy(df)` handles that for you.

### Evaluation

Four metrics in `revenue_ranker.evaluation`:

- `ndcg_at_k(y_true, y_score, k)` - standard `2^rel - 1` DCG normalized by ideal DCG.
- `revenue_at_k(revenues, y_score, k, discount=True)` - discounted revenue captured in the top-k. With `discount=False` it is the raw sum.
- `mean_reciprocal_rank(y_true, y_score, threshold)` - first rank at which `y_true >= threshold`.
- `coverage(item_ids, catalog_size)` - fraction of the catalogue surfaced. A long-tail / marketplace-fairness diagnostic.

Group-aware helpers: `mean_ndcg_at_k`, `mean_revenue_at_k`.

## API

| Function / class | What it does |
|---|---|
| `generate_search_logs(n_queries, docs_per_query, seed)` | Synthetic search log with per-row features, click / cart / purchase events, realized revenue, and a ground-truth relevance grade. |
| `build_relevance_labels(df, weights, revenue_weight)` | 0..4 graded label blending behavior and revenue. The core regularization knob. |
| `LightGBMRanker` | LambdaMART via `lightgbm.LGBMRanker`. |
| `XGBoostRanker` | Pairwise ranker via `xgboost.XGBRanker`. |
| `ndcg_at_k`, `mean_ndcg_at_k` | NDCG@k, per-query and group-averaged. |
| `revenue_at_k`, `mean_revenue_at_k` | Discounted revenue@k. |
| `mean_reciprocal_rank`, `coverage` | MRR and catalogue coverage. |
| `sweep_revenue_weight(data, weights)` | Train at each weight; return DataFrame of NDCG@k and revenue@k. Pareto frontier in three lines. |
| `SearchSessionSimulator(n_queries, n_docs, seed)` | Reproducible sessions with a known optimal ranking; `ab_compare(a, b)` gives offline A/B-style deltas. |
| `train_test_split_by_query(df, test_frac)` | Holds whole queries out. |
| `to_xy(df, label_col, feature_cols)` | Convert a DataFrame to `(X, y, groups)` ready for the rankers. |

## Worked example

From [`examples/pareto_sweep.py`](examples/pareto_sweep.py), run with `seed=7` on 600 queries of 20 candidates each. Features restricted to `RELEVANCE_ONLY_FEATURES` so the revenue-weight knob is the only channel through which revenue information reaches the model.

| `revenue_weight` | NDCG@10 | expected-revenue@10 | dNDCG | dRevenue |
|---|---|---|---|---|
| 0.00 | 0.7790 | 1.8849 | baseline | baseline |
| 0.25 | 0.7425 | 1.9137 | -4.7% | +1.5% |
| 0.50 | 0.7269 | 1.9558 | -6.7% | +3.8% |
| 0.75 | 0.7162 | 1.9425 | -8.1% | +3.1% |
| 1.00 | 0.7193 | 1.9775 | -7.7% | +4.9% |

Reading: shifting from a pure-relevance label to `revenue_weight = 1.0` trades about 8% of NDCG@10 for about 5% of expected revenue@10. On a platform where 1% of revenue is a nine-figure annual number, that is a material trade worth the product-level conversation the article describes. Where a live system sits on this curve is a policy choice, not a technical default.

The frontier is not monotone at every step because of stochastic training and sparse revenue realization. The monotone limits (`w = 0` has the best NDCG and `w = 1` has the highest revenue) are enforced by construction and covered by tests.

## Limitations

- **Position bias.** The synthetic generator injects position bias into the click model (`click_prob = sigmoid(quality) / log2(position + 1)`), but the training pipeline does not apply inverse-propensity weighting. For a production-grade model, follow Joachims et al. (2017) and weight observed clicks by `1 / P(click | position)`, or use the EM approach of Wang et al. (2018).
- **Counterfactual evaluation.** Offline NDCG and revenue@k are computed against a held-out slice of the same log that produced the training data. They are not counterfactual estimators of what the ranker would have earned had it been live. See Agarwal et al. (2017) for IPS-based counterfactual LTR.
- **Seasonality and distribution drift.** The generator draws every row i.i.d. Production ranking systems face hourly, weekly, and promotional seasonality that changes the joint distribution of features and outcomes; any offline frontier can mislead if the evaluation window does not match the deployment window.
- **Relevance as constraint, not soft weight.** The linear label blend treats relevance and revenue as compensatory. In practice, relevance below a minimum threshold destroys trust regardless of margin. A constrained formulation (maximize revenue subject to NDCG >= tau) is closer to what production systems use; this library provides the soft-weight version as the simplest place to start.
- **Single-query independence.** The evaluator treats each query independently. Session-level, user-level, and marketplace-fairness effects (which the article spends time on) are out of scope for the metrics shipped here.

## References

- Burges, C. J. (2010). *From RankNet to LambdaRank to LambdaMART: An overview.* Microsoft Research Technical Report MSR-TR-2010-82.
- Agarwal, A., Takatsu, K., Zaitsev, I., & Joachims, T. (2017). *A general framework for counterfactual learning-to-rank.* Proceedings of the 42nd International ACM SIGIR Conference, 5-14.
- Joachims, T., Swaminathan, A., & Schnabel, T. (2017). *Unbiased learning-to-rank with biased feedback.* Proceedings of the 10th ACM International Conference on Web Search and Data Mining, 781-789.
- Donmez, P., Svore, K. M., & Burges, C. J. (2009). *On the local optimality of LambdaRank.* Proceedings of the 32nd International ACM SIGIR Conference, 460-467.
- Cao, Z., Qin, T., Liu, T. Y., Tsai, M. F., & Li, H. (2007). *Learning to rank: From pairwise approach to listwise approach.* Proceedings of the 24th International Conference on Machine Learning, 129-136.

### BibTeX

```bibtex
@techreport{burges2010ranknet,
  title       = {From RankNet to LambdaRank to LambdaMART: An overview},
  author      = {Burges, Christopher J. C.},
  institution = {Microsoft Research},
  number      = {MSR-TR-2010-82},
  year        = {2010}
}

@inproceedings{agarwal2017counterfactual,
  title     = {A general framework for counterfactual learning-to-rank},
  author    = {Agarwal, Aman and Takatsu, Kenta and Zaitsev, Ivan and Joachims, Thorsten},
  booktitle = {Proceedings of the 42nd International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages     = {5--14},
  year      = {2017}
}

@inproceedings{joachims2017unbiased,
  title     = {Unbiased learning-to-rank with biased feedback},
  author    = {Joachims, Thorsten and Swaminathan, Adith and Schnabel, Tobias},
  booktitle = {Proceedings of the 10th ACM International Conference on Web Search and Data Mining},
  pages     = {781--789},
  year      = {2017}
}

@inproceedings{donmez2009lambdarank,
  title     = {On the local optimality of LambdaRank},
  author    = {Donmez, Pinar and Svore, Krysta M. and Burges, Christopher J. C.},
  booktitle = {Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages     = {460--467},
  year      = {2009}
}

@inproceedings{cao2007listwise,
  title     = {Learning to rank: From pairwise approach to listwise approach},
  author    = {Cao, Zhe and Qin, Tao and Liu, Tie-Yan and Tsai, Ming-Feng and Li, Hang},
  booktitle = {Proceedings of the 24th International Conference on Machine Learning},
  pages     = {129--136},
  year      = {2007}
}
```

## License

MIT. Copyright 2026 Murat Ova.
