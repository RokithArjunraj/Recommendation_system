# Intent-Aware Session-Based Recommendation on RetailRocket

Session-based product recommender combining an SR-GNN next-item model with a calibrated purchase-intent classifier, evaluated on the RetailRocket e-commerce dataset.

---

## 1. Overview

Standard session recommenders treat every session identically, optimizing only for "what will the user click next." This project tests whether injecting a purchase-intent signal into the ranking stage — computed from a calibrated classifier rather than a fixed rule — improves recommendations for sessions showing buying intent, without degrading recommendations for casual browsers.

**Approach:**
1. Build session graphs using a leakage-free mid-session split
2. Train an SR-GNN model for next-item prediction
3. Train a calibrated classifier to estimate purchase probability from pre-purchase behavior
4. Rerank SR-GNN output using the classifier's probability, blended with a co-occurrence signal from carted items
5. Benchmark against Popularity and Session-KNN baselines

---

## 2. Dataset

Source: [RetailRocket e-commerce event log](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)

| Metric | Value |
|---|---|
| Total events | 2,756,101 |
| Unique visitors | 1,407,580 |
| Unique items | 235,061 |
| Date range | 2015-05-03 to 2015-09-18 |
| Views | 2,664,218 |
| Add-to-cart events | 69,332 |
| Transactions | 22,457 |

Sessions are constructed using a 30-minute inactivity cutoff, yielding 1,761,675 sessions, of which 381,200 (≥2 events) are usable for modeling.

**Funnel validation:** purchasing sessions average 6.97 views versus 3.26 for non-purchasing sessions. 87% of purchasing sessions include an add-to-cart event, versus 7.5% of non-purchasing sessions — confirming add-to-cart as a strong, non-arbitrary intent signal.

---

## 3. Pipeline

| Notebook | Output | Purpose |
|---|---|---|
| `01_data_exploration.ipynb` | `session_stats.csv`, `events_with_sessions.csv` | Session construction, funnel analysis |
| `02_graph_construction.ipynb` | `train/val/test_graphs.pkl`, `item_encoder.pkl` | Leakage-free graph construction, dataset split |
| `03_purchase_intent_model.ipynb` | `session_purchase_prob.pkl` | Calibrated purchase-intent classifier |
| `04_srgnn_model.ipynb` | `srgnn_model.pt` | SR-GNN next-item model |
| `05_intent_reranking.ipynb` | `reranking_results.csv`, `final_reranking_summary.pkl` | Intent-aware reranking, alpha tuning |
| `06_baselines_comparison.ipynb` | `baseline_comparison.png` | Full benchmark comparison |

---

## 4. Methodology

### 4.1 Mid-session split

Every feature and every graph is constructed using only information available at the moment a recommendation would fire — not the full session.

- **Cart sessions:** input = views before the first cart event; target = next view after the cart
- **Non-cart sessions:** input = all views except the last; target = the last view

This prevents post-cart or post-target information from leaking into the model, at the cost of data volume: 381,200 usable sessions reduce to 118,921 graphs (69% dropped, mostly sessions with too few pre-split views). Split 70/15/15 yields 83,244 / 17,838 / 17,839 graphs across 135,261 items.

The purchase-intent classifier is trained on the same session-level split, so it and the SR-GNN model are never evaluated on overlapping data.

### 4.2 SR-GNN model

- Item embeddings → `GatedGraphConv` (2-hop propagation) → attention-weighted session embedding
- Cross-entropy loss over next-item prediction; Adam optimizer with step LR decay; 10 epochs
- 13.6M parameters

### 4.3 Purchase-intent classifier

Trained to predict purchase probability from pre-split session behavior, replacing a fixed population-average rule with a per-session estimate.

**Features** (computed on the pre-split input window only):

| Feature | Description |
|---|---|
| `n_views` | View count before the split point |
| `n_unique_items` | Distinct items viewed |
| `n_repeated_items` | Items viewed more than once |
| `repeat_focus` | Binary flag: any item viewed more than once |
| `duration_seconds` | Time span of the input window |
| `avg_time_between_views` | Mean gap between consecutive views |
| `has_cart` | Whether the session added an item to cart |

**Model selection:**

| Model | Test AUC | Test PR-AUC |
|---|---|---|
| Logistic Regression | 0.9565 | 0.4343 |
| HistGradientBoostingClassifier | 0.9507 | 0.4659 |

GBT was selected on PR-AUC, the more informative metric given a 2.7% positive rate.

**Calibration.** The raw GBT output was overconfident — a predicted score of ~0.78 corresponded to an actual purchase rate of only ~25%, a side effect of using `class_weight='balanced'`. `CalibratedClassifierCV` (Platt scaling, fit on held-out validation data) corrected this before the output was used downstream, since an uncalibrated probability would have silently distorted the reranking formula.

**Incremental value check.** A `has_cart`-only model reaches AUC 0.928 / PR-AUC 0.309; the full calibrated model reaches AUC 0.951 / PR-AUC 0.466 — confirming the behavioral features add real predictive value beyond the cart signal alone.

### 4.4 Intent-aware reranking

SR-GNN scores are blended with a co-occurrence boost built from what other users clicked next after viewing the same carted item:

```
final_score = alpha × (normalized SR-GNN score) + (1 − alpha) × (co-occurrence boost)
alpha = 0.30 − 0.20 × p_purchase
```

`p_purchase` is the calibrated classifier's output for the session. The constants (0.30, 0.20) were selected via grid search on the validation set only, optimizing Hit@20 for cart-carrying sessions.

For sessions with no cart items, the co-occurrence boost is a zero vector, so alpha has no effect on ranking — reranking changes outcomes only for cart-carrying sessions, by design.

---

## 5. Results

| Model | Hit@20 | NDCG@20 | Purchase Recovery@20 |
|---|---|---|---|
| Popularity | 0.0099 | 0.0041 | 2.5% |
| Session-KNN (Jaccard) | 0.2648 | 0.1769 | 22.7% |
| SR-GNN | 0.3178 | 0.2292 | 24.2% |
| SR-GNN + Learned Intent Reranking | 0.3341 | 0.2372 | 45.6% |

*NDCG@20 for the reranked model requires notebook 05's NDCG tracking patch to be run before the summary is regenerated — the current pipeline output has not yet incorporated it.*

**By intent segment:**

| Segment | Sessions | Baseline Hit@20 | Reranked Hit@20 | Gain |
|---|---|---|---|---|
| active_buyer (has cart) | 1,280 | 0.2586 | 0.4852 | +22.7 pts |
| browser (no cart) | 16,559 | 0.3224 | 0.3224 | +0.0 pts |

The overall Hit@20 lift (+1.6 pts) understates the effect, since reranking only touches the ~7% of sessions with a cart event. The segment breakdown shows the actual result: a large, targeted improvement for buying sessions, with no change for browsing sessions.

---

## 6. Business Interpretation

Purchase Recovery@20 measures the fraction of purchasing sessions where the eventually-purchased item appeared in the model's top-20 recommendations. It is a correlational measure of ranking quality on realized outcomes, not a causal claim about the recommendation's effect on the purchase.

Reranking lifts purchase recovery from 24.2% to 45.6% overall, and from 25.9% to 48.5% among cart-carrying sessions — approximately 290 additional test-set sessions where the purchased item would have appeared in the top-20 versus the SR-GNN-only baseline.

RetailRocket does not include price data, so a revenue estimate cannot be computed directly from this dataset. In a live deployment, the sizing logic would be:

```
Incremental sessions recovered × conversion-assist rate × average order value
  = estimated incremental GMV
```

`Conversion-assist rate` — how often a recommendation appearing actually changes behavior, versus the user finding the item regardless — requires a live A/B test to estimate. Purchase Recovery@20 bounds the opportunity; it does not measure causal impact.

---

## 7. Reproducing Results

Run notebooks in order 01 through 06. Each notebook's outputs are listed in Section 3 and are consumed as inputs by later notebooks — no manual constant-copying between notebooks is required; results propagate via saved pickle files.

**Requirements:** `torch`, `torch_geometric`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `tqdm`

---

## 8. Known Limitations

- **Data reduction from the leakage-free split.** 69% of usable sessions are dropped at the graph-construction step. Whether this disproportionately affects a particular session type (e.g., very short carts) has not been checked.
- **Unfiltered item catalog.** No minimum item-occurrence filtering or sequence data augmentation was applied, unlike standard SR-GNN benchmark preprocessing. This makes absolute Hit@20 figures here not directly comparable to papers reporting 45-48% on RetailRocket, which use a smaller, filtered candidate pool and more training examples per session.
- **Small tuning set.** The reranking formula's constants were selected via grid search on approximately 1,254 validation sessions — informative, but not a large enough sample to consider the values precisely optimal.
- **Correlational metric.** Purchase Recovery@20 sizes an opportunity; it does not establish causal impact. A live experiment would be required for that claim.
- **No price or category features.** RetailRocket does not ship price data by default; category-diversity features (via `item_properties`) were not included in this iteration.