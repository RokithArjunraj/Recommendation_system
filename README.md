# Intent-Aware Session-Based Recommendation on RetailRocket

A session-based recommender that combines an **SR-GNN** (Session-based Recommendation with Graph Neural Networks) next-item model with a lightweight **purchase-intent signal** to rerank recommendations for users who show buying intent (add-to-cart) mid-session.

## Motivation

Most session recommenders (including vanilla SR-GNN) treat every session the same way and optimize purely for "what will the user click next." But an e-commerce session that has an add-to-cart event is qualitatively different from one that's just browsing — the user has already signaled purchase intent. This project tests whether injecting that signal into the ranking stage improves recommendations specifically for sessions that are likely to convert, without hurting recommendations for casual browsers.

## Dataset

[RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) e-commerce event log:

| | |
|---|---|
| Total events | 2,756,101 |
| Unique visitors | 1,407,580 |
| Unique items | 235,061 |
| Date range | 2015-05-03 → 2015-09-18 |
| Event types | view (2.66M), addtocart (69.3K), transaction (22.5K) |

Sessions are built with a 30-minute inactivity cutoff (standard in session-rec literature), giving **1,761,675 sessions**, of which **381,200** have ≥2 events and are usable for modeling.

**Funnel validation (EDA):** purchasing sessions average 6.97 views vs 3.26 for non-purchasing sessions, and 87% of purchasing sessions include an add-to-cart vs 7.5% of non-purchasing ones — confirming add-to-cart is a strong, non-noisy intent signal rather than an arbitrary rule.

## Pipeline

| Notebook | Purpose |
|---|---|
| `01_data_exploration.ipynb` | Load raw events, build sessions, funnel/behavioral analysis |
| `02_graph_construction.ipynb` | Encode items, build session graphs with a **mid-session split** (see below), train/val/test split |
| `03_intent_classification.ipynb` | *(exploratory, not used downstream)* Random Forest attempt at learning purchase intent from behavioral features — dropped in favor of the direct rule below |
| `04_srgnn_model.ipynb` | SR-GNN model: gated graph conv + attention pooling, trained for next-item prediction |
| `05_intent_reranking.ipynb` | Rerank SR-GNN scores using purchase probability + co-occurrence boost from carted items |
| `06_baselines_comparison.ipynb` | Compare against Popularity and Session-KNN baselines |

### Mid-session split (the key methodological idea)

To keep evaluation realistic, each graph is built only from information available **at the moment a recommendation would fire**, not the full session:

- **Sessions with add-to-cart:** input = views before the cart event; target = next view after the cart (or last pre-cart view if none)
- **Sessions without add-to-cart:** input = all views except the last; target = the last view (standard SR-GNN framing)

This avoids leaking post-cart or post-target behavior into the model's input, at the cost of a lot of data: 381,200 usable sessions → **118,921 graphs** after this filtering (69% dropped, mostly single-view-before-split sessions). Split 70/15/15 → 83,244 / 17,838 / 17,839 graphs, 135,261 items.

### Model: SR-GNN

- Item embeddings → `GatedGraphConv` (2-hop propagation) → attention-weighted session embedding (soft-attention over last item vs. all session nodes, à la Wu et al. 2019)
- Trained with cross-entropy over next-item prediction, Adam + step LR decay, 10 epochs
- 13.6M parameters

### Intent-aware reranking

- Purchase probability: **hard-coded 0.85 if the session added to cart, 0.05 otherwise** (from the EDA funnel finding that 83% of cart sessions convert) — *not* fed from the notebook 03 classifier
- Blends normalized SR-GNN scores with a co-occurrence boost (built from what other users clicked next after viewing the same carted item), weighted by `alpha = 0.95 - 0.45 × purchase_prob`
  - active_buyer → alpha ≈ 0.57 (lean on co-occurrence)
  - browser → alpha ≈ 0.93 (trust SR-GNN almost entirely)

## Results

| Model | Hit@20 | NDCG@20 | Purchase Recovery@20 |
|---|---|---|---|
| Popularity | 0.0099 | 0.0041 | 2.5% |
| Session-KNN (Jaccard) | 0.2648 | 0.1769 | 22.7% |
| SR-GNN | 0.3178 | 0.2292 | 24.2% |
| **SR-GNN + Intent Reranking** | **0.3294** | **0.2354** | **40.0%** |

The overall lift from reranking looks modest (+1.16 pts Hit@20) because it only touches the ~7% of test sessions with a cart event — but broken out by segment, the effect is exactly where it should be:

| Intent class | Sessions | Purchase rate | Baseline Hit@20 | Reranked Hit@20 | Gain |
|---|---|---|---|---|---|
| active_buyer (has cart) | 1,280 | 33.9% | 25.9% | 42.0% | **+16.2%** |
| browser (no cart) | 16,559 | 0.3% | 32.2% | 32.2% | +0.0% |

And on buying sessions specifically, purchase recovery jumps from 23.3% → 40.8% for cart sessions, while browser sessions are correctly left untouched.

## How to reproduce

```
01_data_exploration.ipynb      → session_stats.csv, events_with_sessions.csv
02_graph_construction.ipynb    → train/val/test_graphs.pkl, item_encoder.pkl
03_intent_classification.ipynb → intent_classifier_baseline.pkl (exploratory; not used downstream)
04_srgnn_model.ipynb           → srgnn_model.pt
05_intent_reranking.ipynb      → reranking_results.csv
06_baselines_comparison.ipynb  → final comparison table + plots
```

Requires: `torch`, `torch_geometric`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `tqdm`.

## Known limitations

- As built, the notebook 03 classifier is tautological: `has_cart` is both the input feature and the definition of the `active_buyer` label it predicts, so its 100% precision/recall reflects that identity rather than genuine intent prediction. If intent classification is revisited later, `has_cart` needs to be excluded from the features and the label needs to come from an independent signal (e.g., eventual purchase), otherwise it'll always underperform the direct rule for the same reason.
- The `focused_considerer` intent class described in the notebook 03 markdown was never implemented — only `active_buyer`/`browser` exist in the code. Harmless now that the notebook is deprecated, but worth cleaning up the markdown if it's kept.
- 69% of usable sessions are dropped at the graph-construction step; worth double-checking that this isn't disproportionately removing a particular session type (e.g., very short carts).
- Notebook 06 pastes several metrics from notebook 05's printed output as literal constants (`srgnn_purchase_recovery = 24.2`, etc.) rather than recomputing them — fine for a one-off report, but brittle if upstream numbers change.