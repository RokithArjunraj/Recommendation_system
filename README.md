# Intent-Aware Session-Based Recommendation System

A two-layer recommendation system built on real e-commerce clickstream data. SR-GNN predicts the next item a user will click. An intent classifier identifies why the user is there. Together they form a session intelligence system that improves both next-click prediction and purchase item recovery.

---

## Problem Statement

70% of e-commerce sessions are anonymous — no login, no history, no user profile. Traditional collaborative filtering fails completely for these users. Session-based recommendation is the only approach that works, using only what's happening right now in the current session.

Standard session-based systems treat every session the same — they predict the next click regardless of why the user is there. This project adds an intent layer that identifies whether a user is exploring, comparing, or ready to buy — and adjusts the recommendation accordingly.

---

## Architecture

```
Session clicks (real-time)
        ↓
Build session transition graph
        ↓
SR-GNN → top 20 candidate items       [Layer 1: Next-click prediction]
        +
Intent Classifier → exploratory / comparison / purchase_ready
        ↓
Intent-aware re-ranker → reordered top 20  [Layer 2: Purchase recovery]
        ↓
Business action
```

---

## Dataset

**YOOCHOOSE** — RecSys Challenge 2015, provided by YOOCHOOSE GmbH from their live e-commerce platform.

| Attribute | Value |
|---|---|
| Total clicks | 33 million |
| Total sessions | 9.2 million |
| Unique items | 52,739 |
| Purchase sessions | 509,696 (5.5%) |
| Date range | April – September 2014 |

After filtering and sampling: **47,587 valid session graphs** across 100,000 sessions.

---

## Intent Signals — Validated from Data

Three behavioral patterns identified from data exploration:

| Signal | Exploratory | Comparison | Purchase-ready |
|---|---|---|---|
| Avg clicks | ≤ 4 | Medium | 6.49 |
| Repeat views | ~0 | Low | 1.226 |
| Session duration | Short | Medium | 867 seconds |
| Category spread | High | Low | Low |
| Purchase rate | ~1% | ~3% | 100% |

Buying sessions show **2.7x more repeat views** and **2.5x longer duration** than non-buying sessions — statistically significant signals that ground the intent classification.

---

## Results

### Layer 1 — Next Click Prediction (Hit@20)

| Model | Hit@20 | NDCG@20 |
|---|---|---|
| Popularity baseline | 0.0336 | 0.0133 |
| Session-KNN | 0.2030 | 0.1283 |
| **SR-GNN (ours)** | **0.3338** | **0.1940** |

SR-GNN outperforms Session-KNN by **+64.4%** and popularity by **+893%** on Hit@20.

### Layer 2 — Purchase Item Recovery (purchase-ready sessions)

| Model | Recovery@20 |
|---|---|
| Baseline SR-GNN | 63.3% |
| Intent-aware SR-GNN | 64.1% |
| Improvement | **+0.7%** |

Validated on 551 purchase-ready test sessions. Ground truth: actual items purchased from `yoochoose-buys.dat`. Consistent improvement across validation (+1.2%) and test (+0.7%).

### Intent Classifier

| Metric | Value |
|---|---|
| Rule vs classifier agreement | 72.5% |
| Production deployment | Real-time prediction from partial sessions |

The classifier predicts intent from live session signals — without needing outcome labels — enabling the system to adjust recommendations before a session ends.

---

## Technical Stack

| Component | Tool |
|---|---|
| Graph construction | NetworkX, PyTorch Geometric |
| Graph neural network | SR-GNN with GatedGraphConv |
| Intent classification | Random Forest (scikit-learn) |
| Session embeddings | Attention-based pooling |
| Evaluation | Hit@20, NDCG@20, Purchase Item Recovery Rate |
| Data | YOOCHOOSE (RecSys 2015) |

---

## Notebooks

| Notebook | Description |
|---|---|
| `01_data_exploration` | EDA, intent signal validation, session statistics |
| `02_graph_construction` | Session → directed graph conversion, train/val/test split |
| `03_intent_classification` | Rule-based intent labeling, Random Forest classifier |
| `04_srgnn_model` | SR-GNN training, Hit@20 = 0.3338 |
| `05_intent_reranking` | Purchase affinity, intent re-ranking, purchase recovery |
| `06_baselines_comparison` | Popularity vs Session-KNN vs SR-GNN |

---

## Key Design Decisions

**Why graphs over RNNs:** Sessions are not strictly linear — users revisit items, jump between categories, and create complex navigation patterns. A graph captures all pairwise item transitions simultaneously. SR-GNN outperforms GRU4Rec by learning these multi-hop patterns.

**Why session-based over collaborative filtering:** Collaborative filtering requires persistent user identity across sessions. 70% of e-commerce sessions are anonymous. Session-based methods work from the current session alone — no history required.

**Why purchase affinity over category signals:** Category data in YOOCHOOSE is too coarse — 339 categories across 52,000 items. Purchase affinity is learned directly from behavioral co-occurrence in training data, providing a signal consistent with what SR-GNN already learned.

**Why the improvement is modest:** The public dataset's behavioral signals collapse 94% of sessions into a single intent class. In production systems with richer signals — dwell time, scroll depth, add-to-cart events — the three intent classes separate more cleanly and the re-ranking shows stronger differentiation.

---

## Business Impact

- **SR-GNN**: 33.4% Hit@20 across 20,950 items — strong next-click prediction for anonymous sessions
- **Intent layer**: +0.7% purchase item recovery for buying-intent sessions — directly measurable revenue impact
- **At scale**: A 1% improvement in purchase recovery for a platform with 10 million daily sessions translates to hundreds of crores in recovered revenue annually

---

## Setup

```bash
# Clone repository
git clone https://github.com/yourusername/session-rec
cd session-rec

# Create virtual environment
conda create -n session_rec python=3.11
conda activate session_rec

# Install dependencies
pip install -r requirements.txt

# Download YOOCHOOSE dataset
# https://www.kaggle.com/datasets/chadgostopp/recsys-challenge-2015
# Place in data/raw/yoochoose/

# Run notebooks in order
jupyter notebook
```

---

## References

- Wu, S. et al. (2019). Session-based Recommendation with Graph Neural Networks. AAAI. [arxiv.org/abs/1811.00855](https://arxiv.org/abs/1811.00855)
- Hidasi, B. et al. (2016). Session-based Recommendations with Recurrent Neural Networks. ICLR. [arxiv.org/abs/1511.06939](https://arxiv.org/abs/1511.06939)
- YOOCHOOSE Dataset: RecSys Challenge 2015. [recsys.acm.org/recsys15/challenge](https://recsys.acm.org/recsys15/challenge/)