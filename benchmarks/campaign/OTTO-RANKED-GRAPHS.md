# OTTO Multi-Objective Recommender System, final top ten

OTTO ranked recommendations for clicks, carts and orders with weighted Recall@20. All teams documented candidate generation followed by learned scoring. The available reports expose different portions of the final submissions. The fourth and eighth positions use the final private ranks from the team records. The corresponding original post titles say fifth and ninth. The receipt pins the team and original post IDs. [Competition and metric](https://www.kaggle.com/competitions/otto-recommender-system/overview/evaluation) · [Final standings](https://www.kaggle.com/competitions/otto-recommender-system/leaderboard) · [Attribution and source hashes](reports/otto-ranked-c58.json)

| Decision | Comparisons worth making |
| --- | --- |
| Candidate sources | Compare action-typed co-visitation, prefix revisits, nearest sessions, learned retrieval and transition subgraphs at the same retrieved row count. Measure per-action recall before the reranker. |
| Candidate allocation | Rank 9 allocated more candidates to longer visible prefixes. Rank 8 increased width from 100 at fit to 300 at inference. Test adaptive allocation against a fixed cap at the same total row count and report tail latency. |
| Objective | Rank 5 used one graded session ranker. Ranks 8 and 10 used a ranker per action. Compare at the same candidate set and total tree budget with per-action metrics. |
| Blend | The winner averaged raw scores from nine LightGBM rankers. Rank 2 blended ranks across team branches. Rank 7 first shifted tree margins to match graph-model score means. Fit any blend using held-fold scores and compare on the same union of candidate IDs. |

Rank 1 reported local weighted Recall@20 of 0.588359 for the complete pipeline, 0.583136 after removing co-visitation information and 0.583055 after removing neural retrieval information. Each removal touched both retrieval and reranker inputs. Rank 7 reported 0.60008 on the private board for the tree branch and 0.60313 for the selected tree–graph fusion. These are author measurements specific to the original competition. [Winner ablations](https://www.kaggle.com/competitions/otto-recommender-system/discussion/384022) · [Rank 7 ensemble](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383769)

The comparison of a fixed candidate cap against observable adaptive allocation is registered in the [experiment catalogue](idea-cards.json). Three nodes from the third-place branch have code locations at a pinned revision. The other dependencies are attributed to the respective team reports. [Structured graphs](otto-top-ten-ranked-graphs.json) · [Third-place repository](https://github.com/TheoViel/kaggle_otto_rs)

## Pipelines

### Rank 1, mrkmakr

```mermaid
flowchart LR
    n1["1. Include items already visited in the observed session"]
    n2["2. Generate candidates from several action-weight and time-window matrices, including iterative expansion"]
    n3["3. Generate and score additional candidates with MLP or transformer retrieval conditioned on the target action"]
    n4["4. Rerank candidates with LightGBM using recall ranks, neural similarity, session statistics and action-specific negative sampling"]
    n5["5. Average the scores of nine LightGBM rankers"]
    n1 --> n4
    n2 --> n4
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/otto-recommender-system/discussion/384022), [2](https://www.kaggle.com/competitions/otto-recommender-system/discussion/384022), [3](https://www.kaggle.com/competitions/otto-recommender-system/discussion/384022), [4](https://www.kaggle.com/competitions/otto-recommender-system/discussion/384022), [5](https://www.kaggle.com/competitions/otto-recommender-system/discussion/384022)

### Rank 2, SOS3

```mermaid
flowchart LR
    n1["1. Use the shared candidate set produced by a teammate"]
    n2["2. Aggregate action-specific item-pair counts, time gaps and sequence gaps"]
    n3["3. Fit an XGBoost member in this documented second-stage branch"]
    n4["4. Fit a CatBoost member in the same documented branch"]
    n5["5. Merge the team members’ second-stage predictions by rank"]
    n1 --> n2
    n2 --> n3
    n2 --> n4
    n3 --> n5
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382790), [2](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382790), [3](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382790), [4](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382790), [5](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382790)

### Rank 3, G & B & D & T

```mermaid
flowchart LR
    n1["1. Generate candidates from multiple co-visitation matrices and observed items in Theo’s branch"]
    n2["2. Aggregate weighted candidate-to-history co-visitation features on aligned session-item rows"]
    n3["3. Fit an XGBoost reranking branch on candidate features"]
    n4["4. Combine member rankings per user and action for the team result"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://github.com/TheoViel/kaggle_otto_rs/blob/b1507a8728cfed4edb7c36a48417c8603a697fcc/src/data/candidates.py#L61-L84), [2](https://github.com/TheoViel/kaggle_otto_rs/blob/b1507a8728cfed4edb7c36a48417c8603a697fcc/src/fe_main.py#L260-L283), [3](https://github.com/TheoViel/kaggle_otto_rs/blob/b1507a8728cfed4edb7c36a48417c8603a697fcc/src/training/boosting.py#L226-L234), [4](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383013)

### Rank 4, CWKTJ

```mermaid
flowchart LR
    n1["1. Use both the organizer-inspired split and a separately generated split in the final ensemble"]
    n2["2. One branch retrieves with four click, cart and order co-visitation matrices"]
    n3["3. Add candidate similarities to recent-session embeddings and session latent factors"]
    n4["4. Train CatBoost rankers including cross-branch selected features"]
    n5["5. Fit XGBoost classifiers including a branch with features exchanged after the team merge"]
    n6["6. Combine raw score mixtures and weighted position-based votes in multiple levels"]
    n2 --> n3
    n1 --> n4
    n3 --> n4
    n1 --> n5
    n3 --> n5
    n4 --> n6
    n5 --> n6
```

Sources in node order. [1](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382783), [2](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382783), [3](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382783), [4](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382783), [5](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382783), [6](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382783)

### Rank 5, NikhilMishra

```mermaid
flowchart LR
    n1["1. Retrieve through action-typed, frequency-normalized co-visit weights and session recency"]
    n2["2. Combine session-item relationship counts, temporal distances and first-stage rank"]
    n3["3. Use a single session-level ranker with different gains for orders, carts and clicks"]
    n4["4. Fit the LightGBM session ranker on the two latest training weeks with sampled negatives"]
    n5["5. Use Treelite to speed reranking inference"]
    n1 --> n2
    n2 --> n4
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382802), [2](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382802), [3](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382802), [4](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382802), [5](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382802)

### Rank 6, THLUO

```mermaid
flowchart LR
    n1["1. Pool standard co-visitation with two weighted item-to-item retrieval variants"]
    n2["2. Combine action statistics, co-visitation ranks, pair similarities and Word2Vec scores"]
    n3["3. Fit a binary LightGBM classifier and refit with the validation slice for the final forecast"]
    n4["4. Blend probabilities with an earlier model version"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/otto-recommender-system/discussion/384120), [2](https://www.kaggle.com/competitions/otto-recommender-system/discussion/384120), [3](https://www.kaggle.com/competitions/otto-recommender-system/discussion/384120), [4](https://www.kaggle.com/competitions/otto-recommender-system/discussion/384120)

### Rank 7, Jack & toshi_k

```mermaid
flowchart LR
    n1["1. Rank candidates with recency-weighted log association ratios and include previously visited items"]
    n2["2. Build separate historical co-visitation periods for training, validation and test queries"]
    n3["3. Rerank with two LambdaRank fits trained on different weeks and average their scores"]
    n4["4. Extract a candidate subgraph for each session from the global transition graph"]
    n5["5. Use eight graph-convolution layers with target-specific softmax and sigmoid heads"]
    n6["6. Shift LambdaRank logits per session and action to match the GNN score mean"]
    n7["7. Average the aligned tree and graph scores under two tried branch weight settings"]
    n1 --> n3
    n2 --> n3
    n4 --> n5
    n3 --> n6
    n5 --> n6
    n6 --> n7
    n5 --> n7
```

Sources in node order. [1](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383769), [2](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383769), [3](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383769), [4](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383769), [5](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383769), [6](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383769), [7](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383769)

### Rank 8, rotto

```mermaid
flowchart LR
    n1["1. Pool past visits with action-specific co-visitation across time and position windows"]
    n2["2. Retrieve cosine neighbors from click-transition ProNE and Word2Vec representations"]
    n3["3. Add similarity to last and all session items alongside co-visitation counts"]
    n4["4. Train a separate LambdaRank model for clicks, carts and orders"]
    n5["5. Use 100 candidates per session during training and extend to 300 for inference"]
    n1 --> n3
    n2 --> n3
    n3 --> n4
    n4 --> n5
    n1 --> n5
    n2 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383130), [2](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383130), [3](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383130), [4](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383130), [5](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383130)

### Rank 9, Apolo

```mermaid
flowchart LR
    n1["1. Allocate more candidate slots to longer visible session prefixes while merging item and user CF"]
    n2["2. Train separate CatBoost action models with action-dependent negative sampling"]
    n3["3. Fit later rerankers on selected top-50 candidates for carts and orders, using OOF predictions to select cart examples"]
    n4["4. Fuse five model and target-split seeds with weighted rank voting"]
    n5["5. Fill short output lists with popular items"]
    n1 --> n2
    n2 --> n3
    n2 --> n4
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383792), [2](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383792), [3](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383792), [4](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383792), [5](https://www.kaggle.com/competitions/otto-recommender-system/discussion/383792)

### Rank 10, learn recsys / X-GBDT

```mermaid
flowchart LR
    n1["1. Use weighted co-visitation with buy-to-buy and last-item variants"]
    n2["2. Retrieve from recent similar sessions using SKNN and a sequence- and time-aware variant"]
    n3["3. Combine candidate ranks with Word2Vec, BPR and session-item features"]
    n4["4. Fit three LambdaRank models for clicks, carts and orders"]
    n1 --> n3
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382851), [2](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382851), [3](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382851), [4](https://www.kaggle.com/competitions/otto-recommender-system/discussion/382851)
