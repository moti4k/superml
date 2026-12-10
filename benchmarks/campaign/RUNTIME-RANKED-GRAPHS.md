# Google Fast or Slow, final top ten

Predict the order of compilation configurations from a computational graph. Layout is evaluated by Kendall tau. Tile rewards the best measured runtime among the five proposed configurations. The team reports are matched to the ranked teams and original opener IDs in the frozen Meta Kaggle export. [Competition and scoring](https://www.kaggle.com/competitions/predict-ai-model-runtime/overview) · [Final standings](https://www.kaggle.com/competitions/predict-ai-model-runtime/leaderboard)

| Question | Mechanisms documented across the ten teams |
| --- | --- |
| How much of the graph is worth encoding? | Immediate neighbors in ranks 1 and 3, whole graphs in ranks 2 and 5, five hops in rank 6, paths to configurable nodes in rank 9 |
| When should configuration features enter? | Early fusion for rank 2, dimension tokens before graph layers for rank 5, intermediate fusion for rank 10 |
| How should the loss match the decision? | Hinge ranking in ranks 1, 3, 5, 6 and 9. ListMLE in different tracks for ranks 2, 6 and 10. Rank 2 also reports a pairwise difference-matrix objective and rank 8 uses LightGBM with scaled targets |
| Which cheap signals are competitive? | Rank 4 pools an explicit node–configuration interaction in an MLP. Rank 8 uses graph summaries and observable shape matching to train a tabular model |

The graphs describe documented stages. Some teams published only a subset of their models or inference paths. A rank belongs to the whole submission. An individual dependency has no inferred effect size. [Structured graph records](c55-runtime-ranked-pipelines.json)

In Table 8, EarlySAGE test top-five error on Tile:XLA is 4.2% with ListMLE and 10.3% with MSE. In Table 6, the full-graph model gets better Layout:XLA:Random test Kendall tau than segmented training, 0.37 vs 0.32, alongside worse top-one error, 12.2% vs 8.1%. Reproduce these comparisons using the destination collection and its decision metric. [TpuGraphs, Tables 6 and 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/ded1a89e2b3b925444ada973af66336e-Paper-Datasets_and_Benchmarks.pdf)

The registered follow-up matches candidates, entity splits, backbone, seeds and optimizer updates across pointwise, pairwise and listwise losses. It measures within-entity ranking and the quality of the shortlisted candidates using the target units for each task. [Experiment card](idea-cards.json)

## Pipelines

### Rank 1, Viet-Br Connection

```mermaid
flowchart LR
    n1["1. Retain configurable layout nodes and their immediate neighbors"]
    n2["2. Remove duplicate layout configurations before training"]
    n3["3. Scale numerical node fields and use shared learned embeddings for aligned categorical inputs"]
    n4["4. Process the sampled layouts with residual SAGE blocks"]
    n5["5. Apply a bottleneck gate to node feature channels"]
    n6["6. Normalize a learned gate across configurations of the same graph"]
    n7["7. Train the per-configuration scores with pairwise hinge loss"]
    n8["8. Rebatch configuration permutations and restore original order before averaging"]
    n1 --> n4
    n2 --> n4
    n3 --> n4
    n4 --> n5
    n5 --> n6
    n6 --> n7
    n7 --> n8
```

Sources in node order. [1](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456343), [2](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456343), [3](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456343), [4](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456343), [5](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456343), [6](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456343), [7](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456343), [8](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456343)

### Rank 2, Latenciaga

```mermaid
flowchart LR
    n1["1. Use a configuration deduplicator that keeps the row with the lowest normalized target"]
    n2["2. Sample hierarchical batches with multiple configurations per graph"]
    n3["3. Fuse configuration and node inputs at the start of residual SAGE blocks and sum node predictions"]
    n4["4. Train the Layout-NLP models with masked ListMLE"]
    n5["5. Apply the DiffMat pairwise objective to Tile and combine it with MAPE on Layout-XLA"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n3 --> n5
    n2 --> n5
```

Sources in node order. [1](https://github.com/obs01ete/kaggle_latenciaga/blob/b6b55b16fd444d423946eab3d5c8b293f7dc8939/src/data.py#L41-L69), [2](https://github.com/obs01ete/kaggle_latenciaga/blob/b6b55b16fd444d423946eab3d5c8b293f7dc8939/src/data.py#L349-L384), [3](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456365), [4](https://github.com/obs01ete/kaggle_latenciaga/blob/b6b55b16fd444d423946eab3d5c8b293f7dc8939/src/losses.py#L74-L114), [5](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456365)

### Rank 3, Duck

```mermaid
flowchart LR
    n1["1. Add operation semantics and the ordered operand shapes from compiler metadata"]
    n2["2. Compute random-walk positional encodings on the original graph"]
    n3["3. Keep configurable nodes plus neighbors in most layout collections and contract other nodes in one collection"]
    n4["4. Mix directional SAGE convolution and Linformer features in each block"]
    n5["5. Train model scores with a hinge objective within a list of configurations"]
    n2 --> n3
    n1 --> n4
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456377), [2](https://github.com/jafluri/kaggle_tpu_graph/blob/c03e8649ef7e1b5b9a8b2f8435ce1eabb1c2c9cb/src/tpu_graph/data/data_loader.py#L252-L271), [3](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456377), [4](https://github.com/jafluri/kaggle_tpu_graph/blob/c03e8649ef7e1b5b9a8b2f8435ce1eabb1c2c9cb/src/tpu_graph/networks/networks.py#L350-L389), [5](https://github.com/jafluri/kaggle_tpu_graph/blob/c03e8649ef7e1b5b9a8b2f8435ce1eabb1c2c9cb/scripts/training.py#L177-L194)

### Rank 4, ri🚀Ethan

```mermaid
flowchart LR
    n1["1. Join selected endpoint and opcode fields to edges involving configurable nodes"]
    n2["2. Form a node-feature and configuration-feature cross-product and concatenate mean configuration features"]
    n3["3. Feed the interaction summary into a dense runtime-ranking head"]
    n1 --> n2
    n2 --> n3
```

Sources in node order. [1](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456462), [2](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456462), [3](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456462)

### Rank 5, knshnb

```mermaid
flowchart LR
    n1["1. Encode six tensor dimensions as tokens and reuse attention output for repeated inputs"]
    n2["2. Propagate along forward and reverse edges with configurable graph convolution"]
    n3["3. Mix hinge losses within each graph and across batch elements"]
    n4["4. Normalize each model score within graph and average aligned configuration scores"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://github.com/knshnb/kaggle-tpu-graph-5th-place/blob/3f2dfb86836156a3ce86fecb64becc5baa632659/src/nn.py#L132-L139), [2](https://github.com/knshnb/kaggle-tpu-graph-5th-place/blob/3f2dfb86836156a3ce86fecb64becc5baa632659/src/nn.py#L141-L155), [3](https://github.com/knshnb/kaggle-tpu-graph-5th-place/blob/3f2dfb86836156a3ce86fecb64becc5baa632659/scripts/train.py#L209-L240), [4](https://github.com/knshnb/kaggle-tpu-graph-5th-place/blob/3f2dfb86836156a3ce86fecb64becc5baa632659/scripts/make_submission.py#L18-L36)

### Rank 6, none‎

```mermaid
flowchart LR
    n1["1. Construct five-hop subgraphs from configurable nodes for the layout models"]
    n2["2. Compare residual GraphSAGE and GIN on the smaller layout graphs"]
    n3["3. Train relative configuration scores using a pairwise layout objective"]
    n4["4. Accumulate layout gradients over individual subgraphs before one optimizer update"]
    n5["5. Use graph-attention convolutions for the Tile branch"]
    n6["6. Optimize the ordering of Tile candidates with ListMLE"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n5 --> n6
```

Sources in node order. [1](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456084), [2](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456084), [3](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456084), [4](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456084), [5](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456084), [6](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456084)

### Rank 7, LLLLL

```mermaid
flowchart LR
    n1["1. Sample 500 or 1000 configurations per layout instance to reduce training memory"]
    n2["2. Use pooled models and specialists assigned through observed node and edge shapes"]
    n3["3. Combine predictions from the layout model variants"]
    n1 --> n2
    n2 --> n3
```

Sources in node order. [1](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456673), [2](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456673), [3](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456673)

### Rank 8, 30CrMnSiA & senkin13

```mermaid
flowchart LR
    n1["1. Summarize graph and configuration inputs with counts and statistics on Tile"]
    n2["2. Flatten configured inputs and remove constant or duplicate columns on Layout"]
    n3["3. Find comparable training graphs using observed graph dimensions for Layout"]
    n4["4. Fit track-specific boosters against scaled runtime targets"]
    n2 --> n3
    n1 --> n4
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456645), [2](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456645), [3](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456645), [4](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456645)

### Rank 9, Preferred Runtimer

```mermaid
flowchart LR
    n1["1. Keep the union of paths from selected graph root to configurable nodes"]
    n2["2. Transform the remaining node features to reduce scale differences"]
    n3["3. Sample 512 configurations per layout graph for training"]
    n4["4. Train separate layout-collection models with a pairwise hinge objective"]
    n5["5. Fit additional models for observable architecture families"]
    n6["6. Blend pooled and specialized layout models"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
    n4 --> n6
    n5 --> n6
```

Sources in node order. [1](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456206), [2](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456206), [3](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456206), [4](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456206), [5](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456206), [6](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456206)

### Rank 10, DI

```mermaid
flowchart LR
    n1["1. Stream chunks of layout configurations while keeping graph features resident"]
    n2["2. Use local GNN mixing with global linear attention in the layout graph encoder"]
    n3["3. Pool configurable-node states and fuse them with each configuration before the final reduction"]
    n4["4. Run ListMLE across hundreds of candidates from the same graph"]
    n5["5. Mix layout predictions from alternative graph models and model configurations"]
    n2 --> n3
    n1 --> n3
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456129), [2](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456129), [3](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456129), [4](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456129), [5](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456129)

## C58, measured transfer to text retrieval and time-of-day ranking

The registered comparison froze the candidates, feature transform, 16-unit scorer, 160 Adam updates and sample frames at each slate length and seed. Both families score 24 candidates at inference. SciFact holds out 300 complete queries and uses a lexical pool with 86.7% mean judged-document recall. Seoul holds out 80 functioning days in 14 calendar weeks after the fit cutoff. It ranks the 24 hours using calendar variables available before each day. [Frozen protocol](tasks/slate-rank-c58.json) · [SciFact dataset](https://huggingface.co/datasets/BeIR/scifact) · [Seoul Bike Sharing dataset](https://archive.ics.uci.edu/dataset/560/seoul%2Bbike%2Bsharing%2Bdemand)

| Objective and training slate | SciFact Δ nDCG@10 [simultaneous 95%] | Seoul Δ nDCG@10 [simultaneous 95%] |
| --- | ---: | ---: |
| Pairwise hinge, 8 | +0.03268 [0.00628, 0.05957] | +0.03602 [0.01616, 0.05229] |
| ListMLE, 8 | +0.01965 [0.00357, 0.03687] | +0.03243 [0.01321, 0.05167] |
| Pairwise hinge, 24 | +0.05447 [0.02263, 0.08656] | +0.04285 [0.02009, 0.06133] |
| ListMLE, 24 | +0.01448 [0.00040, 0.02941] | +0.03316 [0.01228, 0.05280] |

Deltas use the separate pointwise MSE control at each length. All four variants passed the preregistered transfer rule. At length 24 the pairwise scores were 0.64303 versus 0.58855 on SciFact and 0.92767 versus 0.88483 on Seoul. SciFact miss@3 dropped by 7 percentage points. Seoul's top-three regret dropped by an average of 21.36 rentals. The pairwise scores at length 8 were 0.64333 and 0.92786, close to the length-24 scores on both panels. The shorter fit saw 40,960 candidates across its slates per seed, compared with 122,880 at length 24. Across both families and all seeds, median CPU time per pairwise fit was 0.048 seconds at length 8 and 0.061 at length 24. The experiment establishes the within-length loss comparison. Changing slate length also changes the number of examples processed. SciFact has about 92% tied candidate pairs. Pairwise training excludes ties. ListMLE shuffles ties before sorting and follows the original paper's total-order approach. [Complete metric, seed and replay receipt](reports/slate-rank-c58.json) · [ListMLE paper, section 6.2](https://icml.cc/Conferences/2008/papers/167.pdf)

The published report includes independent export scoring and the fixed candidate coverage. The updated index promotes a matched experiment on similar tasks. Absolute prediction calibration, larger slates, other candidate sources and compiler runtime require their own comparisons.

To reproduce, fetch the two BEIR repositories at the revisions and paths in the protocol, preserving the local `file` paths under the BEIR directory. Download the original Seoul ZIP. The command checks their hashes and runs the fit inside the existing macOS sandbox before independent evaluation.

```bash
python -m benchmarks.campaign.slate_rank_trial run /path/to/new-run \
  --protocol benchmarks/campaign/tasks/slate-rank-c58.json \
  --beir /path/to/beir --bike /path/to/seoul.zip
```
