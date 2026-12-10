# Ranked temporal, document and categorical pipelines

This audit follows 19 ranked teams across three competitions. It uses the original reports joined to the authors’ final team records. Six stages have additional pinned code anchors. Each graph describes the stages supported by those sources.

| Contest | Recovered ranked coverage | Mechanisms for matched follow-up |
| --- | --- | --- |
| Child Mind Institute Detect Sleep States | Places 1–10 | Compare dense-model peaks with sensor-rule candidates, or hold the candidate set fixed and vary calibration and temporal suppression |
| Feedback Prize Predicting Effective Arguments | Places 1–7 on the primary log-loss board | Compare standalone span scoring with essay-level context, and isolate the masking schedule from teacher-generated labels |
| Categorical Feature Encoding Challenge II | Places 1–2 | Compare categorical interaction networks and tree baselines under matched features and an outer evaluation for any blend |

**Temporal decisions.** The event metric averages precision over timestamp tolerances and event types. The first team scores how much model probability lies within those tolerances. The fifth uses an inactivity-boundary proposal stage and a held-fold offset correction. The eighth combines regression votes with a conditional time density. These ideas use complete recordings in the source solutions. The registered comparison keeps candidates fixed and separates offline context from a causal scoring option. [Competition metric](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/overview) · [Registered decoding experiment](idea-cards.json)

**Masked text.** The third-place Feedback Prize team changed both the mask shape and the masking rate and used synthetic text as one of its training sources. SpanBERT Table 6 isolates masking policy under its registered setup. On SQuAD 2.0 development, geometric spans reached 85.4 F1 versus 83.8 for subwords. The same comparison reached 76.4 versus 77.7 for coreference. Use the same masking budget to test the mechanism on held documents. [Third-place report](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347433) · [SpanBERT paper](https://aclanthology.org/2020.tacl-1.5/)

**Tabular validation.** The second-place team reported that some interactions and stacks improved local selection scores with weaker public results. The final ranked pipeline kept selected interaction models. Its reported outcomes motivate a nested blend comparison with a common held population. [Second-place report](https://www.kaggle.com/competitions/cat-in-the-dat-ii/discussion/140383)

[Structured graphs and anchors](c56-event-text-tabular-ranked-pipelines.json) · [Measured index coverage](reports/code-flow-c56.json)

## Sleep event detection

### Rank 1, shimacos vs. sakami vs. kami

```mermaid
flowchart LR
    n1["1. Mark repeated watch signal segments as an observable feature"]
    n2["2. Downsample with convolutions, mix temporal context with residual GRUs and upsample event scores"]
    n3["3. Offset successive inference windows and aggregate aligned per-series predictions"]
    n4["4. Find peaks on the minute-level average and extract nearby event spans for the second model"]
    n5["5. Rescore candidates using nearby first-stage probabilities and observed sensor measurements"]
    n6["6. Rank events by probability mass inside evaluation tolerances and discount already covered mass"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
    n5 --> n6
```

Sources in node order. [1](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459715), [2](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459715), [3](https://github.com/sakami0000/child-mind-institute-detect-sleep-states-1st-place/blob/d50865a396c466281c1853f893da4c18005e08a3/kami/run/cv_inference.py#L215-L250), [4](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459715), [5](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459715), [6](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459715)

### Rank 2, K_mat

```mermaid
flowchart LR
    n1["1. Use a one-dimensional U-Net to predict event and sleep-state signals"]
    n2["2. Extract first-stage event candidates from the dense predictions"]
    n3["3. Learn candidate confidences from daily event constraints and longer-term context"]
    n4["4. Fuse candidates from the two independently rescored model families"]
    n5["5. Generate shifted candidates around base events and apply the learned score model"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459627), [2](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459627), [3](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459627), [4](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459627), [5](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459627)

### Rank 3, Quants and poets

```mermaid
flowchart LR
    n1["1. Supply repeated-sensor indicators alongside the window features"]
    n2["2. Predict onset and wakeup scores with a recurrent branch"]
    n3["3. Predict event scores with a one-dimensional U-Net branch"]
    n4["4. Train an alternative event-scoring branch with engineered features"]
    n5["5. Blend the recurrent, U-Net and LightGBM predictions for the highest private result reported by the team"]
    n6["6. Use distance-separated peak selection to decode event scores"]
    n1 --> n2
    n1 --> n3
    n2 --> n5
    n3 --> n5
    n4 --> n5
    n5 --> n6
```

Sources in node order. [1](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459599), [2](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459599), [3](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459599), [4](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459599), [5](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459599), [6](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459599)

### Rank 4, penguin46 &  NikhilMishra

```mermaid
flowchart LR
    n1["1. Patch the long sensor sequence before the lower-rate temporal encoder"]
    n2["2. Use transformer and recurrent blocks inside the U-Net and reshape outputs to the original event grid"]
    n3["3. Generate peaks with score-weighted local windows and neighbor suppression"]
    n4["4. Fuse aligned predictions across teammates using a weighted box fusion variant"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459637), [2](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459637), [3](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459637), [4](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459637)

### Rank 5, Ruby

```mermaid
flowchart LR
    n1["1. Propose events around the boundaries of quiet or repeated sensor segments"]
    n2["2. Use grouped fit folds to learn a LightGBM correction of candidate event times"]
    n3["3. Use held-fold offsets to train the second model on proximity targets"]
    n4["4. Suppress duplicate candidates conditionally on distance and relative confidence"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459766), [2](https://www.kaggle.com/code/w5833946/cmi-lgb-v9-train-reproduce) (cell 23, line 24), [3](https://www.kaggle.com/code/w5833946/cmi-lgb-v9-train-reproduce) (cell 24, line 44), [4](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459766)

### Rank 6, Fritz Cremer

```mermaid
flowchart LR
    n1["1. Detect repeated sensor runs on shifted, padded daily windows"]
    n2["2. Use bidirectional LSTMs and transformer mixing in a temporal U-Net"]
    n3["3. Predict event occurrence under five temporal radii with weighted binary losses"]
    n4["4. Sum the event-radius scores, select the maximum and suppress a local neighborhood"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459604), [2](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459604), [3](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459604), [4](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459604)

### Rank 7, Rob & Ahmet

```mermaid
flowchart LR
    n1["1. Summarize short and long local volatility in minute-level windows"]
    n2["2. Mix convolutional receptive fields with WaveNet-style blocks and day-scale pooling"]
    n3["3. Supervise separate exact and window-event heads and mask selected near misses"]
    n1 --> n2
    n2 --> n3
```

Sources in node order. [1](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459598), [2](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459598), [3](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459598)

### Rank 8, Chau YH

```mermaid
flowchart LR
    n1["1. Use a Huber-trained event-time regressor to generate an offset vote distribution"]
    n2["2. Predict a distribution over onset and wakeup times from overlapping sensor windows"]
    n3["3. Extract proposals by finding peaks in the accumulated votes"]
    n4["4. Renormalize the learned time density on the proposed events and weight by event existence probability"]
    n1 --> n3
    n3 --> n4
    n2 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/460617), [2](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/460617), [3](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/460617), [4](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/460617)

### Rank 9, tomo & shu & chris & youri

```mermaid
flowchart LR
    n1["1. Keep complete series within a fold while stratifying by the sleep annotation"]
    n2["2. Use convolutional downsampling and GRU backbones for full-rate and minute-binned streams"]
    n3["3. Train recurrent temporal members including a deeper GRU variant"]
    n4["4. Combine the team members’ event outputs before their shared postprocessing"]
    n1 --> n2
    n1 --> n3
    n2 --> n4
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/460372), [2](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459613), [3](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/460276), [4](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/460372)

### Rank 10, ohkawa3

```mermaid
flowchart LR
    n1["1. Include exact duplicate flags and timestamp phase features with sensor differences"]
    n2["2. Mix narrow and wide Gaussian target envelopes to cover different event tolerances"]
    n3["3. Predict dense event heatmaps with one-dimensional U-Net and GRU models"]
    n4["4. Aggregate predictions from a large collection of model fits"]
    n5["5. Smooth model scores and retain maxima plus additional separated proposals"]
    n1 --> n3
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459894), [2](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459894), [3](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459894), [4](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459894), [5](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states/discussion/459894)

## Discourse effectiveness

### Rank 1, Team Hydrogen

```mermaid
flowchart LR
    n1["1. Mark each discourse span in a full essay with ordered boundary tokens"]
    n2["2. Read all discourse spans through one text encoder and pool their representations"]
    n3["3. Use held predictions and essay-level aggregates to train second-stage boosters and neural models"]
    n4["4. Use ensemble probabilities on permitted earlier essays as fold-specific soft supervision"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://github.com/ybabakhin/kaggle-feedback-effectiveness-1st-place-solution/blob/fe5522b0a3240485b4893cc74cb410a7b55f1e68/datasets/feedback_essay_ds.py#L159-L187), [2](https://github.com/ybabakhin/kaggle-feedback-effectiveness-1st-place-solution/blob/fe5522b0a3240485b4893cc74cb410a7b55f1e68/models/feedback_essay_model.py#L177-L197), [3](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347536), [4](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347536)

### Rank 2, SKT

```mermaid
flowchart LR
    n1["1. Insert typed boundaries and line up token offsets with discourse indices"]
    n2["2. Encode each full essay and pool spans before classification"]
    n3["3. Repeat soft-target pretraining on permitted earlier essays followed by labeled fine-tuning"]
    n4["4. Fit LightGBM on out-of-fold predictions, neighbors and essay statistics"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://github.com/shujun-he/teamskt-feedback-prize---predicting-effective-arguments-2nd-place-solution/blob/e88553963a7c9348a68bdf1d3f78ea4826b2b506/Shujun_solution/src/Feedback_Prize/Dataset.py#L138-L175), [2](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347359), [3](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347359), [4](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347359)

### Rank 3, Darjeeling Tea

```mermaid
flowchart LR
    n1["1. Pretrain on essays using contiguous blocked masking with a higher mask fraction"]
    n2["2. Generate context-conditioned discourse text and mix the selected variants into labeled training"]
    n3["3. Fine-tune a transformer with mean discourse-span pooling and span interactions"]
    n4["4. Train LSTM and LightGBM meta-models on out-of-fold probabilities"]
    n1 --> n3
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347433), [2](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347433), [3](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347433), [4](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347433)

### Rank 4, …

```mermaid
flowchart LR
    n1["1. Adapt DeBERTa to the essay domain with masked-language-model training"]
    n2["2. Read first or last span boundary states through alternative heads"]
    n3["3. Add effectiveness rank or topic supervision for selected heads"]
    n4["4. Fit supervised models on essay labels plus earlier essay soft targets with higher weight on true labels"]
    n5["5. Train LightGBM on averaged second-stage predictions and essay context features"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347692), [2](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347692), [3](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347692), [4](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347692), [5](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347692)

### Rank 5, H & Y.N & R & 鲲 & T

```mermaid
flowchart LR
    n1["1. Attach discourse types and boundary markers to tokens"]
    n2["2. Train token and sequence classifiers over the discourse text"]
    n3["3. Model the sequence of first-stage probabilities with a recurrent stack"]
    n4["4. Apply a third stacking stage to the recurrent model predictions"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347387), [2](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347387), [3](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347387), [4](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347387)

### Rank 6, Good Ineffective

```mermaid
flowchart LR
    n1["1. Combine discourse elements into one essay input separated by type and segment markers"]
    n2["2. Fine-tune DeBERTa models for discourse effectiveness with a multi-dropout head"]
    n3["3. Include model-generated labels for permitted prior competition essays"]
    n4["4. Use a simple weighted fusion of the essay transformers"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/352458), [2](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/352458), [3](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/352458), [4](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/352458)

### Rank 7, Now You See Me

```mermaid
flowchart LR
    n1["1. Insert observable type and boundary tokens into whole essays"]
    n2["2. Mask and predict boundary tokens in essay-domain pretraining"]
    n3["3. Classify discourse spans with selected boundary or mean representations"]
    n4["4. Add soft pseudo labels from earlier essays"]
    n5["5. Blend several contextual transformer models"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347891), [2](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347891), [3](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347891), [4](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347891), [5](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347891)

## Categorical encoding

### Rank 1, Zetyun.com - DT

```mermaid
flowchart LR
    n1["1. Encode categorical fields and preserve explicit ordinal values alongside them"]
    n2["2. Train several categorical neural interaction models with CIN, cross layers, PNN and attention"]
    n3["3. Fit a separate categorical boosting branch"]
    n4["4. Combine four neural models, CatBoost and selected public outputs"]
    n1 --> n2
    n2 --> n4
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/cat-in-the-dat-ii/discussion/140465), [2](https://www.kaggle.com/competitions/cat-in-the-dat-ii/discussion/140465), [3](https://www.kaggle.com/competitions/cat-in-the-dat-ii/discussion/140465), [4](https://www.kaggle.com/competitions/cat-in-the-dat-ii/discussion/140465)

### Rank 2, Changhao Lee

```mermaid
flowchart LR
    n1["1. Derive missing counts and component fields from categorical values"]
    n2["2. Compare explicit categorical interaction layers and retain CIN and xDeepFM"]
    n3["3. Stack the selected interaction models after a wider stack was dropped"]
    n1 --> n2
    n2 --> n3
```

Sources in node order. [1](https://www.kaggle.com/competitions/cat-in-the-dat-ii/discussion/140383), [2](https://www.kaggle.com/competitions/cat-in-the-dat-ii/discussion/140383), [3](https://www.kaggle.com/competitions/cat-in-the-dat-ii/discussion/140383)
