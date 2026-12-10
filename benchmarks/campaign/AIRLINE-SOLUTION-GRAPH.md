# Графы подходов

## playground-series-s6e10

### План SuperML

```mermaid
flowchart LR
    n1["1. Stratified folds when time and entity keys are absent"]
    n2["2. Shallow boosting control"]
    n3["3. Matched change in rating representation"]
    n4["4. Missingness indicators"]
    n5["5. Regularized logistic challenger"]
    n6["6. Clipped covariate-shift weights"]
    n7["7. Fixed probability mean of complementary candidates"]
    n2 --> n3
    n1 --> n3
    n2 --> n4
    n1 --> n4
    n1 --> n5
    n2 --> n6
    n1 --> n6
    n2 --> n7
    n5 --> n7
    n1 --> n7
```

Источники по порядку узлов. [1](receipts/case-07.json#/plan/validation), [2](receipts/case-07.json#/plan/baseline), [3](receipts/case-07.json#/plan/hypotheses/0/controlled_change), [4](receipts/case-07.json#/plan/hypotheses/1/controlled_change), [5](receipts/case-07.json#/plan/hypotheses/2/controlled_change), [6](receipts/case-07.json#/plan/hypotheses/3/controlled_change), [7](receipts/case-07.json#/plan/selection_and_ensemble)

### 1-е место, Chris Deotte

```mermaid
flowchart LR
    n1["1. Shared stratified folds"]
    n2["2. Raw-feature XGBoost control"]
    n3["3. Label-conditional generator trained on the original survey"]
    n4["4. Fold-local likelihood ratio across field orders"]
    n5["5. One aligned OOF/test pair per stream"]
    n6["6. Logit transform and regularized OOF stack"]
    n1 --> n2
    n3 --> n4
    n1 --> n4
    n1 --> n5
    n2 --> n5
    n4 --> n5
    n5 --> n6
```

Источники по порядку узлов. [1](https://github.com/cdeotte/kaggle-playground-solutions/blob/e5a03fffe08a8904feb40c66b85142abb1ec6cc7/s6e10_airline_satisfaction/common/data.py#L45-L52), [2](https://github.com/cdeotte/kaggle-playground-solutions/blob/e5a03fffe08a8904feb40c66b85142abb1ec6cc7/s6e10_airline_satisfaction/models/xgboost_raw/train.py#L20-L49), [3](https://github.com/cdeotte/kaggle-playground-solutions/blob/e5a03fffe08a8904feb40c66b85142abb1ec6cc7/s6e10_airline_satisfaction/models/gpt2_replica/train_replica.py#L66-L72), [4](https://github.com/cdeotte/kaggle-playground-solutions/blob/e5a03fffe08a8904feb40c66b85142abb1ec6cc7/s6e10_airline_satisfaction/models/gpt2_target_first/train.py#L148-L170), [5](https://github.com/cdeotte/kaggle-playground-solutions/blob/e5a03fffe08a8904feb40c66b85142abb1ec6cc7/s6e10_airline_satisfaction/common/pairs.py#L36-L48), [6](https://github.com/cdeotte/kaggle-playground-solutions/blob/e5a03fffe08a8904feb40c66b85142abb1ec6cc7/s6e10_airline_satisfaction/stack/stack.py#L111-L139)

## What the sources establish

The [official final top ten](airline-c40-final-top10.json) pins every team and score. This graph has six code-anchored nodes for the first-place release. It shares stratified development folds and the raw boosting control with the frozen plan. Source-domain generative pretraining, likelihood aggregation, paired forecast manifests and logit stacking are additions. The code is a cleaned release. The author reports that the 27-model own-only stack achieved 0.96314 private AUC and the competition entry 0.96318. These are author results at different scale and data scope from C40. [Author report](https://github.com/cdeotte/kaggle-playground-solutions/blob/e5a03fffe08a8904feb40c66b85142abb1ec6cc7/s6e10_airline_satisfaction/README.md#L19-L27) · [Graph comparison](reports/airline-c40-method-delta.json)

## Ninth-place comparison

Fritz Cremer used one token per column and a shared pretrained tabular Transformer with reconstruction and replacement detection. Short supervised fold fine-tunes provided one family of predictions. Other branches included LightGBM with flight distance, a separate source-only model, kNN, MLP/DCN-style models, and four public TabPFN prediction pairs. The author reports nested-CV stack selection and **0.96259** final private AUC, consistent with the final board. These are author-report anchors, with exact mechanisms described separately from measured component gains. [Author's write-up](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/9th-place-solution-pre-trained-transformer-and-tr) · [Updated graph comparison](reports/airline-c40-method-delta.json)

```mermaid
flowchart LR
    A["One token per column"] --> B["Reconstruction and corruption detection"]
    B --> C["Supervised fold fine-tunes"] --> D["Nested-CV ensemble"]
    E["Distance-derived route features"] --> D
    F["Source-only classifier"] --> D
    G["Public TabPFN forecast pairs"] --> D
```

The remaining published leads for this pass include the fourth, fifth and seventh places. [Fourth place](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/4th-place-solution-writeup) · [Fifth place](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/5th-place-solution-from-a-late-joiner) · [Seventh place](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/7th-place-solution-generative-transformer-stacking)

The two catalog entries propose a cheap likelihood-ratio comparison and an independently evaluated OOF stack. Each requires matched data and budget, and the stacking experiment needs paired predictions with verified fit exclusion.
