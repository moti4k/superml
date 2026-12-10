# How six M5 leaders built their forecasts

This author-only audit covers ranks **1, 2, 4 and 5** in the M5 Accuracy standings. The organizer's archive has code for these four Accuracy solutions. The audit also reconstructs ranks **3 and 7** from author reports, with a separate evidence label. Each notebook was inspected as source. Code was pinned to an organizer Git snapshot and checked against its blob hash. Coordinates in the graph are one-based notebook cell and line positions. [Organizer archive](https://github.com/Mcompetitions/M5-methods) · [Accuracy rank workbook](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Scores%20and%20Ranks.xlsx) · [Graphs and source anchors](m5-author-graphs.json)

## Rank 1 · YJ_STU

```mermaid
flowchart LR
  A["Sales history, calendar and prices"] --> B["Per-series shifts and rolling moments"]
  B --> C["Direct LightGBM forecasts"]
  B --> D["Recursive LightGBM forecasts"]
  D --> F["Predicted sales refresh the next day's features"]
  C --> G["Align by series ID and forecast day"]
  F --> G
  G --> H["Equal average of six forecasts"]
```

The feature notebook joins calendar by forecast day and prices by store, item and week. Rolling target statistics are computed after shifting. The direct branch uses store models with a chronological validation window. The recursive branch replaces unavailable sales with its predictions before constructing features for subsequent days. The final notebook aligns and equally averages three direct and three recursive forecasts at different modelling grains. To transfer, compare the branches singly and as a fixed blend on the same origins. Check price release times separately from the calendar join. [Preprocessing](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A1/3.%20code/1.%20preprocessing/1.%20preprocessing.ipynb) · [Direct fit](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A1/3.%20code/2.%20train/2-1.%20nonrecursive_store_TRAIN.ipynb) · [Recursive inference](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A1/3.%20code/3.%20predict/1-1.%20recursive_store_PREDICT.ipynb) · [Ensemble](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A1/3.%20code/3.%20predict/3-1.%20Final%20ensemble.ipynb)

## Rank 2 · Matthias

```mermaid
flowchart LR
  A["Item-level recursive LightGBM forecasts"] --> B["Candidate bottom-level mixtures"]
  A --> C["Aggregate item forecasts to levels 1 to 5"]
  D["N-BEATS ensemble trained on aggregate series"] --> E["Compare aggregate trajectories"]
  C --> E
  E -. "Author describes selection" .-> B
  B --> F["Write fixed weighted mixture"]
```

The final notebook computes aggregate diagnostics against independent N-BEATS predictions and contains a fixed LightGBM mixture. The README describes using agreement with the aggregate reference to guide the choice, and the organizers report an adjustment using multipliers. The archived export cell writes a materialized prediction frame. Which changes came from the multiplier versus mixture selection cannot be attributed from that cell alone. This archive supports studying aggregate-guided selection. A specific MinT estimator, an optimized reconciliation operator and an isolated score gain would require separate evidence. The notebook copies the already observed earlier window into the corresponding submission half. The graph and prospective transfer recipe concern only forecasting the genuinely unobserved horizon. [Author reproduction notes](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A2/readme.md) · [Aggregate model](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A2/M5_NBEATS_TopLevel.ipynb) · [Comparison and export](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A2/m5-alignandsubmit.ipynb)

## Rank 3 · mf

```mermaid
flowchart LR
  A["Sample 28-day windows across product-store series"] --> B["Recursive DeepAR-style LSTM with Tweedie loss"]
  B --> C["Select checkpoints on scores across 14 periods"]
  C --> D["Average 43 forecasts with and without dropout"]
```

The authors describe trying direct WRMSSE optimization, other network families and alternative levels of the hierarchy. Their report favors the tested recurrent recipe. They also report fitting through the period used for retrospective checks. Archive the checkpoint screen as retrospective evidence, and test the transferable idea by fitting before each validation origin and comparing a small, fixed ensemble against a single fit at matched compute. This separates objective choice, architecture and checkpoint selection. [Author report](https://www.kaggle.com/competitions/m5-forecasting-accuracy/writeups/mf-3rd-place-solution-nn-approach) · [Organizer analysis](https://doi.org/10.1016/j.ijforecast.2021.11.013)

## Rank 4 · monsaraida

```mermaid
flowchart LR
  A["Multiple historical forecast origins"] --> B["Shift by the prediction horizon"]
  B --> C["Rolling statistics and store-level fits"]
  C --> D["Forecast sequentially and update the feature state"]
  D --> E["Evaluate by origin"]
```

The author runs multiple origins and forecast lengths. Some rolling features are shifted by the full selected horizon, and the inference loop refreshes other state from predictions. Preserve the formal feature availability at each origin when testing either route. A useful ablation keeps the estimator fixed and varies only which lagged information is actually available as the horizon advances. [Feature construction](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A4/kaggle-m5a-4th/m5a_main.py#L299-L326) · [Inference](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A4/kaggle-m5a-4th/m5a_main.py#L540-L565) · [Origin loop](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A4/kaggle-m5a-4th/m5a_main.py#L631-L648)

## Rank 5 · Alan Lahoud

```mermaid
flowchart LR
  A["Earlier forecasts and realized outcomes"] --> B["Join by series"]
  B --> C["Average by department and store"]
  C --> D["Actual mean divided by prediction mean"]
  D --> F["Scale predictions on the later horizon"]
```

The notebook estimates group-specific multiplicative factors from an earlier 28-day window. This corrects persistent bias without an independent forecast at the upper hierarchy level. Transfer with identity and global calibration controls, fit factors before the evaluation cutoff, check denominator stability, and shrink estimates based on group support. The archived notebook's simple ratio is the observed mechanism. [Estimate factors](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A5/4-compute-mean-error-factors.ipynb) · [Apply factors](https://github.com/Mcompetitions/M5-methods/blob/18e4e776cfa1ded3b387fabe008c6c2c44922007/Code%20of%20Winning%20Methods/A5/5-apply-factors-m5.ipynb)

## Rank 7 · RandomLearner

```mermaid
flowchart LR
  A["Three stores from different states"] --> B["Several historical forecast origins"]
  B --> C["Low-cost configuration search"]
```

The author uses a reduced study panel that preserves store and time variation. A meaningful transfer test is the shortlist's recall of good full-data recipes and the stability of the candidate ordering, measured against spending the same budget uniformly. SuperML C19 found no gain for one staged screening configuration on three confirmation tasks. Ranking stability must be checked before using the smaller panel to allocate major compute. [Author report](https://www.kaggle.com/competitions/m5-forecasting-accuracy/discussion/164826) · [SuperML C19](RESULTS.md#c19--transfer-of-budgeted-search)

## Mechanisms to transfer

| Decision | Required evidence at the destination | Controlled test |
|---|---|---|
| Add known calendars | Published values available at forecast origin | Same lag model with and without scheduled features |
| Run direct and recursive models | Multi-step horizon and a state update using predictions | Estimate error per horizon and compare a fixed blend |
| Compare bottom-up and aggregate forecasts | Stable mapping from series to aggregates | Compare plain bottom-up with aggregate-guided selection at identical origins |
| Calibrate multiplicative group bias | Earlier predictions and labels with usable support for each group | Identity, global and shrunk group scaling on a later window |

The organizers report that the overall winner was strongest on levels 7–9, while the sixth-place team led the bottom product-store level. Their analysis of picking models by target aggregation level uses observed final performance. For a live system, choose any level-specific weighting on earlier origins and validate it on a later period. [Organizer analysis](https://doi.org/10.1016/j.ijforecast.2021.11.013)

Block dependencies are specific to the problem. In Eedi the candidate pool comes before reranking and bounds its attainable recall. In NFL tracking synchronization comes before drawing pair masks. In ARC the demonstrated examples provide a cheap validity check before additional computation is spent. The common transferable pattern is to test upstream dependencies before tuning downstream models. [Eedi and NFL graphs](FAST-AUDIT-GRAPHS.md) · [ARC graphs](ARC-SOLUTION-GRAPHS.md)
