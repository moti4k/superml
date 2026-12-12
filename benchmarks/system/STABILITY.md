# Does rejecting fold-dependent gains improve ensemble selection?

**Keep fold sensitivity as a diagnostic.** On twelve new panels the proposed rule improved one score over the incumbent, hurt one and tied ten. Against unrestricted search it prevented one regression and rejected two improvements. Neither primary nor secondary comparison qualified for promotion.

## What changed

[C67](DISTINCT.md) identified a time panel where dropping the first validation fold reversed an apparent improvement. The [C68 protocol](stability-c68.json) locked six other datasets, three decisions and the acceptance gate before fitting. Every decision used the same three recipes on the same three development folds. Each member was refitted once on development. Across twelve panels this consumed 108 development fits and 36 refits. With two simultaneous workers the summed fit-process time was 78.09 seconds, including the shared workflow and extra exports.

1. **Incumbent** compares the best pooled single with the equal triple. A blend needs a pooled improvement above .001 over the single and a strict majority of positive folds.
2. **Unrestricted** also considers all equal pairs with that same test. It chooses the best eligible pooled score, preferring fewer members on exact ties.
3. **Stable** compares that proposed replacement with the actual incumbent. Require a positive pooled gain, positive gain after omitting each individual validation fold, and for chronological tasks a positive last-window gain. Keep the incumbent on failure.

The omission test keeps the models and compositions fixed. It measures dependence on validation rows. All decisions share the same training budget, which rules out additional training as the source of differences. The full refit of all three models is an experiment cost even when only one model is exported for a decision.

## Held results

Lower values are better. Grouped panels use seeds 307 and 919. The time panels use distinct years with seed 307. The two partitions from a dataset count as one source for transfer. [Full receipts](stability-c68-results.json)

| Panel | Held rows | Metric | Incumbent | Unrestricted | Stable |
|---|---:|---|---:|---:|---:|
| Airfoil 307 | 364 | RMSE | 3.42546 | 3.12982 | 3.12982 |
| Airfoil 919 | 385 | RMSE | 3.15062 | 3.15062 | 3.15062 |
| Wine 307 | 1,236 | RMSE | .70603 | .70603 | .70603 |
| Wine 919 | 1,250 | RMSE | .68759 | .68759 | .68759 |
| Banknotes 307 | 337 | Log loss | .02038 | .01130 | .02038 |
| Banknotes 919 | 338 | Log loss | .04371 | .04371 | .04371 |
| Reviews 307 | 691 | Log loss | .56181 | .56181 | .56181 |
| Reviews 919 | 711 | Log loss | .56689 | .56689 | .56689 |
| Jena 2015 | 2,184 | RMSE | 9.18341 | 5.10439 | 9.18341 |
| Jena 2016 | 2,157 | RMSE | 14.15512 | 18.55051 | 14.15512 |
| Household 2008 | 2,176 | RMSE | .95382 | .95382 | .95382 |
| Household 2009 | 2,157 | RMSE | .81861 | .91586 | .91586 |

Five unrestricted choices changed. The table gives gain against the incumbent, positive for improvement. Intervals use 1,000 paired resamples of held groups or seven-observed-day blocks. Each chronological panel has just 13 blocks. The intervals are per comparison, with no adjustment for multiple tests.

| Panel | Gain | Paired 95% interval | Stability decision |
|---|---:|---:|---|
| Airfoil 307 | +.29564 | +.17817 to +.39770 | Accepted |
| Banknotes 307 | +.00908 | +.00714 to +.01141 | Rejected after omitting fold 3 |
| Jena 2015 | +4.07903 | +1.44456 to +6.06748 | Rejected after omitting fold 1 |
| Jena 2016 | −4.39539 | −4.91263 to −3.77392 | Rejected after omitting fold 1 and on latest window |
| Household 2009 | −.09725 | −.12015 to −.06920 | Accepted |

The two Jena years illustrate the cost of a veto. In 2015, removing the first window reversed the gain, yet the pair improved held RMSE by 44%. In 2016 the veto helped. In 2009 household consumption, all three omissions and the latest window indicated improvement, yet the held error rose by 11.9%. Fold consistency alone cannot establish future performance. The time recipes have only calendar inputs and training stops before the last quarter. Seasonal coverage is a candidate explanation that requires a separate study.

## Scope and sources

- [Airfoil](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise) keeps frequencies for a single tunnel setting together. [White wine](https://archive.ics.uci.edu/dataset/186/wine+quality) and [banknotes](https://archive.ics.uci.edu/dataset/267/banknote+authentication) group identical predictor tuples. No claim is made about unseen producers or physical objects.
- [DrugLib reviews](https://archive.ics.uci.edu/dataset/461/drug+review+dataset+druglib+com) use the supplied training partition. Predict whether the reviewer's rating is at least eight from three text fields. Product names and normalized duplicate texts define connected groups. This measures review classification only.
- [Jena](https://www.tensorflow.org/tutorials/structured_data/time_series) and [household power](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) use complete hourly means. Date splits include a one-observed-day gap. The feature set is hour, weekday, weekday indicator and month. There is no measured weather or power input. Counts and checksums for these specific archives are bound in the design and trial records.

## Reproduce

Use the [system environment](README.md#installation-and-single-task-runs) and run from the project root.

```bash
python -m benchmarks.system.stability_audit
python -m unittest benchmarks.system.tests.test_stability
```

The audit reconstructs 36 scores and 36 paired contrasts from the [unit losses](stability-c68-losses.json.gz) without fitting or loading models. Rows contain the number of examples and the three sums of squared errors or negative log probabilities, in the protocol's decision order. The audit applies the square root after pooling squared errors. It checks every score and interval endpoint within 1e-11. It cannot verify the original forecasts from group summaries alone.

Run the full panel on macOS in a fresh directory. Repeating the command verifies stored model exports, choices, inputs and grades. With the original directory, `python -m benchmarks.system.stability_audit --replay "$work"` also rebuilds the group losses from the original prediction and target files. A fresh run has different timings and receipt hashes.

```bash
work=$(mktemp -d)
python -m benchmarks.system.stability_trial "$work"
python -m benchmarks.system.stability_trial "$work"
```

For one CSV use a registered three-recipe contract with at least three folds and an explicit budget covering three fits per fold and three refits. The command below uses the example files generated above. Mask all other copies of held data. The macOS batch masks source archives, sibling panels and raw CSVs. The single-task Linux path uses Bubblewrap and accepts file masks. Only the macOS path was exercised here.

```bash
python -m ml_system.stability run "$work/example" \
  --contract "$work/runs/airfoil-all-307/contract.json" --csv "$work/airfoil-all.csv" \
  --hide "$work/runs" --hide "$work/sources" --hide "$work/report.json"
```

Inspect `choices.json` for omission gains and rejection reasons. The three models and predictions live in `comparison/`. Each export is checked against the native fitted members and reloaded in a separate sandbox process. The grader uses prediction tables and targets without loading joblib models. The batch freezes all twelve exports before the first grade. No official leaderboard scores enter this experiment.
