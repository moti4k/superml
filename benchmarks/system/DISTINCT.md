# When do different forecasts improve selection?

**Keep the current defaults.** A first-fold distance filter changed two shortlists and left all nine held forecasts identical. A separate search over equal pairs changed two final blends. The text change produced two more correct answers. The time series change increased the error on a later period.

## C66 · Test the shortlist

The [design](distinct-c66.json) compares ordinary ranking to `search.policy = "distinct_forecasts"` on the same five first-fold forecasts. The audit checks the five hashes on every panel. The experimental policy walks that ranking and skips forecasts too close to an earlier survivor. The threshold is .001 RMS probability distance for classification or .01 standard deviations of the fit target in the regression metric's space. The largest distance across outputs governs selection. A constant target requires exact equality on that output. There is no duplicate backfill.

Each arm passes up to three survivors to two more folds and uses the existing single-versus-equal-blend rule. We cap the workflow at 15 fits including refits. Across 18 workflows the two arms consumed 120 fits each and 41.62 and 42.22 summed fit-process seconds respectively. Concurrent execution and startup time limit speed comparisons. The isolated fit processes denied network, held labels, raw files and sibling runs. The exported models reproduced held forecasts exactly. [Complete records](distinct-c66-results.json)

| Data and split | Held rows per panel | Linear or word baseline | Both search policies |
|---|---:|---:|---:|
| [Board](https://archive.ics.uci.edu/dataset/101/tic+tac+toe+endgame), accuracy ↑ | 260 / 246 | .93846 / .95122 | .99231 / .98780 |
| [Forest fires](https://archive.ics.uci.edu/dataset/162/forest+fires), RMSLE ↓ | 123 / 131 | 1.42350 / 1.26482 | 1.42350 / 1.26482 |
| [SST-2](https://huggingface.co/datasets/SetFit/sst2), accuracy ↑ | 1730 / 1730 | .78960 / .80405 | .80520 / .80983 |
| [Beijing PM2.5](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data), RMSE ↓ | 2052 / 2156 / 2141 | 98.70 / 116.89 / 131.71 | 98.29 / 106.64 / 120.10 |

The first three rows use seeds 271 and 811. Board rotations and reflections share a split group. The two tree encodings gave identical first-fold forecasts there. The filter admitted Extra Trees while the ordinal histogram model still won. Forest fires uses nine held grid cells per panel with weather available at prediction. SST-2 uses the training partition only and groups normalized texts. The time task uses calendar inputs only, with one observed-day gap before the last quarter of observed dates in each of 2012, 2013 and 2014. These are three windows of one dataset. The scores are local. This comparison isolates screening, with fixed menus shared between arms.

## C67 · Test the blend

This [exploratory follow-up](subsets-c67.json) reuses the nine ordinary C66 selections after their grades had been seen. The worker tests three pairs and one triple on the saved development rows. Each must beat the best single by more than .001 on pooled forecasts and win a majority of folds. Highest eligible pooled score wins, with smaller sets first on ties. The worker has no access to the private labels or the original grade files. All decisions and prediction receipts were frozen before regrading. Seven unchanged choices reuse their original export, two changed pairs use four additional fits. [Full results](subsets-c67-results.json)

| Changed choice | Original → pair on held rows | Gain and paired 95% interval |
|---|---:|---:|
| SST-2, seed 271, accuracy | .80520 → .80636 | +.00116 [−.00231, +.00407] |
| PM2.5, 2014, RMSE | 120.102 → 122.555 | −2.453 [−3.304, −1.548] |

Positive gain favors the pair. Intervals use 1,000 resamples of normalized text groups or seven-observed-day blocks. The latter panel has just 13 blocks. The comparison is exploratory and carries no official rank.

**Diagnostic.** Compare against the actual incumbent blend. On PM2.5 the pair of ordinal trees and linear regression improved pooled development RMSE by .918. Fold gains were +2.069, +.079 and −.153. Omitting the earliest window reversed the gain to −.027. On SST-2 the word/character and stable character pair beat the original triple on all three folds. Its held interval still contains zero. Fold omission measures dependence on validation rows with compositions held fixed. It cannot provide fresh confirmation. A future study can test whether keeping the incumbent when gains reverse transfers to unseen tasks.

## Reproduce

Use the [system environment](README.md#installation-and-single-task-runs) from the repository root. The first two commands use the checked-in records. The training scripts require macOS isolation. Use a fresh directory for C66 and keep other copies of the data outside the worker environment.

```bash
python -m benchmarks.system.distinct_audit
python -m benchmarks.system.subset_audit
python -m unittest benchmarks.system.tests.test_distinct
work=$(mktemp -d)
python -m benchmarks.system.distinct_trial "$work"
python -m benchmarks.system.distinct_audit --replay "$work"
python -m ml_system.ensemble_audit "$work/runs/pm-2014-271-registered/run"
```

The general audit recomputes scores directly from development predictions for each omission, including non-additive metrics. It writes the report to stdout and leaves the policy and model unchanged. It covers the top three complete finalists of a standard CSV selection. A separate exact C67 replay requires the original C66 receipts, including timings. Run `python -m benchmarks.system.subset_trial "$original_c66" "$original_c67"` to verify those decisions, exports and held metrics. A fresh C66 run can reproduce the development comparisons via the general audit, with its own hashes and timings.

Historical C61–65 audits load the pinned search and replay modules from [c65](c65/) in a temporary package. The current workflow remains in place. The compatibility entry points validate the archived source hashes before running.
