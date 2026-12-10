# Multi-target regression with independent evaluation

One CSV contract can contain several labels. The sealed workflow separates all held outcomes, fits transforms and models on development data, and freezes the choice of recipes using pooled out-of-fold predictions. The model callback emits named target columns in contract order. The reload check reproduces the frozen predictions under the same fit restrictions. The grade includes the mean of per-target RMSE, log RMSE or RMSLE and the individual target losses. C46 uses fully observed outcomes.

## Matched comparison

Independent and shared ExtraTrees use the same preprocessing, labels, splits, seeds and estimator settings, including 100 trees for a given target. Independent ExtraTrees fits 100 trees for each of the two targets. Shared ExtraTrees fits 100 trees with vector predictions. Thus the comparison matches tree votes per target and the number of recipe fit attempts. Compute and total model size can differ.

C46 uses three outer seeds and three grouped development folds per seed. The two candidate recipes use one CPU thread each, within eight complete recipe attempts per panel. The forecaster for an outer holdout is selected only from the development results. NOMAD uses the 2,160 public training rows prepared in C45 and its fixed geometry descriptors. C46's outer NOMAD result is a subset of those training rows. Energy Efficiency uses held-out Ecotect building shapes, with a copy of relative compactness as the grouping key. The 12 shapes produce three held groups per outer seed. [C46 protocol](../campaign/tasks/multi-target-c46.json) · [UCI Energy Efficiency dataset](https://archive.ics.uci.edu/dataset/242/energy+efficiency) · [C45 preparation](../campaign/MLE-BENCH.md#nomad-2018-periodic-descriptors)

| Dataset and seed | OOF independent | OOF shared | Selected | Outer independent | Outer selected |
| --- | ---: | ---: | --- | ---: | ---: |
| Energy Efficiency 41 | 5.45353 | 5.40272 | Shared | 4.88997 | 4.69095 |
| Energy Efficiency 42 | 5.23909 | 5.21033 | Shared | 4.19883 | 4.09567 |
| Energy Efficiency 43 | 3.11238 | 3.13616 | Independent | 9.84152 | 9.84152 |
| NOMAD train 41 | 0.06327 | 0.06558 | Independent | 0.05063 | 0.05063 |
| NOMAD train 42 | 0.06089 | 0.06444 | Independent | 0.06028 | 0.06028 |
| NOMAD train 43 | 0.06699 | 0.06944 | Independent | 0.06394 | 0.06394 |

The shared forest improved the two selected Energy Efficiency panels by 0.199 and 0.103 RMSE. The intervals were [−0.006, +0.291] and [−0.002, +0.241]. On NOMAD, it lost on formation energy in all three development runs, even though its bandgap error was smaller in two. The selection kept the independent control on all NOMAD panels and one Energy Efficiency panel, so only the incumbent was refitted there. The transfer criterion remained unmet. The paper's predictive clustering tree method scales target variances. This comparison used scikit-learn forests on the metric's target transform. Normalization is a distinct hypothesis. [Kocev and Ceci, Sections 2–4](https://kt.ijs.si/DragiKocev/wikipage/lib/exe/fetch.php?media=2015ds_extra_pcts.pdf)

Across the three development folds, the shared model took about **0.12 s** on Energy Efficiency compared with **0.22 s** for the separate models. On NOMAD the corresponding times were **2.15–2.19 s** and **4.26–4.34 s**. For the two selected Energy Efficiency models, the shared exports were 1.24–1.25 MB versus 1.86–1.88 MB. Runtime and file size describe this environment and fit budget.

The independent repeat matched the SHA-256 of all **36 development predictions and 12 held prediction tables**. The serialized model bundles had different hashes. Structural checks found matching nodes and leaf values for all 2,200 trees across the bundles. Each bundle separately reproduced its own frozen export. [Evaluation and replay receipt](../campaign/reports/multi-target-c46.json)

## Reproduction

Use the pinned requirements, the macOS workflow sandbox and a fresh output directory. The trial denies the original inputs and each earlier seed's labeled files from the same population. Provide `--mask` for any other local copies of the labels or data archive. Every fit and export verification probes access to the relevant files and denies network access.

```bash
curl -fLsS https://archive.ics.uci.edu/static/public/242/data.csv -o /path/to/energy.csv
python -m benchmarks.campaign.multi_target_trial benchmarks/campaign/tasks/multi-target-c46.json \
  /path/to/energy.csv /path/to/c45-prepared/public/train.parquet /path/to/c46-run \
  --mask /path/to/nomad.tar.gz --mask /path/to/c45-prepared/public/train.csv \
  --mask /path/to/c45-prepared/raw/train.csv/train.csv \
  --mask /path/to/c45-prepared/raw/train.csv.zip
```

For direct use on a new CSV, pass the ordered target list and the metric in the usual contract and run `python -m ml_system.workflow contract.json data.csv run-directory`. The output contains `result.json`, the target-free public holdout, fit receipts, per-target grading and the serialized exporter.
