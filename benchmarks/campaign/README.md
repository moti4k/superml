# Competition campaign

SuperML keeps a competition catalogue, a code evidence index, an anonymous task cohort, and a record of experiments. The benchmark tracks the coverage of each artifact separately. A catalogue row records a competition. A code observation locates a technique in a source file. A completed experiment reports measured predictions from an evaluator.

## Reproduce the catalogue and source index

Install Python 3.12. Download the public [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle) competition CSV. The file is roughly 195 MB for the snapshot used here. Store it outside the repository. The fixed cohort records its SHA-256 digest and selection date.

```bash
python -m ml_system.campaign.catalog /path/to/Competitions.csv \
  --as-of 2026-12-10T12:00:00+03:00 --cohort cohort.json --index catalog.sqlite3
python -m ml_system.campaign.collect_sources benchmarks/campaign/source-repositories.json \
  code-cache source-receipts.json
python -m ml_system.campaign.techniques build source-receipts.json code-cache techniques.sqlite3
python -m ml_system.campaign.techniques search techniques.sqlite3 --stage validation
```

The pinned [historical repositories](source-repositories.json), [recent repositories](source-repositories-recent.json) and [public notebooks](notebook-sources-20261210.json) contain author code from several placements and platforms. The collector checks GitHub blob digests, and notebook snapshots record the digest of the downloaded source. Source execution is outside the collector's scope. Temporary cache files stay outside Git. Repository and notebook licenses remain with their sources.

The parser recognizes Python calls, captures relevant parameters, and anchors them to a file line or notebook cell. Generic receiver calls such as `df.merge` remain heuristic. A source may be incomplete, and conditional branches may be unused. Compare actual implementations and keep stage-specific claims at the appropriate evidence level. For a transfer experiment, use a small observable assumption, a matching control and a preregistered rejection condition. [Code coverage](code-coverage-20261210.json)

Use the transfer command to query prior evidence based on the input contract. It excludes the destination competition and never derives effect sizes from ranks.

```bash
python -m ml_system.campaign.transfer benchmarks/campaign/tasks/s6e11-traits.json \
  --code-index techniques.sqlite3 --archive-index /path/to/index.sqlite3
```

## Plan first, analyze competitors after the freeze

The default cohort fixes the 10 latest submission deadlines in the official snapshot with verified final leaderboards and at least ten teams. The original campaign used `--deadline-field closed_at`, which also considers model-delivery dates. Both manifests are preserved. Access checks, dataset sizes and notebook availability do not affect inclusion. The catalogue's recorded closure can differ from the manual entry cutoff. A recent cohort can contain judged, simulation or code tasks that need different evaluators. [Cohort](cohort-20261210.json), [access checks](access-20261210.json)

```bash
python -m ml_system.campaign.blind benchmarks/campaign/briefs-20261210.json blind-receipts
```

The blind runner accepts only anonymous contracts, starts a new ephemeral Codex process, disables web search, and rejects tool events. Each receipt stores the contract, prompt and plan digests. The measured result is absence of within-run retrieval. Model pretraining exposure remains unknown. The source index and real contest IDs are introduced after the corresponding plans are frozen.

## Train and improve

```bash
pip install -r ml_system/requirements-benchmark.txt
python -m ml_system.campaign.tabular_search /path/to/playground-series-s6e11.zip \
  benchmarks/campaign/tasks/s6e11.json runs/first --max-fit-rows 180000 --export-test
python -m ml_system.campaign.challenge /path/to/playground-series-s6e11.zip \
  benchmarks/campaign/tasks/s6e11.json benchmarks/campaign/tasks/s6e11-keys.json \
  runs/first/registration.json runs/xgb
python -m ml_system.campaign.scale /path/to/playground-series-s6e11.zip runs/first runs/scaled
python -m ml_system.campaign.additive /path/to/playground-series-s6e11.zip runs/first runs/additive
```

The tabular adapter starts with a native categorical booster and regularized logistic control. It audits feature presence, imbalance and duplicate predictors. Each generation registers its change, fits preprocessing inside training folds, and selects with pooled development AUC and per-fold stability. It scores a frozen recipe once on local held rows. Exports follow the official test IDs, preserve probabilities, and record their training counts and SHA-256. Creation of a CSV is a local action.

The assessment module accepts a rank comparison only when the metric, evaluator and held population match. Compare final private scores to final standings. For incomplete standings prefixes or numerical ties it reports a rank interval or an unknown bound. Platform late scores must be checked for test-population equivalence. An MLE-bench score may support comparison on the benchmark's re-created split and retains that provenance. [Kaggle leaderboard documentation](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md), [MLE-bench](https://github.com/openai/mle-bench)

A candidate policy can be promoted only through a preregistered confirmation receipt on independent competition families. The gate rejects altered configurations, non-matching split and metric receipts, duplicate runs, insufficient independent wins and credible regressions. Use each round's archived receipt to propose the next version. The gate validates structure; provenance of external graders and held sets must be checked at collection.

[Measured results and remaining coverage](RESULTS.md), [journal](../../experiments/journal.md)

## Other task adapters

The [submission-deadline cohort](cohort-submission-deadline-20261210.json) and its [new anonymous briefs](briefs-submission-deadline-20261210.json) keep administrative dates out of cohort selection. The original Orbit Wars case remains a supplemental simulation benchmark.

```bash
pip install jsonschema==4.26.0
python -m ml_system.campaign.orbit /path/to/engine-cache benchmarks/campaign/tasks/orbit-engine.json runs/orbit
git clone https://github.com/arcprize/ARC-AGI-2.git arc-reference
git -C arc-reference checkout f3283f727488ad98fe575ea6a5ac981e4a188e49
python -m ml_system.campaign.arc arc-reference runs/arc
```

Orbit uses the pinned official interpreter, fixed development and held seeds, two- and four-player modes, and a declared opponent pool. ARC selects its program search tier using 120 public training tasks and scores the organizer's separate open evaluation panel. Both report evaluation provenance and keep local scores distinct from final platform places.
