# Competition campaign

SuperML keeps a competition catalogue, a code evidence index, an anonymous task cohort, and a record of experiments. The benchmark tracks the coverage of each artifact separately. A catalogue row records a competition. A code observation locates a technique in a source file. A completed experiment reports measured predictions from an evaluator.

The [SuperML research specification](SUPERML-RESEARCH.md) defines the top-five objective, the full task pipeline and the comparison against previously unread ranked solutions.

## Blind comparison with ranked approaches

The [Eedi and NFL audit](FAST-AUDIT.md) includes the anonymized plans, top-five graphs from both competitions, source anchors, final standings and controlled follow-up recipes. See the [diagram gallery](FAST-AUDIT-GRAPHS.md) and [machine-readable comparison](reports/fast-audit-20261210.json).

## Reproduce the catalogue and source index

Install Python 3.12. Download the public [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle) competition CSV. The file is roughly 195 MB for the snapshot used here. Store it outside the repository. The fixed cohort records its SHA-256 digest and selection date.

```bash
python -m ml_system.campaign.catalog /path/to/Competitions.csv \
  --as-of 2026-12-10T12:00:00+03:00 --cohort cohort.json --index catalog.sqlite3
python -m ml_system.campaign.collect_sources benchmarks/campaign/source-repositories.json \
  code-cache source-receipts.json
python -m ml_system.campaign.techniques build source-receipts.json code-cache techniques.sqlite3
python -m ml_system.campaign.techniques search techniques.sqlite3 --stage validation
python -m ml_system.campaign.techniques search techniques.sqlite3 --stage validation --rank-from 2 --rank-to 10
```

The pinned [historical repositories](source-repositories.json), [recent repositories](source-repositories-recent.json) and [public notebooks](notebook-sources-20261210.json) contain author code from several placements and platforms. The collector checks GitHub blob digests, and notebook snapshots record the digest of the downloaded source. Source execution is outside the collector's scope. Temporary cache files stay outside Git. Repository and notebook licenses remain with their sources.

The parser recognizes Python calls, captures relevant parameters, and anchors them to a file line or notebook cell. Generic receiver calls such as `df.merge` remain heuristic. A source may be incomplete, and conditional branches may be unused. Compare actual implementations and keep stage-specific claims at the appropriate evidence level. For a transfer experiment, use a small observable assumption, a matching control and a preregistered rejection condition. [Code coverage](code-coverage-20261210.json)

### Expand coverage across platforms

The Kaggle notebook collector rotates through year and competition category. Each collection pass uses a persistent ledger, stops on HTTP 429 or access errors, and can continue with the same registration after the provider's limit clears. Notebook votes affect discovery order. Rank filters apply only to receipts with attributed placements. The notebook input query reports dependencies declared in metadata, including a version suffix when supplied. Voting order and dependency metadata provide no evidence that a code snapshot produced a final score.

```bash
python -m ml_system.campaign.harvest plan catalog.sqlite3 harvest-plan.json \
  --as-of 2026-12-10T12:00:00+03:00
python -m ml_system.campaign.harvest run harvest-plan.json harvest --limit 60 --interval 3
python -m ml_system.campaign.harvest snapshot harvest-plan.json harvest --sources harvest-snapshot.json
python -m ml_system.campaign.discovery codabench codabench-catalogue.json
python -m ml_system.campaign.collect_sources benchmarks/campaign/source-repositories-drivendata-20261210.json \
  drivendata-cache drivendata-receipts.json --max-files-per-entry 2
python -m ml_system.campaign.techniques build source-receipts.json code-cache expanded.sqlite3 \
  --additional harvest/sources.json harvest/code-cache \
  --additional drivendata-receipts.json drivendata-cache
python -m ml_system.campaign.techniques inputs expanded.sqlite3 owner/notebook
```

Kaggle harvesting uses the locally authenticated official Python SDK. The experiment ran with `kaggle==2.2.5`. The [DrivenData registration](source-repositories-drivendata-20261210.json) pins archive submodules to their recorded commits. Rows from the [Codabench public API](https://docs.codabench.org/latest/Participants/User_Participating-in-a-Competition/) carry public metadata and participant counts. They enter discovery without an inferred final rank, task score or claim that code was reviewed.

Use the transfer command to query prior evidence based on the input contract. It excludes the destination competition and never derives effect sizes from ranks.

```bash
python -m ml_system.campaign.transfer benchmarks/campaign/tasks/s6e11-traits.json \
  --code-index techniques.sqlite3 --archive-index /path/to/index.sqlite3
```

For binary ROC AUC with paired component predictions, the task profile can declare `auc-ranking-metric` and `paired-component-predictions`. Pass saved `--transfer-report` files to surface independent confirmation outcomes alongside code examples. The report's promotion decision is recomputed from per-trial receipts. A failed transfer applies to the recorded recipe scope.

```bash
python -m ml_system.campaign.blend_transfer benchmarks/campaign/tasks/rank-transfer-openml.json \
  /path/to/openml-arff rank-transfer.json
python -m ml_system.campaign.blend_transfer benchmarks/campaign/tasks/weight-transfer-openml.json \
  /path/to/openml-arff weight-transfer.json
```

Save each ARFF from its registered URL as `<id>.arff` in the input directory. Both runners verify dataset bytes and hold out exact feature duplicates as groups where present. Models share the same fit rows and predictions across the two arms. The calibration partition alone supplies percentile maps or the weight choice. The report records both seeds, paired intervals and prediction digests.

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

## MLE-bench replay

The [Spaceship Titanic recipe](tasks/mle-spaceship.json) fixes the dataset source, official benchmark commit, published prepared checksums and model selection settings. The official preparation and grading Python modules require `py7zr` and `PyYAML` in the benchmark environment. The isolated fitting step receives the public directory and writes the prediction hashes before scoring.

```bash
python -m ml_system.campaign.mle_replay prepare benchmarks/campaign/tasks/mle-spaceship.json \
  /path/to/mle-bench /path/to/train.csv prepared
python -m ml_system.campaign.mle_replay fit benchmarks/campaign/tasks/mle-spaceship.json \
  prepared/public frozen
python -m ml_system.campaign.mle_replay grade benchmarks/campaign/tasks/mle-spaceship.json \
  /path/to/mle-bench prepared frozen grade.json
```

In the recorded run, a macOS application sandbox blocked the fitting process from reading the private directory or original CSV and disabled networking. A separate process loaded the untouched official grader after the predictions were frozen. The prepared population matches one MLE-bench development case. Kaggle leaderboards and the 75-competition agent comparison use separate evaluation populations. [Experiment results](RESULTS.md#standardized-mle-bench-replay)

## Other task adapters

ARC-AGI-3 uses the public environments and the official toolkit in offline mode. The evaluation code passes the policy screen pixels and permitted actions. A separate scorecard supplies levels, scoring baselines and actions. Install the toolkit at the [registered commit](https://github.com/arcprize/arc-agi/tree/f2e6fee26aba92243cf768a01c8e9f08b8579a31) with `arcengine==0.9.3`. Use the toolkit in normal mode for the one-time public environment fetch. The registered full game IDs identify the versions to download with `Arcade.make`.

```bash
OPERATION_MODE=offline MPLBACKEND=Agg python -m ml_system.campaign.arc_interactive \
  benchmarks/campaign/tasks/arc-agi-3-public.json /path/to/environment_files arc3-trials
```

Confirmation uses different game IDs from development. The development result is frozen before confirmation begins. The runner records every action-trace digest, measures the same action budget including resets for each arm, and uses the SDK's scoring on the public environment population. The [complete results](RESULTS.md#arc-agi-3-interactive-evaluation) report the final board separately.

The [submission-deadline cohort](cohort-submission-deadline-20261210.json) and its [new anonymous briefs](briefs-submission-deadline-20261210.json) keep administrative dates out of cohort selection. The original Orbit Wars case remains a supplemental simulation benchmark.

```bash
pip install jsonschema==4.26.0
python -m ml_system.campaign.orbit /path/to/engine-cache benchmarks/campaign/tasks/orbit-engine.json runs/orbit
git clone https://github.com/arcprize/ARC-AGI-2.git arc-reference
git -C arc-reference checkout f3283f727488ad98fe575ea6a5ac981e4a188e49
python -m ml_system.campaign.arc arc-reference runs/arc
```

Orbit uses the pinned official interpreter, fixed development and held seeds, two- and four-player modes, and a declared opponent pool. ARC selects its program search tier using 120 public training tasks and scores the organizer's separate open evaluation panel. Both report evaluation provenance and keep local scores distinct from final platform places.

### Kaggriculture and BEIR

Kaggriculture fits no models. The [registered interpreter](tasks/kaggriculture-c15.json) pins six files with SHA-256. Place those files under their relative paths in an engine cache, then run the fixed local tournament. The report distinguishes changes in prices, policy actions and wins.

```bash
python -m ml_system.campaign.farm_search /path/to/engine-cache \
  benchmarks/campaign/tasks/kaggriculture-c15.json runs/kaggriculture
```

For BEIR, obtain the four Hugging Face repositories at the revisions in the [C16 receipt](reports/beir-hard-negatives-c16-20261210.json). Copy its `sources` object to `sources.json` in the input directory. Store the files by their basename in a subdirectory for each repository name, such as `scifact/queries-00000-of-00001.parquet` or `scifact-qrels/test.tsv`. The loader checks the published digests before running. Install PyArrow in the benchmark environment.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m ml_system.campaign.retrieval_trial \
  /path/to/beir benchmarks/campaign/tasks/beir-hard-negatives-c16.json runs/beir.json
```
