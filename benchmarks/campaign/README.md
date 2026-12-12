# Competition campaign

SuperML keeps a competition catalogue, a code evidence index, an anonymous task cohort, and a record of experiments. The benchmark tracks the coverage of each artifact separately. A catalogue row records a competition. A code observation locates a technique in a source file. A completed experiment reports measured predictions from an evaluator.

The [SuperML operating and self-improvement protocol](SUPERML-RESEARCH.md) describes the research loop, evidence requirements and validation across tasks.

## Blind comparison with ranked approaches

The [Eedi and NFL audit](FAST-AUDIT.md) includes the anonymized plans, top-five graphs from both competitions, source anchors, final standings and controlled follow-up recipes. See the [diagram gallery](FAST-AUDIT-GRAPHS.md) and [machine-readable comparison](reports/fast-audit-20261210.json).

The [deadline-cohort status](cohort-status-20261210.json) keeps all ten cases, their frozen blind plans, exact scopes of numerical evidence and status of official score access. The [recomputed audit](reports/cohort-evidence-c62.json) verifies all ten plans and records the artifact hashes for each case. No official rank has been verified.

The [deadline scorecard](SCORECARD.md) joins the ten plans with numerical results, measurement populations and archived access checks. Run `python -m ml_system.campaign.scorecard` to validate both the table and [JSON](reports/scorecard-c69.json) against source reports. Supply `--fraud PATH --airline PATH` together to check both prediction CSVs by SHA256, header, complete ID sequence and probability range. The table uses submission deadlines. Some blind receipts keep earlier case numbers, so the join checks both the competition slug and the sealed receipt. Use `--write` to regenerate the two documents after reconciliation.

## Idea lookup by problem and data

The [research index](RESEARCH-INDEX.md) combines implementation guides, pipeline dependencies, papers and competition evidence. The [idea lookup](IDEA-LOOKUP.md) ranks experiments and surfaces missing or incompatible input requirements. For the evidence by stage and architecture, see the [M5 source audit](M5-NOTEBOOK-AUDIT.md) and [coverage snapshot](coverage-idea-catalog-20261210.json).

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

The [M5 source registration](source-repositories-m5-20261210.json) pins the code reviewed for ranks 1, 2, 4 and 5. Use it with `collect_sources` and add the resulting manifest and cache to the index with `--additional`. Nine files fit the 2 MiB static index. The rank-five factor notebook exceeds that cap and has manually verified cell anchors in the [M5 graph](m5-author-graphs.json). [Coverage after the C20 replay](coverage-post-c20-20261210.json)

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

The call observation index contains 1,806 source files from 1,408 competitions and 6,455 code observations. Observations were found in 1,101 files from 946 competitions. The index includes 155 records with an attributed placement. The separate method audit contains 31 ranked solution graphs from eight competitions. Twenty-two graphs link to specific code. The first catalogue pass completed 3,271 of 3,271 registered Kaggle competitions. The pass requested at most one eligible public notebook per contest. [Coverage receipt](coverage-c37-20261210.json) · [Optiver source graphs](OPTIVER-SOLUTION-GRAPHS.md)

The pipeline extractor inspected 11,410 pinned source records. It found 2,166 partial graphs across 790 contests, representing 2,067 distinct source digests. The reviewed index contains 146 ranked pipelines across 40 evaluation scopes. [Dependency evidence and audited examples](CODE-FLOW-GRAPHS.md) · [Temporal, document and categorical solution audits](EVENT-TEXT-TABULAR-RANKED-GRAPHS.md) · [OTTO top-ten diagrams](OTTO-RANKED-GRAPHS.md) · [ECG top-ten diagrams](ECG-RANKED-GRAPHS.md) · [Kaggriculture diagrams](KAGGRICULTURE-RANKED-GRAPHS.md)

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

## Sealed execution from one contract

The [Electricity contract](tasks/sealed-electricity.json) specifies the task fields, split rules, search policy and research context. Prepare freezes the outer panels, held labels and exact development folds. Fit uses those folds, freezes the selected recipes, and refits the selection and its baseline on the complete allowed training partition. Use `verify-export` to reload trusted models and reproduce both sets of predictions exactly while held targets are still inaccessible. Grade reads the held targets and both sets of predictions. It checks row order, hashes and the links to the frozen plan without loading joblib models.

```bash
pip install -r ml_system/requirements-benchmark.txt
python -m ml_system.sealed prepare runs/electricity \
  --contract benchmarks/campaign/tasks/sealed-electricity.json --csv /path/to/electricity.csv
python -m ml_system.sealed fit runs/electricity --code-index /path/to/techniques.sqlite3
python -m ml_system.sealed verify-export runs/electricity --out runs/electricity/export-check.json
python -m ml_system.sealed grade runs/electricity --out runs/electricity/grade.json
```

Set `search.max_fits` in the contract for a hard limit on model fit attempts, including the final refits. With no override, the upper bound covers all proposed screening fits, finalist fits and up to three final ensemble members plus the baseline. Add headroom if you expect interruptions. A started attempt counts against the bound. Rerunning fit reuses completed checkpoints after verifying their hashes, so an interrupted run can resume within the remaining budget. Use a fresh registration when changing the budget or fitting implementation. The fit limit counts model attempts. Measured seconds are reported for attempts that returned.

The OpenML ARFF URL and checksum are in the [sealed evaluation report](reports/sealed-electricity-20261210.json). Read the ARFF with `liac-arff`, create a DataFrame from the named attributes and write a CSV with `index=False`. Run fit and export verification in an offline sandbox with the original source and held target paths denied. The [C22 replay protocol](../system/sealed-v2-protocol.json) fixes the previous and current paths, outer panels and provenance. [Replay instructions](../system/README.md#replay-the-budgeted-sealed-workflow)

The cohort validator checks that the status ledger accounts for every registered case, that each anonymous plan matches its content hash, and that any reported official rank has comparable score and leaderboard receipts.

```bash
python -m ml_system.campaign.cohort_review \
  benchmarks/campaign/cohort-status-20261210.json \
  benchmarks/campaign/cohort-submission-deadline-receipts.json
```

### Compare search allocations

Follow the OpenML file URLs and digests in the [racing registration](tasks/search-racing-c19.json) and save each input as `<id>.arff`. All training settings and both iteration allocations are fixed there.

```bash
python -m ml_system.campaign.search_racing prepare benchmarks/campaign/tasks/search-racing-c19.json \
  runs/racing --data /path/to/openml
python -m ml_system.campaign.search_racing fit benchmarks/campaign/tasks/search-racing-c19.json runs/racing
python -m ml_system.campaign.search_racing grade benchmarks/campaign/tasks/search-racing-c19.json \
  runs/racing --out runs/racing/report.json
```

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
python -m ml_system.campaign.farm_crew /path/to/engine-cache \
  benchmarks/campaign/tasks/kaggriculture-crew-c20.json runs/kaggriculture-crew
```

[C60 dispatch comparison](KAGGRICULTURE-RANKED-GRAPHS.md#c60-controlled-dispatch-and-crop-menu) compares two crop menus and two job assignment rules through the official interpreter, with separate sealed development and confirmation receipts. Its reproduction command also verifies the ten-case cohort ledger.

C20 saves the development selection before opening the confirmation panel. Compare its deterministic trace digests with the [C20 receipt](reports/kaggriculture-c20-20261210.json). Elapsed callback timings vary with the run.

For BEIR, obtain the four Hugging Face repositories at the revisions in the [C16 receipt](reports/beir-hard-negatives-c16-20261210.json). Copy its `sources` object to `sources.json` in the input directory. Store the files by their basename in a subdirectory for each repository name, such as `scifact/queries-00000-of-00001.parquet` or `scifact-qrels/test.tsv`. The loader checks the published digests before running. Install PyArrow in the benchmark environment.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m ml_system.campaign.retrieval_trial \
  /path/to/beir benchmarks/campaign/tasks/beir-hard-negatives-c16.json runs/beir.json
```

### Sealed ARC-AGI-2 reference comparison

Prepare the exact official public checkout and task specification used in the [C17 receipt](reports/arc-agi-2-c17-20261210.json). Fit reads demo pairs and test inputs. Select and grade read the reference checkout separately. For the verified replay, fit ran without network access and without permission to open the checkout's raw targets.

```bash
protocol=benchmarks/campaign/tasks/arc-agi-2-objects-c17.json
python -m ml_system.campaign.arc_objects prepare "$protocol" runs/arc-c17 --reference /path/to/arc-agi-2
python -m ml_system.campaign.arc_objects fit "$protocol" runs/arc-c17 --panel development
python -m ml_system.campaign.arc_objects select "$protocol" runs/arc-c17 --reference /path/to/arc-agi-2
python -m ml_system.campaign.arc_objects fit "$protocol" runs/arc-c17 --panel confirmation
python -m ml_system.campaign.arc_objects fit "$protocol" runs/arc-c17 --panel public_evaluation
python -m ml_system.campaign.arc_objects grade "$protocol" runs/arc-c17 --reference /path/to/arc-agi-2
```

For the independent reference, check out AlexNot at the [C18 revision](tasks/arc-agi-2-alexnot-c18.json) and install its pinned `func_timeout` dependency in a separate directory. Deny fit-time access to both ARC labels and AlexNot's shipped `arc/levels` data. The reference wrapper records runtime and task failures. It does not evaluate with the original authors' task-average metric.

```bash
reference=benchmarks/campaign/tasks/arc-agi-2-alexnot-c18.json
python -m ml_system.campaign.arc_reference fit "$reference" runs/arc-c17 runs/alexnot-predictions.json \
  --alexnot /path/to/alexnot --dependencies /path/to/alexnot-dependencies
python -m ml_system.campaign.arc_reference grade "$reference" runs/arc-c17 runs/alexnot-report.json \
  --reference /path/to/arc-agi-2 --c17-protocol "$protocol" --predictions runs/alexnot-predictions.json
```

The [ranked ARC approach diagrams](ARC-SOLUTION-GRAPHS.md) connect the anonymous plan to the available author code and reports. The independent AlexNot comparison used the released public ARC-AGI-2 population. [Comparison](reports/arc-agi-2-c18-20261210.json), [official private leaderboard](final-arc-agi-2-top10-20261210.json)

## Audit published agent-configuration traces

C24 reads the Apache-2.0 author episode logs pinned by the [Gemma Trace Audit protocol](tasks/gemma-trace-audit-c24.json). It verifies their checksums and extracts task membership, setting identities, final verdicts and costs. It reports paired effects, then selects from the logged configurations with each evaluation repository omitted. The public calibration scope is recorded separately from organizer replay or platform rank.

```bash
python -m ml_system.campaign.agent_trace_audit benchmarks/campaign/tasks/gemma-trace-audit-c24.json \
  /path/to/trace-cache /path/to/c24-report.json
```

The cache can start empty and fetch the pinned files. With a populated cache the replay can run offline. [C24 results](RESULTS.md#c24--independent-audit-of-the-gemma-paper-track-evidence)

## Reproduce perception and camera transfer

C25 generates synthetic camera sessions, fits with training and development data, writes held predictions and grades those predictions in a separate phase. Fit needs the training and development inputs and labels. Prediction needs the held inputs and the frozen model. Give the grader access to the held labels only after hashing the outputs. [Registered panels and thresholds](tasks/robotics-occupancy-c25.json)

```bash
synthetic=benchmarks/campaign/tasks/robotics-occupancy-c25.json
python -m ml_system.campaign.clip_occupancy prepare "$synthetic" runs/occupancy
python -m ml_system.campaign.clip_occupancy fit "$synthetic" runs/occupancy
python -m ml_system.campaign.clip_occupancy predict "$synthetic" runs/occupancy
python -m ml_system.campaign.clip_occupancy grade "$synthetic" runs/occupancy
```

C26 uses the committed frozen model. Download the three archive files named in the protocol, preserving their filenames. Preparation verifies their digests and separates features and targets. Prediction reads prepared frames only. Both branches use the same unlabeled camera prefix to build their references. [Frozen archive manifest](tasks/cdnet-occupancy-transfer-c26.json)

```bash
python -m pip install Pillow==12.2.0
external=benchmarks/campaign/tasks/cdnet-occupancy-transfer-c26.json
model=benchmarks/campaign/reports/robotics-occupancy-c25-model.json
python -m ml_system.campaign.cdnet_transfer prepare "$external" "$synthetic" "$model" runs/cdnet --archives /path/to/archives
python -m ml_system.campaign.cdnet_transfer predict "$external" "$synthetic" "$model" runs/cdnet
python -m ml_system.campaign.cdnet_transfer grade "$external" "$synthetic" "$model" runs/cdnet
```

The verification runs denied network and hidden-label access during prediction and probed both denials. See the receipts for the exact hashes, per-session or per-camera outcomes, and the scoring scope. [C25–C26 results](RESULTS.md#c25-and-c26--from-rendered-occupancy-to-real-video-motion)

## Reproduce the chromosome-held expression ablation

Download the public CC0-1.0 Roadmap mirror, preserving its archive and digest. C30 streams its count and expression tables, verifies bin order and coordinate alignment across five marks, and joins chromosome-held inputs with independent targets. The original Tour contest file is a separate source. [Archive metadata](https://www.kaggle.com/datasets/mariamali12/deepchrome-e047-counts) · [Protocol and digest](tasks/tour-expression-c30.json)

```bash
protocol=benchmarks/campaign/tasks/tour-expression-c30.json
python -m ml_system.campaign.expression_windows prepare "$protocol" /tmp/superml-c30 \
  --archive /path/to/deepchrome-e047-counts.zip
for fold in 0 1 2 3 4; do
  python -m ml_system.campaign.expression_windows fit "$protocol" /tmp/superml-c30 --fold "$fold"
done
python -m ml_system.campaign.expression_windows grade "$protocol" /tmp/superml-c30
```

In the verified macOS execution, `ml_system.workflow.sandbox_command` denied the original ZIP, the current fold's private directory, and the four other fold directories for each fit subprocess. The isolation probe explicitly checked the other folds' training inputs because they can contain the active fold's labels. Both replays followed the same registration. [C30 scores and evidence](RESULTS.md#c30--expression-windows-on-held-chromosomes)

## Reproduce the KneeMRI slice-model comparison

C31 registers a single-sequence ACL component test against the frozen RSNA plan. The four arms share a compact slice encoder, deterministic center positions, update counts and folds. The interventions are learned slice pooling and adjacent-slice input. The public dataset contains exam identifiers, which are kept together, and no separate patient linkage. It tests one label from retrospective KneeMRI volumes. [C31 protocol](tasks/rsna-acl-kneemri-c31.json)

Use the Clinical Hospital Centre Rijeka data published by Štajduhar et al. The release is CC BY-NC-ND 4.0. Store the archive, metadata and private caches locally for research. The preparation streams the archive, checks the published digest and decodes each selected volume with a restricted numeric-array loader. It leaves out the annotated region of interest. [Dataset and release terms](https://zenodo.org/records/14789903) · [Study](https://doi.org/10.1016/j.cmpb.2016.12.006)

With the ML requirements and PyTorch, Pillow and `py7zr==1.1.0` available, run the three phases through the Linux launcher. The host needs `bubblewrap` for the network namespace and per-fold data restrictions.

```bash
python -m benchmarks.campaign.run_kneemri_linux benchmarks/campaign/tasks/rsna-acl-kneemri-c31.json \
  /path/to/volumetric_data.7z /path/to/metadata.csv /path/to/research-runs/kneemri-c31 --workers 2
```

The fitter receives only the current fold's cached pixels and fitting labels. The launcher probes access to the original archive, current held targets and other folds' training labels. The grader checks every export receipt and study alignment before scoring.

The [result receipt](reports/rsna-kneemri-c31-20261210.json) publishes fit, model and prediction hashes with aggregate metrics. The MRI volumes, transformed inputs and per-exam predictions stay on the research host. Use a fresh output directory to repeat planning, fitting and grading.

The ranked RSNA solution review can be regenerated independently from the sealed plan and the registered sources.

```bash
python -m ml_system.campaign.method_graph benchmarks/campaign/rsna-c31-plan-graph.json \
  benchmarks/campaign/rsna-c31-ranked-graphs.json /tmp/rsna-method-delta.json \
  --scoreboards benchmarks/campaign/rsna-c31-scoreboard.json --diagrams /tmp/rsna-method-graphs.md
```

[Model scores and ranked source comparison](RESULTS.md#c31--slice-aggregation-on-external-kneemri-examinations)


## Reproduce file localization on open repository snapshots

C32 reads the official SWE-bench Verified parquet at the revision and hash in its protocol. Preparation uses the task source for the queries and the edited source paths, and downloads each exact GitHub base commit archive. Save the parquet in a directory separate from the archives and outputs. The run command uses Bubblewrap on Linux and requires enabled user and network namespaces. No repository code is executed. [C32 protocol](tasks/gemma-localization-c32.json) · [Pinned parquet](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/blob/78f471bf655a3137b2e8a75af1501690ec009ec3/data/test-00000-of-00001.parquet)

```bash
protocol=benchmarks/campaign/tasks/gemma-localization-c32.json
python -m ml_system.campaign.code_snapshot "$protocol" \
  /path/to/data/verified.parquet /path/to/archive-cache /path/to/experiment/run
python -m benchmarks.campaign.run_code_localization_linux "$protocol" \
  /path/to/data/verified.parquet /path/to/archive-cache /path/to/experiment/run
```

Prepare and rank again in a fresh sibling directory to reproduce the prediction digest. Both registered runs used the same immutable archive cache. The fit receives only task descriptions and source snapshots. A separate grader reads the reference edit paths. [Scores and replay receipt](RESULTS.md#c32--locate-python-edits-from-a-frozen-repository-snapshot)

## Scientific evidence and MLE-bench v1

The scientific catalog links reviewed papers to task descriptions and data capabilities. The MLE-bench protocol records the pinned split, official grader, budget and task coverage. [Literature lookup](IDEA-LOOKUP.md#find-and-audit-scientific-papers) · [MLE-bench v1 pilot](MLE-BENCH.md)

### Reproduce Airline Satisfaction from the pinned CSV mirror

Install the [benchmark dependencies](../../ml_system/requirements-benchmark.txt). Fetch the three CSVs listed in the [protocol](tasks/airline-s6e10-c40.json) to a local directory. Every input is checked on registration and on the full-data export. Use a fresh output directory for each replay. The measured macOS fit and export verification ran with the raw CSV folder, held targets and network denied. Use the workflow sandbox helper to set those restrictions and run the isolation probe before fitting.

```bash
protocol=benchmarks/campaign/tasks/airline-s6e10-c40.json
python -m benchmarks.campaign.airline_s6e10 "$protocol" register /path/to/csvs runs/airline
python -m benchmarks.campaign.airline_s6e10 "$protocol" fit runs/airline
python -m benchmarks.campaign.airline_s6e10 "$protocol" verify runs/airline
python -m benchmarks.campaign.airline_s6e10 "$protocol" grade runs/airline runs/airline/grade.json
python -m benchmarks.campaign.airline_s6e10 "$protocol" export /path/to/csvs runs/airline runs/airline/export
```

The last command carries out one predeclared full-data refit and needs read access to the three raw CSVs. It uses the recipe frozen by `fit`, reloads the exported model to check identical predictions and writes the local submission CSV. The holdout report and final standings remain excluded during refit. [Results and scope](RESULTS.md#c40-airline-satisfaction-on-the-recovered-competition-training-mirror)

### Reproduce the class-conditional ensemble comparison

Use the [benchmark dependencies](../../ml_system/requirements-benchmark.txt) and save the four pinned source files under their registered names. Fit and reload use feature-only calibration and held panels. The measured run denied the source paths, private held outcomes and network in the macOS sandbox. Apply the workflow sandbox helper and isolation probe to `fit` and `verify` to reproduce that boundary.

```bash
protocol=benchmarks/campaign/tasks/conditional-transfer-c41.json
python -m benchmarks.campaign.conditional_transfer "$protocol" prepare /path/to/data runs/conditional
python -m benchmarks.campaign.conditional_transfer "$protocol" fit runs/conditional
python -m benchmarks.campaign.conditional_transfer "$protocol" verify runs/conditional
python -m benchmarks.campaign.conditional_transfer "$protocol" grade runs/conditional runs/conditional/report.json
python -m benchmarks.campaign.conditional_auc_clusters "$protocol" runs/conditional runs/conditional/groups.json
```

The report links the ordered predictions, exported models, held population and attempted fits. The graded traces record the matched comparison and the independent group-resampling diagnostic. [Evaluation and scope](RESULTS.md#c41--test-class-conditional-likelihood-as-an-alternative-ensemble-member)

### Reproduce the OOF logit-stack comparison

Use the [benchmark dependencies](../../ml_system/requirements-benchmark.txt) and save the four source files under the names in the [C42 protocol](tasks/oof-stack-c42.json). The campaign generates one normal SuperML CSV contract per panel and uses the ordinary prepare, fit, export and grade entry point. Choose the macOS sandbox or Linux Bubblewrap at launch. Add `--hide-held-copy` for any existing labeled aliases from prior experiments.

```bash
protocol=benchmarks/campaign/tasks/oof-stack-c42.json
python -m benchmarks.campaign.oof_stack_trial "$protocol" prepare /path/to/data runs/stack-data
python -m benchmarks.campaign.oof_stack_trial "$protocol" run /path/to/data runs/stack-data runs/stack-models --isolation macos
python -m benchmarks.campaign.oof_stack_trial "$protocol" report runs/stack-data runs/stack-models runs/stack-report.json
```

For a single binary task, `search.policy = "oof_stack"` takes two or three distinct compatible `search.members` in fixed order. The attempt cap must cover `members * (folds + 1) + 1` for all base fits, full-development refits and the logistic head. This opt-in path evaluates one fixed learned ensemble and two fixed means. The outer report does not select or refit methods from held labels.

The study additionally checks cached row IDs and class order, fold fingerprints and prediction equality for each exported member against its original refit. The post-hoc comparison with the single member chosen by pooled OOF AUC is recorded separately from the promotion gate. [C42 results](RESULTS.md#c42--evaluate-oof-logit-stacking-against-two-fixed-means)

## Reproduce nested aggregation selection

The [C43 protocol](tasks/aggregation-transfer-c43.json) fixes the data sources, split rules, three learners, four controls and promotion gate. Download the files under their registered names and use the benchmark environment. The study prepares labelled development and feature-only held data before fitting. macOS isolation probes denial of the original source files, held labels, other task panels and network access. Add `--hide-held-copy` for any existing local aliases of the labelled data or previously inspected results.

```bash
protocol=benchmarks/campaign/tasks/aggregation-transfer-c43.json
python -m benchmarks.campaign.aggregation_transfer "$protocol" prepare /path/to/data runs/aggregation
python -m benchmarks.campaign.aggregation_transfer "$protocol" run /path/to/data runs/aggregation
python -m benchmarks.campaign.aggregation_transfer "$protocol" grade runs/aggregation runs/aggregation-report.json
```

All exported methods are reconstructed from the same three refits. Verification reloads trusted models without opening held outcomes. The final grader uses the frozen prediction file without loading the models. The Occupancy population uses the later provider test file with the provider training file and a chronological split within training. [C43 results](RESULTS.md#c43--select-aggregation-on-nested-development-splits)

## Reproduce the nonnegative stacking comparison

For a frozen binary OOF stack, set `search.stack_head` to `"signed"` or `"nonnegative"` to compare the same standardized logistic objective with unrestricted or nonnegative coefficients. Both use L2 regularization and an unrestricted intercept. Omitting the option uses the existing scikit-learn head. The choice is fixed in the plan and validated when assembling the inference bundle.

Download the archives with the names and hashes in the [C44 protocol](tasks/nonnegative-stack-c44.json). The campaign uses the normal isolated workflow twice per panel and verifies the exact correspondence of the OOF streams, members, controls and held rows. The [C44 results](RESULTS.md#c44--constrain-the-sign-of-oof-logit-weights) record the scope and performance of each arm.

```bash
protocol=benchmarks/campaign/tasks/nonnegative-stack-c44.json
python -m benchmarks.campaign.nonnegative_stack "$protocol" prepare /path/to/archives runs/sign-data
python -m benchmarks.campaign.nonnegative_stack "$protocol" run /path/to/archives runs/sign-data runs/sign-arms --isolation macos
python -m benchmarks.campaign.nonnegative_stack "$protocol" report runs/sign-data runs/sign-arms runs/sign-report.json
```

For the retrospective Occupancy diagnostic, supply a previously reproduced C43 run directory and the versioned report as inputs to `stress_replay`. Checkpoints and split membership are verified against that report.

```bash
python -m benchmarks.campaign.nonnegative_stack "$protocol" stress_replay /path/to/c43-run \
  benchmarks/campaign/reports/aggregation-transfer-c43.json runs/occupancy-stress.json
```

To include the diagnostic in a fresh summary, pass `--stress runs/occupancy-stress.json` to `report`.
