# SuperML system benchmark

[C76–C79](TEMPORAL.md) add panel, hourly, L1 quote and cross-market contracts. Run `python -m benchmarks.system.temporal_suite /tmp/superml-time --download` for the public inputs, chronological fits, independent comparison, inference checks and cost diagnostics. See [market scope](MARKET-REPLAY.md) for additional venue constraints.

[C70–C72](ORIGINS.md) cover direct daily forecasting, calendar-aligned validation and a transfer test of an annual correction. Use the [history-only contract](forecast-example.json) with `python -m ml_system.forecast run RUN --csv daily.csv --contract forecast.json`.

[C68](STABILITY.md) runs one three-model contract through ordinary selection, equal-pair search and a fold-sensitivity check. The decisions share fit artifacts and have independently graded exports. The sensitivity veto remains experimental.

The executable system audits a CSV task, registers hypotheses, screens them on development data, selects a single model or fixed ensemble, and measures a frozen outer holdout. The artifacts include a prediction model, split manifests, an append-only event trace, and paired comparisons. The older [Kaggle review benchmark](../kaggle/README.md) evaluates a different capability, the accuracy of research analysis given source material.

The [offline planning comparison](SKILL-CHOICE.md) isolates the effect of original instructions, current instructions and added retrieval on one model choice. It includes a neutral reference and a separate test of a retrieved idea on three text datasets.

The [C65 comparison and runnable contract](BALLOT.md) link the index, balanced recommendations, three-fold selection, export and independent evaluation. Run `python -m ml_system.plan_run` with local or archived planning votes. Use `python -m ml_system.selection_audit RUN` to replay a registered CSV selection from its development forecasts alone.

## Installation and single-task runs

The [C66 and C67 experiments](DISTINCT.md) measure screening diversity and ensemble choice. Use `python -m ml_system.ensemble_audit RUN` on a completed standard CSV selection to inspect all equal pairs among the top three finalists. It uses only development labels and leaves the selected export intact.

Use Python 3.12 and invoke these commands from the repository root.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r ml_system/requirements.txt
```

A task contract identifies the target, metric, split unit, and features available at prediction. This example holds each customer out as a unit and excludes any post-outcome field.

```json
{
  "name": "retention",
  "target": "retained",
  "metric": "auc",
  "split": "group",
  "group": "customer_id",
  "features": ["plan", "tenure", "support_requests"],
  "categorical": ["plan"]
}
```

```bash
python -m ml_system fit task.json labeled.csv results/retention
python -m ml_system predict results/retention/model.joblib incoming.csv predictions.csv
```

| Decision | Behavior |
|---|---|
| Task setup | Explicit target, fitting unit and evaluation metric. Prefer a feature allowlist after checking each input's availability. |
| Profiling | Missingness, raw and base-model cardinality, constants, development target distribution and exact input overlap. Matching feature rows can represent duplicates or legitimate repeated observations. |
| Splits | Stratified rows, groups, or ordered blocks. Time splits keep equal timestamps together and can leave a gap before predictions. Specify the forecast grain in the time column. |
| Hypotheses | Models and preprocessing are named, with proposed mechanisms, suggested controls and a source record. A matched comparison supports a mechanism claim. A search-policy win can result from several changes. |
| Screening | The default evaluates four candidates on the first development fold. The best three are evaluated on all three development folds. Fits are shared when policies evaluate the same recipe on the same fold. |
| Selection | Score pooled development predictions. Use an equal blend of at most three finalists only if it improves the pooled metric by the margin and wins on a majority of development folds. |
| Confirmation | Freeze the recipe IDs before refitting. Report the single model, policy choices, baseline, and compatible external comparison on the same outer rows. The paired bootstrap resamples people or groups when configured, and seven-time-unit blocks for chronological data. |
| Export | Export neutral by default. Select `--policy guided` or `--policy diverse` to validate and export an experimental policy. Export selection is fixed before scoring the holdout. Load joblib artifacts from trusted sources. |

Classification metrics are accuracy, binary F1, AUC, average precision and log loss. Regression metrics are RMSE, log RMSE and RMSLE. Classification predictions are probabilities with named classes, and the positive class for binary metrics is the sorted second label. Short text uses a single input column and word, character, stemmed or mixed TF-IDF. Calendar recipes use explicitly provided `hour`, `weekday`, `month` and `workingday` columns. Domain adapters may reserve fields for specific feature ablations.

For multi-target tabular regression, set `target` to an ordered JSON list such as `["heating_load", "cooling_load"]`. All targets must have finite labels. RMSE, log RMSE and RMSLE are calculated separately for each target, then averaged with equal weights. The trusted grade includes individual target errors. Both targets are removed from the feature matrix and the exported columns follow the declared order. The first two multi-target screening slots compare independent forests and a forest with shared splits. This preserves a target-specific control even when labels share the same inputs. See the [sealed workflow comparison](MULTI-TARGET.md).

For a new project, use SuperML's [planning](../../skills/ml-plan/SKILL.md), [competition research](../../skills/ml-competition/SKILL.md) and [verification](../../skills/ml-verify/SKILL.md) workflows to review the resulting contract. Set a new outer split when earlier scores informed a change. The runner implements local model selection for tabular data, short text and tabular forecasting. Other modalities or special inference contracts need their own evaluator and model adapter.

### Freeze a comparison before fitting

For the sealed CSV workflow use the following `search` object inside the contract. The first entry must be the task's baseline. The list must fill all slots with distinct compatible recipe IDs. The runner still selects on development folds, checks the fit budget and records the final refits.

```json
{"search":{"policy":"registered","candidates":["text_word","text_word_char"],"slots":2,"folds":3,"finalists":2,"max_fits":8,"seed":271}}
```

This example applies to short text. Six fits cover the development folds and up to two refits fit within the limit. [Protocol and held results](SKILL-CHOICE.md)

## Historical competition index

The [2026 archive snapshot](https://github.com/TaeyanG4/kaggle-top-solutions-and-strategies/tree/5eed0d0ccb330a4b887c0e0f773f5938265c1458) links public writeups to ranks and machine-extracted method tags. Its [CC BY-NC-SA 4.0 license](https://github.com/TaeyanG4/kaggle-top-solutions-and-strategies/blob/5eed0d0ccb330a4b887c0e0f773f5938265c1458/LICENSE) applies to that source. Competition rank provenance comes from [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle). Keep the source files and derived SQLite index in your own research directory. SuperML distributes the importer, coverage counts and independent evidence cards.

```bash
mkdir -p archive
snapshot=5eed0d0ccb330a4b887c0e0f773f5938265c1458
for table in competitions solutions strategies; do
  curl -fsSL "https://raw.githubusercontent.com/TaeyanG4/kaggle-top-solutions-and-strategies/${snapshot}/data/${table}.csv" -o "archive/${table}.csv" || exit
done
python -m ml_system.archive build archive archive/index.sqlite3
python -m ml_system.archive coverage archive/index.sqlite3 --since 2016 --until 2025
python -m ml_system.archive survey archive/index.sqlite3 --modality tabular --stage preprocessing
python -m ml_system.archive search archive/index.sqlite3 --modality tabular --stage validation --limit 15
python -m ml_system.archive search archive/index.sqlite3 --competition otto-recommender-system --usage tested_rejected
```

[Measured coverage](archive-coverage.json) for the ten completed calendar years 2016–2025 is **477 contests**, **5,748 solution or partial-solution writeups**, **2,174 distinct officially linked top-10 positions** across 398 contests, and **37 complete top tens**. The numerator deduplicates entries for the same competition and rank; the denominator counts expected slots only among indexed competitions. The source's year governs assignments, which can differ from the title year when a competition ended later. An index hit is a lead to its author, not proof of causal benefit. The survey tracks final use and rejected experiments across rank bands. Differences in documentation and selection prohibit interpreting the counts as win rates. See [research notes](RESEARCH.md) for cross-source examples and transfer checks.

`fit --index archive/index.sqlite3 --exclude-competition <slug>` adds related citations to the plan. Author reports and independent papers inform registered hypotheses. Archive annotations support review and do not execute code or change executable priorities. The comparison evaluates the hand-written task and profile routing, so it cannot estimate the causal value of database retrieval.

## Reproduce the benchmark and promotion decision

```bash
pip install -r ml_system/requirements-benchmark.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.system.run --cache cache --out results/seed42 --seed 42 --profile-scope raw --index archive/index.sqlite3
python -m benchmarks.system.run --cache cache --out results/seed137 --seed 137 --profile-scope raw --index archive/index.sqlite3
python -m benchmarks.system.gate benchmarks/system/promotion.json results/seed42 results/seed137
python -m benchmarks.system.collect results/seed42 results/seed137 > result-summary.json
python -m unittest discover -s benchmarks/system/tests -v
```

The archive is optional for training. [Source specifications](data.json) pin the dataset digests and origins. Use each source according to its terms. The archives and original labeled rows stay outside the repository. The flags `--case` and `--flaml-seconds` allow capped repeat runs. On macOS, LightGBM requires libomp.

The [benchmark report](RESULTS.md), [machine-readable runs](results.json), [promotion result](promotion-result.json) and [experiment journal](../../experiments/journal.md) document wins, regressions and reproduction limits.

To reproduce the family reservation experiment, add `--diverse --profile-scope raw --flaml-seconds 0` for both seeds and use [the diversity promotion protocol](promotion-diverse.json). With `--diverse`, the default benchmark panel contains three previously evaluated tasks and two additional UCI archives. The CLI uses the corrected base-model profile. Benchmark `--profile-scope raw` preserves the old research setting.

## Run binary image classification from a sealed contract

The image adapter accepts a supplied evaluation split and uses ROC AUC. The contract points to separate training and held CSVs and JPEG/PNG ZIPs, all with SHA256. Each CSV has a unique basename column and a binary target column. No extraction is needed. The adapter decodes to a fixed square RGB size, groups exact matches after preprocessing, and excludes training copies of held images. The development screen uses one of the specified stratified group folds. If the task depends on aspect ratio, orientation or source identity, define which transformations and evaluation splits preserve its semantics before choosing the recipe shortlist.

```bash
pip install -r ml_system/requirements-vision.txt
python -m ml_system.workflow /tmp/image-run \
  --contract image-task.json --image-data data-directory --isolation macos
```

Include the archive fingerprints, size, seed, training settings and a fit-attempt budget in the contract. Register the color logistic control first, then optionally a compact CNN and its D4 augmentation variant. All listed arms are refitted after development selection and independently verified on export. Full fit attempts are reusable when resuming the same contract. The report identifies the development-selected arm and the standalone scores of the registered comparisons. Keep a supplied final split isolated until selection and export. [Example image contract](../campaign/tasks/mle-cactus-c49.json) · [Controlled benchmark](../campaign/MLE-BENCH.md#aerial-cactus-identification)

## Replay the budgeted sealed workflow

The C22 comparison freezes the same outer panel and search configuration for the original sealed path and the registered path. The current path tracks every fit attempt and scores a matched control. The original path includes the additional inner holdout and its final refits in the fit count.

Prepare the OpenML Electricity 151 CSV using the pinned [protocol](sealed-v2-protocol.json) and the conversion described in the [campaign instructions](../campaign/README.md#sealed-execution-from-one-contract). Use a separate cache for the pinned Spaceship and SMS inputs in [data.json](data.json). The replay fetches and verifies cached files if needed before starting the fitting stages.

```bash
python -m benchmarks.system.sealed_replay benchmarks/system/sealed-v2-protocol.json \
  /path/to/electricity.csv /path/to/benchmark-cache runs/sealed-c22 --macos-sandbox
```

The macOS mode denies the source files, held labels and network for fitting and export verification. It probes each denial before starting. On other hosts, run under equivalent process isolation. A replay without `--macos-sandbox` records that the process boundary was not exercised. Results and prediction hashes apply to the pinned local holdouts.

## Compare executable evidence against guided screening

C23 uses two screening slots, three fit-only development folds and up to eight model fits per arm. The `evidence` arm can replace the second candidate with a registered recipe linked to a ready catalog idea. It keeps the same control and candidate count. The `guided` arm starts from the normal feature-profile order.

```bash
python -m benchmarks.system.evidence_replay benchmarks/system/evidence-vs-guided-20261210.json \
  /path/to/benchmark-cache runs/evidence-vs-guided --macos-sandbox --workers 3
```

The [protocol](evidence-vs-guided-20261210.json) pins six tasks and two seeds. See [data source digests](data.json) for the cache. Forecast contracts use calendar features observable for the whole evaluation horizon. Category roles preserve their source type when the input is written to CSV. Fitting and export verification use the same label and source-file isolation probe as C22.

The C23 results record the original execution commit and catalog hash. Later catalog notes attach the measured outcomes to the same three bindings. [Results summary](RESULTS.md#c23--one-executable-idea-at-a-fixed-screening-budget)

## Run or resume from one contract

The workflow command calls preparation, fitting, export verification and grading in separate processes. Preparation saves the held labels separately and pins the development folds. Fit locks its recipe and budget before using the held inputs for prediction. Verification reloads the locally produced models and requires exact agreement with both prediction files. The grader sees the labels after predictions and export checks are complete. It computes the held score and a paired comparison against the same control and population. [Example contract](workflow-demo.json)

```bash
python -m ml_system.workflow /tmp/superml-evaluation --contract task.json --csv input.csv
```

The default `--isolation auto` uses the macOS sandbox when available. `--isolation macos` requires that backend. On Linux, `--isolation linux` requires Bubblewrap and support for user and network namespaces. It masks the raw source and private held labels and runs fit and export verification in a separate network namespace. Both backends probe their restrictions before fitting and stop on failure. Automatic mode on Linux and explicit `--isolation phases` use separate processes with the caller's permissions. The report records the selected protection.

The Linux run reproduced the results across a same-host resume on the four registered comparisons. The cross-host check exposed different tied character terms in the SMS vectorizer. [C33 execution and limits](RESULTS.md#c33--run-the-complete-workflow-under-linux-isolation)

The directory can be resumed with the original contract, source data, evidence files and isolation mode. A completed run replays export and grading without training any extra models. An interrupted attempt still counts toward `search.max_fits`. Leave headroom beyond the planned fits if you anticipate interruption. `result.json` joins the export and scoring receipts to the input fingerprints and phase timing. To inspect the decision path, open `search/research.json`, `search/plan.json`, `search/selection.json` and the receipts in `search/attempts`.

The offline demonstration writes its CSV from the unscaled dataset included in scikit-learn. The fitted preprocessing handles scaling within training. The score demonstrates the workflow on a small benchmark dataset. [Dataset documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_diabetes.html)

```bash
python -m benchmarks.system.workflow_demo /tmp/superml-demo
# Linux with Bubblewrap
python -m benchmarks.system.workflow_demo /tmp/superml-demo-linux --isolation linux
```

To confirm the C27 replay, reuse the exact registered C22 CSVs and contracts. Compare `evaluation.population_sha256`, `evaluation.targets_sha256`, and the selected and baseline prediction digests with the `registered` entry for the same case in the C22 result. Read the resulting `evaluation.sealed.fit_budget` and rerun the same command. [Frozen C27 checks](workflow-c27-protocol.json) · [C22 reference results](sealed-v2-results.json)

## Run a document retrieval contract

The retrieval adapter accepts a pinned corpus and query table in Parquet and separate training and held qrels in TSV. Each entry in `data` gives a path relative to the data directory and its SHA256. The qrels have `query-id`, `corpus-id` and nonnegative integer `score` columns. Prepare the four files at the paths and release revisions in the example contracts. [SciFact contract](retrieval-scifact-c35.json) · [FiQA contract](retrieval-fiqa-c35.json)

```bash
python -m ml_system.workflow /tmp/superml-scifact \
  --contract benchmarks/system/retrieval-scifact-c35.json \
  --retrieval-data /path/to/beir-source --isolation linux
```

The command keeps the source directory separate from the run directory. It builds a fixed lexical candidate pool. It groups identical normalized query text before the development split and removes training queries that duplicate held query text. Development compares the lexical ranking with the registered rerankers. The search budget counts every attempted fit, including a refit on all visible queries when a reranker wins. `--code-index`, `--archive-index` and `--transfer-report` bind the research evidence used in the run record.

The export contains a reranker or lexical selection, the prepared candidate features and the rankings. Export verification checks exact replay on those features. The independent grader checks query coverage, rejects repeated or out-of-pool documents, and computes nDCG@10 relative to the full held judgments. The report also shows candidate recall and a paired interval grouped by normalized query text. [C35 evaluation](RESULTS.md#c35--one-contract-for-document-retrieval)

## Isolate calendar features from the learner

C28 keeps the model configuration fixed within each matched pair and exports an additional hour-by-working-day Ridge variant. Preparation reads the three UCI archives from the benchmark cache, checks the frozen digests, and writes separate public inputs and held labels. Give the fit phase access to the prepared public inputs only. In the verified macOS run, `ml_system.workflow.sandbox_command` denied the three original ZIPs, the staged CSVs and every case's `private` directory. The network and these file denials were probed before fitting. [Protocol](calendar-factorial-c28.json)

```bash
protocol=benchmarks/system/calendar-factorial-c28.json
python -m benchmarks.system.calendar_factorial prepare "$protocol" /tmp/superml-c28 --cache /path/to/benchmark-cache
python -m benchmarks.system.calendar_factorial fit "$protocol" /tmp/superml-c28
python -m benchmarks.system.calendar_factorial grade "$protocol" /tmp/superml-c28
```

Independent grading writes `report.json` after checking row order, source identity, fit count and prediction hashes. The committed summary appends the measured fit-and-serialization times and replay results. [C28 results](RESULTS.md#c28--isolate-calendar-representation-from-learner-choice)

## Compare a protected evidence slot

The experimental `search.policy = "paired_evidence"` requires at least three screening slots to offer a candidate. It starts with the normal guided list and keeps all slots except the last. A catalog-bound candidate must satisfy the task's data requirements and name a same-learner control already in the kept prefix. In the fixed C29 setup that protects the linear or lexical control and the leading guided challenger. Both policies use the same fold budget and finalist rule.

```bash
python -m benchmarks.system.paired_evidence benchmarks/system/paired-evidence-c29.json \
  /path/to/benchmark-cache /path/to/uci-cache /tmp/superml-c29 --macos-sandbox --workers 3
```

The comparison records first-fold scores for the candidate and matched parent, chosen models and blend, paired effects on held rows, actual fit counts and elapsed fit time. Two UCI confirmation archives are fetched and hash-checked in preparation. The Adult benchmark uses the historical `adult.data` file with exact-feature duplicate groups. The sentiment benchmark keeps normalized duplicate sentences together. On other hosts omit `--macos-sandbox` to reproduce the scores with separate phases. Use the recorded execution commit for the original catalog hash. [Frozen C29 protocol](paired-evidence-c29.json) · [Results and execution commit](paired-evidence-c29-results.json)

## Reproduce the capped text vocabulary comparison

Use the prepared SMS directory from C22 and the guided directories at seed 42 for Disaster Tweets and Sentiment from C29. Place each panel's `public` and `private` directories under its name in `/path/to/inputs`. C34 verifies the byte digests of the prepared partitions and runs two fits per panel.

```bash
python -m benchmarks.system.stable_char_trial fit \
  benchmarks/system/stable-char-c34.json /path/to/inputs /path/to/output
python -m benchmarks.system.stable_char_trial grade \
  benchmarks/system/stable-char-c34.json /path/to/inputs /path/to/output
```

Run fit with the three private directories masked and network access disabled when verifying the isolation used in the published comparison. Repeat on the second host with identical inputs and compare each `fit.json` ordered vocabulary digest. [C22 preparation](#replay-the-budgeted-sealed-workflow) · [C29 outputs](#compare-a-protected-evidence-slot) · [C34 report](RESULTS.md#c34--break-character-vocabulary-ties-deterministically)

## Compare sparse and dense retrieval candidate pools

C36 compares the TF-IDF control, BM25, BGE-small and fixed reciprocal-rank fusion on the same held queries and corpus for each task. All arms return 50 distinct candidates where the corpus permits. An identical document ID is excluded before applying the cap. The protocol pins the three data releases and the six files in the local BGE checkpoint. [C36 protocol](retrieval-candidates-c36.json) · [BGE release](https://huggingface.co/BAAI/bge-small-en-v1.5)

Install the existing ML environment with PyTorch CUDA support and Transformers 4.57.3. Put the registered source files and model files in separate directories. The Linux runner requires Bubblewrap, a CUDA device, and a separate output directory. It verifies that the ranking process cannot read the held labels or share the host network namespace.

```bash
python -m benchmarks.system.run_retrieval_candidates_linux \
  benchmarks/system/retrieval-candidates-c36.json \
  /path/to/data /path/to/bge-small /path/to/c36-run
```

A second run uses a fresh directory. Pass `--hide /path/to/c36-run/private` when the first run's held targets are present on the same host. Compare the prediction SHA256 and per-collection scores. The grader reports recall@50, nDCG@10, query hit rate, oracle nDCG within the returned pool, paired intervals and each stage's wall time.

### Reproduce a run after the index changes

New sealed runs store `idea-catalog.json` and, when a research index is configured for the brief, `research-index.sqlite3` in the run directory before fit. Keep them with `workflow-inputs.json`. A resume uses the two stored files. Use the same frozen files for a fresh replay under a different directory. To reproduce the historical C47 run on the C29 outputs, use a fresh destination and the SQLite hash recorded in its report.

```bash
python -m benchmarks.campaign.evidence_snapshot_trial \
  benchmarks/campaign/tasks/evidence-snapshot-c47.json /path/to/c29-output \
  /path/to/c47-research-index.sqlite3 /path/to/c47-replay
```

The trial stops between preparation and fitting, removes the original index, resumes and verifies identical plans and held predictions against an uninterrupted run. Pass `--hide-held-copy` for additional data copies on the machine. [C47 replay and blind-scope checks](../campaign/reports/evidence-snapshot-c47.json)

To compare an unpacked SQLite file to a gzip copy of the same snapshot, pass the gzip path via `--resume-index`. Both arms pin the uncompressed database hash. [Snapshot commands and C57 verification](../campaign/RESEARCH-INDEX.md#pack-or-unpack-a-snapshot)

C57 used the same SQLite database in both arms. Seoul Bike and Sentiment produced identical held predictions, split receipts, research references and selection between an uninterrupted raw-index run and a run resumed after its external gzip file was deleted. Both arms reloaded and verified their saved estimators. On Sentiment, scikit-learn stored a process-local stop-word cache identifier, which changed the joblib file hashes. The report records each exported file hash and the matching prediction hashes. [C57 workflow evidence](../campaign/reports/index-bundle-c57.json) · [scikit-learn 1.7.2 source](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/feature_extraction/text.py)

### Use a pinned candidate snapshot

An optional `data.candidates` record supplies `file`, `sha256` and an optional `provider` label. The file maps every query ID in the query table to its ordered shortlist of distinct corpus document IDs. Supply exactly `search.pool_size` documents per query, or the available corpus size when smaller. Exclude self-matches. Prepare appends known positives for training examples when needed. Development scores and held predictions use the registered shortlist. Selection can keep the candidate order or use a reranker. The export can reproduce the rankings from prepared inputs. Generating new shortlists requires the upstream retriever.

With explicit filesystem isolation, repeat `--hide-held-copy PATH` for additional on-disk copies of the held labels. The runner probes those files and pins the mask list for resumption.

C37 uses the C35 source contracts and C36 release pins. Build a corpus-only directory with the two registered corpora and query tables. Run the exporter in a network-isolated CUDA process with the qrels and their aliases masked. Linux with Bubblewrap and the dependency versions in the result receipt reproduce the measured setup.

```bash
python -m benchmarks.system.export_candidate_pools \
  benchmarks/system/retrieval-workflow-c37.json \
  benchmarks/system/retrieval-candidates-c36.json \
  /path/to/corpus-only /path/to/pinned-bge /path/to/snapshots
```

With the completed snapshots, run the common workflow for TF-IDF, BGE and fusion. The trial verifies the candidate receipts, creates hash-pinned contracts, compares the same panel and resumes each completed export with `--replay`. Supply `--hide-held-copy` for any additional copies of the held labels. Use an isolated output directory distinct from the raw sources.

```bash
python -m benchmarks.system.retrieval_workflow_trial \
  benchmarks/system/retrieval-workflow-c37.json \
  /path/to/beir-source /path/to/snapshots /path/to/runs --replay
```

See the [frozen protocol](retrieval-workflow-c37.json) and [C37 results](RESULTS.md#c37--compare-complete-retrieval-workflows-at-fixed-depth) for the comparison and its scope.
