# SuperML research index

Use the bundled [compressed SQLite snapshot](research-index.sqlite3.gz) to research a task, inspect individual methods and follow the steps of ranked solutions. The [method guides](method-guides.tsv) record the data and inference conditions, the expected benefit, an implementation outline and a matched check. [Experiment cards](idea-cards.json) add machine-readable prerequisites and conflicts. The [paper records](research-papers.json) preserve the original comparison, result location and limitations.

## Search while planning a task

[C76–C79](../system/TEMPORAL.md) add [ten temporal comparisons](reports/context-c79.json) alongside the seven C75 records. Use `python -m ml_system.campaign.trial_lookup 'HFT order book execution slippage'` or `python -m ml_system.campaign.trial_lookup 'hourly forecasting weekly residual'`. [Source notes](TEMPORAL-REVIEW.md) distinguish paper mechanisms, code examples and local findings. Temporal cards exclude whole mixed studies when any of their recorded sources is excluded. The command keeps this evidence separate from the historical SQLite snapshot.

The temporal lookup returns `reviews` for relevant reading and `trials` for measured local comparisons. A paper, notebook or audit utility can be returned without any supporting model run. Try `python -m ml_system.campaign.trial_lookup 'Polymarket Kalshi settlement'` for a cash reconciliation check, or `python -m ml_system.campaign.trial_lookup 'Chronos PatchTST forecast uncertainty'` for the evaluation prerequisites. The original paper and example URLs are preserved. Exclusions depend on the registered source identifiers, without claiming to remove knowledge from a pretrained model.

The [C75 evidence layer](reports/context-c75.json) joins SQLite methods with seven measured comparisons. It preserves negative effects, matching controls, missing capabilities, code locations and report hashes. Each entry distinguishes a directly measured intervention from related components. The command keeps this evidence separate from automatic recipe selection. The two annual-weight trials illustrate why an exploratory win must be read alongside a later failed transfer. [Daily experiments](../system/ORIGINS.md) · [Request classification](PIZZA.md)

```bash
python -m ml_system.campaign.trial_lookup 'binary request metadata word and character features' \
  --available short-text-variation --available tabular-input --available binary-target --available text-input
python -m ml_system.campaign.trial_lookup 'annual seasonal weight for daily forecasts' \
  --available time-order --available target-history --available daily-frequency
python -m ml_system.campaign.trial_lookup --verify
```

Use `--exclude random-acts-of-pizza` to withhold C73, or name another registered source to withhold that trial. Exclusion uses the recorded source names. Inspect the returned scope before using the results on another task. The base SQLite snapshot stays unchanged for historical replay.

Run commands from the repository root with Python 3.12 and SQLite FTS5.

```bash
python -m ml_system.campaign.research_index search \
  'masked loss for output with partial labels' \
  --available multiple-targets --available partially-observed-targets

python -m ml_system.campaign.research_index method training:observed-target-masked-loss
python -m ml_system.campaign.research_index pipeline neurips-open-polymer-prediction-2025 3
python -m ml_system.campaign.research_index gaps image-matching-challenge-2025
python -m ml_system.campaign.research_index coverage
```

The first query surfaces a shared encoder as a candidate when several targets and sparse labels are available. The card specifies the control, separate output models on the same fit splits and budget. The guide adds a test for NaN gradients and batches without labels. The source graph connects graph and fingerprint features to the property heads, masked loss, per-property calibration and averaging. The ranking supports the full pipeline. A matched comparison estimates the effect of masking or sharing separately. [Image Matching and Open Polymer solution diagrams](VISION-MATERIALS-SOLUTION-GRAPHS.md)

Search scores reflect relevance to the brief. An `experimental_candidate` has the declared capabilities for a registered test. `needs_data` lists unconfirmed capabilities. `blocked` lists explicit conflicts. `review_source` points to a method and illustrates how to check it. Use `--stage` when focusing on a specific pipeline stage and `--exclude` to remove target-competition evidence for a solution-blind evaluation.

The sealed CSV, image and retrieval workflows freeze the resolved idea catalogue and the SQLite research index before fit. The run receipt records both hashes and the exact references in `search/research.json`. Resuming a run uses its stored snapshots even if the configured index has moved or changed. If a local file does not match the recorded hash, the workflow stops before fitting. Build and close the index before using it as an input.

For blind evaluation, use an anonymous profile and identify the target in `research.contest`. A card linked to that contest is withheld as a whole in the general, paper-only and SQLite lookups. A card can inherit scope from ranked references and scoped papers, or explicitly declare it in `competitions` when based on an experiment on that contest's data. Leave the scope for a general method empty when its mechanism and findings are independent of the protected competition. The filters rely on the recorded provenance. Callable recipes still need an explicit implementation binding and the existing evaluation workflow.

For a crystal regression task, query by available geometry and atom species. The first card exposes an executable research recipe, its held results and the exact implementation. The second proposes a comparison of richer descriptors. Each ranked graph shows which representation feeds the regressor and whether the authors used feature selection, blending or seed averaging. Use `gaps` to see which positions still need source review. [NOMAD measurements and diagrams](MLE-BENCH.md#nomad-2018-periodic-descriptors)

```bash
python -m ml_system.campaign.research_index search \
  'crystal lattice bandgap and formation energy descriptors' \
  --available periodic-geometry --available atomic-species \
  --available small-to-medium-regression --available group-split
python -m ml_system.campaign.research_index method idea:periodic-radial-contact-kernels
python -m ml_system.campaign.research_index pipeline nomad2018-predict-transparent-conductors 1
```

The sealed tabular workflow recognizes ordered multi-target contracts and supplies the fully observed target requirements to the index. The resulting ExtraTrees comparison card records the shared and independent recipe IDs, the target-specific check, the primary paper, and the measured win/loss and fit-cost results. [Multi-target workflow and comparison](../system/MULTI-TARGET.md)

The Insults study records an OOF selection reversal and a pinned second-place text pipeline. Retrieve the measured recipe card with the escaped-text, binary-target and classification capabilities. Follow the source graph to compare pairwise ranking, sentence pooling and tree stacking with the lexical control. [Insults results and graph](MLE-BENCH.md#detecting-insults-in-social-commentary)

For square RGB classification, supplying the label-preserving rotation hypothesis makes the D4 experiment eligible. Without that declaration, search asks for it. If orientation or laterality defines the target, declare the conflict. The measured card includes the weak and negative results from the matched CNN comparison. The equivariant-convolution card links the primary CIFAR comparison, lists the activation-cost check and proposes crossing architecture with augmentation. [Image ablations](MLE-BENCH.md#aerial-cactus-identification)

```bash
python -m ml_system.campaign.research_index search \
  'D4 square image rotations reflection augmentation' --stage preprocessing \
  --available image-input --available supervised-classification --available binary-target \
  --available square-image-tiles --available label-preserving-rotation-hypothesis
python -m ml_system.campaign.research_index method idea:dihedral-augmentation-for-square-images
```

## Add measured outcomes to a separate index

The [C61 and C62 trials](../system/SKILL-CHOICE.md) tested two retrieved ideas. For `idea:hour-by-workingday-profile`, calendar-only Ridge with an hourly interaction lost 0.884 RMSE against cyclic features on one later window. For `idea:nb-log-ratios-for-text`, the [supervised weighting](https://aclanthology.org/P12-2018.pdf) gave mixed spam results and positive sentiment F1 differences on both seeds. The [implementation](../../ml_system/campaign/insults.py#L60) uses logistic regression. Both cards retain their experimental status.

Build a separate snapshot using the [receipt audit](../system/SKILL-CHOICE.md#reproduce). The command preserves the original study inputs and refuses to replace an existing file.

```bash
python -m benchmarks.system.skill_audit --index-out outcomes.sqlite3
python -m ml_system.campaign.research_index --db outcomes.sqlite3 method idea:nb-log-ratios-for-text
export SUPERML_RESEARCH_INDEX_PATH="$PWD/outcomes.sqlite3"
```

The derived database adds fourteen comparisons including their intervals, controls and implementation hashes. Higher reported gains favor the candidate for every metric. Search excludes each annotated card when the destination matches a registered alias in its linked report. Use the same aliases in the task contract. The underlying idea catalogue and the choice of default recipes are unchanged.

## Pack or unpack a snapshot

The CLI and `SUPERML_RESEARCH_INDEX_PATH` accept an unpacked SQLite file or a `.gz` snapshot. The bundled snapshot is unpacked locally in a temporary directory when queried. Workflows take a byte-for-byte SQLite copy inside the run directory before fit. The research hash in a run receipt identifies the database bytes, so it remains stable when a snapshot is packed.

```bash
python -m ml_system.campaign.research_index --db /path/to/index.sqlite3 \
  pack /path/to/index.sqlite3.gz
python -m ml_system.campaign.research_index unpack /path/to/research-index.sqlite3
```

The pack command reports the SQLite and gzip SHA256 values and sizes. The unpack command also accepts `--sha256` for the expected SQLite digest. Both commands publish a new file only after validation and preserve any existing destination. Timestamp and filename are excluded from compression metadata to allow byte-identical packing with the same zlib version. The C57 verification recreated the preceding C56 bundled snapshot. The current snapshot hash and rebuilt bundle sizes are in the coverage receipt. [Snapshot verification receipt](reports/index-bundle-c57.json) · [Current coverage and hashes](research-index-coverage-20261210.json) · [Python gzip format options](https://docs.python.org/3/library/gzip.html)

## Evidence and coverage

| Signal | Current coverage | What it establishes |
|---|---:|---|
| Applicability and implementation | 507 method guides and 81 experimental hypotheses | An implementable comparison or a research starting point |
| Ranked solution graphs | 146 solutions in 40 ranked evaluation scopes, with 590 pipeline dependencies | Documented pipeline steps, including 205 code anchors and 477 author-reported observations |
| Primary writeup evidence | 2,480 team and topic links in 538 contests. 2,478 original posts mapped to document coordinates | Team and source identity, document structure, mentions and links to pinned code graphs |
| Scientific research | 45 paper analyses | Comparators, reported results and limits of each claim |
| Static source inspection | 6,455 observations across a corpus of 1,806 files and 1,408 contests | Source locations, calls and settings for review |
| Partial source graphs | 2,166 pinned source records in 790 contests, with 2,067 distinct file digests and 21,186 edges. 1,932 records in 703 contests have edges between distinct methods | Exact code positions for explicit value flow, declared step order, augmentation choices, model construction, training and scoring |
| File handoff graphs | 45 links across 15 repository revisions in 14 contests | Potential producer and consumer paths with exact I/O locations |
| Ranked slots | 1,580 API placements, 95 verified slots with scores and 10 verified places from team records | Captured standings. The API can return the provider-default board. Final rank records without scores carry a separate scope |
| Frozen catalogue | 3,269 contests, 163 with a leaderboard receipt in the placement table | Queryable coverage and known gaps |
| Local historical archive | 23,735 annotations for 2,361 attributed top-ten slots in 426 contests | Third-party writeups and tags awaiting primary-source review |

The placement cohorts can overlap. Use `gaps` to inspect coverage for each rank from 1 through 10. Kaggle paused the new fetches with HTTP 429. The client has a saved receipt for each completed request and can resume after the provider's limit clears. [Coverage receipt](research-index-coverage-20261210.json)

The expanded graph batch covers speech recognition, raster segmentation and polygon packing. Several separately scored tracks share a contest parent. Each graph counts once per final rank and track. Compare the role of code anchors and author-reported technique notes before turning a graph into an experiment. [C50 graph walkthrough](RANKED-GRAPH-BATCH-C50.md)

### Review thousands of placements in batches

The bundled index includes 2,480 organizer-verified team and topic links. The graph review command returns document structure and candidate method mentions alongside code graphs cited by the exact team, topic and post digest. It also exposes a missing original post when only the placement and topic are available. [Source coverage and reproducible commands](RANKED-WRITEUP-REVIEW.md)

```bash
python -m ml_system.campaign.research_index graph-backlog --batch 1 --size 50
python -m ml_system.campaign.research_index review-graph physionet-ecg-image-digitization 2
python -m ml_system.campaign.research_index pipeline physionet-ecg-image-digitization 2
```

The combined local snapshot with the historical archive has 3,865 slots in 641 ranked scopes. Of 3,719 pending places, 387 already cite exact code graphs, including 347 with dependencies between distinct methods. Publishing a reviewed graph removes its slot on the next batch snapshot. Save the snapshot digest with each review batch. A document edge can represent a section or a textual connector. An attributed pipeline dependency requires a verified upstream output and downstream input. [Audit of the bundled source receipts](reports/portable-writeup-review-c59.json)

The Google Fast or Slow audit includes every final placement from 1 to 10. Several teams used candidate-level ranking, but they made different choices about graph reduction, fusion, and shortlist metrics. The audit includes nine pinned code anchors and a controlled transfer hypothesis. [Ten solution diagrams](RUNTIME-RANKED-GRAPHS.md) · [Coverage and source receipts](reports/code-flow-c55.json)

The C56 audit includes all ten Sleep States placements, seven Feedback Prize solutions from the primary log-loss board and the two leading categorical encoding solutions. It registers separate comparisons for time-tolerance event decisions and contiguous masking. [Nineteen solution diagrams](EVENT-TEXT-TABULAR-RANKED-GRAPHS.md) · [Coverage and source receipts](reports/code-flow-c56.json)

The OTTO top ten adds 47 pipeline dependencies and 20 method guides for session retrieval, action weighting and candidate fusion. The new budget-allocation card compares a variable per-session candidate cap against a fixed cap at identical total row count. The ranking-loss card now returns isolated experiment evidence from two independent datasets and a primary ListMLE paper analysis. [OTTO diagrams and hypotheses](OTTO-RANKED-GRAPHS.md) · [Measured transfer](RUNTIME-RANKED-GRAPHS.md#c58-measured-transfer-to-text-retrieval-and-time-of-day-ranking)

The ECG Digitization top ten adds 46 dependencies across orientation, reconstruction and waveform postprocessing. It compares geometry, trace supervision and specialist gating through two new registered hypotheses. [ECG diagrams and study](ECG-RANKED-GRAPHS.md)

Five Kaggriculture teams illustrate how to extract executed actions, choose teachers, and switch between policies. A separate local experiment isolates menu expansion from joint worker assignment. [Ranked pipelines and matched games](KAGGRICULTURE-RANKED-GRAPHS.md)

See [code flow extraction and examples](CODE-FLOW-GRAPHS.md) for reproduction and coverage limits.

## Build or extend the snapshot

Follow the [source collection commands](README.md#reproduce-the-catalogue-and-source-index) to supply the static observations database. Use the same frozen registration for subsequent leaderboard batches. The local collector uses the authenticated Kaggle SDK and stores each response. Supply selected JSON receipts using additional `--board` options when rebuilding.

```bash
campaign=benchmarks/campaign
python -m ml_system.campaign.rank_harvest "${campaign}/rank-scope-20261210.json" rank-cache --limit 50
python -m ml_system.campaign.research_index --db research-index-new.sqlite3 build \
  --observations techniques.sqlite3 --flows source-flow.sqlite3 --handoffs file-flow.sqlite3 \
  --registration "${campaign}/rank-scope-20261210.json" \
  --primary-writeups /path/to/primary-writeups.sqlite3 \
  --board "${campaign}/leaderboard-prefixes-20261210.json" \
  --board "${campaign}/fast-audit-scoreboards-20261210.json" \
  --board "${campaign}/rsna-c31-scoreboard.json" \
  --board "${campaign}/final-arc-agi-2-top10-20261210.json" \
  --board "${campaign}/final-arc-agi-3-top10.json" \
  --board "${campaign}/final-s6e11-top10.json" \
  --board "${campaign}/airline-c40-final-top10.json" \
  --board "${campaign}/reports/gemma-final-references-20261210.json" \
  --board "${campaign}/organizer-ranked-speech-and-flood.json" \
  --board "${campaign}/reports/otto-ranked-c58.json"
```

Build the [historical archive](../system/README.md#historical-competition-index) in a private research directory under its existing license. Add `--archive /path/to/archive/index.sqlite3` to the build for the joined local view. This enables `leads 'cross validation'` and `queue` with that snapshot. To use it in the normal sealed workflow, export `SUPERML_RESEARCH_INDEX_PATH` with its absolute path.

To promote a lead, open the primary implementation or paper, verify the version and attributed placement, and add or update the guide. Record pipeline edges only when the source shows how an upstream step feeds a downstream step. Record contradictory evidence as well as improvements. Update the experiment card when the method has specific prerequisites and a matched control. The builder requires a guide for each reviewed graph node and each recognized static technique.
