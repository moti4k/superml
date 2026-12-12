# MLE-bench v1 evaluation

The pinned public release has 75 scored tasks. The official files assign 22 to Lite, 38 to Medium and 15 to High. Spaceship Titanic is a development case outside those 75. In December 2026, the main table lists Famou-Agent 2.0 at 64.44% ± 1.18 percentage points Any Medal, with 24 hours per task. The repository says leaderboard submissions are paused. Its separate test-feedback table and the internal 72-task Revised benchmark use different conditions. [Main table and protocol](https://github.com/openai/mle-bench#leaderboard) · [Revised evaluation description](https://deploymentsafety.openai.com/gpt-6-2-astra-sol/model-safety-training-and-evaluation)

The canonical comparison uses at least three seeds, reports mean and SEM across runs, and counts all tasks in each declared split. Its reference resources are one 24 GB A10, 36 vCPUs, 440 GB RAM and 24 hours per task. Log the actual resource envelope, weights, internet access and exposure to exact task solutions. Once a test panel has influenced choices, use it for development and confirm changes on other frozen tasks. Keep official test labels and benchmark feedback outside fitting and selection.

The workflow research catalog covers [MLE-STAR](https://arxiv.org/abs/2506.15692), [Gome](https://arxiv.org/abs/2603.01692v3), [MLEvolve](https://arxiv.org/abs/2606.06473v2) and [HMA](https://arxiv.org/abs/2610.13494v2). HMA reports 78.2% on 75 tasks at six hours in its preprint. Compare that protocol, models and resource accounting separately from the official main table. MLE-STAR's Lite ablation measured the same Any Medal rate for its adaptive blend and simple averaging. That is a reason to include a matched averaging control in a future ensemble test.

## Measured coverage

The [C74 coverage ledger](reports/mle-progress-c74.json) reconciles six task-specific pilots against the hashes of all four upstream split lists. The three seeds share the same held population within each task. The table uses the frozen selection, including the target-wise NOMAD policy. It excludes later improvements chosen with access to scores, external predictions, unrelated test populations and the Spaceship development task.

| Lite task | Seed 41 | Seed 42 | Seed 43 | Distinct export hashes | MLE-bench threshold on all seeds |
|---|---:|---:|---:|---:|---|
| Spooky log loss ↓ | .44091 | .40848 | .40848 | 2 | None |
| Leaf log loss ↓ | .06297 | .06297 | .06297 | 1 | None |
| NOMAD mean RMSLE ↓ | .05747 | .05886 | .05747 | 2 | Silver |
| Insults AUC ↑ | .89858 | .89900 | .89858 | 2 | Gold |
| Cactus AUC ↑ | .99884 | .99925 | .99832 | 3 | None |
| [Pizza AUC ↑](PIZZA.md) | .69676 | .69676 | .69676 | 1 | Bronze |

Six of 22 Lite tasks have receipts. The remaining 16 Lite, 38 Medium and 15 High tasks are unmeasured. Three tasks crossed a medal threshold on every run. The tasks were chosen for data access and feasibility under heterogeneous CPU budgets. A suite-wide success rate and a comparison with leaderboard agents remain unmeasured.

Run the first command to rebuild the ledger from the local receipts. For the second, use the [pinned checkout and environment](PIZZA.md#replay-c73) and download the six board files into a separate directory. The script verifies upstream grading source hashes, board bytes and split membership. It reruns the official threshold calculation for all 18 stored scores. Raw predictions require the individual task replays.

```bash
python -m benchmarks.campaign.mle_progress
mkdir -p "$root/boards"
for task in spooky-author-identification leaf-classification nomad2018-predict-transparent-conductors detecting-insults-in-social-commentary aerial-cactus-identification random-acts-of-pizza
do
  curl -fsSL "https://media.githubusercontent.com/media/openai/mle-bench/$rev/mlebench/competitions/$task/leaderboard.csv" -o "$root/boards/$task.csv"
done
python -m benchmarks.campaign.mle_progress --reference "$root/upstream" --boards "$root/boards"
```

## Inventory

```bash
python -m benchmarks.campaign.mle_suite_inventory /path/to/mle-bench /path/to/mle-data
```

The [pilot inventory](reports/mle-suite-inventory-c38.json) covers all 75 registered tasks and distinguishes data missing in this inventory root from a presence check. Official preparation checksums are verified in the scoring workflow for each task. A presence check does not imply the dataset was graded.

## Spooky Author Identification paper transfer

Three experiments tested the NB log-count ratio idea from Wang and Manning alongside two logistic-regression controls. Binary features and TF-IDF use the same word and character n-grams. The adaptation fits one-vs-rest logits and normalizes their probabilities for multiclass log loss. The paper's own experiments do not establish that adaptation. [Primary paper, Sections 2–3](https://aclanthology.org/P12-2018/) · [Frozen candidate protocol](tasks/mle-spooky-research-c38.json)

The pinned raw training CSV came from a public mirror. Only the data file was fetched. The official preparer reproduced all four checksums and provided 17,621 training texts and 1,958 held texts. Each seed screened three recipes on a public training fold with normalized-text grouping, then refit only the selected recipe. The fit sandbox denied the raw CSV, the wrapped source copy, held labels and network. All three final exports were frozen before the official grader loaded labels. The leaderboard CSV was verified against the Git LFS object hash at the pinned upstream commit. [Official preparer](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/competitions/spooky-author-identification/prepare.py) · [Evaluation receipt](reports/mle-spooky-research-c38.json)

| Seed | Selected using development only | Official held log loss | Any Medal |
|---:|---|---:|---|
| 41 | NB log-count ratios | 0.44091 | No |
| 42 | TF-IDF logistic regression | 0.40848 | No |
| 43 | TF-IDF logistic regression | 0.40848 | No |

The bronze cutoff on this benchmark is 0.29381. NB log-count ratios won the development comparison in one seed. The fixed n-gram recipes missed the medal cutoff in every seed under the reported CPU budget. One measured task leaves 74 full-suite cases unmeasured.

### Reproduce the pilot

Use a clean checkout of MLE-bench at `3f3a50b15ed3a7362562dd3153bae373dde8f4d5` and the Python versions recorded in the evaluation receipt, including `py7zr`, `PyYAML` and `tqdm` to import the official routines. Fetch the registered training CSV and verify its SHA256. Prepare the panels before starting a fit process. Use a distinct output directory.

```bash
protocol=benchmarks/campaign/tasks/mle-spooky-research-c38.json
python -m benchmarks.campaign.mle_spooky_trial "$protocol" prepare \
  /path/to/mle-bench /path/to/train.csv /path/to/prepared
```

Run the following fit commands in an isolated process with the source CSV, `prepared/raw`, `prepared/private` and the network denied. On repeats, also mask earlier grades and candidate exports. Use the same prepared public files and one CPU thread for the comparison.

```bash
mkdir -p /path/to/fits
for seed in 41 42 43; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python -m benchmarks.campaign.mle_spooky_trial "$protocol" fit \
    /path/to/prepared/public "/path/to/fits/$seed" --seed "$seed"
done
```

After freezing all three submissions, run the grader outside the fit sandbox. If the repository contains only the Git LFS pointer, download the official payload from the pinned media URL. The grade command validates the object SHA256 and length before scoring.

```bash
curl -fLsS https://media.githubusercontent.com/media/openai/mle-bench/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/competitions/spooky-author-identification/leaderboard.csv \
  -o /path/to/leaderboard.csv
python -m benchmarks.campaign.mle_spooky_trial "$protocol" grade \
  /path/to/mle-bench /path/to/prepared /path/to/fits /path/to/report.json \
  --leaderboard /path/to/leaderboard.csv
```

## Leaf Classification descriptor transfer

The second task uses the official low-complexity split, with 891 training leaves, 99 held leaves and 99 classes. The [frozen protocol](tasks/mle-leaf-c39.json) identifies the raw data mirror and checks all four official prepared-file MD5 values. Preparation reads the original descriptors and images. Training only uses the provided shape, margin and texture descriptors.

The controlled comparison uses RBF kernel ridge on standardized descriptors and on three separately L1-normalized, square-rooted blocks. The latter is a histogram representation experiment motivated by work on additive kernels. A standardized multinomial logistic control uses the same development split. Each seed spends three screening fits and one full refit. [Vedaldi and Zisserman](https://ora.ox.ac.uk/objects/uuid%3A53814ad8-d66c-47db-82e5-fe493c15d358)

| Seed | Selected using development only | Held official log loss | Medal |
| --- | --- | ---: | --- |
| 41 | Standardized logistic regression | 0.06297 | None |
| 42 | Standardized logistic regression | 0.06297 | None |
| 43 | Standardized logistic regression | 0.06297 | None |

The bronze threshold is 0.01526 and the median threshold is 0.108345. Both kernel recipes lost to the linear control on every development split. The same full-data refit produced identical submission bytes in all seeds and their repeated runs. This pilot therefore measures one held forecast, with repeatability across three independent development selections. [Leaf report](reports/mle-leaf-c39.json)

Use the same pinned upstream checkout and environment as above. Fetch the raw archive URL from the frozen protocol and fetch the corresponding Git LFS leaderboard CSV. Create the parent fit directory before running the three fit commands. The measured fits used the macOS sandbox to deny the prepared private split, raw archive, leaderboard and network. Fit and grade use separate command invocations.

```bash
protocol=benchmarks/campaign/tasks/mle-leaf-c39.json
python -m benchmarks.campaign.mle_leaf_trial "$protocol" prepare \
  /path/to/mle-bench /path/to/source.tar.gz /path/to/prepared
mkdir -p /path/to/fits
for seed in 41 42 43; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python -m benchmarks.campaign.mle_leaf_trial "$protocol" fit \
      /path/to/prepared/public "/path/to/fits/$seed" --seed "$seed"
done
python -m benchmarks.campaign.mle_leaf_trial "$protocol" grade \
  /path/to/mle-bench /path/to/prepared /path/to/fits /path/to/report.json /path/to/leaderboard.csv
```

## NOMAD 2018 periodic descriptors

C45 used 2,160 training structures from the official Lite preparation. It evaluated the same fitted models on the 240 official Lite holdout structures and the 600 original competition structures whose targets the organizers released after closing. The preparer reproduced all four upstream checksums. The fit process had access to target-free descriptors for the two panels. The sandbox denied their labels, the raw source archive, local copies and network access. The grader opened labels after verifying re-export from the fitted models. [Frozen protocol](tasks/mle-nomad-c45.json) · [Pinned source data](https://github.com/csutton7/nomad_2018_kaggle_dataset/tree/8ab1dd297a3692a3ec24fa9528c18bd0883ce85f)

Every seed compared four additive RBF kernel ridge recipes on three composition-group folds. The control used composition, cell dimensions and symmetry. The geometry variants added typed radial histograms, oxygen-coordination counts, or both. The ridge penalty, processed data and split were held fixed. Seeds spent 14, 15 and 14 fits including refits. All three seeds selected the combined descriptors on mean-column OOF RMSLE and produced identical shared-model prediction hashes. The independent replay matched all 18 prediction files and seven fitted artifacts byte for byte. The neighborhood calculation checks 27 images around each wrapped displacement and was evaluated on the fixed NOMAD cell distribution.

| Evaluation population | Tabular RMSLE | Combined RMSLE | Combined minus tabular, paired 95% interval range across seeds |
| --- | ---: | ---: | --- |
| MLE-bench Lite, 240 structures in 174 groups | 0.06154 | **0.05747** | Lower bounds −0.01388 to −0.01346, upper bounds +0.00617 to +0.00648 |
| Original combined test, 600 structures in 284 groups | 0.06760 | **0.05200** | Lower bounds −0.02232 to −0.02147, upper bounds −0.00929 to −0.00901 |

The combined model obtained per-target RMSLE of 0.02971 and 0.08522 on the Lite panel, and 0.01920 and 0.08480 on the released panel. Separate recipe selection by target tied the common recipe twice. In seed 42 it chose contacts without the radial block for bandgap and worsened RMSLE to 0.05886 and 0.05364, respectively. The preregistered improvement criterion across both populations was unmet. The official MLE-bench grader marked the tabular and combined results silver. Its gold threshold is 0.05589. The original 600 rows pool Kaggle's 100 public and 500 private examples, and the release does not provide their membership. Consequently the 0.05200 cannot be assigned a final Kaggle rank. Among the three scored Lite tasks evaluated here, NOMAD is the first with an MLE-bench medal. [Evaluation and replay receipt](reports/mle-nomad-c45.json)

### What the top three solutions contribute

The organizer paper reports the full paths and a cross-comparison of three representations with three regressors. Its original test-set per-target RMSLE estimates were 0.020 and 0.078 for the winning n-gram KRR ensemble, 0.022 and 0.081 for c/BOP + LightGBM, and 0.021 and 0.083 for the SOAP network. Table 4 shows that the ensemble selected by cross-validation scored 0.0510 on the private board, and the retrospectively scored 4-gram model alone reached 0.0506. Table 3 shows that withholding an entire lattice symmetry sharply increased errors, especially for SOAP with the neural regressor. The portable index preserves each pipeline step, its dependencies and a matched experiment for comparing these richer representations. C45 only evaluates simple periodic distance and contact descriptors. [Ranked graphs](nomad-c45-ranked-graphs.json) · [Sutton et al., Tables 1, 3 and 4](https://pure.mpg.de/rest/items/item_3027538_11/component/file_3178791/content#page=3)

```mermaid
flowchart LR
    A["Periodic structure"] --> B["Rank 1 · Typed bond paths"] --> C["RBF kernel ridge"] --> D["Blend of descriptor depths"]
    A --> E["Rank 2 · Composition and bond-order moments"] --> F["Target-specific feature selection"] --> G["LightGBM"]
    A --> H["Rank 3 · SOAP local density"] --> I["Mean-pool atomic descriptors"] --> J["Dense networks by target"] --> K["Seed average"]
    A --> L["C45 · Radial and contact histograms"] --> M["Additive kernel ridge"]
```

Reproduce from the repository root with the pinned MLE-bench checkout and the package versions in the report. The measured sandbox was macOS. Supply `--hide-held-copy` for other accessible copies of the labels and archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
protocol=benchmarks/campaign/tasks/mle-nomad-c45.json
curl -fLsS https://codeload.github.com/csutton7/nomad_2018_kaggle_dataset/tar.gz/8ab1dd297a3692a3ec24fa9528c18bd0883ce85f \
  -o /path/to/nomad.tar.gz
curl -fLsS https://media.githubusercontent.com/media/openai/mle-bench/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/competitions/nomad2018-predict-transparent-conductors/leaderboard.csv \
  -o /path/to/leaderboard.csv
python -m benchmarks.campaign.mle_nomad_trial "$protocol" prepare \
  /path/to/mle-bench /path/to/nomad.tar.gz /path/to/prepared
python -m benchmarks.campaign.mle_nomad_trial "$protocol" run \
  /path/to/nomad.tar.gz /path/to/prepared /path/to/runs --hide-held-copy /path/to/leaderboard.csv
python -m benchmarks.campaign.mle_nomad_trial "$protocol" grade \
  /path/to/mle-bench /path/to/prepared /path/to/runs /path/to/leaderboard.csv /path/to/report.json
```

## Detecting Insults in Social Commentary

C48 reproduced all five prepared-file checksums from the pinned MLE-bench release. The training mirror matches the original bytes. A second mirror supplies the full test with its `Usage` column. Restoring CRLF line endings reproduces the benchmark's private-file digest. Both files are pinned in the protocol. Models use only comment text. The development folds keep comments with identical normalized text together, and the grading process reads releases after all candidate forecasts have frozen. [Frozen protocol and source files](tasks/mle-insults-c48.json) · [Official preparer](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/competitions/detecting-insults-in-social-commentary/prepare.py)

Five recipes share a word and character feature family and the same logistic estimator. The factorial comparison changes literal escape decoding and NB log-ratio weighting on binary features. The fifth recipe is a raw TF-IDF control. Each seed spends 15 development fits and five full refits on one CPU thread. Fit time for all 20 attempts was about 30–32 seconds per seed in the first execution. [NB weighting reference](https://aclanthology.org/P12-2018/)

| Recipe | Development AUC range across seeds | Official held AUC, 2,647 comments |
| --- | ---: | ---: |
| Raw TF-IDF | 0.88782–0.89064 | **0.90414** |
| Raw binary | 0.87636–0.88153 | 0.88624 |
| Decoded binary | 0.87705–0.88343 | 0.88602 |
| Raw NB weights | 0.89425–0.90107 | 0.89900 |
| Decoded NB weights | 0.89448–0.90079 | 0.89858 |

The OOF selector chose an NB recipe on all three seeds. Its held difference from TF-IDF was **−0.00514 to −0.00556 AUC**. The paired confidence intervals included zero, and the preregistered improvement criterion remained unmet. Decoding reduced held AUC slightly at both matched weighting settings. The TF-IDF ordering persisted in the 662-row public and 1,985-row private subsets of the original release, and after excluding 23 comments overlapping with normalized training text. Twenty test rows repeat exact comment IDs after their first occurrence. Each model produced identical probabilities for identical comments, which makes the official text-keyed sort safe for this comparison. [Report with all outcomes and replay hashes](reports/mle-insults-c48.json)

The frozen development selections cleared the official MLE-bench gold threshold of **0.83321**. Kaggle selected the prize winners on a later verification set. C48 scored the full released test from the earlier stage. C48 is the fourth scored Lite task measured here and the first with a gold flag. The gold flag applies to this benchmark task and evaluation protocol. [Kaggle evaluation timeline and winners](https://www.kaggle.com/competitions/detecting-insults-in-social-commentary/overview/winners)

Literal escape sequences appeared in 1,283 of 3,947 training comments and 865 of 2,647 held comments. A fresh preparation and run matched all 45 development prediction arrays and all 15 held CSVs byte for byte. Serialized model hashes differed. Their vocabularies, weights and transforms agreed, and inspection copies matched byte for byte after removing a process-local scikit-learn stop-word cache. [Replay receipt](reports/mle-insults-c48.json)

### What the published solutions contribute

The verified second-place source uses stem and POS subsequences, character features, supervised token scoring, separate logistic, ranking and sentence branches, and repeated OOF stacking. The inspected stack fits ExtraTrees. Its published README describes a random forest and max-pooling, while the pinned implementation uses ExtraTrees and mean-pools the sentence scores. These code anchors support distinct tests for pooling, the pairwise AUC training surrogate and the ensemble head. The author uses smoothed class probabilities. C48 tests NB log ratios. [Ranked pipeline](insults-c48-ranked-graphs.json) · [Pinned stack and refit code](https://github.com/tuzzeg/detect_insults/blob/b1def1678cd6cdfdfa7586e34ae19d137c153d89/stack.py#L174-L207) · [Pinned sentence branch](https://github.com/tuzzeg/detect_insults/blob/b1def1678cd6cdfdfa7586e34ae19d137c153d89/model.py#L132-L157)

Andrei Olariu's contemporary write-up describes word and character SVM branches and a distance-based directed-address score, combined with a small neural network. His placement claim comes from the author account. The directed-address score is a separate hypothesis about local context, with dictionary construction and external-data rules to be fixed before any matched evaluation. [Author report](https://webmining.olariu.org/my-first-kaggle-competition-and-how-i-ranked/)

The separate study by Safi Samghabadi et al. compared feature groups across three corpora. Its reported Insults AUC was 0.813 with word unigrams and 0.798 with its full feature bank. The order varied across corpora. The populations differ in annotations and sampling, which limits comparisons with C48. [Paper, Table 6](https://aclanthology.org/W17-3010/)

```mermaid
flowchart LR
   A["Stem and POS skip-grams"] --> C["Fit-only class token weights"]
   B["Character n-grams"] --> C
   C --> D["Pointwise and pairwise models"] --> E["Sentence and document streams"]
   E --> F["Repeated OOF forecasts"] --> G["ExtraTrees stack"]
   H["C48 raw or decoded text"] --> I["Word and character features"] --> J["Binary, NB or TF-IDF weighting"]
```

Reproduce with the pinned MLE-bench checkout and the package versions in the receipt. Download the two URLs from the protocol into the raw directory under their declared names. Keep the raw data, private preparation files and scoreboard out of the fit environment. On macOS, the trial verifies these denials and denies network access. Pass another `--hide-held-copy` for alternative copies of the labels on the same host.

```bash
protocol=benchmarks/campaign/tasks/mle-insults-c48.json
curl -fLsS https://media.githubusercontent.com/media/openai/mle-bench/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/competitions/detecting-insults-in-social-commentary/leaderboard.csv \
  -o /path/to/leaderboard.csv
python -m benchmarks.campaign.mle_insults_trial "$protocol" prepare \
  /path/to/mle-bench /path/to/raw /path/to/prepared
python -m benchmarks.campaign.mle_insults_trial "$protocol" run \
  /path/to/raw /path/to/prepared /path/to/runs --hide-held-copy /path/to/leaderboard.csv
python -m benchmarks.campaign.mle_insults_trial "$protocol" grade \
  /path/to/mle-bench /path/to/prepared /path/to/runs /path/to/leaderboard.csv /path/to/report.json
```

## Aerial Cactus Identification

C49 exercised the image adapter on 14,175 training crops and the 3,325-image MLE-bench Lite holdout. The prepared CSVs match the three upstream checksums. The ZIPs are pinned by SHA256. The adapter groups identical decoded pixels, checks for overlap across partitions and preserves group boundaries on the development split. It found no exact-pixel train/holdout overlap. The original source documents one study site, with positives cropped around individually marked cacti and negative crops selected from cactus-free ground. Exact-pixel grouping does not detect nearby patches or establish performance across flights. [Frozen protocol](tasks/mle-cactus-c49.json) · [Benchmark data](https://huggingface.co/datasets/TIGER-Lab/mle-bench/tree/01a3db85f9245ba64d87ed2a1170d486ee147e1f/data/aerial-cactus-identification/prepared) · [Dataset construction, §3.2](https://jivg.org/wp-content/uploads/2019/05/rp_cactus_recognition_accepted.pdf#page=10)

The cheap control fits logistic regression to RGB moments, coarse spatial averages and intensity contrast. The matched CNN arms use the same compact architecture, initialization, batch order and six passes over fit rows. One draws from the eight lossless right-angle rotations and reflections using a separate random stream. The three seeds each use one grouped development screen and refit all three predeclared arms on the full training partition. Each arm predicts the original image with one inference pass.

| Seed | Color control, official AUC | Plain CNN, official AUC | CNN with D4, official AUC | D4 minus plain, paired 95% interval |
| --- | ---: | ---: | ---: | --- |
| 41 | 0.97709 | 0.99909 | 0.99884 | −0.000243 [−0.000945, +0.000224] |
| 42 | 0.97709 | 0.99923 | 0.99925 | +0.000017 [−0.000308, +0.000308] |
| 43 | 0.97709 | 0.99937 | 0.99832 | −0.001045 [−0.001773, −0.000455] |

Development favored D4 for all three seeds. Held results failed the registered augmentation gate. The plain CNN consistently adds information beyond the RGB control. The six fits per seed took 72–74 seconds end to end for the fit phase using three CPU threads. Export checks reproduced the probabilities from each saved model before grading. The fresh seed 41 repeat reproduced the three CSVs and three model artifacts byte for byte. All three MLE-bench medal thresholds were 1.00000, so the benchmark assigned none of these runs a medal. The whole benchmark population comes from a split of the original Kaggle training archive. It cannot determine Kaggle final standing. [Independent evaluation and replay](reports/mle-cactus-c49.json) · [Frozen official grader](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/competitions/aerial-cactus-identification/grade.py)

The original authors' model used a modified LeNet-5 and tested independent horizontal and vertical flips. It reported a small improvement in validation accuracy toward the end of training. Cohen and Welling tested a different mechanism, tying convolution filters across orientations. Their CIFAR-10 factorial comparison also changed input augmentation independently of the model. The index records separate entries for the standard CNN test, the D4 input test and the proposed group-convolution test, with conditions on orientation and target meaning. [Cactus paper, §4–5](https://jivg.org/wp-content/uploads/2019/05/rp_cactus_recognition_accepted.pdf#page=12) · [Cohen and Welling, Table 2](https://proceedings.mlr.press/v48/cohenc16.pdf#page=8)

SuperML independently regraded Impulse's published 3,325-row CSV on the same labels at **1.00000** official AUC (unrounded **0.99999805**). The published notes describe an ensemble with a proprietary image operator. The released artifact establishes a reference score. Attribution of that gain to the ensemble, transformations or any individual architecture requires implementation evidence. [Pinned forecast and author notes](https://github.com/impulse-ai/mlebench-medals/tree/14b4b4898ba593f3fcc07163579ee02cdba0ab6d/solutions/aerial-cactus-identification)

Use the pinned MLE-bench checkout and the image requirements below. Fetch each file in `contract.data` and `public/sample_submission.csv` using the pinned `source` URL and relative paths in the protocol. Fetch the exact leaderboard via Git LFS. A fresh replay of an existing run uses the matching index and idea catalogue for that run. The measured revisions of both research assets are in the report.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pip install -r ml_system/requirements-vision.txt
protocol=benchmarks/campaign/tasks/mle-cactus-c49.json
curl -fLsS https://media.githubusercontent.com/media/openai/mle-bench/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/competitions/aerial-cactus-identification/leaderboard.csv \
  -o /path/to/leaderboard.csv
python -m benchmarks.campaign.mle_cactus_trial "$protocol" \
  /path/to/mle-bench /path/to/source /path/to/leaderboard.csv /path/to/runs
```
