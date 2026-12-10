# MLE-bench v1 evaluation

The pinned public release has 75 scored tasks. The official files assign 22 to Lite, 38 to Medium and 15 to High. Spaceship Titanic is a development case outside those 75. In December 2026, the main table lists Famou-Agent 2.0 at 64.44% ± 1.18 percentage points Any Medal, with 24 hours per task. The repository says leaderboard submissions are paused. Its separate test-feedback table and the internal 72-task Revised benchmark use different conditions. [Main table and protocol](https://github.com/openai/mle-bench#leaderboard) · [Revised evaluation description](https://deploymentsafety.openai.com/gpt-6-2-astra-sol/model-safety-training-and-evaluation)

The canonical comparison uses at least three seeds, reports mean and SEM across runs, and counts all tasks in each declared split. Its reference resources are one 24 GB A10, 36 vCPUs, 440 GB RAM and 24 hours per task. Log the actual resource envelope, weights, internet access and exposure to exact task solutions. Once a test panel has influenced choices, use it for development and confirm changes on other frozen tasks. Keep official test labels and benchmark feedback outside fitting and selection.

The workflow research catalog covers [MLE-STAR](https://arxiv.org/abs/2506.15692), [Gome](https://arxiv.org/abs/2603.01692v3), [MLEvolve](https://arxiv.org/abs/2606.06473v2) and [HMA](https://arxiv.org/abs/2610.13494v2). HMA reports 78.2% on 75 tasks at six hours in its preprint. Compare that protocol, models and resource accounting separately from the official main table. MLE-STAR's Lite ablation measured the same Any Medal rate for its adaptive blend and simple averaging. That is a reason to include a matched averaging control in a future ensemble test.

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

The bronze threshold is 0.01526 and the median threshold is 0.108345. Both kernel recipes lost to the linear control on every development split. The same full-data refit produced identical submission bytes in all seeds and their repeated runs. This pilot therefore measures one held forecast, with repeatability across three independent development selections. Two official tasks have been measured so far, each without a medal. [Leaf report](reports/mle-leaf-c39.json)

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
