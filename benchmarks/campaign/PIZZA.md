# From grouped selection to a scored MLE-bench submission

SuperML selected the same representation on three training partitions of Random Acts of Pizza. The official v1 grader returned **0.69676 AUC** on 1,162 held requests. The benchmark's bronze threshold was 0.69210. The selected CSV was byte-identical across seeds, so there is one held comparison. The original [Kaggle task](https://www.kaggle.com/competitions/random-acts-of-pizza) awarded no medals. This result measures a local replay on the [benchmark split](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/competitions/random-acts-of-pizza/prepare.py).

## What was measured

[Althoff, Danescu-Niculescu-Mizil and Jurafsky, ICWSM 2014](https://arxiv.org/abs/1405.3282) motivated the comparison of prior activity, narrative, reciprocity and gratitude. Their study used the same community. The task description and source discovery exposed prior work, so this is a paper-guided trial. [Source of historical JSON](https://github.com/marycboardman/Random-Acts-of-Pizza/tree/a1ff9de6dc49583d7ffefaeacf5ec7582eb19a66) · [Registered design](tasks/mle-pizza-c73.json) · [Receipts](reports/pizza-c73/results.json)

The adapter reads only the approved columns. Giver and requester identities, later votes, badges, later edits and retrieval-time activity are excluded. Inputs include UTC posting time, log-transformed historical activity, the title and the edit-aware body. The latter is the dataset's cleaned representation. The experiment cannot certify that all retrospective text was removed or that the exact representation was available live.

| Candidate | Change | Held AUC | Change from matched control |
|---|---|---:|---:|
| Metadata | Regularized logistic regression on 14 posting-time features | .66179 | — |
| Style | Add 12 numeric descriptors of title, body, links and narrative | .68703 | +.02524 |
| Word | Add word and phrase TF-IDF to Style | **.69676** | +.00973 |
| Mixed | Add character TF-IDF to Word | .69020 | −.00656 |
| Trees | Replace logistic regression in Style with histogram boosting | .67683 | −.01020 |

Each seed used three folds grouped on normalized title and body. For every candidate, preprocessing is fitted only on its training fold. Selection compares the best pooled single against an equal blend of the best three. A blend needs more than .001 gain with a majority of positive folds. Word won with pooled development AUC .68341, .68370 and .68847. The selected candidate beat metadata by .03497 on held data. The paired 95% request bootstrap interval was [.00618, .06030] for the unrounded difference. The other contrasts are descriptive. They cannot establish that an individual cue, such as gratitude, caused an outcome.

Each run used 15 development fits and five refits on all 2,878 public training rows. Learner threads were limited to one. Combined fit, check, predict and replay process time was 64.79 seconds across the three sequential runs, excluding setup, probes and external grading. Training and selection checks could not access test features, sample order, raw data, private files or network. Two other isolated processes generated and replayed all submissions. Only after freezing all seeds did a separate grader read answers. The independent audit reproduced the fold selections and all 18 AUC values using average ranks. [Implementation](mle_pizza_trial.py) · [Rank-sum audit](mle_pizza_audit.py)

## Run on your own data

Use the [example contract](../system/submission-example.json) with Python 3.12 and [the system dependencies](../../ml_system/requirements.txt).

```bash
python -m ml_system.submission run runs/requests train.csv test.csv sample.csv \
  --contract benchmarks/system/submission-example.json --hide private
```

Supply one train CSV with ID, target, split key and allowlisted features. Test requires the same features and distinct, non-overlapping IDs. A time split requires the timestamp in test and a period later than training. Group membership controls development validation. External group overlap is outside that guarantee. Pass a two-column template containing ID and target in the intended order. ID strings preserve leading zeros. Empty numeric fields are imputed in the fit fold. Keep labels and post-outcome fields out of all feature construction. Use repeated `--hide` flags for known restricted copies outside the run, or omit the option if none exist.

The adapter supports IID, group and forward splits, binary AUC, average precision, log loss and single-target RMSE. The time gap counts distinct observed time units during cross-validation. Enforce release delays in the supplied test features. Numeric inputs are required. The extra feature block and text are optional. Keep the matched control before each candidate. The fit limit covers every candidate on every fold plus each full refit. Interrupted attempts count toward the cap. A completed run replays on the same inputs. The tested platform is macOS. The Linux backend requires Bubblewrap and file masks.

Use `export/selected.csv` for the frozen selection. A local `result.json` records development estimates, fit counts, artifacts and export evidence. Its external grade remains unset until an external evaluator runs. No network submission is performed. The method lookup is logged for review and cannot silently add candidates. [Learner definitions](../../ml_system/views.py) · [Fit and serving](../../ml_system/submission.py)

## Replay C73

Run from the SuperML root on macOS with Git, curl and a clean Python 3.12 environment. The data mirror supplies only the two JSON files. No participant notebook is executed. All four canonical prepared files must match the published checksums. The leaderboard must match its Git LFS digest. Use a fresh directory for a new run.

```bash
python -m pip install -r ml_system/requirements.txt py7zr==1.1.0 PyYAML==6.0.3 tqdm
root=/tmp/superml-pizza
rev=3f3a50b15ed3a7362562dd3153bae373dde8f4d5
mkdir -p "$root/raw"
git init -q "$root/upstream"
git -C "$root/upstream" fetch --depth=1 https://github.com/openai/mle-bench.git "$rev"
GIT_LFS_SKIP_SMUDGE=1 git -C "$root/upstream" checkout -q FETCH_HEAD
mirror=https://raw.githubusercontent.com/marycboardman/Random-Acts-of-Pizza/a1ff9de6dc49583d7ffefaeacf5ec7582eb19a66
curl -fsSL "$mirror/train.json" -o "$root/raw/train.json"
curl -fsSL "$mirror/test.json" -o "$root/raw/test.json"
curl -fsSL "https://media.githubusercontent.com/media/openai/mle-bench/$rev/mlebench/competitions/random-acts-of-pizza/leaderboard.csv" -o "$root/leaderboard.csv"
python -m benchmarks.campaign.mle_pizza_trial prepare "$root"
python -m benchmarks.campaign.mle_pizza_trial fit "$root"
python -m benchmarks.campaign.mle_pizza_trial grade "$root"
python -m benchmarks.campaign.mle_pizza_audit "$root"
```

The audit checks archived predictions byte for byte and validates independently computed scores to the grader's precision. Differences due to platform or package versions should be investigated as replay failures. The generated joblib files are local trusted artifacts. No answer file is packaged in this repository.
