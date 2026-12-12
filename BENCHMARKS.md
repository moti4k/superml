# SuperML benchmarks

[Home](README.md) · [Agent reviews](#agent-reviews) · [Model search](#model-search) · [MLE-bench](#mle-bench) · [Reproduce](#reproduce)

**Which question are you trying to answer?** Reviews measure what an agent recommends. Model comparisons measure predictions on the same held rows. MLE-bench pilots compare task scores against frozen reference boards. Each has a different denominator.

All numbers below have a [machine-readable comparison record](benchmarks/release/comparisons.json). Use `python -m superml benchmarks` to recompute the review totals, model comparisons and task medians from the local files. The [full verification](#reproduce) also checks 27 external files.

## Agent reviews

| Evaluation | Plain | With skills | Wins / ties / losses for skills |
| --- | ---: | ---: | ---: |
| Codex · three contest reviews | 21/24 | **23/24** | 2 / 1 / 0 |
| Claude Code · historical ML and agent prompts | 282/510 | **450/510** | 32 / 0 / 2 |
| Claude Code · historical non-ML controls | **31/60** | 30/60 | 2 / 0 / 2 |

**Codex.** The same model (`gpt-6.2-sol`) received the same source packet in each pair. The treatment included five SuperML skill files. One reviewer scored anonymized answers on four criteria worth two points each. Optiver improved from 7 to 8, Jane Street tied at 8 and M5 improved from 6 to 7. Both M5 answers missed a seasonal baseline. With one response per arm, the two-point difference is exploratory. A separate [identical-instructions check](benchmarks/kaggle/REFINEMENT.md) varied by three points. [Six responses, ratings and assignment](benchmarks/kaggle/runs/2026-12-08/) · [Cases and rubric](benchmarks/kaggle/cases.json)

**Claude Code.** The [original snapshot](SOURCE_SNAPSHOT.json) includes a [38-prompt evaluation](TESTED_TASKS.md). Three model judges rated each answer with a 15-point rubric using the median score. The table separates 34 ML and agent tasks from four controls. Combined totals were 313/570 plain and 480/570 with skills. GPU tasks were judged on plans and code. This is historical evidence about that snapshot. A fresh paired evaluation of this release on current Claude models remains open.

The two protocols differ in models, cases and judges. Neither gives a Codex-versus-Claude ranking or an estimate of end-to-end competition performance.

## Model search

Each comparison uses the same held population and metric for both arms. A win is any positive difference in the correct direction at stored precision. Win counts do not measure statistical significance. Two seeds on each dataset share a task definition.

| Comparison | Datasets × seeds | Wins | Ties | Losses |
| --- | ---: | ---: | ---: | ---: |
| Neutral search vs regularized linear model | 7 × 2 | 13 | 0 | 1 |
| Neutral search vs FLAML 2.3.6 | 5 × 2 | 5 | 0 | 5 |
| Guided vs neutral search | 7 × 2 | 6 | 2 | 6 |

The panel covers Titanic, House Prices, Amazon Employee Access, Bike Sharing, SMS Spam, Spaceship Titanic and Disaster Tweets. FLAML ran on the five non-text tasks. It searched for up to 30 seconds or 40 iterations. Each SuperML policy screened at most four candidates and advanced three to cross-validation. Search costs differ. Neutral beat FLAML twice on House Prices and twice on Amazon. FLAML beat neutral twice on Bike Sharing and twice on Spaceship Titanic. Titanic split by seed. [Per-task metrics and intervals](benchmarks/system/RESULTS.md#earlier-seven-dataset-benchmark) · [Raw scores](benchmarks/system/results.json)

**Decision.** Neutral remains the default in `fit`. A targeted Spaceship feature bundle merits a local check. The [promotion test](benchmarks/system/promotion-result.json) and [option-order sensitivity study](benchmarks/system/SKILL-CHOICE.md) give insufficient evidence for globally preferring guided selection.

**Time series.** Across eight evaluation origins on ETTh1 and ETTh2, a 48-hour forecast using daily and weekly structure reduced mean scaled error from 1.0117 to 0.8741. The [daily transfer study](benchmarks/system/ORIGINS.md) and [execution study](benchmarks/system/TEMPORAL.md) include negative findings. The forecasting results establish no live trading return.

## MLE-bench

**SuperML has no official agent leaderboard position.** Six Lite tasks have local research runs, each with seeds 41, 42 and 43. Sixteen Lite, 38 Medium and 15 High tasks remain unmeasured. Three tasks crossed a medal threshold on every run. The same held split is reused within each task and some seeds produced identical predictions.

### Where each score falls

The numbers in the three seed columns are **hypothetical insertion positions** in the archived score tables used by MLE-bench. The reference column counts existing teams. The benchmark can use a reconstructed holdout that differs from Kaggle's original test set. No competition entry or medal was awarded.

| Task | Median score | Reference teams | Seed 41 | Seed 42 | Seed 43 | Threshold in all runs |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Insults](benchmarks/campaign/MLE-BENCH.md#detecting-insults-in-social-commentary) · AUC ↑ | .89858 | 50 | 1 | 1 | 1 | Gold |
| [NOMAD](benchmarks/campaign/MLE-BENCH.md#nomad-2018-periodic-descriptors) · mean RMSLE ↓ | .05747 | 879 | 18–19 | 25 | 18–19 | Silver |
| [Pizza](benchmarks/campaign/PIZZA.md) · AUC ↑ | .69676 | 462 | 91 | 91 | 91 | Bronze |
| [Spooky](benchmarks/campaign/MLE-BENCH.md#spooky-author-identification-paper-transfer) · log loss ↓ | .40848 | 1,242 | 694 | 584 | 584 | Below bronze |
| [Leaf](benchmarks/campaign/MLE-BENCH.md#leaf-classification-descriptor-transfer) · log loss ↓ | .06297 | 1,596 | 682 | 682 | 682 | Below bronze |
| [Cactus](benchmarks/campaign/MLE-BENCH.md#aerial-cactus-identification) · AUC ↑ | .99884 | 1,221 | 631 | 597 | 660 | Below bronze |

Position equals one plus the count of strictly better reference scores. Ties span every possible insertion slot at the recorded precision. Rounded board values can limit resolution. For example, 17 reference scores beat .05747 on NOMAD and one matched it. Cactus illustrates why high AUC alone can be misleading. [18 scores, split membership and export hashes](benchmarks/campaign/reports/mle-progress-c74.json) · [Official threshold logic](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/grade_helpers.py)

### Seven systems on the same six task IDs

Each cell is the median task score from three runs. Passes count all 18 task runs at or above the corresponding bronze threshold. An invalid submission counts as a miss and suppresses that median. SuperML used task-specific development, prior research and varying CPU budgets. The published agents ran their own workflows with different models, hardware and time allowances. This is descriptive context for each task. It cannot isolate the effect of the harness.

| System | Insults ↑ | NOMAD ↓ | Pizza ↑ | Spooky ↓ | Leaf ↓ | Cactus ↑ | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SuperML pilots** | .89858 | .05747 | .69676 | .40848 | .06297 | .99884 | **9/18** |
| Famou-Agent 2.0 | .95789 | .05679 | .70079 | .24801 | .00186 | 1.00000 | 18/18 |
| AIBuildAI | .93539 | .06255 | .79324 | .22503 | .00375 | 1.00000 | 18/18 |
| MARS+ | .95484 | .04993 | .70917 | .25858 | .00000 | 1.00000 | 18/18 |
| MLEvolve | .95405 | .05979 | .69719 | .22212 | .00449 | 1.00000 | 18/18 |
| Thesis | .94839 | .06019 | — | .25761 | .00895 | 1.00000 | 17/18 |
| MLE-STAR-Pro-1.5 | .94967 | .06088 | .67572 | .28116 | .01193 | 1.00000 | 16/18 |
| R&D-Agent | .91753 | .06074 | .78955 | .26729 | .00444 | 1.00000 | 16/18 |

**What to investigate next.** NOMAD is competitive with several reference systems. On Leaf and Spooky every reference median is better. Test the representation and probability calibration separately, using development folds and a newly frozen confirmation panel. For Cactus, check image equivalences and class errors on training folds before expanding the model. Insults beats the historical board maximum while trailing all seven agent medians. That contrast shows why both comparisons matter.

### Official main table for context

The [OpenAI MLE-bench v1 main table](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/README.md#leaderboard) reports **Any Medal across 75 tasks**, mean ± standard error. Selected configurations are shown below. The table at this revision says new leaderboard submissions are paused. Additional test-feedback runs belong to a separate protocol.

| Published system | Model | Hours per task | All 75, % |
| --- | --- | ---: | ---: |
| Famou-Agent 2.0 | Gemini 3 Pro Preview | 24 | 64.44 ± 1.18 |
| AIBuildAI | Claude Opus 4.6 | 24 | 63.11 ± 0.44 |
| MARS+ | Gemini 3 Pro Preview | 24 | 62.67 ± 0.77 |
| MLEvolve | Gemini 3 Pro Preview | 12 | 61.33 ± 1.33 |
| Thesis | GPT-5-Codex | 24 | 48.44 ± 3.64 |
| MLE-STAR-Pro-1.5 | Gemini 2.5 Pro | 24 | 44.00 ± 1.33 |
| R&D-Agent | GPT-5 | 12 | 35.11 ± 0.44 |

The [run archive](https://github.com/openai/mle-bench/tree/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/runs) contains the underlying reports. The experiment mapping CSV at this revision contains unresolved Git LFS pointer conflict markers. The [reproduction code](benchmarks/release/compare.py) pins each group explicitly and checks that its aggregate matches the published percentage. The three MLEvolve reports contain 73, 74 and 74 tasks. Each includes the six shared tasks. The full-suite check counts absent tasks as misses. The [comparison file](benchmarks/release/comparisons.json) records every report path and SHA256.

## Reproduce

From the checkout with the [core environment](README.md#run-a-real-experiment) installed, use the bundled records offline.

```bash
python -m superml benchmarks
python -m benchmarks.campaign.mle_progress
python -m superml evidence --verify
```

To verify the reference data, use a throwaway checkout with Git LFS pointers retained. The final command downloads only the six score tables and 21 grading reports into a separate cache. It checks hashes, metric directions, task coverage, ties, group totals and the published comparison record. Omit `--download` to repeat from cache.

```bash
work=$(mktemp -d)
rev=3f3a50b15ed3a7362562dd3153bae373dde8f4d5
git init -q "$work/mle"
git -C "$work/mle" fetch --depth=1 https://github.com/openai/mle-bench.git "$rev"
GIT_LFS_SKIP_SMUDGE=1 git -C "$work/mle" checkout -q FETCH_HEAD
python -m superml benchmarks --upstream "$work/mle" --cache "$work/cache" --download
```

This verifies stored measurements. To retrain models use the [individual MLE-bench instructions](benchmarks/campaign/MLE-BENCH.md), [numerical replay](benchmarks/system/README.md#reproduce-the-benchmark-and-promotion-decision) or [temporal replay](benchmarks/system/TEMPORAL.md). To grade reviews again use the [paired Codex protocol](benchmarks/kaggle/README.md). Live model sessions require your own account and consume its quota.
