# Does a second proposal help development selection?

**Keep the existing defaults.** In C65 the first challenger was unchanged on all three tasks. Varying the ordering and reserving a different second challenger helped question classification over the single-cycle policy, tied the existing profile policy on two tasks, and increased error on one chronological panel compared with a single cycle. No family cleared both primary confidence intervals.

## What ran

The [protocol](ballot-c65.json) fixes three new datasets, two training seeds, four policies and a cap of 12 fits per arm. Every arm evaluated the baseline and two challengers on all three development folds. The existing selector used pooled out-of-fold predictions to choose a single recipe or equal blend. A separate process graded the export after exact replay. The macOS sandbox denied network access, the source CSV, its archive directory, held labels and the other 23 experiment directories.

| Policy | How the two challengers enter development | Fits | Summed fit process seconds |
|---|---|---:|---:|
| Guided | Existing profile router | 68 | 37.64 |
| Single | Highest two average letter logits in one rotation cycle with index evidence | 68 | 23.94 |
| Balanced | Most cycle wins, then best mean rank and recipe ID. Reserve the other slot for a different guided model family where available | 68 | 35.66 |
| No index | Same balanced policy with the retrieved passages removed from the prompts | 70 | 38.64 |

The new policy uses a schema-only guided order for its reserve slot. Guided itself can see the development cardinalities. The comparison with Single changes both voting and reservation. The No index arm isolates prompt retrieval. Its workflow still logs the evidence catalogue. Every proposal sees a fixed question and compatible recipe descriptions, with no data files as prompt inputs. Each rotation puts each recipe once at every letter. The four arrangements are alphabetical, reverse and two seeded hash orders. The planner used the [C61 local model and environment](SKILL-CHOICE.md#reproduce). The 144 prompt scores took 35.35 additional seconds excluding model startup and were shared across seeds. Costs are process sums with two workers. Fit limits match, elapsed costs vary.

## Held results

| Task | Guided | Single | Balanced | No index |
|---|---:|---:|---:|---:|
| Ring count RMSE ↓ | **2.10657** | 2.11706 | 2.11492 | 2.11492 |
| Coarse question accuracy ↑ | **86.18%** | 84.71% | **86.18%** | 85.55% |
| Hourly CO RMSE ↓ | 1.14925 | **1.10465** | 1.14925 | 1.14925 |

Numbers are means of the seed metrics. The paired intervals use 1,000 resamples per seed. The two time seeds share one holdout. These are local results with no official leaderboard interpretation. [Scores, grades, votes and hashes](ballot-c65-results.json) · [Development predictions audit](ballot-c65-development.json)

- [UCI Abalone](https://archive.ics.uci.edu/dataset/1/abalone) uses all 4,177 rows and one random quarter per seed after checking feature duplicates. The second seed lost 0.02581 RMSE to Guided, with a paired gain interval of [−0.05021, −0.00048]. Two of the three equally weighted members were near-duplicate linear regressions. Their mean absolute prediction differences were 0.00197 and 0.00275 rings. The policy guaranteed diversity relative to the first challenger alone.
- [Li and Roth question classification](https://cogcomp.seas.upenn.edu/Data/QA/QC/) uses 5,452 training questions and holds out normalized text groups. The combined word and character model matched Guided exactly. Balanced gained 2.06 and 0.88 percentage points over Single with intervals [1.17, 2.95] and [−0.22, 1.99]. Removing retrieved passages led to two character recipes with maximum probability difference below 1e-10 on all development rows. Retrieval changed the selected forecasts, with held accuracy gains of 1.25 and 0 points over No index.
- [UCI Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality) is used for research only. From the CSV, 7,674 rows had a valid CO measurement after dropping missing targets and the −200 sentinel. Only calendar inputs were available. We reserved later days, left a one-day gap and grouped 2,007 held hours into 13 blocks of seven observed days including the final partial block. Calendar trees beat the hourly Ridge profile by 0.00539, 0.06682 and 0.21475 RMSE on the three development folds, then lost by 0.04460 on the future window. The paired interval includes zero. A fold unanimity rule would also have picked the trees.

The actionable gap is duplicate predictions among candidates with distinct recipe names. A future test can compare replacing redundant members after a development screen against retaining the original set at equal cost. C65 cannot confirm a rule designed from these results.

## Reproduce the comparison

Use the [system environment](README.md#installation-and-single-task-runs) and run from the project root. The first command checks the archived report, contract digests, fit counts, score differences and gate without training. Full replay needs macOS, the repository history and the [derived C62 index](../campaign/RESEARCH-INDEX.md#add-measured-outcomes-to-a-separate-index). The registered study checks the exact SQLite bytes. If your SQLite build produces a different digest, preserve this run and register the new environment as a separate experiment.

```bash
python -m benchmarks.system.ballot_audit
work=$(mktemp -d)
mkdir "$work/sources"
python -m benchmarks.system.skill_audit --index-out "$work/outcomes.sqlite3"
export SUPERML_RESEARCH_INDEX_PATH="$work/outcomes.sqlite3"
python -m benchmarks.system.ballot_trial restore "$work"
curl -fsSL https://archive.ics.uci.edu/static/public/1/abalone.zip -o "$work/sources/shell.zip"
curl -fsSL https://archive.ics.uci.edu/static/public/360/air+quality.zip -o "$work/sources/hour.zip"
curl -fsSL https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label -o "$work/sources/question.label"
python -m benchmarks.system.c65 benchmarks.system.ballot_trial run "$work"
python -m benchmarks.system.c65 benchmarks.system.ballot_trial report "$work"
```

The report command repeats the held calculations from stored predictions and compares them with the local report. For the original run directory use `python -m benchmarks.system.ballot_audit --replay "$work"` to match all 24 development traces to the archived hashes. Fresh runs have different timings and receipt hashes. To regenerate proposals in a new directory, replace the restore command with `python -m benchmarks.system.ballot_trial propose "$work" --interpreter "$mlx_python" --weights "$weights"` using the pinned MLX environment. Keep the weights local.

## Run one contract

The [example](ballot-example.json) uses the prepared shell CSV, the index above and the workflow default seed 42. The first invocation can use archived planning votes. To score fresh proposals instead, replace the votes option with `--interpreter "$mlx_python" --weights "$weights"`. The second invocation verifies and resumes the local run. Mask any other copies of held data explicitly.

```bash
python -m ml_system.plan_run benchmarks/system/ballot-example.json "$work/shell.csv" "$work/example" \
  --votes "$work/proposals/shell-balanced/votes.jsonl" \
  --hide-held-copy "$work/sources" --hide-held-copy "$work/runs"
python -m ml_system.plan_run benchmarks/system/ballot-example.json "$work/shell.csv" "$work/example" \
  --hide-held-copy "$work/sources" --hide-held-copy "$work/runs"
python -m ml_system.selection_audit "$work/example/run"
```

The live example used 12 fits and reproduced the same [summary](ballot-example-result.json) on resume. This is a separate integration check outside the C65 comparison. Find the plan under `plan/registered.json`, the exported model under `run/sealed/model.joblib` and the linked result in `summary.json`. The selection audit reloads hashed development forecasts without reading private labels or deserializing models. It reports per-fold gains, pairwise prediction differences and selection reversals across folds. It leaves the original selection unchanged.
