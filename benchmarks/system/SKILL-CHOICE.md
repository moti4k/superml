# Does the planning evidence change held performance?

**Keep the current default.** The effect of the planning instructions depended on the order of the options. In C61 only vehicles passed the primary paired test on both seeds. The registered rule required both new families. The later C63 and C64 sensitivity checks reuse those data and preserve the original decision.

## C61 · Offline choice experiment

The [replay inputs](c65/skill-inputs.json.gz) hold both instruction pairs as inert experiment data. The label `current` refers to the version evaluated in C61. The [registration code](skill_choice.py) checks each arm against its original SHA256 before generating prompts. This works from a source ZIP without Git history and keeps subsequent edits out of the comparison. Run `python -m benchmarks.system.skill_audit` to check the archived votes, prompts, protocol and decision.

The original snapshot [ee3808b](../../SOURCE_SNAPSHOT.json) contains skills but no common executable fit loop. We measured how the full text of two skills changes one constrained decision. The model read the same anonymous brief and menu, chose one challenger and then a common runner trained it alongside the same control. This does not measure a full Codex session, independent code writing, iterative debugging, original online knowledge access or competition rankings.

| Held task | Seed | Original instructions | Current instructions | Current + index | Neutral registry order |
|---|---:|---:|---:|---:|---:|
| Vehicle accuracy ↑ | 271 | .91898 | .99769 | .99537 | .96528 |
| Vehicle accuracy ↑ | 811 | .93287 | .99537 | .99769 | .97454 |
| Comment spam AP ↑ | 271 | .98935 | .99230 | .99230 | .98674 |
| Comment spam AP ↑ | 811 | .99555 | .99585 | .99585 | .99099 |
| Hourly consumption RMSE ↓ | 271 | 373.250 | 373.250 | 374.134 | 372.724 |
| Hourly consumption RMSE ↓ | 811 | 373.250 | 373.250 | 374.134 | 372.722 |

- **Vehicles.** The original choice pooled rare categories and added a log count. Both current variants selected boosted trees. The indexed version improved accuracy over the original by 7.64 and 6.48 percentage points, with paired 95% intervals of [5.09, 10.42] and [4.17, 8.80] points. The index changed ordinal encoding to frequency features. That comparison moved one correct answer in opposite directions on the two 432-row holdouts. One arm also selected a blend, so this is a search-policy result.
- **Comments.** Both current arms chose mixed word and character features. The original chose a stable character vocabulary. The AP gains of .00295 and .00030 over the original both have intervals crossing zero. There were 433 normalized message groups per seed. Author overlap was unrestricted.
- **Energy.** This dataset had previous project exposure. The original and current instructions picked calendar Ridge, while the index led to separate weekday and weekend hourly profiles. RMSE increased by .884. The later 810 hours form only five seven-day blocks. Both seeds use the same time panel and duplicate the Ridge forecasts. The neutral search blended trees and Ridge and achieved the lowest errors.

The [protocol](skill-choice-c61.json) pins inputs, model and eligibility. The 48 [raw choice records](skill-choice-c61-votes.jsonl) cover every cyclic order of the challengers. Each method appears once per position. The decision uses the mean next-letter logit, which limits positional effects but still depends on wording, model and option set. The original and current arms used the full `ml-plan` and `ml-research` documents. Indexed adds up to three eligible cards from the frozen C60 database with the registered destination aliases excluded. Only the last arm uses extra retrieved content. The neutral policy skips the language model.

We used [Qwen3 1.7B, four-bit MLX](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/tree/3b1b1768f8f8cf8351c712464f906e86c2b8269e) locally. All prompts fit without truncation. Total input tokens across rotations were 280,384, 13,536 and 15,586 respectively. Shared prefix caching and fixed execution order make the measured 40.0, 3.4 and 3.5 seconds unsuitable for a cold-start comparison. An earlier interrupted run left a header and zero predictions. The completed run limited the free MLX cache to 64 MiB and recorded 3.30 GiB peak MLX memory.

Each arm used three folds, two candidates, six development fits, up to two refits and identical blend selection. The fit processes denied network, input archives, raw CSVs, held labels and sibling directories. Export checks reproduced predictions before grading. The 24 arms used 190 fits: 48 each for the three planning policies and 46 for neutral. Total fit-phase process seconds were 12.1, 16.1, 16.3 and 11.7 respectively, using two concurrent workers. [Full receipts with data and scorer hashes, model choices and paired intervals](skill-choice-c61-results.json)

## C62: test a missing recipe

The index returned `idea:nb-log-ratios-for-text` on comments, but that weighting was outside the C61 menu. The separate [protocol](text-weight-c62.json) transfers the [C48 implementation](../../ml_system/campaign/insults.py) to short texts. It uses logistic regression with the same word and character blocks, comparing binary presence, smoothed class log ratios fitted inside train, and TF-IDF. The ratio comparison draws on [Wang and Manning, section 2](https://aclanthology.org/P12-2018.pdf). This implementation uses a logistic classifier. The paper's SVM results do not establish its performance here.

| Gain from NB weighting | Against binary, seeds 271 / 811 | Against TF-IDF, seeds 271 / 811 |
|---|---:|---:|
| Comment AP | +.00063 / −.00090 | −.00021 / +.00030 |
| SMS AP | +.00008 / −.00477 | +.00179 / −.00281 |
| Sentiment F1 | +.02400 / +.01185 | +.01152 / +.01845 |

Only the first sentiment comparison against binary has a strictly positive lower paired bound. All 18 saved models replayed exactly. The evidence supports keeping NB weighting as a sentiment experiment. The default-use gate failed. The comment panels have the same target digests as C61. SMS and sentiment have prior project exposure. [Scores, intervals, costs and hashes](text-weight-c62-results.json)

## C63 and C64: does the ordering matter?

The [order protocol](choice-order-c63.json) holds every option's description fixed. Three more arrangements each rotate all candidates through every position. Each task and instruction pair therefore has four choices from four balanced cycles including C61. The [144 additional prompts](choice-order-c63-votes.jsonl) took 77.49 seconds of local model scoring. Only two of nine task and instruction pairs kept the same winner across all four cycles, both on electricity demand. [All choices](choice-order-c63-results.json)

The [full menu protocol](choice-menu-c64.json) measures how much these differences matter for actual predictions. Each of the 16 challengers across all tasks receives its own two-slot comparison with the same baseline on both seeds. The planner still picks just one challenger per design. The larger menu serves only to evaluate sensitivity. No held score enters any choice.

All overlapping C61 choices reproduced the original prediction hashes. The 32 comparisons consumed 252 fits and 79.06 summed fit-process seconds. Each entry below is the gain of current instructions with the index over the original instructions, averaged across two seeds. Positive gains favor retrieval. [Complete scores, choices, contrasts and fit receipts](choice-menu-c64-results.json)

| Metric | C61 order | Reverse | SHA256 order 1 | SHA256 order 2 |
|---|---:|---:|---:|---:|
| Vehicle accuracy, percentage points | +7.06 | 0 | 0 | 0 |
| Comment AP | +.00163 | −.00186 | −.00024 | −.00024 |
| Energy RMSE reduction | −.884 | −.884 | −.884 | −.884 |

The original instructions also picked boosted trees in the three new vehicle cycles. Both revised modes achieved the same vehicle accuracy in all four. For comments, retrieval helped over the current instructions alone in two cycles and tied in two. On energy, the current instructions alone chose calendar trees in the three additional cycles, achieving RMSE 363.770 compared with 374.134 for the indexed choice. The energy comparison still uses one chronological panel. No task showed a strict gain across all four cycles against the original. These are sensitivity checks on the same held outcomes, so they cannot increase the number of independent tasks.

For the next independent trial, let retrieved evidence propose a challenger and preserve a separate control. Select with development data. If several balanced orderings disagree, record the disagreement and compare compatible candidates within the original fit cap. Test this rule on new tasks before changing the default.

## Reproduce

Use the repository revision containing these reports, with Git history through `ee3808b`. Run from the repository root with Python 3.12 and [the system requirements](../../ml_system/requirements.txt). The receipt audit uses the bundled C60 snapshot and Git. It checks vote coverage, matches the trained choices to the votes, checks recorded export digests, recomputes contrasts and promotion decisions, and compares comment populations. It does not retrain the models.

```bash
python -m benchmarks.system.skill_audit
```

For the original run directory use `python -m benchmarks.system.skill_audit --regrade "$work"`. This checks the saved models by hash, reads predictions and labels, then recomputes 24 planning grades, six text panels and all 36 paired contrasts including intervals. It requires the original receipts and model files. A fresh training run has different timings and hashes. Compare its scores, selections and intervals separately. The optional [derived index](../campaign/RESEARCH-INDEX.md#add-measured-outcomes-to-a-separate-index) carries the two measured ideas forward without changing the registered snapshot.

For the full replay on macOS, use a fresh local directory. C61 uses [Car Evaluation](https://archive.ics.uci.edu/dataset/19/car+evaluation), [YouTube Spam Collection](https://archive.ics.uci.edu/dataset/380/youtube+spam+collection) and [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction). Sum six consecutive ten-minute readings per complete clock hour and discard incomplete hours. Use a day gap. C62 adds [SMS spam](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) and [sentiment sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences). Keep the original ZIPs local.

```bash
work=$(mktemp -d)
mkdir "$work/data"
python -m benchmarks.system.skill_choice "$work/trial"
cp benchmarks/system/skill-choice-c61-votes.jsonl "$work/trial/votes.jsonl"
curl -fLsS https://archive.ics.uci.edu/static/public/19/car+evaluation.zip -o "$work/data/19.zip"
curl -fLsS https://archive.ics.uci.edu/static/public/380/youtube+spam+collection.zip -o "$work/data/380.zip"
curl -fLsS https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip -o "$work/data/374.zip"
python -m benchmarks.system.c65 benchmarks.system.skill_trial "$work/trial" "$work/data" "$work/c61"
python -m benchmarks.system.text_weight_trial "$work/c62" --data "$work/data" --prior-run "$work/c61"
```

To regenerate the votes, replace the copy command with these steps in the same shell on Apple Silicon. Keep the system interpreter separate. The first line of the votes file identifies the exact files and versions. Report hardware-dependent changes to logits and choices.

```bash
python3.12 -m venv "$work/mlx"
"$work/mlx/bin/python" -m pip install mlx-lm==0.32.2 mlx==0.32.5 transformers==5.27.1 tokenizers==0.23.3
"$work/mlx/bin/hf" download mlx-community/Qwen3-1.7B-4bit --revision 3b1b1768f8f8cf8351c712464f906e86c2b8269e --local-dir "$work/weights" --include '*.json' '*.safetensors' 'merges.txt'
HF_HUB_OFFLINE=1 "$work/mlx/bin/python" -m benchmarks.system.skill_logits "$work/trial" "$work/weights"
```

Verify the C63 choices from the checked-in votes and run C64 using the original data directory after C61 and C62. Their folders are denied to each new fit. The full comparison checks prediction hashes for every overlapping C61 candidate.

```bash
python -m benchmarks.system.choice_order > "$work/choices.json"
cmp "$work/choices.json" benchmarks/system/choice-order-c63-results.json
python -m benchmarks.system.c65 benchmarks.system.choice_menu "$work"
```

For fresh C63 votes run the following in the same environment. The result is a separate sensitivity check. C64 uses the archived choices.

```bash
python -m benchmarks.system.choice_order --prepare "$work/c63"
HF_HUB_OFFLINE=1 "$work/mlx/bin/python" -m benchmarks.system.skill_logits "$work/c63" "$work/weights"
python -m benchmarks.system.choice_order --votes "$work/c63/votes.jsonl"
```
