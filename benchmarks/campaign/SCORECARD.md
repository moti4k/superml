# Deadline cohort · measured results and access

Verified blind plans **10** · comparable official ranks **0**.

Submission flags at 2026-12-10T10:45:30.135948+00:00. An unset flag does not establish access to scoring.
The local measurements below have different populations and metrics. Keep them separate.
The [evidence ledger](reports/cohort-evidence-c62.json) binds the source files by digest.
The [machine-readable table](reports/scorecard-c69.json) retains full precision.

## case-01 · gemma-4-developer-agent

[Blind plan](receipts/case-01.json) · [Submission flag](cohort-status-20261210.json) unset

C32 measures edited Python file retrieval on 50 independent public issues from seven SWE-bench Verified repositories. The original task data and hosted private issue pass rate are unavailable.

[File access](reports/gemma-access-refresh-c32-20261210.json) · HARNESS_README.md HTTP 403, published/tasks.jsonl HTTP 404

[file recall@8](reports/gemma-localization-c32-20261210.json) · 50 external issues

| Variant | Value |
|---|---:|
| bm25 | 0.610000 |
| bm25_lsa | 0.683333 |
| bm25_graph | 0.573333 |
| bm25_lsa_graph | 0.653333 |

## case-02 · playground-series-s6e11

[Blind plan](receipts/case-02.json) · [Submission flag](cohort-status-20261210.json) unset

Test predictions frozen. Equivalent final-grade population for a late score remains unverified.

[File access](downloads-20261210.json) · available

[ROC AUC](reports/s6e11-scale-42.json) · 174,990 held train rows

| Variant | Value |
|---|---:|
| capped | 0.943342 |
| scaled | 0.945226 |

[ROC AUC](reports/source-lookups-c50.json) · 174,990 held rows in source lookup test, seed 425

| Variant | Value |
|---|---:|
| raw | 0.944686 |
| counts | 0.945306 |
| rates | 0.944072 |
| permuted | 0.944212 |

[ROC AUC](reports/source-lookups-c50.json) · 174,990 held rows in source lookup test, seed 731

| Variant | Value |
|---|---:|
| raw | 0.941233 |
| counts | 0.941902 |
| rates | 0.941179 |
| permuted | 0.941526 |

Frozen test predictions · 299,984 rows · ungraded

## case-03 · a-tour-of-machine-learning-2021

[Blind plan](receipts/case-03.json) · [Submission flag](cohort-status-20261210.json) unset

External Roadmap E047 chromosome-held expression-window ablation. The original competition archive returned HTTP 403.

[File access](reports/cohort-access-refresh-20261210.json) · data_train.csv HTTP 403

[macro AUC](reports/tour-expression-c30-20261210.json) · 22 external chromosomes

| Variant | Value |
|---|---:|
| linear_raw | 0.906022 |
| linear_summary | 0.906020 |
| hist_raw | 0.913905 |
| hist_summary | 0.915944 |

## case-04 · build-with-ai-smart-automation-robotics-and-vision

[Blind plan](receipts/case-05.json) · [Submission flag](cohort-status-20261210.json) unset

Sealed synthetic perception ablation and a separate external CDnet motion transfer on three videos. The competition evaluated complete projects via judging.

[File access](reports/cohort-access-refresh-20261210.json) · listing only

[macro F1](reports/robotics-occupancy-c25-20261210.json) · 492 synthetic clips

| Variant | Value |
|---|---:|
| baseline | 0.644239 |
| normalized | 0.895946 |
| persistence | 0.635146 |
| shape | 0.448273 |
| normalized_persistence | 0.880885 |
| normalized_shape | 0.935065 |

[macro F1](reports/cdnet-occupancy-transfer-c26-20261210.json) · 239 external clips

| Variant | Value |
|---|---:|
| baseline | 0.927732 |
| normalized | 0.859184 |
| normalized_shape | 0.931411 |

## case-05 · gemma-4-developer-agent-paper

[Blind plan](receipts/case-06.json) · [Submission flag](cohort-status-20261210.json) unset

C24 independently replays author calibration verdicts on 150 tasks and holds out repositories when choosing settings. Jury scores and the authors’ sealed task panel are unavailable.

[File access](reports/cohort-access-refresh-20261210.json) · listing only

[working-tree pass fraction](reports/gemma-trace-audit-c24-20261210.json) · 150 logged tasks

| Variant | Value |
|---|---:|
| fixed | 0.306667 |
| repository-held choice | 0.306667 |

## case-06 · arc-prize-2026-arc-agi-2

[Blind plan](receipts/case-101.json) · [Submission flag](cohort-status-20261210.json) disabled

Platform reports submissions disabled. The organizer-public evaluations omit the final private tasks.

[pass@2](reports/arc-agi-2-c17-20261210.json) · 167 confirmation queries

| Variant | Value |
|---|---:|
| objects | 0.029940 |

[pass@2](reports/arc-agi-2-c18-20261210.json) · 167 organizer-public queries

| Variant | Value |
|---|---:|
| objects | 0.000000 |
| external reference | 0.125749 |

## case-07 · arc-prize-2026-arc-agi-3

[Blind plan](receipts/case-102.json) · [Submission flag](cohort-status-20261210.json) disabled

Platform reports submissions disabled. The organizer-public game panels omit the private environments.

[local game score](reports/arc-agi-3-c13-20261210.json) · 13 held public games

| Variant | Value |
|---|---:|
| novelty | 0.000000 |
| object-clicks | 0.000000 |

## case-08 · playground-series-s6e10

[Blind plan](receipts/case-07.json) · [Submission flag](cohort-status-20261210.json) unset

Official file names and byte sizes match the pinned public mirror. Paired lightGBM comparison uses 174,909 held rows from the contest train mirror; full-train refit exports 299,844 ordered official-style test predictions. Hosted private test labels and equivalent late-score population remain unavailable.

[File access](reports/cohort-access-refresh-20261210.json) · train.csv HTTP 403

[ROC AUC](reports/airline-c40-20261210.json) · 174,909 mirror train rows

| Variant | Value |
|---|---:|
| ordered (selected) | 0.957267 |
| categorical | 0.957344 |

[ROC AUC](reports/source-lookups-c50.json) · 174,909 held rows in source lookup test, seed 425

| Variant | Value |
|---|---:|
| raw | 0.957471 |
| counts | 0.957674 |
| rates | 0.958222 |
| permuted | 0.957671 |

[ROC AUC](reports/source-lookups-c50.json) · 174,909 held rows in source lookup test, seed 731

| Variant | Value |
|---|---:|
| raw | 0.957055 |
| counts | 0.957488 |
| rates | 0.958145 |
| permuted | 0.957442 |

Frozen test predictions · 299,844 rows · ungraded

## case-09 · rsna-knee-abnormality-detection

[Blind plan](receipts/case-103.json) · [Submission flag](cohort-status-20261210.json) unset

C31 evaluated 909 external KneeMRI exams, one sagittal series and one ACL outcome. A direct download of the original Kaggle train.csv returned HTTP 403. The official twelve-label score and ranking are unmeasured.

[File access](reports/cohort-access-refresh-20261210.json) · train.csv HTTP 403

[single-label AUC](reports/rsna-kneemri-c31-20261210.json) · 909 external exams

| Variant | Value |
|---|---:|
| center_mean_41 | 0.534951 |
| center_attention_41 | 0.511694 |
| adjacent_mean_41 | 0.543827 |
| adjacent_attention_41 | 0.554523 |
| center_mean_79 | 0.533662 |
| center_attention_79 | 0.560246 |
| adjacent_mean_79 | 0.537452 |
| adjacent_attention_79 | 0.545650 |

## case-10 · kaggriculture

[Blind plan](receipts/case-104.json) · [Submission flag](cohort-status-20261210.json) disabled

Official interpreter replay holds out map seeds, both seats and a stronger local opponent panel. The C60 2-by-2 compares assignment and crop support. The hosted final match population remains unavailable.

[win equivalent](reports/kaggriculture-dispatch-c60.json) · 96 games per policy

| Variant | Value |
|---|---:|
| greedy-three | 0.500000 |
| joint-three | 0.500000 |
| greedy-five | 0.729167 |
| joint-five (selected) | 0.729167 |
