# December 2026 competition research and refinement

The casebook covers 18 competitions, with evidence packets and grading rubrics for nine. It spans time series, tabular and hierarchical metrics, video and medical imaging, bioacoustics, text, search and recommendation, constrained inference, and search-based reasoning. It summarizes published methods and independently proposed transfer checks.

## First automated cycle

The development cases were BirdCLEF, OTTO, and SIIM-ISIC. CommonLit, RSNA Abdominal Trauma, and Home Credit Stability were assigned to confirmation before the cycle. Development feedback was the sole input for automatic proposals. Both reviewers and judges used the same Codex model, `gpt-6.2-sol`.

| Run | Paired total versus incumbent | Gate outcome |
| --- | ---: | --- |
| Identical instructions on both sides | −3 | Diagnostic variation. One review allowed an invalid full-holdout transformation in a streaming evaluation. |
| Require fit and prediction cutoffs at every stage | −2 | Rejected after a regression on OTTO. |
| Specify subgroup tolerances and held-group checks | −2 | Rejected after regressions on BirdCLEF and OTTO and the recurrence of the streaming error. |

The initial incumbent scored 20/24. The control against itself scored 17/24 in the other set of responses. A two-point change on this sample is therefore weak evidence on its own. The promotion rule also catches individual regressions and critical errors. Neither automatic proposal opened confirmation. See the [complete automatic run](runs/2026-12-08-auto-refine/).

The most valuable findings were requirements the reviewer repeatedly skipped. Raw relevant-item coverage, ideal ranking under an output cap, and actual ranker quality require three distinct calculations. A scoring comparison must reproduce the serving contract even when a whole-holdout diagnostic is informative. A pooled score and subgroup description do not demonstrate transfer to genuinely held groups. These checks are recorded in the [casebook](PATTERNS.md).

## Targeted follow-up and confirmation

One prewritten revision added three operational checks: distinguish raw candidate coverage from the capped ranking oracle and the actual ranker, restrict scored comparisons to deployment-equivalent inputs, and hold out groups when claiming transfer to unseen groups.

On the same development cases, under a fresh paired replay, the revision scored **21/24 versus 20/24**. The increase was in the OTTO analysis. The revision was frozen before the first confirmation inference. The same candidate and incumbent responses were graded twice on confirmation, once in each display order.

| Confirmation case | Incumbent | Targeted revision |
| --- | ---: | ---: |
| CommonLit | 10/16 | 10/16 |
| RSNA Abdominal Trauma | 15/16 | 14/16 |
| Home Credit Stability | 12/16 | 11/16 |
| **Total** | **37/48** | **35/48** |

The revision was rejected. In Home Credit it omitted the within-week Gini conversion. In one RSNA grading order it lost credit because the uncropped control left the classifier and training recipe open. The improved OTTO explanation did not establish generalization. The published skill remains the incumbent. See the [complete targeted run](runs/2026-12-08-targeted/).

The model judged reviews of evidence packets. These runs measure review quality, not leaderboard performance, and the two display orders reuse the same reviews. A future benchmark iteration should use new confirmation cases, multiple review samples, and independent judges when available. Adding executable checks for score math and time-of-observation constraints would reduce reliance on text grading.
