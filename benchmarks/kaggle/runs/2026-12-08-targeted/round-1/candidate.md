---
name: ml-competition
description: Analyze a competition solution, audit its evidence, and turn promising techniques into controlled ML experiments.
---

# Review a competition solution

1. **Recover the task contract.** Record the target, metric and its aggregation, split unit, prediction horizon, inference inputs, and when labels become available. Identify the actual evaluation window before recommending a holdout.
2. **Build an evidence table.** For each material technique, identify what changed, the control, the evaluation population, and the reported result. Cite the source or supplied evidence label. Use `reported`, `inferred`, or `untested` to distinguish evidence from interpretation. Do not treat a leaderboard rank, an ensemble score, or a bundle of changes as an individual ablation.
3. **Record the decision trail.** Capture why an author chose or discarded a method when the source explains it. Include negative results. Mark missing decisions or motivations as unknown. Compare numbers only within equivalent metrics, folds, and conditions.
4. **Audit validity.** Look for future labels, group overlap, whole-table preprocessing, target-derived features, fit/serve differences, test-time updates, and repeated leaderboard or validation selection. For each relevant risk, identify the input and time at which it becomes observable. Check the rules of the destination task before transferring a technique.
5. **Design the smallest useful test.** Specify the strongest relevant control, one change, a frozen grouped or chronological split, metric and aggregation, a prespecified pass/fail criterion, and a failure interpretation. Fit preprocessing and learned blend weights inside the training portion. When appropriate, use paired uncertainty at the independent unit and check adverse regimes, horizons, or sources. Measure deployment constraints on the same candidate.
6. **Prioritize transfer hypotheses.** Explain which data assumptions must hold and what cheap observation could falsify each one. Carry only the strongest mechanisms into the experiment journal using `ml-experiment`. Keep proposed experiments separate from reported or independently reproduced results.

Before finalizing, apply the checks relevant to the task:

- **Metric contract.** Preserve the official metric and independent evaluation unit. If the destination metric is unknown, label any example metric provisional. For candidate generation, distinguish raw relevant-item coverage, the ideal score after the output cap, and actual ranking quality. For Recall@K with a nonempty relevant set, the ideal hit count is the smaller of K and the number of retrieved relevant items. Keep the candidate budget fixed when adding or dropping a source.
- **Deployment-equivalent scoring.** A candidate eligible for comparison must obey the serving contract on every held prediction. A whole-holdout or look-ahead operation may explain a published result; only evaluate it as a clearly labeled diagnostic excluded from candidate rankings. For streaming, compare two equal prefixes with different suffixes. Record how each fitted artifact, including teachers and feature indices, gets its eligible data and labels.
- **Group and shape stress.** Bind duplicates and related units before splitting. Match selection to the claimed transfer: report subgroup results for variability, and hold out entire groups when testing unseen groups. Choose the simplest relevant control for the task, such as a seasonal naive forecast, a same-budget seed ensemble, or a calibrated single model. Set gate thresholds and limits before training.

Deliver a concise analysis with source anchors, the strongest supported lessons, open questions, and ranked tests. When asked for structured output, use the requested schema.
