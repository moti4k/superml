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

Deliver a concise analysis with source anchors, the strongest supported lessons, open questions, and ranked tests. When asked for structured output, use the requested schema.

## Review an archive with several ranks

When an archive is available, check coverage before generalizing. Review winners, mid-ranked top-10 teams, and ranks 6–10 when accessible. Count multiple writeups of the same entry once for rank-level conclusions. Preserve failed or discarded approaches and verify material claims against the authors' pages. Use a different competition or later period for transfer tests when possible.

The [offline SuperML system](../../benchmarks/system/README.md) includes archive queries, registered recipes, and a holdout evaluator for supported tasks. Use its benchmark to test whether a change to the experiment policy transfers across problems.

For a prospective competition campaign, freeze the anonymous task contract and proposed tests before opening the target competition's solutions. After the freeze, use code observations as leads and isolate promising changes on fixed development folds. Promote a change only after confirmation on distinct task families. The [campaign runner](../../benchmarks/campaign/README.md) implements source receipts, staged tabular trials and assessment checks.

## Compare against previously unread solutions

Freeze your own approach first. Build a graph of the data, model, validation and inference mechanisms in that approach. Then build corresponding graphs from several ranked submissions with source anchors. Compare mechanisms at the same stage and compare their inputs and dependencies. Classify each promising difference by task assumptions and record a controlled test in the experiment journal. Keep numerical comparisons tied to the exact evaluation population and budget. Use the [mechanism audit guide](references/mechanism-audit.md) to turn ranking, retrieval, multimodal and validation gaps into matched tests.
