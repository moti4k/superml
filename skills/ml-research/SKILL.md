---
name: ml-research
description: Research ML techniques and compare approaches using primary sources and project evidence.
---

# Research an ML mechanism

1. Recover the decision the research must inform. Record available inputs, baseline, evaluation protocol, and runtime constraints.
2. Read primary sources appropriate to the claim. Use papers for reported comparisons, versioned docs or source code for API behavior, and original write-ups for author decisions. Inspect original tables and ablations when making quantitative claims.
3. For each candidate, describe its mechanism, what was compared, scope of the evidence, and prerequisites for transfer. Separate author reports from your interpretation. Flag claims that could not be verified and avoid assigning a joint gain to one component.
4. Choose the simplest check that could disprove the transfer hypothesis. Record matched controls, metric and split, key costs, and stop conditions. Use `ml-competition` for competition solutions and `ml-experiment` for registration.

## Use and extend the evidence catalog

When the research modules are available, search the bundled evidence index with `python -m ml_system.campaign.research_index search 'task and mechanism' --available capability`. Supply missing capabilities with `--unavailable`. Use `method ID` to inspect fit conditions, implementation, the control and source locations. Use `pipeline CONTEST RANK` for dependencies between stages. Exclude the evaluated competition with `--exclude CONTEST` when the experiment requires source blindness.

Use `python -m ml_system.campaign.ideas --profile profile.json --source paper` for reviewed paper analyses. A paper and a competition writeup may point to the same experiment. Preserve the paper version, exact comparator, result locator and scope. Archive tags and static call hits are leads. Review the primary material and register a matched local test before turning them into a recipe.

If coverage is sparse, search by task family, learning mechanism and deployment constraint. `python -m ml_system.campaign.literature 'public research keywords'` returns bibliographic metadata from Crossref. Read the original reports before recording findings. Record conflicting results and budget differences, and register separate local controls for the useful claims. For a solution-blind benchmark, avoid adding papers that contain a solution to the exact evaluation task.

## Forecasting and execution

For ordered data, run `python -m ml_system.campaign.trial_lookup 'hourly forecasting weekly residual'` or substitute the task brief. Pass the capabilities and source exclusions from the contract. Check the [temporal review](../../benchmarks/campaign/TEMPORAL-REVIEW.md) and [tested workflows](../../benchmarks/system/TEMPORAL.md). Read the matched comparator and trial scope before selecting an experiment. A period, horizon, or asset change can reverse the effect.

For market tasks record event, receipt, decision, arrival and outcome availability clocks. Compare predictive error with persistence or the visible market, then compare fixed intentions after costs, delays and inventory constraints. Keep no action eligible. Report missing exits separately. Require an audited cash ledger before describing realized returns. A forecast-only result cannot establish deployable profit.
