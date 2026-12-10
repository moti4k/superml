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

When SuperML's research modules are available, use `python -m ml_system.campaign.ideas --profile profile.json --source paper` for reviewed analyses. Combine these with the ranked-solution and code indexes. A paper and a competition writeup may point to the same experiment. Preserve the paper version, exact comparator, result locator and scope.

If coverage is sparse, search by task family, learning mechanism and deployment constraint. `python -m ml_system.campaign.literature 'public research keywords'` returns bibliographic metadata from Crossref. Read the original reports before recording findings. Record conflicting results and budget differences, and register separate local controls for the useful claims. For a solution-blind benchmark, avoid adding papers that contain a solution to the exact evaluation task.
