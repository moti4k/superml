---
name: ml-research
description: Research ML techniques and compare approaches using primary sources and project evidence.
---

# Research an ML mechanism

1. Recover the decision the research must inform. Record available inputs, baseline, evaluation protocol, and runtime constraints.
2. Read primary sources appropriate to the claim. Use papers for reported comparisons, versioned docs or source code for API behavior, and original write-ups for author decisions. Inspect original tables and ablations when making quantitative claims.
3. For each candidate, describe its mechanism, what was compared, scope of the evidence, and prerequisites for transfer. Separate author reports from your interpretation. Flag claims that could not be verified and avoid assigning a joint gain to one component.
4. Choose the simplest check that could disprove the transfer hypothesis. Record matched controls, metric and split, key costs, and stop conditions. Use `ml-competition` for competition solutions and `ml-experiment` for registration.
