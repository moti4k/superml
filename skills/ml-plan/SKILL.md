---
name: ml-plan
description: Design ML training and deployment workflows with explicit data boundaries, checks, and resource limits.
---

# Plan an ML workflow

- Define the task contract: target, metric and aggregation, expected deployment behavior, data availability, compute, and limits.
- Inspect existing data, code and baselines. Specify the split unit and fit-only operations. Include chronology and overlap handling when observations are dependent. Keep confirmation data out of tuning.
- Start with a simple baseline. Sequence the smallest experiments that reduce uncertainty, with explicit controls, seeds, resource caps, checkpoints, and promotion or stop criteria.
- Verify versioned API behavior against official docs or the installed implementation. Calculate batch size, update count, and memory estimates from the actual configuration when relevant. State assumptions for estimates.
- Preflight with a tiny end-to-end run. Confirm outputs with the production entry point and metric. Include recovery, reproducibility, and a final deployment performance check.
