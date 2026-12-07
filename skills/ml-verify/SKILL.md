---
name: ml-verify
description: Verify ML code, loss math, configurations, evaluation, and inference before expensive runs.
---

# Verify an ML workflow

1. Trace data from split through preprocessing, training, scoring, and serving. Check fit scope, target alignment, input availability, state reset, warm-up, and train/serve parity.
2. Derive the units, shapes, bounds, and aggregation of the objective or metric. Test a tiny hand-computable example, edge cases, and gradients when relevant.
3. Check current package versions and the actual signatures, defaults, and config keys. Cite the applicable docs or source. Identify unverified requirements explicitly.
4. For training changes, run a small representative step and inspect finite outputs, gradients, optimizer updates, and checkpoint restore. For streaming, compare common prefixes and step versus batch predictions. For deployment, exercise the exported artifact with its real entry point.
5. Report each check as passed, failed, or unrun and cite the observed result. Give the smallest fix and the verification needed after it.
