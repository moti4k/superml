---
name: ml-debug
description: Diagnose ML failures, regressions, and silent data or configuration errors using discriminating checks.
---

# Diagnose an ML failure

Start from the exact error, first failing step, package versions, hardware, and the last working run. Compare data, shapes, dtypes, devices, losses, and configuration against that control. Read versioned official documentation or implementation for framework behavior.

Rank a few hypotheses by evidence and cost to falsify. For each, state the expected observation and an isolated diagnostic. Use a minimal reproducer, a single batch, or a synthetic fixture when possible. For divergence, inspect non-finite inputs, loss components, gradient scales, and update sequence. For memory, identify peak allocation by phase. For quality regressions, check data and scorer parity before tuning.

Apply the narrowest fix supported by the evidence and rerun the failing path. Report the verified effect, residual uncertainty, and any unrun checks. Record learned facts in the experiment journal.
