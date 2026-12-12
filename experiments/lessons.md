# Lessons from evaluated SuperML experiments

- Use feature statistics from the inputs each candidate actually sees. A reserved identifier can displace an applicable feature hypothesis even when no fitted model receives the raw identifier. [S04](../benchmarks/system/RESULTS.md#10-december--profile-only-fields-available-to-the-base-model)
- Search-budget decisions need their own control. One preprocessing family can crowd out a useful ensemble partner, and reserving extra families can crowd out a useful transformation. Check the roster and score contributions at equal budgets. [S01–S03](../benchmarks/system/RESULTS.md)
- Treat repeated chronological seeds as sensitivity to fitting randomness. Independent time blocks or new sources carry evidence about transfer. [S03 promotion decision](../benchmarks/system/promotion-diverse-result.json)

- When pooling held probabilities from different fold models, report pair-weighted within-fold AUC alongside pooled AUC. Cross-fold pairs can dominate the pooled comparison when learned score scales differ. Treat a post-hoc decomposition as a diagnostic and preserve the declared metric. [C31](../benchmarks/campaign/RESULTS.md#c31--slice-aggregation-on-external-kneemri-examinations)

- Model daily shapes separately from their weekly and level corrections. A weekly copy alone failed on all three C78 panels. Hourly week-conditioned boosting helped, with a much smaller incremental effect on ETTh2. [Hourly comparison](../benchmarks/system/TEMPORAL.md)
- Price error, executable edge and realized risk need different baselines. C76 and C79 reduced prediction errors with queue data. The lower-threshold BTC probe lost after costs. Count signals, missed entries and outstanding exits on a fixed opportunity grid before estimating PnL. [Book trials](../benchmarks/system/TEMPORAL.md)
