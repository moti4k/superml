# Kaggle review pilot

On December 8, 2026, six ephemeral Codex sessions ran with the same model, `gpt-6.2-sol`. Each pair received the same source packet. The SuperML arm also received five local skill files as prompt instructions. The rubric was written before execution and used to review the A/B files before reading the arm assignment. Scores come from one manual reviewer and one response per arm.

| Author solution | Baseline | SuperML | Observable difference |
| --- | ---: | ---: | --- |
| Optiver Trading at the Close, 1st | 7/8 | 8/8 | SuperML explicitly excluded supervised online updates, checked prefix equivalence, and distinguished constant centering from a causal, time-varying adjustment under Pearson. |
| Jane Street Real-Time Market Data Forecasting, 8th | 8/8 | 8/8 | Both respected label horizons and unavailable identifiers. The baseline proposed a shallow/deep blend against a two-seed shallow ensemble at the same inference budget. |
| M5 Forecasting Accuracy, 1st | 6/8 | 7/8 | SuperML required future covariates to be known at the forecast origin. Both reviews omitted an explicit seasonal baseline. |
| **Total** | **21/24** | **23/24** | Most rubric items were already covered by the baseline. |

The grading records and all six responses are available in [the pilot run](runs/2026-12-08/). In Optiver, the baseline instead proposed label-free normalization and explained how to test it, but left the status of supervised updates implicit. In M5, the baseline simulated recursive lags correctly and used an intermittent-demand baseline. Its availability check was generic and it did not itemize future covariates. Both M5 answers received partial credit for experiment design because the rubric called for a seasonal baseline. These scores assess write-up analysis. The pilot neither trains competition models nor measures an effect on leaderboard scores.

## Extracted mechanisms

| Source | Author decision or reported comparison | Cheapest transfer check |
| --- | --- | --- |
| [Optiver](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) | Chronological holdout, complementary trees and sequence networks, validation-selected blend, centering, and day-wise processing to manage memory. The reported online-training comparison includes an overtime run. | Fit blend weights on earlier out-of-fold predictions, then compare the frozen blend against both parents on a later holdout. Measure callback latency. Check the target's centering assumptions and exact inputs before transferring postprocessing. |
| [Jane Street](https://github.com/evgeniavolkova/kagglejanestreet/blob/master/solution.md) | Gap stress test, a more recent training window, rolling and cross-sectional features, auxiliary targets, and a weaker standalone GRU that still contributes to the ensemble. The feature gain describes a bundle. | Check label windows at the split, compare one feature group at a time, and test architecture diversity against multiple seeds of the stronger model at equal inference cost. |
| [M5](https://doi.org/10.1016/j.ijforecast.2021.11.013) | Multiple training pools and both recursive and nonrecursive forecasts in an equal-weight blend. The combined result does not isolate a contribution from any one part. | Replay the full horizon at rolling origins, feed only predictions back into future target lags, and compare pooling and forecast modes separately. Include a seasonal-naive and an intermittent-demand control. |

## Next validation

Broaden to cases whose solutions require spotting a negative result, an invalid split, or a method that fails to transfer. Keep the case prompts and rubrics fixed across versions, and reserve some cases before changing the skills. For end-to-end checks, use independently runnable public data and compare actual predictions, held-out scores, and runtime. Source retrieval should have its own check with URL provenance and evidence verification.
