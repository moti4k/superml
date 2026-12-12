# Daily forecasts and validation windows

SuperML can forecast one daily series from historical observations alone. The C70 experiment tested whether the choice of validation dates improves the prediction. The follow-up C71 tested how much weight to give the value from 52 weeks earlier. Both are optional. The existing general search defaults stay unchanged.

## Forecast from a CSV

Install the [pinned packages](../../ml_system/requirements.txt) in Python 3.12. Run from the repository root. Start with the [example contract](forecast-example.json). Change the forecast origin, task name and brief. Supply a sorted CSV with unique `date,value` columns, ISO dates and finite values. For the example origin of 2020-03-01, end the data on 2020-02-28. The leap day is the one-day gap. The earliest validation window needs 728 training rows and a further 371 days of feature history. Supply at least 2,282 contiguous observations for the example.

```bash
python -m ml_system.forecast run /tmp/daily-run \
  --csv daily.csv --contract benchmarks/system/forecast-example.json
python -m benchmarks.system.anchor_predict /tmp/daily-run
```

The first command writes `export/forecast.csv`, the exported model, the member predictions, a validation plan and an exact replay receipt. The second writes `annual-blend.csv` and an explanation in `annual-blend.json`. This alternative always uses the recent selection and recent validation weights. The primary export follows the contract. Repeating either command checks the previous output. Use a new directory when the data or forecast date changes. Only load models from trusted local runs.

For backtesting, change `mode` to `evaluate` and include the whole evaluation horizon. The preparer withholds the gap and future observations. Separate fit and verification processes run with network and source access denied. Use additional `--hide PATH` arguments for known copies. The grader checks identities, the attempt ledger and the export before reading the outcomes. It never loads an estimator. The sealed boundary covers registered files and assumes trusted runner code. This study ran on macOS. The individual Linux path requires Bubblewrap and file masks. The two batch scripts use macOS directory restrictions.

Only a daily horizon plus gap of at most 35 days is supported. Missing historical dates preserve calendar offsets. The imputer learns inside each training window. Incomplete evaluation blocks fail. Every started fit counts toward the limit. The example uses all 30 attempts, so an interrupted in-flight fit can exhaust its budget. Completed fits are reusable. Pin package versions for replay. The tested pandas and NumPy combination emits a timedelta deprecation warning.

## C70 · Which validation dates predict the next 28 days?

The [source audit of M5](../campaign/M5-NOTEBOOK-AUDIT.md) motivated direct forecasts using shifted observations and rolling moments. [Rolling forecast origins](https://otexts.com/fpp3/tscv.html) provide a way to test each recipe on the required horizon. The exact window comparison here is our own. Retrieved sources and paper matches are logged for each task. The recipes, lags and windows were fixed in the [protocol](origins-c70.json) before fitting.

The four daily sources were [US births](https://github.com/fivethirtyeight/data/tree/master/births), [Melbourne minimum temperatures](https://github.com/jbrownlee/Datasets/blob/master/daily-min-temperatures.csv), [German electricity consumption](https://github.com/jenfly/opsd) and [Fremont Bridge counts](https://data.seattle.gov/Transportation/Fremont-Bridge-Combined-Bicycle-and-Scooter-Counte/65db-xm6k). Seattle includes complete days through 2024. The protocol pins the daily snapshots, including the Seattle cutoff, and all 16 dates. Dates were chosen after inspecting availability. Each series has four disjoint 28-day horizons. Later training can include earlier evaluation dates once observed.

Each validation block uses 728 earlier observations, a one-day gap and the same 28-day horizon. Recent windows start 105, 70 and 35 days before the origin. Seasonal windows start 1,092, 728 and 364 days earlier. Spread windows start 1,183, 819 and 182 days earlier, matching the mean age of seasonal windows. All offsets are whole weeks. The fourth policy matches marginal month, weekday and lag-35 distributions using historical quartiles. It chose seasonal windows **16 times out of 16**, giving no evidence of an additional benefit from matching.

Each schedule compares calendar Ridge, histogram boosting and ExtraTrees on 84 validation days. The equal triple must beat the best single by more than .001 pooled RMSE and improve a majority of windows. The three schedules share three final refits per origin, for 432 validation fits and 48 refits. Summed fit process time was 71.52 seconds across two workers. All 16 exports were frozen before grading. Replaying all panels reproduced the same report hash.

| Source | Recent RMSE | Seasonal RMSE | Spread RMSE | Lag 35 | Lag 364 | Recent minus seasonal, paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Births | 805.67 | 695.97 | 831.85 | 1208.79 | 759.52 | +109.70 [51.81, 222.27] |
| Temperature | 2.6845 | 2.6713 | 2.8797 | 3.7889 | 4.1741 | +0.0133 [0, 0.0417] |
| Electricity | 94.87 | 96.22 | 93.00 | 120.55 | 77.85 | −1.35 [−13.73, 8.54] |
| Bridge | 593.93 | 611.13 | 694.22 | 988.21 | 849.77 | −17.20 [−32.80, −0.79] |

Lower RMSE is better. Pool all 112 squared errors per series before taking the square root. The 2,000 paired resamples draw whole origins. Four origins with overlapping training history give limited evidence. These intervals describe sensitivity to the sampled periods. Promotion required positive lower bounds on two sources and no negative upper bounds. Both primary comparisons failed. The seasonal choice won all four birth windows and lost three bridge windows with one tie.

**Validation accuracy and selection quality diverged.** On the bridge, the mean absolute gap between the chosen validation RMSE and the subsequent RMSE fell from 140.98 to 113.85. The selected forecasts nevertheless got worse. The electricity gap fell from 51.89 to 42.11 with a similar deterioration. Monitor both outcomes.

## C71 · Can the annual forecast help after fitting?

This [exploratory follow-up](anchor-c71.json) reuses the C70 dates after seeing their results. In particular we knew the annual control was strong on electricity. Keep the recent model selection fixed. Predict the annual value plus a fraction of the difference from annual to model. Estimate the fraction on earlier validation dates by minimizing squared error. The numerator sums the product of observed and predicted deviations from annual. Divide by the sum of squared predicted deviations and clip to [0,1]. If the denominator vanishes, use the model. Missing annual values use the corresponding fit median.

| Source | Recent model | Annual | Equal average | Weight from recent | Weight from recent and seasonal |
|---|---:|---:|---:|---:|---:|
| Births | 805.67 | 759.52 | 738.64 | 723.46 | 823.82 |
| Temperature | 2.6845 | 4.1741 | 3.2635 | 2.7116 | 2.7030 |
| Electricity | 94.87 | 77.85 | 85.18 | 89.50 | 90.78 |
| Bridge | 593.93 | 849.77 | 664.01 | 585.28 | 587.54 |

Recent weights improved three point estimates. The paired intervals for gains were [−29.16, 390.42], [−0.084, 0], [0.27, 8.62] and [0.25, 18.32] in table order. More development windows hurt three point estimates relative to recent weighting. On electricity the recent procedure gave the model 70–100% weight, leaving a gap to the simpler annual forecast. All 16 choices used cached historical predictions with zero additional learner fits. These observations motivate fresh transfer tests. Keep the correction optional.

## C72 · Does the recent weight transfer?

**Keep it off by default.** We locked the [new sources, dates and test](anchor-c72.json) before fitting. The four series cover [Wikipedia log views](https://facebook.github.io/prophet/docs/quick_start.html), [SILSO daily sunspot numbers](https://www.sidc.be/index.php/SILSO/newdataset), [USGS mean discharge at station 01646500](https://waterdata.usgs.gov/monitoring-location/01646500/) and [Coin Metrics daily Bitcoin transaction counts](https://github.com/coinmetrics/data/blob/master/csv/btc.csv). The last task measures network activity. It gives no evidence about trading returns.

The original model panel, 28-day horizon and weight calculation were unchanged. We picked complete windows based on date availability. The three long sources use the C70 bridge dates. Each source uses a separate dataset from C70. Each series has four dependent forecast origins. Network and registered outcomes were masked while calculating the weights. We sealed all 16 prediction files before grading. The 480 learner fits took 69.84 summed fit process seconds. The comparator and correction shared every learner. [Frozen choices and sufficient statistics](transfer-c72/results.json)

| Series | Model RMSE | Recent weight | Equal average | Pooled weight | Model minus recent weight, paired 95% interval | Wins / ties / losses |
|---|---:|---:|---:|---:|---:|---:|
| Wikipedia | .51722 | .52652 | .59665 | .52675 | −.00930 [−.06204, .04438] | 1 / 2 / 1 |
| Sunspots | 46.516 | 46.516 | 42.083 | 46.516 | 0 [0, 0] | 0 / 4 / 0 |
| River | 7017.11 | 6616.52 | 6663.23 | 6126.56 | +400.59 [−940.22, 2602.33] | 2 / 1 / 1 |
| Bitcoin transactions | 79084.73 | 82394.81 | 100119.85 | 82845.34 | −3310.08 [−8563.09, −8.36] | 0 / 1 / 3 |

The predeclared test required positive lower bounds on two series with no negative upper bounds. Zero lower bounds were positive, and the Bitcoin upper bound was negative. The fitted coefficient kept the original forecast in eight windows. Of the eight changes, three helped and five hurt. In every sunspot window, the fitted model weight was 1 even though the equal blend had lower aggregate error. The bridge and electricity gains in C71 therefore give weak guidance about a new series. Comparing controls at deployment time remains important. Choosing the best column separately for each test series would use its outcomes.

## Reproduce the evidence

The first three commands use [C70 sums and receipts](origins-c70-results.json), [C71 cross products](anchor-c71-results.json) and [C72 transfer evidence](transfer-c72/results.json). They require no downloads. The next three rebuild forecasts on macOS from public data. A source change that affects a pinned daily snapshot stops the run. C71 verifies that the parent forecast hashes, choices, schedules and losses match the archive. Timings and local path hashes vary across new runs.

```bash
python -m benchmarks.system.origins_audit
python -m benchmarks.system.anchor_trial
python -m benchmarks.system.anchor_transfer
python -m benchmarks.system.origins_trial /tmp/superml-c70
python -m benchmarks.system.anchor_trial /tmp/superml-c70 /tmp/superml-c71
python -m benchmarks.system.anchor_transfer /tmp/superml-c72
python -m unittest benchmarks.system.tests.test_origins
```
