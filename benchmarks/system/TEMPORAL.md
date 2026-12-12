# From temporal forecasts to executable tests

The strongest new result is a **48-hour forecast conditioned on the previous day and week**. Across two transformer datasets the selected models reduced mean scaled error from 1.0117 to 0.8741. On futures, queue information improved short-term forecasts but did not justify crossing the book at the registered costs. This is offline historical research. The modules have no broker credentials, account access, or order submission path.

[Contracts and measured effects](temporal-results.json) · [Per-series errors](temporal-results.errors.json.gz) · [Paired checks](temporal_audit.py) · [Paper and source notes](../campaign/temporal-sources.json) · [Indexed comparisons](../campaign/reports/context-c79.json)

## Reproduce the four studies

Run from the root of SuperML with Python 3.12, [pinned packages](../../ml_system/requirements.txt), curl and bsdtar with RAR support. The tested host used macOS sandbox-exec. On Linux the runner requires Bubblewrap and network namespace support. That backend has not been tested for these trials.

```bash
python -m benchmarks.system.temporal_suite /tmp/superml-time --download
python -m benchmarks.system.temporal_suite /tmp/superml-time
python -m ml_system.campaign.trial_lookup --verify
python -m unittest benchmarks.system.tests.test_panel benchmarks.system.tests.test_hourly \
  benchmarks.system.tests.test_quotes benchmarks.system.tests.test_cross_market \
  benchmarks.campaign.tests.test_temporal_cards
```

The first command acquires the public archives, checks SHA256, runs 196 model fits with separate budgets, restores the exports, compares results with the stored measurements and replays example predictions. The second uses cached fits. A started attempt costs a slot even after interruption. Keep raw files and runs private. The source files and fitted joblib objects are outside the repository. Use a fresh directory for different data. Source changes, model drift, contract drift, or mismatched IDs invalidate a replay. Numeric or serialization changes across library versions or hardware can also fail an exact check.

The [suite](temporal_suite.py) uses the [M4 archive](https://github.com/Mcompetitions/M4-methods/tree/6c1067e5a57161249b17289a565178dc7a3fb3ca), [ETT-small](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small) and public first-of-month [Tardis quotes](https://docs.tardis.dev/downloadable-csv-files). A mismatched download fails closed. For an offline run prepopulate `raw` with the files listed under `receipt.inputs` and both submission-118 files. The archive is used for comparison after scoring.

```mermaid
flowchart LR
    A[Ordered histories + contract] --> B[Fit prefixes and matured targets]
    A --> C[Hidden outcomes]
    B --> D[Temporal validation and fixed controls]
    D --> E[Freeze choice and refit]
    E --> F[Verify export in second process]
    F --> G[Grade matched observations]
    C --> G
    G --> H[Paired blocks and costs]
    H --> I[Searchable comparison cards]
```

The trainer and export checker are denied network, registered source files and private targets. The runner assumes trusted code. It does not defend against malicious code reconstructing labels from a later lagged input. Time-aware inputs are built with strictly trailing windows. Earlier observed prices and prior completed ETT windows can be seen at subsequent decisions. The models do not update on the held windows. These are historical simulations. A rerun verifies reproducibility and creates no additional independent test.

## Use it on another task

| Available data | Start with | What to verify |
|---|---|---|
| One daily series | [Direct forecast](ORIGINS.md) | Explicit date gaps, release calendar, lag 35 and lag 364 controls |
| Multiple regular histories | [Panel contract](panel-c77.json) and `ml_system.panel` | End all series at a common information cutoff. For a retrospective benchmark preserve each series' published split |
| Hourly series with daily and weekly shape | [Hourly model](../../ml_system/hourly.py) | Compare day, week, conditional correction and both scales on separate origins |
| Best bid, ask and size with two clocks | [Quote contract](quotes-c76.json) and `ml_system.quotes` | Same local decision grid, benchmark the signal and the ability to cross separately |
| Two synchronized feeds | [Cross-market contract](cross-c79.json) | Missing peer data must disable the decision. Measure volatility and direction separately |
| Binary prediction markets | [Kalshi probability evaluation](MARKET-REPLAY.md) | Score the contemporaneous market probability and delayed settlement first. A linear futures return is not a binary payout |

```bash
# From the reproduced suite, or another run you trust
p=/tmp/superml-time
python -m ml_system.time_predict "$p/C78" Hourly "$p/raw/Hourly-train.csv" > forecast.csv
python -m ml_system.time_predict "$p/C79" BTCUSDT-risk "$p/raw/2025-05-01-BTCUSDT.csv.gz" \
  --peer "$p/raw/2025-05-01-ETHUSDT.csv.gz" --cutoff-us 1746059400000000
python -m ml_system.panel run /tmp/new-panel --raw /path/to/your/panel --contract panel.json
python -m ml_system.quotes run /tmp/new-books --raw /path/to/your/quotes --contract quotes.json
```

Only load joblib archives from a trusted source. `time_predict` needs no evaluation labels. It outputs forecasts, never trade orders. Panel inputs are CSV rows with an ID then regularly spaced numeric observations from oldest to newest. A header is required. Allow trailing padding only. Retraining uses one `GROUP-train.csv` and `GROUP-test.csv` per configured group, with identical ID sets. Include exactly one test horizon for grading and enough history for the lookback plus all validation horizons and one training horizon. The hourly model consumes 336 previous values and outputs 48, in the same units. The C78 runner uses fixed benchmark file names. Its `design`, `fit` and `forecast` functions also accept numeric arrays.

Quotes use `YYYY-MM-DD-SYMBOL.csv.gz` and the eight [Tardis fields](https://docs.tardis.dev/downloadable-csv-files/data-types) for exchange, symbol, UTC exchange and receipt times in microseconds, best prices and positive amounts. Reject out-of-order clocks, crossed books, and negative apparent delays. Equal timestamps preserve file order. Supply one session through the requested decision time. The CLI uses the frozen grid, emits a missing forecast on an invalid observation, and requires a complete trailing minute grid for risk. Its Python implementation is for offline replay. No production throughput or submillisecond execution claim is made.

## C77 and C78 · M4 and transformer loads

Each series contributes its mean absolute error divided by its training seasonal-difference scale. The [M4 definition](https://github.com/Mcompetitions/M4-methods/blob/6c1067e5a57161249b17289a565178dc7a3fb3ca/Benchmarks%20and%20Evaluation.R#L24-L35) uses periods 24, 1 and 1 on these groups. Lower is better. The original C77 search compared persistence, seasonal repeats, direct and one-step ridge, multi-resolution moments, trees and equal mixtures. Each fold hides a full horizon. One constant daily training prefix had an undefined MASE at each of the three validation cutoffs. The same row mask applies to all arms. All 5,000 final series were scored.

| Series | Count | Horizon | Seasonal | Direct ridge | Direct/recursive mean | C77 selected | C78 selected | Archived #118 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hourly | 414 | 48 | 1.1932 | 1.3278 | 1.4110 | 1.1932 | **0.7804** | 0.8930 |
| Weekly | 359 | 13 | 2.7773 | 2.4850 | 2.4941 | 2.4850 | — | **2.3559** |
| Daily | 4,227 | 14 | 3.2784 | **3.1551** | 3.1736 | 3.2784 | — | 3.4463 |

The **Daily** selection kept persistence and missed a gain from direct ridge. The validation distribution differed sharply from the final window. Reporting the best post hoc arm as the selected model would hide this failure. On **Weekly**, the selected model lost to #118 on mean error even though it won on 193 of 359 series. The pair worsened mean MASE against direct on every frequency.

The [hourly follow-up](hourly-c78.json) used the C77 outcome to pose a new question. Anchor on the last 24 h, then learn a correction per horizon with absolute-loss histogram boosting. Supply current and adjacent phase, drift in daily differences, and past daily shapes. Add aligned offsets from one and two weeks ago and test the difference. Direct weekly repetition alone scored 2.8672, the local correction 0.8554 and the weekly correction 0.7804. The gain over the local correction was 0.0750 [0.0425, 0.1065]. The follow-up beat [archived entry 118](https://github.com/Mcompetitions/M4-methods/tree/6c1067e5a57161249b17289a565178dc7a3fb3ca/Point%20Forecasts) on 274/414 series. It was designed after inspection. Neither this comparison nor Daily performance establishes an official rank on M4, which had other frequencies and an overall competition metric. The [winning approach](https://github.com/slaweks17/ES_RNN) combined exponential smoothing and recurrent models.

| Further test | Day repeat | Week repeat | Local correction | Weekly correction | Selected by previous windows |
|---|---:|---:|---:|---:|---:|
| ETTh1 | 0.9562 | 1.2112 | 0.8608 | 0.8496 | Weekly correction |
| ETTh2 | 1.0672 | 1.2372 | 0.8986 | 0.8947 | Local correction |

For ETT the same method used more rolling training windows per series to compensate for a smaller panel. Each file has seven channels. Fit once before the last 384 hours, then refresh histories at eight successive 48 h origins. Compare the selected recipe to daily repetition on time blocks pooled across both files. Seven of eight favored selection. The gain was 0.1376 [0.0670, 0.2063]. The incremental effect of the weekly inputs alone was uncertain for ETTh2. These are related datasets and a custom split.

## C76 and C79 · BTC and ETH futures

C76 used the first UTC day of each month from January 2024 to April 2025, separately per asset. Four initial dates, four expanding validation dates and eight held dates. C79 used those sixteen dates for development, reserving the last four for validation. It refit once and evaluated May–December 2025, one date per month. Across both studies the 48 distinct files contain **61,821,754** L1 updates. Do not double count the 32 reused files. The data are sparse calendar samples with reconstructed top levels. They cannot establish an all-day or all-regime result.

| Held RMSE, bps | Reference | Price only | With queues | Own incl. flow | With peer |
|---|---:|---:|---:|---:|---:|
| C76 BTC 2 s | 1.0169 | 1.0123 | 0.9828 | 0.9827 | — |
| C76 ETH 2 s | 1.4790 | 1.4750 | 1.4411 | 1.4414 | — |
| C79 BTC 2 s | 0.9059 | 0.8977 | 0.8714 | 0.8711 | 0.8701 |
| C79 ETH 2 s | 1.5522 | 1.5492 | 1.5185 | 1.5195 | 1.5179 |
| C79 BTC 1 min volatility | 2.8245 | — | — | 2.2852 | 2.2868 |
| C79 ETH 1 min volatility | 4.7868 | — | — | 3.8622 | 3.8577 |

Price controls include spread and age. The queue block adds relative size, log depth and lagged imbalance. These are bundle effects. Gains over price were positive on all eight dates for each asset in **each** sample, with ridge in C76 and histogram trees in C79. C76's delayed training target did not improve two-second midpoint RMSE. The effect of the other book on future returns was small and uncertain on BTC. Neither volatility gain from adding a peer had a positive lower bound. Reference forecasts are zero price change or the last minute's realized volatility. Risk uses the square root of the sum of five squared 12-second log changes in bps. Its trailing 1, 5 and 15 minute history and book features improved on persistence. This target does not predict direction.

### Why lower RMSE did not produce net profit

Take one decision every 12 seconds after warm-up. Mark inputs on the local receipt clock. Long and short trades cross opposite sides at entry and exit, using the last exchange update at or before arrival. The same delay applies to both legs. Use 0.001 BTC or 0.01 ETH. Require enough displayed size. Reject an undersized entry and report an unpriced exit separately. Missing exits prevent a full PnL statement. The test assumes unchanged historical liquidity and calibrated exchange and local clocks. Partial fills, response latency, deeper levels, funding, market impact and queue position are not measured.

The main trigger requires absolute forecast above the observed spread, a 0.5 bp buffer and two assumed 2 bp charges. **No main signals passed.** The extra C79 probe removes fees from the trigger but charges them to the resulting same intentions. These are sensitivity parameters, not a quoted exchange tariff. The selected BTC model generated 1,731 probe actions. Each was priced on both legs. At 50 ms the mean was +0.500 bp before fees and −3.500 after. At 300 ms it fell to +0.264 and −3.736. The break-even one-way charge at 50 ms was approximately 0.250 bp. For ETH, 3,820 intents at 50 ms included 58 rejected entries and 17 unpriced exits. The 3,745 resolved trades cannot establish total PnL.

The [cashflow check](temporal_audit.py) independently reconstructs entries and exits from the stored marks. The full local reports also separate expected move less observed spread, forecast error, repricing and fees. C76 uses 100 fits, C77 48, C78 24 and C79 24. Across all four runs the original fit subprocesses consumed about 131 seconds combined, excluding data preparation, grading, checks and repeat runs. Intervals use 4,000 paired bootstrap resamples of dates, ETT origins or M4 series. They do not correct for multiple comparisons, dependent origins, shared instruments or prior inspections.

## Follow the evidence

Read the [source review](../campaign/TEMPORAL-REVIEW.md) for precise transfer conditions and counterexamples. Run this query to see capability gates, code anchors, numerical comparisons and sources.

```bash
python -m ml_system.campaign.trial_lookup 'HFT order book execution slippage' \
  --available time-order --available receipt-clock --available order-book-events --available order-size
python -m ml_system.campaign.trial_lookup 'hourly forecasting weekly residual' \
  --available target-history --available time-order --available hourly-frequency --available multi-step-forecast
```
