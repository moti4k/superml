# C39 Market evaluation

The market track uses the same contract, time split, fit budget, sealed predictions and exact export check as the general SuperML workflow. Its graders score forecasts and hypothetical execution separately. All experiments here use public historical data.

| Task | Forecast control | Economic or operational check |
| --- | --- | --- |
| Spot crypto | Zero return and a price-only model | Held-day results after modeled delay and costs, including unpriced exits |
| Binary markets | Contemporaneous market midpoint | Log loss and Brier before resolution. Execution would require quantity, side, spread, venue payout and cash accounting |
| Order-book HFT | Quote or imbalance control on the same book events | Replay from receipt-time events with gaps, depth, queue assumptions, slippage and size sensitivity |
| Memecoin universe | Liquid-token and no-trade controls | Point-in-time listings and delistings, liquidity strata, executable size and market lifecycle |

C39 evaluated the first two rows. [C76 and C79](TEMPORAL.md) later measured L1 queue features and delayed taker scenarios. Passive fills and market impact remain unverified. DOGE is a liquid single-token stress case. It does not evaluate a point-in-time memecoin universe.

## Crypto spot

The [protocol](market-spot-protocol-c39.json) preserves 24 full UTC days per instrument. The [source manifest](market-spot-sources-c39.json) pins 48 Binance BTCUSDT and DOGEUSDT one-second archives and their SHA256. [Binance public data](https://github.com/binance/binance-public-data/blob/master/README.md)

A decision uses closed bars and 5, 15 and 60 second feature windows. The target is the log return between the next open and the open 15 seconds later. Each arm uses three chronological development folds and the same fit cap. Held scores use 17,262 rows per arm on November 19–24, 2025. All 28 completed fits were run with the grading data and network denied. Forecast and replay use the same held IDs.

| Asset and features | Zero forecast RMSE, bps | Model RMSE, bps | Completed proxy round trips | Gross bps per trip | Net bps per trip |
| --- | ---: | ---: | ---: | ---: | ---: |
| BTC price | 5.06830 | 5.04297 | 75 | +2.510 | −1.490 |
| BTC price and trade flow | 5.06830 | 5.03869 | 97 | +3.291 | −0.709 |
| DOGE price | 7.66919 | 7.67210 | 681 | −0.074 | −4.074 |
| DOGE price and trade flow | 7.66919 | 7.67706 | 710 | +0.206 | −3.794 |

The registered headline uses one second of additional delay, a 1 bp forecast threshold and 2 bps of assumed one-way cost. Prices proxy the first active bar open within each wait window. The DOGE arms have one and two unpriced exits respectively. The grader leaves full-opportunity net undefined for those arms. BTC trade-flow MSE improves on all six days. DOGE trade-flow MSE worsens on all six days. The report retains all 36 fixed delay, threshold and cost combinations per arm without adapting them to the outcome. [Spot report](market-spot-result-c39.json)

These timestamps and prices come from one-second trade bars. Queue priority, book depth, matching, realized fees, available size and price impact remain unmeasured.

## Kalshi probability calibration

The [protocol](kalshi-binary-protocol-c39.json) fixes six scheduled KXBTC15M contracts per UTC day and observes each five minutes after the open. It preserves current and opening-minute quote features and verifies terminal settlement separately. The [source manifest](kalshi-binary-sources-c39.json) pins the public market and candle files. Four of 144 scheduled markets were unavailable with HTTP 404. The matched held panel has 35 markets on August 2–7, 2026. [Historic markets API](https://docs.kalshi.com/api-reference/historical/get-historical-markets) · [Candles API](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks)

| Probability source | Log loss | Brier |
| --- | ---: | ---: |
| Market midpoint | 0.59292 | 0.20130 |
| Logistic recalibration | 0.58517 | 0.19977 |
| Same learner with spread, momentum, volume and opening quote | 0.59392 | 0.20344 |

Recalibration improved three of six held days. Context worsened both aggregate scores versus the midpoint. With 35 contracts this is a small calibration check. The grader gives no PnL estimate. A Polymarket metadata request succeeded; the attempted matching CLOB price-history query returned 403, so there is no matched Polymarket probability result here. [Kalshi report](kalshi-binary-result-c39.json)

## Reproduction

Use an environment with the [workflow dependencies](../../ml_system/requirements.txt) and run from the repository root. Set `ROOT` to an absolute, empty directory. This example uses the macOS isolation backend. On Linux use the Bubblewrap backend with `--isolation linux`.

Download the spot URLs listed in the source manifest, preserving each manifest key as its filename under `$ROOT/spot-raw`. The preparer verifies each archive before use.

```bash
spot=benchmarks/system/market-spot-protocol-c39.json
spot_sources=benchmarks/system/market-spot-sources-c39.json
binary=benchmarks/system/kalshi-binary-protocol-c39.json

python -m benchmarks.system.market_spot_replay "$spot" prepare \
  "$spot_sources" "$ROOT/spot-raw" "$ROOT/spot-prepared"
python -m benchmarks.system.kalshi_binary_collection "$binary" "$ROOT/kalshi-raw"
cmp benchmarks/system/kalshi-binary-sources-c39.json "$ROOT/kalshi-raw/sources.json"
python -m benchmarks.system.kalshi_binary_eval "$binary" prepare \
  "$ROOT/kalshi-raw" "$ROOT/kalshi-prepared"
```

Archive API responses can change. If the manifest differs, preserve the new version and treat its evaluation as a separate acquisition. In Bash run the four spot contracts and two binary contracts as follows.

```bash
spot_hidden=()
for file in "$ROOT"/spot-raw/*.zip "$ROOT"/spot-prepared/*-marks.parquet; do
  spot_hidden+=(--hide-held-copy "$file")
done
for asset in BTCUSDT DOGEUSDT; do
  other=BTCUSDT
  if [[ $asset == BTCUSDT ]]; then other=DOGEUSDT; fi
  for arm in price trade-flow; do
    python -m ml_system.workflow "$ROOT/spot-runs/$asset-$arm" \
      --isolation macos --contract "$ROOT/spot-prepared/$asset-$arm.json" \
      --csv "$ROOT/spot-prepared/$asset.csv" "${spot_hidden[@]}" \
      --hide-held-copy "$ROOT/spot-prepared/$other.csv"
  done
done
kalshi_hidden=()
for file in "$ROOT"/kalshi-raw/*-market.json; do
  kalshi_hidden+=(--hide-held-copy "$file")
done
for arm in calibration context; do
  python -m ml_system.workflow "$ROOT/kalshi-runs/$arm" \
    --isolation macos --contract "$ROOT/kalshi-prepared/$arm.json" \
    --csv "$ROOT/kalshi-prepared/panel.csv" "${kalshi_hidden[@]}"
done
python -m benchmarks.system.market_spot_replay "$spot" grade \
  "$ROOT/spot-prepared" "$ROOT/spot-runs" "$ROOT/spot-result.json"
python -m benchmarks.system.kalshi_binary_eval "$binary" grade \
  "$ROOT/kalshi-prepared" "$ROOT/kalshi-runs" "$ROOT/kalshi-result.json"
```
