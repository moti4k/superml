# Which forecasting ideas transferred?

[C76–C79 measurements and commands](../system/TEMPORAL.md) · [Source index](temporal-sources.json) · [Measured cards](reports/context-c79.json)

This review records 21 paper leads, 14 versioned repository files, seven Kaggle notebook snapshots and four documentation references. The repository records include paths, commits and content digests. The notebook digests identify the inspected versions in the existing archive. Cell and line numbers start at one. Some papers were screened at abstract level. A record is not a claim that the paper was fully reproduced. Most sources propose a mechanism that we changed to suit local inputs.

## Forecast the horizon the user actually needs

1. **Establish the clock and the loss.** Determine whether a forecast row must be produced before the whole horizon or whether new data arrive between steps. Compare with carry-forward, lagged seasonal repetition and a direct linear projection. Keep the date of the last available outcome and the forecast origin separate. In a panel, apply a common cutoff when the series interact. [GIFT-Eval](https://arxiv.org/abs/2410.10393v2) motivates reporting across multiple frequencies and horizons. [M4 evaluation code](https://github.com/Mcompetitions/M4-methods/blob/6c1067e5a57161249b17289a565178dc7a3fb3ca/Benchmarks%20and%20Evaluation.R#L24-L35)
2. **Remove a plausible level and learn the residual.** [NLinear](https://github.com/cure-lab/LTSF-Linear/blob/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6/models/NLinear.py#L28-L40) subtracts the last observation. In C77 a standardized ridge with that reference beat persistence on Weekly, but missed the daily profile in Hourly. C78 used the preceding day's shape at the forecasted hour. Calendar indices alone cannot express how that shape changed. The [ES-RNN paper](https://www.sciencedirect.com/science/article/abs/pii/S0169207019301153) offers a related decomposition idea. Our tree model uses neither ES smoothing nor an RNN.
3. **Test which information to share.** [Locality and globality](https://arxiv.org/abs/2008.00444v3) frames the comparison between individual and pooled models. C77 capped training origins per series and learned one mapping per frequency. Without a local-model ablation, its result says nothing about pooling in isolation. [PatchTST](https://arxiv.org/abs/2211.14730v2) uses local patches. [N-HiTS](https://arxiv.org/abs/2201.12886v6) pools on different scales and interpolates. A multiscale linear view did not improve over direct ridge in C77. A full neural comparison with equal context and budget remains open.
4. **Separate horizon strategy from the learner.** The [M5 archive](https://github.com/Mcompetitions/M5-methods) contains a winner's preprocessing, direct, recursive and final ensemble notebooks. The recursive prediction notebook updates the next features with its own sales forecasts. Final averaging follows an ID join. C77 changed only the rollout and mixture within normalized linear models. The pair was weaker on average in each subset. There is no basis to discard the original tree strategy for hierarchical sales. [Six ranked M5 solutions](M5-NOTEBOOK-AUDIT.md) · [Forecast combination risk](https://arxiv.org/abs/1505.00475)
5. **Add uncertainty only when testable.** [M5 uncertainty notebook](https://www.kaggle.com/code/allunia/m5-sales-uncertainty-prediction) illustrates aggregation and quantiles. Before adapting intervals, freeze a nominal coverage and measure both coverage and width per horizon and regime. Update only after the outcome matures. [Adaptive conformal inference](https://arxiv.org/abs/2106.00170v3) and [time-local regret](https://arxiv.org/abs/2208.08401v3) motivate that distinction. No conformal guarantee was tested here.
6. **Keep pretrained models separate.** A useful [Chronos-2](https://arxiv.org/abs/2510.15821v1) test would align covariates and group membership, freeze inference settings and compare to matched anchors. The [attention mask implementation](https://github.com/amazon-science/chronos-forecasting/blob/1a7d34998c115116fd8aafb91e40741f1a07b709/src/chronos/chronos2/model.py#L117-L125) makes group definitions material. Do not mix series with incompatible cutoffs. Prefer a period collected after training. No foundation model was run here.

## Separate risk, direction and execution

| Question | Evidence and possible failure | Matched test |
|---|---|---|
| Can displayed quantity improve price prediction? | [Gould and Bonart](https://arxiv.org/abs/1512.03492v1) study the next move across Nasdaq stocks. Our clock uses fixed seconds. | Add depth and imbalance snapshots to prices on the same eligible rows. Positive in C76 and C79. |
| Is the flow of changes informative after queue size? | [Cont et al.](https://arxiv.org/abs/1011.6402v3) study contemporaneous impact. Net changes at L1 omit the event identity and deeper levels. | Add signed best-level changes from trailing 1, 5, 15 and 60 s. No stable two-second incremental gain in C76. |
| Does the peer lead? | [Cross-impact](https://arxiv.org/abs/2112.13213v4) separates current impact and lagged predictability. [Bitcoin fragmentation](https://arxiv.org/abs/2108.09750v1) studies venues. A [crypto notebook](https://www.kaggle.com/code/cstein06/tutorial-to-the-g-research-crypto-competition) shows why the time window matters. | C79 tested a second asset, same venue, on a shared receipt clock. No general two-asset pass. |
| Are the errors transferable? | [Universal price formation](https://arxiv.org/abs/1803.06917v1) and [feature importance stability](https://arxiv.org/abs/2602.00776v1) motivate tests beyond one asset. | Hold out an entire venue or tick regime. C79 held out dates, not instruments. |
| Can risk be predicted better than persistence? | [Corsi's HAR-RV](https://doi.org/10.1093/jjfinec/nbp001) motivates several history lengths. [Optiver's financial concepts notebook](https://www.kaggle.com/code/jiashenliu/introduction-to-financial-concepts-and-data) includes weighted quotes and a past volatility control. | C79 compared against the last minute on aligned non-overlapping intervals. Adding history and the own book helped both assets. Minute windows and midpoint inputs are adaptations. |
| Can the forecast pay for two crossings? | [LOBFrame](https://arxiv.org/abs/2403.09267v4) distinguishes classification from the ability to complete a trade. [HftBacktest](https://hftbacktest.readthedocs.io/en/latest/order_fill.html) details replay limits. | Replay both legs after delay. Include fees, spread, quantity checks and unresolved exposure. The C79 BTC probe lost after modeled costs. |
| Does passive entry solve the cost problem? | The [maker study](https://arxiv.org/abs/2502.18625v2) links fills to subsequent returns. A fill can concentrate unfavorable price paths. | Require order updates, trade prints, matching and cancellation semantics, queue assumptions and inventory. No maker claim is allowed by the L1 experiment. |

The [two Optiver graph reviews](optiver-c37-ranked-graphs.json) include multiple ranks and identify their data dependencies. Relative auction features and cross-sectional constraints require simultaneous observations of the relevant universe. The [Jane Street interface example](https://www.kaggle.com/code/ryanholbrook/jane-street-rmf-demo-submission) passes lags explicitly. The [author's recurrent solution](https://github.com/evgeniavolkova/kagglejanestreet/blob/8598feb3ae28e470d1ed65661261f6f035a6e002/solution.md#L74-L82) reports updating after targets become available. Treating every historical outcome as available at its decision time would invalidate that transfer.

## Reusable diagnostic for binary outcomes

For a fixed side and completed quantity q, define model probability p, decision ask a, achieved average execution price f and payout y in units of one. Decompose the net result as

```text
q × (p − a) + q × (a − f) + q × (y − p) − fees
expected edge + execution difference + forecast error − fees
```

Compute the terms on exactly the same completed quantities. Keep cancelled requests, partial quantities and unresolved exposure in separate ledgers. Reconcile this decomposition to the cash ledger. A higher average gain per execution can coincide with lower gain per day if fills become rare. For paired contracts track the residual unmatched side separately. Include all opportunities, the largest contributor's share, performance without the best three markets and a stay-flat option.

Keep probability quality on the full eligible population separate from quantity-weighted calibration on executed trades. Compare with the contemporaneous market midpoint, proper scores and a recalibrator fitted on previously settled events. [Proper scoring rules](https://doi.org/10.1198/016214506000001437) · [Kalshi candle fields](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks) · [Polymarket order semantics](https://docs.polymarket.com/concepts/order-lifecycle) · [Earlier C39 calibration](../system/MARKET-REPLAY.md). C76 and C79 measure continuous prices, without binary settlement.

The [offline ledger checker](../../ml_system/binary_ledger.py) applies the identity above to a supplied, already settled buy-and-hold ledger. Run `python -m ml_system.binary_ledger ledger.csv` with these columns.

```csv
market,id,side,decision_us,close_us,outcome_us,fill_us,p_yes,mid_yes,yes_won,ask,requested,filled,price,fee,net_cash
demo,a,yes,1000000,5000000,6000000,2000000,0.8,0.6,1,0.65,10,5,0.7,0.01,1.49
demo,b,no,2000000,5000000,6000000,3000000,0.7,0.65,1,0.34,3,3,0.3,0.02,-0.92
demo2,c,yes,1000000,6000000,7000000,,0.6,0.5,0,0.53,4,0,,0,0
```

These rows are synthetic. Expect +0.57 in total, one partial, one missed order and two residual units. Each opportunity has a unique ID, including decisions with zero requested quantity. Supply the decision ask and achieved VWAP for the chosen side, YES probabilities and settlement, final fill and settlement availability times in UTC microseconds, fees and net cash after settlement. Use a single currency and unit payout. Blank fill time and price mean zero executed. Group hedges by market. The check rejects an inconsistent settlement, overfill, late fill, duplicate ID or net cash mismatch. It does not reconstruct missing trades, validate forecast creation times, or support pre-settlement sales, cancellations with unknown fills or void outcomes. Daily means include observed decision days only.

## What to try next

- **Regime transfer.** Freeze C78 on a different hourly domain with hourly calendar, DST and missingness documented. Keep 48 h origins, compare local correction, weekly correction and an anchor. Report peak underprediction and tail errors alongside MASE.
- **Cost-aware opportunity prediction.** On an untouched order-event feed compare regression on directional price moves with separate fill and post-fill markout models. Use the same submission opportunities and costs. Freeze one policy before replay. Missing queue data means no fill-quality verdict.
- **Independent strategy families.** Cluster action overlap, then test the best forecast, the most distinct specialist, and a fixed mixture after identical costs. Keep a log of all attempted variants. [Backtest overfitting](https://escholarship.org/uc/item/4w1110bb) is a reason to require a further temporal test after selecting a variant. No resampling procedure converts explored history into new markets.
