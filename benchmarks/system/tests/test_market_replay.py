import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from benchmarks.system.kalshi_binary_collection import schedule
from benchmarks.system.kalshi_binary_eval import historical_quotes, probability_losses
from benchmarks.system.market_spot_replay import execution_marks, first_print, past_features, simulated


class MarketReplayTests(unittest.TestCase):
    def test_features_do_not_change_when_future_bars_change(self):
        bars = pd.DataFrame({
            "close": np.arange(100, 120, dtype=float), "low": np.arange(99, 119, dtype=float),
            "high": np.arange(101, 121, dtype=float), "quote_volume": np.arange(20, dtype=float),
            "taker_buy_quote": np.arange(20, dtype=float)/2, "trades": np.ones(20),
        })
        revised = bars.copy()
        revised.loc[12:, ["close", "high", "quote_volume"]] *= 3
        for before, after in zip(past_features(bars, [2, 5]), past_features(revised, [2, 5])):
            assert_frame_equal(before.iloc[:12], after.iloc[:12])

    def test_entry_is_a_print_after_the_decision_and_wait_is_bounded(self):
        active = np.array([4, 8, 12])
        np.testing.assert_array_equal(first_print(active, np.array([3, 5, 14]), 2), [4, -1, -1])
        bars = pd.DataFrame({"open": np.arange(100, 113, dtype=float), "trades": np.isin(np.arange(13), active)})
        spec = {"execution_delay_seconds": [0, 1], "max_entry_wait_seconds": 1,
                "max_exit_wait_seconds": 1, "horizon_seconds": 3}
        marks = execution_marks(bars, np.array([3]), spec)
        self.assertAlmostEqual(marks["move_0"].iat[0], np.log(108 / 104) * 10_000)
        self.assertFalse(marks["entry_1"].iat[0])
        self.assertTrue(np.isnan(marks["move_1"].iat[0]))

    def test_unpriced_exit_is_not_imputed_and_cost_is_paid_twice(self):
        signals = np.array([True, True, False])
        entries = np.array([True, True, True])
        result = simulated(signals, entries, np.array([5., np.nan, 99.]), 2)
        self.assertEqual(result["round_trips"], 1)
        self.assertEqual(result["unpriced_exits"], 1)
        self.assertIsNone(result["net_bps_per_opportunity"])
        self.assertEqual(result["net_bps_per_resolved_round_trip"], 1)

    def test_prediction_market_quote_requires_exact_observable_minute_ends(self):
        candles = [{"end_period_ts": 60 * i, "volume": "50",
                    "yes_bid": {"close": ".45"}, "yes_ask": {"close": ".55"}} for i in (1, 2)]
        self.assertEqual(historical_quotes(candles, 0, 2)["midpoint"], .5)
        self.assertIsNone(historical_quotes(candles + [candles[-1]], 0, 2))
        self.assertIsNone(historical_quotes(candles[:-1], 0, 2))
        self.assertIsNone(historical_quotes([{**candles[0], "yes_bid": {"close": ".70"}}, candles[1]], 0, 2))

    def test_binary_market_probability_losses_are_distinct(self):
        result = probability_losses(np.array([.6, .2]), np.array([1, 0]))
        np.testing.assert_allclose(result["brier"], [.16, .04])
        np.testing.assert_allclose(result["log_loss"], -np.log([.6, .8]))

    def test_kalshi_schedule_accounts_for_venue_timezone(self):
        spec = {"first_day": "2026-08-01", "days": 1, "utc_hours": [16]}
        self.assertEqual(list(schedule(spec)), [("KXBTC15M-26AUG011215-15", 1785600000)])
