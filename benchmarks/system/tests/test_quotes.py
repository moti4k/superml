import unittest

import numpy as np
import pandas as pd

from ml_system import quote_features as f, quote_replay as r, quotes
from ml_system.sealed import read
from pathlib import Path


def spec():
    return read(Path(__file__).parents[1]/'quotes-c76.json')


def tape():
    t = np.arange(201)*f.SECOND
    mid = 100+np.sin(t/f.SECOND)
    return pd.DataFrame(dict(timestamp=t, local_timestamp=t+10000,
                             bid_price=mid-.01, ask_price=mid+.01, bid_amount=2., ask_amount=1.))


class QuoteTests(unittest.TestCase):
    def test_prefix_and_receipt(self):
        q = tape()
        at = np.array([100*f.SECOND])
        x = f.features(q, at, 2000)
        q.loc[100:, 'ask_amount'] *= 10
        pd.testing.assert_frame_equal(x, f.features(q, at, 2000))
        pd.testing.assert_frame_equal(x, f.features(q.iloc[:100], at, 2000))
        self.assertAlmostEqual(x.imbalance.iloc[0], 1/3)
        self.assertEqual(f.snapshot(q, 'timestamp', at, 2000)[0,3], 10)
        self.assertEqual(f.snapshot(q, 'local_timestamp', at, 2000)[0,3], 1)
        self.assertTrue(f.features(q, at, 500).isna().all().all())

    def test_ofi_price_change_and_cancellation(self):
        a = np.array
        result = f.event_flow(a([9.,9.,10.,9.]), a([11.,11.,12.,11.]),
                              a([1.,2.,3.,1.]), a([4.,3.,4.,5.]))
        np.testing.assert_array_equal(result, [2,6,-8])

    def test_cost_and_missing_exit(self):
        y = f.outcomes(tape(), np.array([99*f.SECOND]), spec())
        y['0_0_bid_price'], y['0_0_ask_price'] = 99., 101.
        y['50_0_ask_price'], y['50_2_bid_price'] = 101., 103.
        def evaluate():
            return r.account(y, np.array([300.]), np.array([200.]), 2, 50, 1, 2, .5)
        score = evaluate()
        self.assertAlmostEqual(score['net_bps'], 200-4.08)
        self.assertAlmostEqual(sum(score['resolved_attribution_bps'].values()), score['net_bps'])
        y['50_2_bid_amount'] = .5
        self.assertIsNone(evaluate()['net_bps'])
        self.assertEqual(evaluate()['unpriced_exit'], 1)
        y['50_0_ask_amount'] = .5
        self.assertEqual(evaluate()['net_bps'], 0.)
        self.assertEqual(evaluate()['insufficient_entry'], 1)
        y['50_0_ask_price'] = np.nan
        self.assertIsNone(evaluate()['net_bps'])

    def test_short(self):
        y = f.outcomes(tape(), np.array([99*f.SECOND]), spec())
        y['0_0_bid_price'], y['0_0_ask_price'] = 99., 101.
        y['50_0_bid_price'], y['50_2_ask_price'] = 99., 96.
        a = r.account(y, np.array([-300.]), np.array([200.]), 2, 50, 1, 2, .5)
        self.assertAlmostEqual(a['net_bps'], 300-3.90)
        self.assertEqual(a['longs'], 0)

    def test_invalid_inputs(self):
        s = spec()
        f.validate(s)
        for changes in (dict(step_s=10), dict(days=s['days'][::-1]), dict(quantities={'X':np.inf})):
            with self.assertRaises(ValueError):
                f.validate({**s, **changes})
        for field in ('ask_price', 'bid_amount', 'local_timestamp', 'timestamp'):
            q = tape()
            q.loc[10,field] = 0
            with self.assertRaises(ValueError):
                f.check(q)

    def test_cash_on_adverse_delay(self):
        def panel(net):
            return {'signal':dict(rows=3, complete=True, net_bps=net)}
        d = dict(main=panel(2.), stress=panel(-1.), forecast={'signal':dict(rows=3, sse=1.)})
        self.assertEqual(r.choose([d]*4, ['signal'])['policy'], 'cash')
        d['stress'] = panel(.1)
        self.assertEqual(r.choose([d]*4, ['signal'])['policy'], 'signal')

    def test_predict_prefix(self):
        q = tape()
        at = np.arange(61, 190)*f.SECOND
        x, y = f.features(q, at, 2000), f.outcomes(q, at, spec())
        models = {n:quotes.train(x.iloc[:90], y.iloc[:90], 2, n, spec()) for n in quotes.COLUMNS}
        pred = quotes.predict(models, x)
        pd.testing.assert_frame_equal(pred.iloc[-1:], quotes.predict(models, x.iloc[-1:]), atol=1e-10)
        with self.assertRaises(ValueError):
            quotes.train(x, y.iloc[::-1], 2, 'queue', spec())
        with self.assertRaises(ValueError):
            r.forecast_scores(y.iloc[::-1], pred, 2, 50)
