from pathlib import Path
import tempfile
import unittest
import numpy as np
from ml_system import panel


class PanelTest(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(period=2, cycle=2, lookback=8, horizon=3)
        self.series = [np.arange(30, dtype=float), np.sin(np.arange(32)), np.ones(29)]

    def test_features_do_not_see_future(self):
        prefix, actual = panel.cut(self.series, 3, 2)
        x, y = panel.examples(prefix, self.cfg, 4)
        np.testing.assert_array_equal(x[0], np.arange(13, 21))
        np.testing.assert_array_equal(y[0], [21, 22, 23])
        np.testing.assert_array_equal(actual[0], [24, 25, 26])
        self.series[0][24:] = 99999
        changed, _ = panel.cut(self.series, 3, 2)
        np.testing.assert_array_equal(y, panel.examples(changed, self.cfg, 4)[1])

    def test_errors(self):
        a = np.array([[1.,2.,3.],[3.,5.,4.]])
        b = a + np.array([[1.],[2.]])
        np.testing.assert_array_equal(panel.scaled_errors(a,b,np.array([1.,4.])), [1.,.5])
        np.testing.assert_array_equal(panel.scaled_errors(a,b,np.array([0.,4.])), [.5])
        np.testing.assert_array_equal(panel.scale(self.series[:1], 2), [2.])
        with self.assertRaises(ValueError):
            panel.scaled_errors(a,b,np.zeros(2))

    def test_serving(self):
        x,y = panel.examples(self.series, self.cfg, 10)
        estimators = {m:panel.train(m,x,y,1) for m in panel.MODELS}
        preds = panel.predict(estimators, x, self.cfg)
        np.testing.assert_array_equal(preds['period'][0], [25.,26.,25.])
        for forecast in preds.values():
            self.assertTrue(np.all(forecast[-1] == 1.))
        bundle = dict(models=estimators, cfg=self.cfg, selected='pair')
        np.testing.assert_allclose(panel.forecast(bundle, x[:1]), preds['pair'][:1])
        np.testing.assert_allclose(panel.forecast(bundle, x*2+10), 2*preds['pair']+10, atol=1e-8)

    def test_no_interior_missing_or_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'data.csv'
            for bad in ['a,1,,3', 'a,1,2,3\na,1,2,3', 'b,1,nan,4']:
                path.write_text('id,1,2,3\n'+bad)
                with self.assertRaises(ValueError):
                    panel.load(path)
