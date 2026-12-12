import unittest

import numpy as np
import pandas as pd

from ml_system import cross_market as m


class CrossTests(unittest.TestCase):
    def test_alignment_and_future(self):
        quote = pd.Series(np.exp(np.arange(100)/10000), index=np.arange(100)*12_000_000)
        past, y = m.realized(quote)
        self.assertAlmostEqual(past.rv15.iloc[81], np.sqrt(5))
        self.assertAlmostEqual(y.iloc[81], np.sqrt(5))
        changed = quote.copy()
        changed.iloc[82:] = 32.
        revised, outcome = m.realized(changed)
        pd.testing.assert_frame_equal(revised.iloc[:82], past.iloc[:82])
        self.assertGreater(outcome.iloc[81], y.iloc[81])
        self.assertTrue(y.iloc[-5:].isna().all())
        with self.assertRaises(ValueError):
            m.aligned(revised.iloc[1:],past)
        with self.assertRaises(ValueError):
            m.realized(quote.drop(index=quote.index[4]))

    def test_no_return_carries_over_missing_tick(self):
        x = pd.Series(np.ones(100),index=np.arange(100)*12_000_000)
        x.iloc[80] = np.nan
        past,y = m.realized(x)
        self.assertTrue(np.isnan(y.iloc[75]))
        self.assertTrue(np.isnan(past.rv1.iloc[85]))
        self.assertEqual(past.rv1.iloc[86],0.)
