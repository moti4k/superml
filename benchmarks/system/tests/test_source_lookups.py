import unittest

import numpy as np
import pandas as pd

from ml_system.source_lookups import SourceLookups


class SourceLookupTest(unittest.TestCase):
    def test_source_rates_and_density_have_distinct_controls(self):
        source = pd.DataFrame({"value": [7, 7, 8, 8, 9], "category": ["a", "a", "b", "b", "c"]})
        target = np.array([1, 1, 0, 0, 1])
        new = pd.DataFrame({"value": [7, 8, 9, 0, None], "category": ["a", "b", "c", "z", None]},
                           index=[29, 13, 30, 42, 75])
        kwargs = {"smoothing": 2, "min_support": 2}
        counts = SourceLookups.fit(source).transform(new)
        rates = SourceLookups.fit(source, target, **kwargs).transform(new)
        permuted = SourceLookups.fit(source, target[::-1], **kwargs).transform(new)
        pd.testing.assert_series_equal(counts["source_count_0"], rates["source_count_0"])
        pd.testing.assert_series_equal(counts["source_count_1"], permuted["source_count_1"])
        np.testing.assert_allclose(rates["source_rate_0"], [.8, .3, .6, .6, .6])
        np.testing.assert_allclose(rates["source_count_0"], np.log1p([2, 2, 1, 0, 0]))
        self.assertNotEqual(rates.loc[29, "source_rate_1"], permuted.loc[29, "source_rate_1"])
        pd.testing.assert_frame_equal(rates[new.columns], new)
        self.assertEqual(list(rates.index), list(new.index))

    def test_mismatched_labels_or_schema_fails(self):
        source = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        with self.assertRaises(ValueError):
            SourceLookups.fit(source, [0, 0])
        with self.assertRaises(ValueError):
            SourceLookups.fit(source).transform(source[["b", "a"]])
        collision = pd.DataFrame({"source_count_0": [1, 2]})
        with self.assertRaises(ValueError):
            SourceLookups.fit(collision).transform(collision)
