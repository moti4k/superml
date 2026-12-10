"""Verify position pooling and the scope of the expression ranking metric."""

import unittest

import numpy as np

from ml_system.campaign.expression_windows import aucs, features


class ExpressionWindowTests(unittest.TestCase):
    def test_summaries_keep_all_raw_bins_and_ignore_window_orientation(self):
        windows = {"center": [45, 55], "inner": [[35, 45], [55, 65]], "outer": [[0, 35], [65, 100]]}
        counts = np.arange(100, dtype=np.float32)[None, :, None]
        raw = features(counts, windows, "raw")
        summary = features(counts, windows, "summary")
        reversed_summary = features(counts[:, ::-1], windows, "summary")
        self.assertEqual(summary.shape, (1, 103))
        np.testing.assert_array_equal(summary[:, :100], raw)
        np.testing.assert_allclose(summary[:, 100:], reversed_summary[:, 100:], rtol=1e-6)

    def test_auc_gives_ties_half_credit_and_leaves_single_class_undefined(self):
        scores = {"tied": np.ones(4), "ranked": np.array([0, .1, .9, 1])}
        self.assertEqual(aucs(np.array([0, 0, 1, 1]), scores), {"tied": .5, "ranked": 1.0})
        self.assertEqual(aucs(np.zeros(4), scores), {"tied": None, "ranked": None})
