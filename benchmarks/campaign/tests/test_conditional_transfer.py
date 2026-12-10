import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from benchmarks.campaign.conditional_transfer import delong_difference, fixed_rank, quarter
from ml_system.conditional_tables import ConditionalTables


class ConditionalTransferTests(unittest.TestCase):
    def test_tree_can_use_dependence_when_both_marginals_are_identical(self):
        frame = pd.DataFrame({"first": [0, 0, 1, 1] * 64, "second": ["a", "b", "a", "b"] * 64})
        labels = np.tile([0, 1, 1, 0], 64)
        tree = ConditionalTables(use_tree=True).fit(frame, labels)
        independent = ConditionalTables(use_tree=False).fit(frame, labels)
        np.testing.assert_allclose(independent.predict_proba(frame)[:, 1], 0.5)
        self.assertEqual(roc_auc_score(labels, tree.predict_proba(frame)[:, 1]), 1.0)

    def test_missing_and_unseen_values_have_distinct_codes_and_finite_forecasts(self):
        train = pd.DataFrame({"metric": [1.0, np.nan, 2.0, 3.0], "tag": ["a", "b", "a", None]})
        model = ConditionalTables().fit(train, [0, 1, 1, 0])
        future = pd.DataFrame({"metric": [np.nan, 5.0], "tag": [None, "unseen"]})
        codes = model._encode(future)
        self.assertEqual(codes[:, 1].tolist(), [0, 1])
        probabilities = model.predict_proba(future)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        np.testing.assert_array_equal(probabilities[0], model.predict_proba(future.iloc[:1])[0])

    def test_pairs_with_equal_scores_receive_half_credit(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([.1, .2, .2, .4])
        control = np.full(4, .5)
        delta = delong_difference(y, p, control)
        self.assertAlmostEqual(delta["auc_difference"], roc_auc_score(y, p) - .5)
        self.assertEqual(delong_difference(y, p, p), {"auc_difference": 0.0, "ci_95": [0.0, 0.0]})
        np.testing.assert_allclose(fixed_rank(p, np.array([.1, .2, .2, .4])), [.125, .5, .5, .875])

    def test_identical_feature_group_is_not_split_across_fit_and_holdout(self):
        groups = pd.Series(np.repeat(np.arange(32), 2))
        y = np.repeat(np.arange(32) % 2, 2)
        fit, held = quarter(y, groups, np.arange(len(y)), 42)
        self.assertEqual(set(groups.iloc[fit]) & set(groups.iloc[held]), set())
        self.assertEqual(len(fit) + len(held), len(y))
