import importlib.util
import math
import unittest

import numpy as np

from benchmarks.campaign.slate_rank_trial import paired_interval, rank_metrics, sample_slates, train_loss


class SlateRankTests(unittest.TestCase):
    def test_matched_sampling_preserves_fit_positives_without_padding(self):
        targets = np.tile([0, 0, 1, 0, 1, 0], (7, 1))
        recipe = {"updates": 3, "batch_groups": 4}
        groups, items = sample_slates({"y": targets}, 4, 17, recipe, keep_relevant=True)
        again = sample_slates({"y": targets}, 4, 17, recipe, keep_relevant=True)
        np.testing.assert_array_equal(groups, again[0])
        np.testing.assert_array_equal(items, again[1])
        self.assertEqual(items.shape, (3, 4, 4))
        self.assertTrue(np.all(np.diff(np.sort(items, axis=2), axis=2) > 0))
        self.assertTrue(np.all(targets[groups[..., None], items].sum(2) == 2))

    def test_missing_relevant_document_stays_in_ideal_for_retrieval(self):
        pred = np.tile(np.arange(12.0)[::-1], (2, 1))
        y = np.zeros_like(pred)
        y[1, 1] = 1
        ideal = np.zeros((2, 10))
        ideal[:, 0] = 1
        ndcg, miss = rank_metrics(pred, {"y": y, "ideal": ideal}, "scifact")
        np.testing.assert_allclose(ndcg, [0, 1 / math.log2(3)])
        np.testing.assert_array_equal(miss, [1, 0])

    def test_week_paired_bootstrap_preserves_the_per_day_estimand(self):
        config = {"bootstrap_seed": 15842, "paired_bootstrap_draws": 500}
        result = paired_interval(np.array([2.0, 2.0, 2.0, -2.0]), ["a", "a", "a", "b"], config, 8)
        self.assertEqual(result["delta"], 1.0)
        self.assertEqual(result["simultaneous_95"], [-2.0, 2.0])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for the loss formulas")
    def test_loss_values_and_tie_gradients(self):
        import torch

        expected = {"pointwise_mse": 0.5, "pairwise_hinge": 1.0, "listmle": math.log(2) / 2}
        for name, value in expected.items():
            logits = torch.zeros((1, 2), requires_grad=True)
            result = train_loss(torch, name, logits, torch.tensor([[1.0, 0.0]]), 1.0)
            self.assertAlmostEqual(result.item(), value)
            result.backward()
            self.assertLess(float(logits.grad[0, 0]), 0.0)
        logits = torch.zeros((1, 2), requires_grad=True)
        ties = train_loss(torch, "pairwise_hinge", logits, torch.ones((1, 2)), 1.0)
        ties.backward()
        self.assertEqual(ties.item(), 0)
        self.assertTrue(torch.equal(logits.grad, torch.zeros((1, 2))))
