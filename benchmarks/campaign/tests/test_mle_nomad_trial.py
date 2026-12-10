import unittest

import numpy as np

from benchmarks.campaign.mle_nomad_trial import choose, property_errors
from ml_system.campaign.crystal import crystal_features, parse_geometry


class NomadTrialTests(unittest.TestCase):
    def test_periodic_descriptors_survive_wrapping_rotation_and_atom_reordering(self):
        cell = np.array([[5.0, 0, 0], [1.5, 5.2, 0], [.2, .4, 5.7]])
        xyz = np.array([[.32, .56, .28], [4.67, .49, .32], [1.3, 1.7, 1.2], [3.7, 4.1, 0]])
        species = np.array(["Al", "Ga", "O", "O"])
        baseline = crystal_features(cell, xyz, species)
        shift = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1], [1, 1, 0]]) @ cell
        angle = .62
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        order = [3, 0, 2, 1]
        changed = crystal_features(cell @ rotation, ((xyz + shift) @ rotation + [2, -3, 2])[order], species[order])
        self.assertEqual(changed.keys(), baseline.keys())
        np.testing.assert_allclose(list(changed.values()), list(baseline.values()), atol=1e-14, rtol=0)

    def test_bad_geometry_fails_before_feature_generation(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            parse_geometry(b"lattice_vector 0 0 0\natom 0 0 0 Ga\natom 0 1 0 O")

    def test_targetwise_recipe_uses_two_oof_losses(self):
        y = np.array([[.1, 2.5], [.2, 3.2]])
        tabular = np.array([[.12, .5], [.22, 1.]])
        graph = np.array([[.3, 2.51], [.42, 3.19]])
        losses, choices = choose({"tabular": tabular, "graph": graph}, y, ["tabular", "graph"])
        self.assertEqual(choices["targetwise"], ["tabular", "graph"])
        self.assertEqual(choices["shared"], ["graph", "graph"])
        mixed = np.column_stack((tabular[:, 0], graph[:, 1]))
        self.assertLess(float(property_errors(y, mixed).mean()), float(np.mean(losses["graph"])))
