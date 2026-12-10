"""Check the registered clip metric, missing frames and illumination handling."""

import unittest

import numpy as np

from ml_system.campaign.clip_occupancy import clip_decisions, crop_frames, metrics


class ClipOccupancyTests(unittest.TestCase):
    def test_scoring_fixtures_count_abstentions_and_unknown_truth(self):
        y = np.array([0, 0, 1, 1, -1])
        perfect = metrics(y, np.array([0, 0, 1, 1, -1]))
        self.assertEqual(perfect["macro_f1"], 1.)
        self.assertEqual(perfect["coverage"], .8)
        self.assertEqual(perfect["indeterminate"], 1)
        self.assertAlmostEqual(metrics(y, np.zeros(5, dtype=int))["macro_f1"], 1 / 3)
        score = metrics(y, np.full(5, -1))
        self.assertEqual(score["macro_f1"], 0.)
        self.assertEqual(score["occupied_abstained"], 2)

    def test_missing_frame_breaks_persistence_and_invalid_clips_abstain(self):
        scores = np.array([[.9, .9, .9, .1], [.9, .9, .9, .9]])
        valid = np.array([[True, False, True, True], [False, False, False, False]])
        protocol = {"clip_fraction": .5}
        fraction = clip_decisions(scores, valid, {"pool": "fraction"}, .7, protocol)
        contiguous = clip_decisions(scores, valid, {"pool": "consecutive"}, .7, protocol)
        np.testing.assert_array_equal(fraction, [1, -1])
        np.testing.assert_array_equal(contiguous, [0, -1])

    def test_uniform_light_change_is_removed_without_using_roi_pixels(self):
        frames = np.ones((2, 6, 6), dtype=np.uint8) * 90
        frames[1] += 25
        frames[1, 2:4, 2:4] += 33
        raw = crop_frames(frames, [2, 4, 2, 4], False)
        corrected = crop_frames(frames, [2, 4, 2, 4], True)
        np.testing.assert_array_equal(raw[1] - raw[0], np.full((2, 2), 58))
        np.testing.assert_array_equal(corrected[1] - corrected[0], np.full((2, 2), 33))
