import unittest

import numpy as np
import pandas as pd

from benchmarks.campaign.aggregation_transfer import choose, eligible, panels
from ml_system.task import Task


class AggregationTransferTests(unittest.TestCase):
    def test_choice_prefers_simpler_competitive_method_and_requires_multiple_folds(self):
        fold_scores = [
            {"one": .91, "mean": .93, "stack": .9310},
            {"one": .92, "mean": .91, "stack": .9105},
        ]
        self.assertEqual(choose(fold_scores, ["one", "mean", "stack"], .001)[0], "mean")
        self.assertEqual(choose(fold_scores, ["one", "mean", "stack"], 0)[0], "stack")
        with self.assertRaisesRegex(ValueError, "At least two"):
            choose(fold_scores[:1], ["one", "mean", "stack"], .001)

    def test_nested_group_calibration_excludes_selection_groups(self):
        frame = pd.DataFrame({"team": np.repeat(np.arange(20), 2), "y": np.tile([0, 1], 20)})
        task = Task("group", "y", "auc", "group", group="team")
        fit, evaluate = panels(frame, task, 70, 3)[0]
        self.assertTrue(eligible(frame, task, fit, evaluate))
        c, d = panels(frame.iloc[fit], task, 71, 3)[0]
        self.assertTrue(eligible(frame, task, fit[c], fit[d]))
        self.assertEqual(len(set(frame.iloc[fit[d]].team) & set(frame.iloc[evaluate].team)), 0)
        with self.assertRaisesRegex(ValueError, "group"):
            eligible(frame, task, np.array([0, 2]), np.array([1, 3]))

    def test_chronological_calibration_and_gap_hold_for_whole_time_units(self):
        frame = pd.DataFrame({"time": np.repeat(np.arange(24), 2), "y": np.tile([0, 1], 24)})
        task = Task("time", "y", "auc", "time", time="time", gap=1)
        fit, evaluate = panels(frame, task, 8, 3)[-1]
        self.assertTrue(eligible(frame, task, fit, evaluate))
        before, later = panels(frame.iloc[fit], task, 9, 3)[-1]
        self.assertTrue(eligible(frame, task, fit[before], fit[later]))
        self.assertLess(frame.iloc[fit[later]].time.max(), frame.iloc[evaluate].time.min())
        with self.assertRaisesRegex(ValueError, "gap"):
            eligible(frame, task, np.array([0, 1]), np.array([2, 3]))
