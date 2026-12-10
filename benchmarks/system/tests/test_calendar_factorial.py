"""Verify the C28 features survive export and that paired gains have the right sign."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from benchmarks.system.calendar_factorial import paired_results
from ml_system.recipes import build
from ml_system.runner import RECIPES, predict_file
from ml_system.task import Task


class CalendarFactorialTests(unittest.TestCase):
    def test_hour_profile_exports_from_raw_calendar(self):
        x = pd.DataFrame({"hour": [7, 7, 12, 12], "workingday": [0, 1, 0, 1]})
        task = Task("calendar", "target", "rmse", "iid")
        recipe = replace(RECIPES["linear_onehot"], engineering="hour_profile")
        model = build(task, recipe, 42).fit(x, [1, 5, 5, 1])
        engineered = model.steps[0][1].transform(x)
        pd.testing.assert_frame_equal(engineered[x.columns], x)
        self.assertEqual(engineered["hour_by_workingday"].tolist(), ["7", "31", "12", "36"])
        with tempfile.TemporaryDirectory() as output:
            path = Path(output) / "model.joblib"
            joblib.dump({"task": task, "models": [model], "labels": None, "features": list(x)}, path)
            np.testing.assert_array_equal(predict_file(x, path)["target"], model.predict(x))

    def test_paired_contrast_preserves_positive_gain_for_lower_error(self):
        task = Task("calendar", "target", "rmse", "iid")
        truth = pd.DataFrame({"target": [2, 4, 6, 8], "unit": [0, 0, 1, 1]})
        predictions = pd.DataFrame({"control": [4, 6, 8, 10], "candidate": [1, 3, 5, 7]})
        scores, contrasts, blocks = paired_results(
            task, truth, predictions, {"improvement": {"control": 1, "candidate": -1}},
            {"seed": 42, "draws": 8},
        )
        self.assertEqual(scores, {"control": 2.0, "candidate": 1.0})
        self.assertEqual(contrasts["improvement"], {"gain": 1.0, "paired_95_interval": [1.0, 1.0]})
        self.assertEqual(blocks, 2)
