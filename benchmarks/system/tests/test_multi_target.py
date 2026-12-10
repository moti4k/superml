"""Protect vector target order, independent grading and export."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from ml_system.runner import predict_file
from ml_system.task import Task, feature_frame, score
from ml_system.workflow import run


class MultiTargetTests(unittest.TestCase):
    def test_scoring_averages_target_errors_and_checks_shape(self):
        y = np.array([[0., 0.], [0., 3.]])
        guess = np.array([[0., 0.], [0., 0.]])
        task = Task("example", ["a", "b"], "rmsle", "iid")
        self.assertAlmostEqual(score(task, y, guess), np.log(4) / (2 * np.sqrt(2)))
        with self.assertRaisesRegex(ValueError, "target shape"):
            score(task, y, guess[:, 0])

    def test_rejects_ambiguous_or_incomplete_contracts(self):
        frame = pd.DataFrame({"first": [2, 4], "second": [3, 5], "x": [1, 2]})
        for names, metric in ((["first"], "rmse"), (["first", "first"], "rmse"),
                              (["first", "second"], "accuracy")):
            with self.subTest(target=names, metric=metric), self.assertRaisesRegex(ValueError, "ordered target list"):
                Task("bad", names, metric, "iid").validate(frame)
        task = Task("leaky", ["first", "second"], "rmse", "iid", features=("x", "second"))
        with self.assertRaisesRegex(ValueError, "includes a target"):
            feature_frame(frame, task)
        frame.loc[0, "second"] = np.nan
        with self.assertRaisesRegex(ValueError, "must be present"):
            task.validate(frame)

    def test_grouped_pipeline_seals_two_targets_and_preserves_contract_order(self):
        frame = pd.DataFrame(
            [(g, step, g * 0.1 + step, 2 + step % 3) for g in range(12) for step in range(12)],
            columns=["family", "value", "alpha", "unit"],
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_csv = root / "data.csv"
            frame.to_csv(input_csv, index=False)
            contract_file = root / "contract.json"
            contract_file.write_text(json.dumps({
                "task": {"name": "vector", "target": ["unit", "alpha"], "metric": "rmse",
                         "split": "group", "group": "family"},
                "search": {"seed": 41, "slots": 2, "finalists": 2, "folds": 2, "max_fits": 6},
                "research": {"description": "Multi-output regression with shared and target-specific tree partitions"},
            }))
            location = root / "run"
            result = run(contract_file, input_csv, location, isolation="phases")
            held = pd.read_parquet(location / "public" / "holdout.parquet")
            self.assertEqual(list(held.columns), ["value"])
            train = pd.read_parquet(location / "public" / "train.parquet")
            self.assertFalse(set(frame.loc[held.index, "family"]) & set(train["family"]))
            self.assertEqual(result["export"]["checks"], {"selected": "exact", "baseline": "exact"})
            research = json.loads((location / "search" / "research.json").read_bytes())
            expected = "idea:shared-vs-independent-forest-partitions"
            matched = next(ref for ref in research["research_index"]["references"] if ref["id"] == expected)
            self.assertEqual(matched["status"], "experimental_candidate")
            prediction = predict_file(held, location / "sealed" / "model.joblib")
            self.assertEqual(list(prediction), ["unit", "alpha"])
            evaluation = result["evaluation"]
            errors = np.sqrt(np.mean((frame.loc[held.index, list(prediction)].to_numpy()
                                      - np.column_stack(list(prediction.values()))) ** 2, axis=0))
            np.testing.assert_allclose(list(evaluation["target_metrics"]["selected"].values()), errors)
            self.assertAlmostEqual(evaluation["metric_value"], errors.mean())
            self.assertEqual(run(contract_file, input_csv, location, isolation="phases"), result)
