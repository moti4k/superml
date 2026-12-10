import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from ml_system.sealed import fit, grade, prepare, verify_export
from ml_system.sealed_search import manifest
from ml_system.stacking import checked_splits, ensemble_values, fit_head, member_logits
from ml_system.task import Task


class StackingTests(unittest.TestCase):
    def test_oof_split_rejects_overlap_duplicate_coverage_and_time_reversal(self):
        frame = pd.DataFrame({"target": [0, 1, 0, 1], "group": [1, 1, 2, 2], "date": [1, 2, 3, 4]})
        expected = manifest([(np.array([0, 1]), np.array([2, 3])),
                             (np.array([2, 3]), np.array([0, 1]))])
        task = Task("grouped", "target", "auc", "group", group="group")
        self.assertEqual(len(checked_splits(task, frame, expected)[1]), 4)
        across_groups = manifest([(np.array([0, 2]), np.array([1, 3]))])
        with self.assertRaisesRegex(ValueError, "OOF group"):
            checked_splits(task, frame, across_groups)
        overlap = manifest([(np.array([0, 1]), np.array([1, 2]))])
        with self.assertRaisesRegex(ValueError, "base learner's fit"):
            checked_splits(task, frame, overlap)
        with self.assertRaisesRegex(ValueError, "Repeated or incomplete"):
            checked_splits(task, frame, [expected[0], expected[0]])
        timed = Task("ordered", "target", "auc", "time", time="date")
        with self.assertRaisesRegex(ValueError, "evaluation period"):
            checked_splits(timed, frame, expected)
        self.assertEqual(checked_splits(timed, frame, expected[:1])[1].tolist(), [2, 3])

    def test_stacking_probabilities_remain_finite_at_exact_zeros_and_ones(self):
        p = np.array([[[1, 0], [0, 1]], [[.6, .4], [.2, .8]]])
        classes = np.array(["no", "yes"])
        head = fit_head(p, classes, classes, 42)
        for values in (ensemble_values(p, head), ensemble_values(p, aggregation="logit_mean")):
            np.testing.assert_allclose(values.sum(axis=1), 1.0)
            self.assertTrue(np.isfinite(values).all())

    def test_negative_member_is_removed_with_matched_objective(self):
        y = np.tile([0, 1], 40)
        rng = np.random.default_rng(42)
        streams = np.array([.25 + .5 * y + rng.normal(0, .05, len(y)),
                            .85 - .7 * y + rng.normal(0, .05, len(y))])
        probabilities = np.stack((1 - streams, streams), axis=-1)
        classes = np.array([0, 1])
        signed = fit_head(probabilities, y, classes, 42, variant="signed")
        nonnegative = fit_head(probabilities, y, classes, 42, variant="nonnegative")
        old = fit_head(probabilities, y, classes, 42)
        old.set_params(logisticregression__tol=1e-10).fit(member_logits(probabilities), y)
        self.assertLess(signed.weights[1], 0)
        self.assertGreater(nonnegative.weights[0], 0)
        self.assertEqual(nonnegative.weights[1], 0)
        np.testing.assert_allclose(ensemble_values(probabilities, signed), ensemble_values(probabilities, old),
                                   rtol=0, atol=1e-6)
        control = ensemble_values(probabilities, nonnegative)
        perturbed = probabilities.copy()
        perturbed[1] = perturbed[1][:, ::-1]
        np.testing.assert_array_equal(control, ensemble_values(perturbed, nonnegative))

    def test_resume_and_verify_a_stacked_contract_with_matched_means(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=240)
        source = pd.DataFrame({"x": x, "y": rng.normal(size=len(x)),
                               "target": (x + rng.normal(size=len(x)) > 0).astype(int)})
        contract = {
            "task": {"name": "stack-check", "target": "target", "metric": "auc", "split": "iid"},
            "search": {"seed": 42, "folds": 2, "policy": "oof_stack",
                       "members": ["linear_onehot", "hist_ordinal"], "max_fits": 7},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            csv = root / "data.csv"
            source.to_csv(csv, index=False)
            run = root / "run"
            prepare(contract, csv, run)
            fit(run)
            receipt_path = run / "sealed" / "receipt.json"
            original = receipt_path.read_bytes()
            fit(run)
            self.assertEqual(receipt_path.read_bytes(), original)
            verify_export(run, root / "verification.json")
            grade(run, root / "grade.json")
            verification = json.loads((root / "verification.json").read_bytes())
            self.assertEqual(verification["checks"], dict.fromkeys(("selected", "baseline", "logit_mean"), "exact"))
            evaluated = json.loads((root / "grade.json").read_bytes())
            receipt = evaluated["sealed"]
            self.assertEqual(receipt["fit_budget"]["attempts"], 7)
            self.assertEqual(receipt["fit_budget"]["development"]["ok"], 5)
            self.assertEqual(receipt["fit_budget"]["refit"]["ok"], 2)
            self.assertEqual(receipt["stack"]["rows"], 180)
            self.assertIn("equal_logit_mean", evaluated)
            head_file = run / "search" / receipt["stack"]["head_bundle"]
            original_head = head_file.read_bytes()
            head_file.write_bytes(original_head + b"altered")
            with self.assertRaisesRegex(ValueError, "stacking artifact"):
                verify_export(run, root / "bad-head.json")
            head_file.write_bytes(original_head)
            sealed_mean = run / "sealed" / "predictions-logit-mean.parquet"
            with sealed_mean.open("ab") as stream:
                stream.write(b"altered")
            with self.assertRaisesRegex(ValueError, "logit control"):
                grade(run, root / "bad.json")
