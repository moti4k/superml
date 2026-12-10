"""Regression checks for campaign boundaries and provenance."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from ml_system.campaign.arc import grid, solve
from ml_system.campaign.assessment import promote, rank_evidence
from ml_system.campaign.blind import audit_events, validate_brief
from ml_system.campaign.catalog import freeze
from ml_system.campaign.orbit import clear_sun, predict_position
from ml_system.campaign.target_encoding import add_target_stats
from ml_system.campaign.techniques import extract


class CatalogueTests(unittest.TestCase):
    def test_freeze_is_newest_verified_and_independent_of_access(self):
        def row(n, day, verified=True, teams=30, accessible=False):
            return {"id": str(n), "slug": f"test-{n}", "closed_at": f"2026-12-{day:02d}T12:00:00+00:00",
                    "leaderboard": True, "final_verified": verified, "teams": teams,
                    "accessible": accessible}
        cohort = freeze([row(1, 2, accessible=True), row(2, 3), row(3, 5, verified=False),
                         row(4, 4, teams=9), row(5, 6)], datetime(2026, 12, 6, tzinfo=timezone.utc), size=2)
        self.assertEqual([x["slug"] for x in cohort["selected"]], ["test-2", "test-1"])


class SourceTests(unittest.TestCase):
    def test_import_alias_spans_and_filesystem_join(self):
        code = ("from sklearn.model_selection import GroupKFold as GK\n"
                "import os.path\n"
                "GK(n_splits=4)\n"
                "os.path.join('a', 'b')\n"
                "table.merge(history, on=['group'], how='left')\n"
                "table.value.shift(-2)\n")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "pipeline.py"
            path.write_text(code)
            _, records, errors = extract(path)
        self.assertEqual(errors, [])
        self.assertEqual([r["technique"] for r in records], ["grouped-cv", "table-join", "lag-or-lead"])
        self.assertEqual([r["line"] for r in records], [3, 5, 6])
        self.assertEqual(records[2]["settings"]["first_argument"], -2)

    def test_notebook_does_not_run_cell_commands(self):
        notebook = {"cells": [{"cell_type": "code", "source": ["!echo something\n", "df.rolling(2)\n"]}]}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "workflow.ipynb"
            path.write_text(json.dumps(notebook))
            _, records, _ = extract(path)
        self.assertEqual(records[0]["cell"], 1)
        self.assertEqual(records[0]["line"], 2)


class BlindTests(unittest.TestCase):
    def test_browse_or_command_event_fails_the_audit(self):
        output = '\n'.join((
            json.dumps({"type": "item.completed", "item": {"type": "command_execution"}}),
            json.dumps({"type": "turn.completed"}),
        ))
        self.assertEqual(audit_events(output)["unexpected_item_types"], ["command_execution"])

    def test_reject_identifying_context(self):
        brief = {"case": "case-01", "modality": "text", "objective": "predict label",
                 "available_data": "training and test CSV", "metric": "accuracy",
                 "deployment_constraints": "offline", "uncertainties": "unknown"}
        validate_brief(brief)
        with self.assertRaises(ValueError):
            validate_brief({**brief, "available_data": "From https://invalid.example/"})

    def test_target_encoder_uses_only_training_information_and_defaults_for_unknown(self):
        x = pd.DataFrame({"category": [str(i) for i in range(32)], "pair": ["a", "b"] * 16})
        y = np.arange(32) % 2
        encoded, test = add_target_stats(x, y, pd.DataFrame({"category": ["new"], "pair": ["c"]}),
                                         [("category",), ("category", "pair")])
        np.testing.assert_array_equal(encoded["_target_mean_0"], np.full(len(x), .5))
        self.assertEqual(test["_target_mean_1"].iat[0], .5)


def measurement(score=.84, evidence="official_private"):
    return {"task": "test", "metric": "auc", "direction": "max", "precision": 5,
            "test_population_sha256": "a" * 64, "evaluator_sha256": "b" * 64,
            "artifact_sha256": "c" * 64, "score": score, "evidence": evidence}


class EvaluationAdapterTests(unittest.TestCase):
    def test_grid_spec_and_demonstration_fit(self):
        with self.assertRaises(ValueError):
            grid([[256]])
        examples = [(grid([[1, 0]]), grid([[2, 0]]))]
        result, _, _ = solve(examples, [grid([[0, 1]])], "shape-and-color")
        np.testing.assert_array_equal(result[0][0], [[0, 2]])

    def test_orbital_projection_and_geometry(self):
        x, y = predict_position((70, 50), np.pi / 2, 1)
        self.assertAlmostEqual(x, 50)
        self.assertAlmostEqual(y, 70)
        self.assertFalse(clear_sun((0, 50), (100, 50)))
        self.assertTrue(clear_sun((0, 10), (100, 10)))


class AssessmentTests(unittest.TestCase):
    def test_rank_guard_and_tie(self):
        board = {**measurement(), "evidence": "official_final_leaderboard", "scores": [.91] * 8 + [.84] * 2,
                 "complete": False}
        self.assertEqual(rank_evidence(measurement(evidence="local_holdout"), board)["status"], "incomparable")
        tied = rank_evidence(measurement(), board)
        self.assertEqual(tied["rank_from"], 9)
        self.assertEqual(tied["top10"], "undetermined")
        win = rank_evidence(measurement(.85), board)
        self.assertEqual((win["rank_from"], win["rank_to"], win["top10"]), (9, 9, "within"))
        miss = rank_evidence(measurement(.83), board)
        self.assertEqual(miss["top10"], "outside")

    def test_reject_incomplete_or_contaminated_promotion(self):
        policy = {"development_families": ["first"], "confirmation_families": ["later"],
                  "minimum_positive_families": 1, "candidate_sha256": "a" * 64,
                  "confirmations": [{"task": "test", "seed": 42, "family": "later"}]}
        self.assertFalse(promote(policy, [])["promote"])
        receipt = {"task": "test", "seed": 42, "family": "later", "policy_sha256": "a" * 64,
                   "paired_gain_interval": [.001, .06], "candidate": measurement(),
                   "control": {**measurement(.82), "artifact_sha256": "d" * 64}}
        self.assertTrue(promote(policy, [receipt])["promote"])
        with self.assertRaises(ValueError):
            promote({**policy, "development_families": ["later"]}, [receipt])


if __name__ == "__main__":
    unittest.main()
