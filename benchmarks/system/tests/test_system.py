"""Regression tests for the evaluation and artifact boundaries."""

import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml_system.archive import SCHEMA, build, coverage, search, survey
from ml_system.planner import plan
from ml_system.recipes import FrequencyEncoder, StableCharCounts, base_model_features, vectorizer
from ml_system.runner import predict_file, run
from ml_system.sealed import fit as sealed_fit, grade as sealed_grade, prepare as sealed_prepare
from ml_system.sealed import verify_export
from ml_system import sealed_search
from ml_system.fit_budget import FitBudget
from ml_system.task import Task, feature_frame, make_splits, score


class SplitTests(unittest.TestCase):
    def test_time_excludes_gap_and_never_divides_a_date(self):
        frame = pd.DataFrame({"day": np.repeat(np.arange(32), 3), "label": np.arange(96)})
        task = Task("forecast", "label", "rmse", "time", time="day", gap=2)
        task.validate(frame)
        development, holdout, cv = make_splits(frame, task, 42)
        for train, valid in [(development, holdout), *cv]:
            last_train = frame.iloc[train]["day"].max()
            first_valid = frame.iloc[valid]["day"].min()
            self.assertGreater(first_valid - last_train, 2)
            self.assertEqual(len(train) % 3, 0)
            self.assertEqual(len(valid) % 3, 0)

    def test_preprocessing_excludes_target_and_keys(self):
        frame = pd.DataFrame({"person": [1, 2], "target": [0, 1], "feature": ["c", "a"]})
        task = Task("example", "target", "accuracy", "group", group="person")
        self.assertEqual(list(feature_frame(frame, task)), ["feature"])
        invalid = Task("example", "target", "accuracy", "group", group="person",
                       features=("target", "feature"))
        with self.assertRaisesRegex(ValueError, "allowlist"):
            feature_frame(frame, invalid)

    def test_zero_frequency_for_unknown_category_without_refitting(self):
        encoder = FrequencyEncoder().fit(pd.DataFrame({"item": ["a", "a", "b"]}))
        encoded = encoder.transform(pd.DataFrame({"item": ["a", "missing", None]}))
        np.testing.assert_allclose(encoded[:, 0], [2 / 3, 0, 0])

    def test_f1_uses_returned_class_order(self):
        task = Task("text", "target", "f1", "iid")
        labels = np.array(["no", "yes"])
        prediction = np.array([[.9, .1], [.2, .8], [.4, .6]])
        self.assertAlmostEqual(score(task, np.array(["no", "yes", "no"]), prediction, labels), 2 / 3)


    def test_diverse_search_keeps_three_families_under_a_four_slot_budget(self):
        x = pd.DataFrame({"category": [str(i) for i in range(40)], "hour": np.arange(40) % 24})
        task = Task("calendar", "value", "rmsle", "time", time="date", calendar=("hour",))
        result = plan(task, x, {"base_categorical_max_cardinality": 40}, 4, include_diverse=True)
        for screen in result["screen"].values():
            self.assertEqual(len(screen), 4)
        models = [result["recipes"][name]["model"] for name in result["screen"]["diverse"]]
        self.assertEqual(models[:3], ["linear", "extra_trees", "hist"])


    def test_reserved_identifiers_do_not_reorder_base_category_recipes(self):
        x = pd.DataFrame({"Cabin": [str(i) for i in range(40)], "category": ["A", "B"] * 20})
        task = Task("passengers", "label", "accuracy", "iid", spaceship=True)
        self.assertEqual(list(base_model_features(x, task)), ["category"])
        profile = {"categorical_max_cardinality": 40, "base_categorical_max_cardinality": 2}
        corrected = plan(task, x, profile, 4, include_diverse=True)
        historical = plan(task, x, profile, 4, include_diverse=True, profile_scope="raw")
        self.assertIn("hist_spaceship", corrected["screen"]["diverse"])
        self.assertNotIn("hist_spaceship", historical["screen"]["diverse"])


class ArtifactTests(unittest.TestCase):
    def test_character_cap_breaks_frequency_ties_by_term_name(self):
        documents = ["zzzz", "zzzz", "aaaa", "aaaa"]
        fitted = StableCharCounts(feature_limit=1)
        counts = fitted.fit_transform(documents)
        self.assertEqual(fitted.get_feature_names_out().tolist(), ["aaa"])
        np.testing.assert_array_equal(counts.toarray(), fitted.transform(documents).toarray())
        self.assertEqual(StableCharCounts(1).fit(reversed(documents)).get_feature_names_out().tolist(), ["aaa"])
        np.testing.assert_array_equal(vectorizer("char").fit_transform(documents).toarray(),
                                      vectorizer("char_stable").fit_transform(documents).toarray())

    def test_frozen_selection_and_saved_prediction_model(self):
        rng = np.random.default_rng(42)
        frame = pd.DataFrame({"x": rng.normal(size=144), "group": np.repeat(np.arange(36), 4)})
        frame["label"] = 2 * frame["x"] + rng.normal(size=144)
        task = Task("small", "label", "rmse", "group", group="group")
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "run"
            report = run(frame, task, output, slots=2, finalists=1)
            events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
            self.assertEqual(events[0]["phase"], "registered")
            frozen = next(i for i, event in enumerate(events) if event["phase"] == "frozen")
            self.assertTrue(all(e["phase"] == "development" for e in events[1:frozen]))
            self.assertEqual(report["export_policy"], "neutral")
            rows = json.loads((output / "splits.json").read_text())[0]["evaluate"]
            held = frame.iloc[rows]
            output_features = held.drop(columns=["label", "group"])
            result = predict_file(output_features, output / "model.joblib")["label"]
            self.assertAlmostEqual(score(task, held["label"].to_numpy(), result),
                                   report["scores"]["neutral"])


class SealedWorkflowTests(unittest.TestCase):
    def test_csv_ingestion_preserves_explicitly_categorical_numeric_codes(self):
        frame = pd.DataFrame({"role": ["001", "1"] * 20, "label": [0, 1] * 20})
        contract = {"task": {"name": "roles", "target": "label", "metric": "accuracy",
                             "split": "iid", "categorical": ["role"]}}
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            source, work = root / "data.csv", root / "run"
            frame.to_csv(source, index=False)
            sealed_prepare(contract, source, work)
            train = pd.read_parquet(work / "public" / "train.parquet")
            self.assertEqual(set(train["role"]), {"001", "1"})

    def test_artifact_resume_and_grade_with_independent_targets(self):
        rng = np.random.default_rng(42)
        samples = pd.DataFrame({"measurement": rng.normal(size=216), "person": np.repeat(np.arange(54), 4)})
        samples["label"] = 2 * samples["measurement"] + rng.normal(size=len(samples))
        contract = {"task": {"name": "assay", "target": "label", "metric": "rmse", "split": "group",
                             "group": "person"},
                    "search": {"slots": 2, "finalists": 1}}
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            source, work = root / "data.csv", root / "run"
            samples.to_csv(source, index=False)
            sealed_prepare(contract, source, work)
            self.assertNotIn("label", pd.read_parquet(work / "public" / "holdout.parquet"))
            private = root / "private"
            (work / "private").rename(private)
            sealed_fit(work)
            first = (work / "sealed" / "predictions.parquet").read_bytes()
            (work / "sealed").rename(root / "first")
            with (patch("ml_system.sealed_search.build", side_effect=AssertionError("search repeated")),
                  patch("ml_system.sealed.build", side_effect=AssertionError("refit repeated"))):
                sealed_fit(work)
            verify_export(work, root / "verify.json")
            verification = json.loads((root / "verify.json").read_bytes())
            self.assertEqual(verification["checks"], {"selected": "exact", "baseline": "exact"})
            self.assertEqual(first, (work / "sealed" / "predictions.parquet").read_bytes())
            with self.assertRaises(FileNotFoundError):
                sealed_grade(work, root / "grade.json")
            private.rename(work / "private")
            self.assertGreater(sealed_grade(work, root / "grade.json"), 0)
            report = json.loads((root / "grade.json").read_text())
            self.assertEqual(report["held_rows"] + report["sealed"]["refit_rows"], len(samples))
            self.assertLessEqual(report["sealed"]["fit_budget"]["attempts"], 6)
            receipt_path = work / "sealed" / "receipt.json"
            original = receipt_path.read_bytes()
            receipt = json.loads(original)
            receipt["recipes"] = ["altered"]
            receipt_path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "selected recipe"):
                sealed_grade(work, root / "altered-recipe.json")
            receipt_path.write_bytes(original)
            with (work / "private" / "targets.parquet").open("ab") as stream:
                stream.write(b"altered")
            with self.assertRaisesRegex(ValueError, "Held targets were altered"):
                sealed_grade(work, root / "corrupt.json")


    def test_interruption_consumes_one_attempt_and_completed_fold_is_reused(self):
        frames = pd.DataFrame({"offset": np.arange(144), "date": np.repeat(np.arange(72), 2)})
        frames["value"] = np.sin(frames["offset"]) + frames["offset"] / 2
        contract = {
            "task": {"name": "time-demo", "target": "value", "metric": "rmse", "split": "time",
                     "time": "date", "gap": 1},
            "search": {"slots": 2, "finalists": 1, "max_fits": 7},
        }
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            source, work = root / "data.csv", root / "run"
            frames.to_csv(source, index=False)
            sealed_prepare(contract, source, work)
            real_build = sealed_search.build
            calls = 0

            def interrupt_second(*args):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise KeyboardInterrupt
                return real_build(*args)

            with (patch("ml_system.sealed_search.build", side_effect=interrupt_second),
                  self.assertRaises(KeyboardInterrupt)):
                sealed_fit(work)
            ledger = work / "search" / "attempts"
            first_receipt = (ledger / "00000001.json").read_bytes()
            interrupted = json.loads((ledger / "00000002.json").read_bytes())
            self.assertEqual(interrupted["status"], "started")
            sealed_fit(work)
            receipt = json.loads((work / "sealed" / "receipt.json").read_bytes())
            self.assertEqual(receipt["fit_budget"]["development"]["started"], 1)
            self.assertLessEqual(receipt["fit_budget"]["attempts"], 7)
            self.assertEqual(first_receipt, (ledger / "00000001.json").read_bytes())
            sealed_grade(work, root / "grade.json")


    def test_json_artifacts_are_excluded_from_fit_attempt_count(self):
        with tempfile.TemporaryDirectory() as scratch:
            ledger = FitBudget(Path(scratch) / "attempts", maximum=2)
            receipt = {"phase": "development", "recipe": "numeric", "fold": 0, "suffix": ".score.json"}
            artifact = ledger.attempt(**receipt, produce=lambda path: path.write_text('{"score": 0.75}'))
            producer = unittest.mock.Mock()
            replay = ledger.attempt(**receipt, produce=producer)
            self.assertEqual(artifact, replay)
            producer.assert_not_called()
            self.assertEqual(ledger.summary()["attempts"], 1)
            ledger.attempt(**{**receipt, "fold": 1}, produce=lambda path: path.write_text('{"score": 0.76}'))
            self.assertEqual(ledger.summary()["attempts"], 2)

    def test_interrupted_attempt_cannot_be_retried_after_budget_exhaustion(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch) / "attempts"
            ledger = FitBudget(directory, maximum=1)
            interrupted = unittest.mock.Mock(side_effect=KeyboardInterrupt)
            context = {"phase": "development", "recipe": "linear", "fold": 0, "suffix": ".npy"}
            with self.assertRaises(KeyboardInterrupt):
                ledger.attempt(**context, produce=interrupted)
            restarted = FitBudget(directory, maximum=1)
            forbidden = unittest.mock.Mock()
            with self.assertRaisesRegex(RuntimeError, "exhausted after 1 attempts"):
                restarted.attempt(**context, produce=forbidden)
            forbidden.assert_not_called()
            self.assertEqual(restarted.summary()["attempts"], 1)


class ArchiveTests(unittest.TestCase):
    def test_distinct_official_ranks_and_negative_results(self):
        competitions = [dict(competition_slug="test", competition_title="Test", year=2025,
                             total_teams=12, modalities='["tabular"]', task_type='["regression"]')]
        solutions = []
        strategies = []
        for i, (rank, origin, kind, usage) in enumerate((
            (1, "official_meta_kaggle", "solution_writeup", "final_used"),
            (3, "official_meta_kaggle", "solution_writeup", "tested_rejected"),
            (3, "official_meta_kaggle", "partial_solution", "tested_rejected"),
            (8, "official_meta_kaggle", "solution_writeup", "final_used"),
            (4, "reported_only", "solution_writeup", "final_used"),
            (5, "official_meta_kaggle", "not_a_solution", "final_used"),
        )):
            solutions.append(dict(writeup_id=str(i), competition_slug="test", rank=rank,
                                  rank_status=origin, writeup_kind=kind))
            strategies.append(dict(strategy_id=str(i), writeup_id=str(i), technique_id="example",
                                   pipeline_stage="preprocessing", usage_status=usage))
        content = {"competitions": competitions, "solutions": solutions, "strategies": strategies}
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            for table, rows in content.items():
                with (root / f"{table}.csv").open("w") as stream:
                    writer = csv.DictWriter(stream, [field.split()[0] for field in SCHEMA[table]])
                    writer.writeheader()
                    writer.writerows(rows)
            db_path = root / "index.sqlite"
            build(root, db_path)
            with self.assertRaises(FileExistsError):
                build(root, db_path)
            with sqlite3.connect(db_path) as db:
                counts = coverage(db, 2025, 2025)["total"]
                self.assertEqual(counts["official_top10_slots"], 3)
                cards = search(db, "tabular", "regression", None, None, (), 10)
                self.assertEqual([card["rank"] for card in cards], [1, 3, 8])
                self.assertEqual(survey(db, 2025, 2025)[0]["rejected_or_failed"], 1)
                self.assertEqual(search(db, None, None, None, None, ("test",), 5), [])


if __name__ == "__main__":
    unittest.main()
