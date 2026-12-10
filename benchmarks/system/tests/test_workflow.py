"""Verify the entry point's fit budget and resumable evidence."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from ml_system.campaign.research_index import DEFAULT, materialize
from ml_system.fit_budget import sha
from ml_system.workflow import command, isolation_mode, run


class WorkflowTests(unittest.TestCase):
    def test_explicit_linux_isolation_does_not_fall_back_to_separate_processes(self):
        with patch("ml_system.workflow.sys.platform", "linux"), patch("ml_system.workflow.shutil.which") as which:
            which.return_value = None
            with self.assertRaisesRegex(RuntimeError, "Linux Bubblewrap sandbox is unavailable"):
                isolation_mode("linux")
            which.return_value = "/usr/bin/bwrap"
            self.assertEqual(isolation_mode("linux"), "linux")
            self.assertEqual(isolation_mode("auto"), "phases")

    def test_resume_keeps_the_receipt_and_rejects_rebound_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            csv = root / "input.csv"
            csv.write_text("family,value,answer\n" + "".join(
                f"{group},{value},{2 * value + group % 3}\n"
                for group in range(12) for value in range(4)
            ))
            contract = root / "contract.json"
            contract.write_text(json.dumps({
                "task": {"name": "grouped", "target": "answer", "metric": "rmse",
                         "split": "group", "group": "family"},
                "search": {"seed": 39, "folds": 2, "slots": 2, "finalists": 1, "max_fits": 5},
            }))
            destination = root / "task"

            def stop_before_export(arguments, **options):
                if arguments[2] == "verify-export":
                    raise InterruptedError("Interrupted after fitting")
                return command(arguments, **options)

            with patch("ml_system.workflow.command", side_effect=stop_before_export):
                with self.assertRaisesRegex(InterruptedError, "after fitting"):
                    run(contract, csv, destination, isolation="phases")

            self.assertFalse((destination / "result.json").exists())
            attempts = sorted((destination / "search" / "attempts").glob("*.json"))
            self.assertGreater(len(attempts), 0)
            first = run(contract, csv, destination, isolation="phases")
            self.assertEqual(first["evaluation"]["sealed"]["fit_budget"]["attempts"], len(attempts))
            self.assertEqual(first["export"]["checks"], {"selected": "exact", "baseline": "exact"})
            self.assertFalse(first["isolation"]["filesystem_and_network_denials_probed"])
            self.assertLessEqual(first["evaluation"]["sealed"]["fit_budget"]["attempts"], 5)
            original = (destination / "result.json").read_bytes()
            self.assertEqual(run(contract, csv, destination, isolation="phases"), first)
            self.assertEqual((destination / "result.json").read_bytes(), original)
            with csv.open("a") as source:
                source.write("12,1,2\n")
            with patch("ml_system.workflow.command", side_effect=AssertionError("Resume must stop before fitting")):
                with self.assertRaisesRegex(ValueError, "original contract, data, evidence"):
                    run(contract, csv, destination, isolation="phases")
            self.assertEqual((destination / "result.json").read_bytes(), original)

    def test_research_version_is_frozen_before_fit_and_survives_replacement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_index = root / "index.sqlite3.gz"
            shutil.copyfile(DEFAULT, source_index)
            with materialize(source_index) as database:
                checksum = sha(database)
            csv = root / "input.csv"
            csv.write_text("x,y\n" + "".join(f"{i},{i * 3}\n" for i in range(24)))
            contract = root / "contract.json"
            contract.write_text(json.dumps({
                "task": {"name": "forecast", "target": "y", "metric": "rmse", "split": "iid"},
                "research": {"description": "forecast cyclic calendar features for hourly demand"},
                "search": {"slots": 1, "finalists": 1, "folds": 2, "max_fits": 3},
            }))
            destination = root / "run"

            def stop_before_fit(arguments, **options):
                if arguments[2] == "fit":
                    raise InterruptedError("Interrupted before fitting")
                return command(arguments, **options)

            with patch.dict(os.environ, {"SUPERML_RESEARCH_INDEX_PATH": str(source_index)}):
                with patch("ml_system.workflow.command", side_effect=stop_before_fit):
                    with self.assertRaisesRegex(InterruptedError, "before fitting"):
                        run(contract, csv, destination, isolation="phases")
                self.assertFalse((destination / "search").exists())
                snapshot = destination / "research-index.sqlite3"
                catalogue = destination / "idea-catalog.json"
                self.assertEqual(sha(snapshot), checksum)
                source_index.write_bytes(b"replacement")
                with patch("ml_system.workflow.load_catalog", side_effect=AssertionError("Already frozen")):
                    result = run(contract, csv, destination, isolation="phases")
                self.assertEqual(result["inputs"]["research_index_sha256"], checksum)
                self.assertEqual(result["inputs"]["idea_snapshot_sha256"], sha(catalogue))
                research = json.loads((destination / "search" / "research.json").read_bytes())
                self.assertEqual(research["research_index"]["sha256"], checksum)
                self.assertEqual(research["paper_lookup"]["catalog_sha256"],
                                 json.loads(catalogue.read_bytes())["catalog_sha256"])
                catalogue_original = catalogue.read_bytes()
                catalogue.write_bytes(b"replacement")
                with patch("ml_system.workflow.command", side_effect=AssertionError("No subprocess may start")):
                    with self.assertRaisesRegex(ValueError, "frozen idea catalogue is missing or changed"):
                        run(contract, csv, destination, isolation="phases")
                catalogue.write_bytes(catalogue_original)
                snapshot.write_bytes(b"replacement")
                with patch("ml_system.workflow.command", side_effect=AssertionError("No subprocess may start")):
                    with self.assertRaisesRegex(ValueError, "frozen research index is missing or changed"):
                        run(contract, csv, destination, isolation="phases")
