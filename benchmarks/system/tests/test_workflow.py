"""Verify the entry point's fit budget and resumable evidence."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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
