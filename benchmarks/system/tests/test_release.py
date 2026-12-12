"""Public interface, installation and metric claims of the release."""
from contextlib import redirect_stdout
from decimal import Decimal
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from benchmarks.release import compare
import superml


class ReleaseTests(unittest.TestCase):
    def command(self, *args, success=True):
        proc = subprocess.run([sys.executable, "-S", "-m", "superml", *args],
                              cwd=superml.ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode == 0, success, proc.stderr)
        return proc

    def test_brief_without_packages(self):
        args = ["brief", "Forecast store demand from recent sales history",
                "--available", "multi-step-forecast", "--available", "target-history",
                "--unavailable", "known-future-covariates", "--limit", "1"]
        result = json.loads(self.command(*args, "--json").stdout)
        self.assertEqual(result["ready"][0]["id"], "lag-features")
        self.assertEqual(result["incompatible"][0]["id"], "calendar-release-join")
        text = self.command(*args).stdout
        self.assertIn("Blocked by known-future-covariates", text)
        self.assertIn("https://", text)
        self.command(*args, "--unavailable", "target-history", success=False)

    def test_paper_source_and_unknown_topic(self):
        self.assertIn("https://", self.command("brief", "forecast", "--source", "paper").stdout)
        self.assertIn("No matching cards", self.command("brief", "unknownwordxyz").stdout)

    def test_install_uninstall_repeated_and_path_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix="ml project ") as base, redirect_stdout(io.StringIO()):
            target = Path(base) / ".agents/skills"
            for _ in range(2):
                superml.link_skills(Path(base))
                self.assertEqual(len(list(target.glob("*/SKILL.md"))), 8)
            user = target / "custom-skill"
            user.mkdir()
            for _ in range(2):
                superml.link_skills(Path(base), remove=True)
            self.assertEqual(list(target.iterdir()), [user])

    def test_no_partial_install_on_collision(self):
        with tempfile.TemporaryDirectory() as base:
            target = Path(base) / ".agents/skills"
            owned = target / "using-superml"
            owned.mkdir(parents=True)
            with self.assertRaises(ValueError):
                superml.link_skills(Path(base))
            self.assertEqual(list(target.iterdir()), [owned])

    def test_ties_both_metric_directions_and_invalid_numbers(self):
        values = list(map(Decimal, ["0.13", "0.20", "0.20", "0.4", "0.5"]))
        self.assertEqual(compare.placement(values, Decimal("0.2"), True), [2, 4])
        self.assertEqual(compare.placement(values, Decimal("0.2"), False), [3, 5])
        self.assertEqual(compare.placement(values, Decimal("1"), False), [1, 1])
        self.assertEqual(compare.placement(values, Decimal("1"), True), [6, 6])
        with self.assertRaises(ValueError):
            compare.placement(values, Decimal("NaN"), False)

    def test_release_figures(self):
        actual = compare.build()
        self.assertEqual(actual, compare.read(compare.OUTPUT))
        self.assertEqual(actual["numerical"]["neutral_vs_baseline"]["wins"], 13)
        self.assertEqual(actual["numerical"]["neutral_vs_flaml"]["wins"], 5)
        self.assertEqual(len(actual["reference"]["boards"]), 6)
        self.assertEqual(len(actual["reference"]["agents"]), 7)
        self.assertIsNone(actual["shared_task_medians"]["Thesis"][-1])

    def test_documented_rankings_and_medians(self):
        record = compare.build()
        ledger = compare.read(compare.LEDGER)
        text = (superml.ROOT / "BENCHMARKS.md").read_text()
        tables = [[v.strip() for v in row.split("|")[1:-1]] for row in text.splitlines()
                  if row.startswith("| ")]
        for task, board in zip(ledger["measured"], record["reference"]["boards"], strict=True):
            ranks = [str(lo) if lo == hi else f"{lo}–{hi}" for lo, hi in board["positions"]]
            self.assertTrue(any(row[2:6] == [f"{board['rows']:,}", *ranks]
                                and float(row[1]) == compare.median(s["score"] for s in task["seeds"])
                                for row in tables if len(row) == 7))
        for name, scores in record["shared_task_medians"].items():
            (row,) = [row for row in tables if len(row) == 8 and row[0].strip("*") == name]
            passes = (sum(t["reference_passes"] for t in ledger["measured"])
                      if name == "SuperML pilots" else
                      record["reference"]["agents"][name]["passes_on_shared_tasks"])
            self.assertEqual(row[-1].strip("*"), f"{passes}/18")
            actual = [None if cell == "—" else float(cell) for cell in row[1:-1]]
            self.assertEqual(actual, [scores[i] for i in (3, 2, 5, 0, 1, 4)])

    def test_historical_pair_hash_survives_skill_edits(self):
        from benchmarks.system.skill_choice import digest, register
        receipt = compare.read(superml.ROOT / "benchmarks/system/skill-choice-c61-results.json")
        self.assertEqual(digest(register()), receipt["freeze"]["registration_sha256"])

    def test_integrations_and_hook(self):
        root = superml.ROOT
        claude = compare.read(root / ".claude-plugin/plugin.json")
        market = compare.read(root / ".claude-plugin/marketplace.json")["plugins"][0]
        cursor = compare.read(root / ".cursor-plugin/plugin.json")
        gemini = compare.read(root / "gemini-extension.json")
        self.assertTrue((root / gemini["contextFileName"]).is_file())
        for manifest in (market, cursor, gemini):
            for key in ("name", "version", "description"):
                self.assertEqual(manifest[key], claude[key])
        hook = subprocess.check_output(["bash", "hooks/run-hook.cmd", "session-start"], cwd=root)
        context = json.loads(hook)["hookSpecificOutput"]
        self.assertEqual(context["hookEventName"], "SessionStart")
        self.assertIn("ml-verify", context["additionalContext"])

    def test_public_links(self):
        for name in ("README.md", "README.ru.md", "BENCHMARKS.md", "GUIDE.md",
                     ".codex/INSTALL.md", "CONTRIBUTING.md"):
            path = superml.ROOT / name
            for dest in re.findall(r"\]\(([^)]+)\)", path.read_text()):
                if dest.startswith(("https://", "#")):
                    continue
                self.assertTrue((path.parent / dest.split("#")[0]).exists(), (name, dest))


if __name__ == "__main__":
    unittest.main()
