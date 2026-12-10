"""Inventory preparation status against the pinned MLE-bench v1 split files."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

import yaml

from ml_system.fit_budget import sha


REVISION = "3f3a50b15ed3a7362562dd3153bae373dde8f4d5"
SPLIT_SIZES = {"low": 22, "medium": 38, "high": 15, "split75": 75}


def inventory(reference, data):
    revision = subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(
        ["git", "-C", str(reference), "status", "--porcelain", "--", "mlebench", "experiments/splits"], text=True
    )
    if revision != REVISION or changes:
        raise ValueError("Check out the pinned, unmodified MLE-bench v1 revision")
    split_root = reference / "experiments" / "splits"
    split_files = {name: split_root / f"{name}.txt" for name in SPLIT_SIZES}
    memberships = {name: path.read_text().splitlines() for name, path in split_files.items()}
    for name, size in SPLIT_SIZES.items():
        if len(set(memberships[name])) != len(memberships[name]) or len(memberships[name]) != size:
            raise ValueError(f"Unexpected membership in MLE-bench split {name}")
    assignments = {task: name for name in ("low", "medium", "high") for task in memberships[name]}
    if set(assignments) != set(memberships["split75"]):
        raise ValueError("The complexity splits do not partition the benchmark suite")
    cases = {}
    for task in memberships["split75"]:
        folder = reference / "mlebench" / "competitions" / task
        config = yaml.safe_load((folder / "config.yaml").read_text())
        checksums = yaml.safe_load((folder / "checksums.yaml").read_text())
        expected_paths = {label: data / task / "prepared" / label for label in ("public", "private")}
        missing = {label: [file for file in sorted(checksums.get(label, {})) if not (path / file).is_file()]
                   for label, path in expected_paths.items()}
        required = {key: data / config["dataset"][key] for key in ("answers", "sample_submission")}
        status = "files_present_checksums_pending"
        if missing["private"] or not required["answers"].is_file():
            status = "held_files_missing"
        if not (expected_paths["public"].is_dir() and any(expected_paths["public"].iterdir())):
            status = "not_prepared_in_inventory_root"
        elif missing["public"] or not required["sample_submission"].is_file():
            status = "public_files_missing"
        cases[task] = {"split": assignments[task], "metric": config["grader"]["name"], "state": status}
    return {"mlebench_commit": revision, "split_sha256": {name: sha(path) for name, path in split_files.items()},
            "split_sizes": SPLIT_SIZES, "states": dict(Counter(case["state"] for case in cases.values())),
            "cases": cases, "scope": "filesystem presence audit, no grading or download attempts"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(args.reference, args.data), ensure_ascii=False, indent=2))
