"""Verify an uninterrupted workflow and a resumed workflow agree on their research evidence."""

import argparse
import os
from pathlib import Path
import shutil
from unittest.mock import patch

from ml_system.campaign.research_index import materialize, snapshot_checksum
from ml_system.fit_budget import sha
from ml_system.runner import write_json
from ml_system.sealed import read
from ml_system.workflow import INDEX_ENV, command, run


class BeforeFit(InterruptedError):
    """Stop a trial after registration and before opening the research inputs in fit."""


def interrupt(arguments, **options):
    if arguments[2] == "fit":
        raise BeforeFit
    return command(arguments, **options)


def trial(protocol, c29, index, output, masks, *, resume_index=None):
    spec = read(protocol)
    resumed_source = resume_index or index
    with materialize(index) as raw:
        expected = snapshot_checksum(raw)
    with materialize(resumed_source) as raw:
        if snapshot_checksum(raw) != expected:
            raise ValueError("Both arms must use the same SQLite database")
    output.mkdir()
    results = {}
    for case, config in spec["cases"].items():
        original = c29 / case
        source = original / "source.csv"
        if sha(source) != config["source_sha256"]:
            raise ValueError(f"{case} input drifted from C29")
        contract = output / f"{case}.json"
        registered = read(original / "42/paired_evidence/public/registration.json")
        write_json(contract, registered["contract"])
        aliases = sorted(set(masks) | set(original.glob("*/*/public/train.parquet"))
                         | set(original.glob("*/*/private/targets.parquet")))
        extension = ".sqlite3.gz" if resumed_source.suffix == ".gz" else ".sqlite3"
        operator = output / f"{case}-external{extension}"
        shutil.copyfile(resumed_source, operator)
        fresh, resumed = (output / f"{case}-{suffix}" for suffix in ("fresh", "resumed"))
        args = {"isolation": "macos", "held_copies": aliases}
        with patch.dict(os.environ, {INDEX_ENV: str(index)}):
            a = run(contract, source, fresh, **args)
        # Its public fit rows and held labels are two more copies of the input.
        other_copies = [fresh / "public/train.parquet", fresh / "private/targets.parquet"]
        args["held_copies"] = [*aliases, *other_copies]
        with patch.dict(os.environ, {INDEX_ENV: str(operator)}):
            with patch("ml_system.workflow.command", side_effect=interrupt):
                try:
                    run(contract, source, resumed, **args)
                except BeforeFit:
                    pass
                else:
                    raise RuntimeError("The workflow did not stop before fit")
            if (resumed / "search").exists():
                raise RuntimeError("Search unexpectedly started before the index was replaced")
            operator.unlink()
            with patch("ml_system.workflow.load_catalog", side_effect=AssertionError("Already frozen")):
                b = run(contract, source, resumed, **args)
        pinned = read(resumed / "workflow-inputs.json")
        if a["inputs"]["research_index_sha256"] != expected or pinned["research_index_sha256"] != expected:
            raise ValueError(f"{case} froze a different research database")
        checked = ("search/research.json", "search/plan.json", "search/selection.json",
                   "public/development-splits.json", "sealed/predictions.parquet", "sealed/predictions-baseline.parquet")
        checks = {}
        for file in checked:
            checks[file] = sha(fresh / file)
            if checks[file] != sha(resumed / file):
                raise ValueError(f"{case} replay differs in {file}")
        selection = read(resumed / "search/selection.json")
        paired = selection["development"]["paired_screen"]
        if paired["recipe"] != config["recipe"] or paired["control"] != config["parent"]:
            raise ValueError(f"{case} lost the intended evidence comparison")
        summary = {k: b["evaluation"][k] for k in (
            "metric", "held_rows", "population_sha256", "metric_value", "baseline_metric_value",
            "evaluation_scope", "targets_sha256", "evaluator_sha256", "grader_sha256",
        )}
        if any(a["evaluation"][key] != value for key, value in summary.items()):
            raise ValueError(f"{case} replay evaluation differs")
        if a["export"]["checks"] != b["export"]["checks"]:
            raise ValueError(f"{case} replay export checks differ")
        results[case] = {
            **summary, "paired_screen": paired, "matched_files": checks,
            "research_index_sha256": pinned["research_index_sha256"],
            "idea_snapshot_sha256": pinned["idea_snapshot_sha256"],
            "recipe_binding": read(resumed / "search/plan.json")["evidence_slot"],
            "fit_attempts": b["evaluation"]["sealed"]["fit_budget"]["attempts"],
            "export_checks": b["export"]["checks"],
            "resumed_isolation": b["isolation"],
        }
    write_json(output / "comparison.json", {
        "experiment": spec["experiment"], "protocol_sha256": sha(protocol), "trial_sha256": sha(Path(__file__)),
        "snapshot_inputs": {"fresh_file_sha256": sha(index), "resumed_file_sha256": sha(resumed_source),
                            "sqlite_sha256": expected, "resumed_packed": resumed_source.suffix == ".gz"},
        "results": results, "scope": spec["scope"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "c29", "index", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--hide-held-copy", type=Path, action="append", default=[])
    parser.add_argument("--resume-index", type=Path, help="Optional second encoding of the same SQLite snapshot")
    args = parser.parse_args()
    trial(args.protocol, args.c29.resolve(), args.index.resolve(), args.output.resolve(),
          [p.resolve() for p in args.hide_held_copy], resume_index=args.resume_index.resolve() if args.resume_index else None)


if __name__ == "__main__":
    main()
