"""Verify an uninterrupted workflow and a resumed workflow agree on their research evidence."""

import argparse
import os
from pathlib import Path
import shutil
from unittest.mock import patch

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


def trial(protocol, c29, index, output, masks):
    spec = read(protocol)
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
        operator = output / f"{case}-external.sqlite3"
        shutil.copyfile(index, operator)
        fresh, resumed = (output / f"{case}-{suffix}" for suffix in ("fresh", "resumed"))
        args = {"isolation": "macos", "held_copies": aliases}
        with patch.dict(os.environ, {INDEX_ENV: str(operator)}):
            a = run(contract, source, fresh, **args)
            # Its public fit rows and held labels are two more copies of the input.
            other_copies = [fresh / "public/train.parquet", fresh / "private/targets.parquet"]
            args["held_copies"] = [*aliases, *other_copies]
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
        )}
        if any(a["evaluation"][key] != value for key, value in summary.items()):
            raise ValueError(f"{case} replay score differs")
        results[case] = {
            **summary, "paired_screen": paired, "matched_files": checks,
            "research_index_sha256": pinned["research_index_sha256"],
            "idea_snapshot_sha256": pinned["idea_snapshot_sha256"],
            "recipe_binding": read(resumed / "search/plan.json")["evidence_slot"],
            "fit_attempts": b["evaluation"]["sealed"]["fit_budget"]["attempts"],
            "resumed_isolation": b["isolation"],
        }
    write_json(output / "comparison.json", {
        "experiment": spec["experiment"], "protocol_sha256": sha(protocol), "trial_sha256": sha(Path(__file__)),
        "results": results, "scope": spec["scope"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "c29", "index", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--hide-held-copy", type=Path, action="append", default=[])
    args = parser.parse_args()
    trial(args.protocol, args.c29.resolve(), args.index.resolve(), args.output.resolve(),
          [p.resolve() for p in args.hide_held_copy])


if __name__ == "__main__":
    main()
