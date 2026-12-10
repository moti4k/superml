"""Compare the evidence and guided shortlists with the same sealed fit budget."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system.fit_budget import sha
from ml_system.runner import paired_interval
from ml_system.sealed import prepare, read, write
from ml_system.task import feature_frame

from .run import FILES, load_source
from .sealed_replay import assert_isolation, run_command, sandbox


def fit_and_grade(output, isolate):
    elapsed = run_command(("fit", output), isolate)
    receipt = output / "export-check.json"
    grade = output / "grade.json"
    run_command(("verify-export", output, "--out", receipt), isolate)
    run_command(("grade", output, "--out", grade))
    plan = read(output / "search" / "plan.json")
    selection = read(output / "search" / "selection.json")["development"]
    return {
        **read(grade), "export_check": read(receipt), "fit_seconds_wall": elapsed,
        "plan": {key: plan[key] for key in ("candidates", "evidence_slot", "implementation_sha256", "versions")},
        "paired_screen": selection.get("paired_screen"),
    }


def compare(job):
    case, seed, options, modes, output, frame_path, task, raw_archive, macos = job
    output.mkdir()
    roots = {mode: output / mode for mode in modes}
    research = {"provider": "kaggle", "contest": case["competitor"],
                "description": case["description"], "traits": case["traits"]}
    for mode, root in roots.items():
        prepare({"task": asdict(task), "search": {**options, "seed": seed, "policy": mode},
                 "research": research}, frame_path, root)
    private = [root / "private" for root in roots.values()]
    sources = [frame_path, raw_archive]
    isolate = sandbox(output, [*sources, *private]) if macos else ()
    assert_isolation(isolate, [*sources, *(path / "targets.parquet" for path in private)])
    reports = {mode: fit_and_grade(roots[mode], isolate) for mode in modes}
    control, candidate = (reports[mode] for mode in modes)
    if (control["population_sha256"] != candidate["population_sha256"]
            or control["targets_sha256"] != candidate["targets_sha256"]):
        raise ValueError("The two policies were scored on different holdouts")
    public_hashes = [read(root / "public" / "registration.json")["development_splits_sha256"] for root in roots.values()]
    if len(set(public_hashes)) != 1:
        raise ValueError("The two policies trained on different development splits")
    tables = [pd.read_parquet(roots[mode] / "sealed/predictions.parquet") for mode in modes]
    truth = pd.read_parquet(roots[modes[0]] / "private/targets.parquet")
    if not all(table.index.equals(truth.index) and table.columns.equals(tables[0].columns) for table in tables):
        raise ValueError("The two prediction files do not have matching row and column order")
    reference, selected = (table.to_numpy() if task.classification else table.iloc[:, 0].to_numpy()
                           for table in tables)
    labels = candidate["sealed"]["class_order"]
    y = truth["target"].to_numpy()
    interval = paired_interval(task, y, selected, reference, np.array(labels) if labels is not None else None,
                               truth["unit"].to_numpy(), seed)
    changed = control["plan"]["candidates"] != candidate["plan"]["candidates"]
    if case.get("abstention_expected") and changed:
        raise ValueError("The policy offered a recipe without its required evidence in the abstention control")
    for mode, report in reports.items():
        budget = report["sealed"]["fit_budget"]
        candidates = len(report["plan"]["candidates"])
        expected = candidates + min(candidates, options["finalists"]) * (options["folds"] - 1)
        if (budget["attempts"] > options["max_fits"] or budget["development"]["ok"] != expected
                or budget["development"]["failed"] or budget["development"]["started"]):
            raise ValueError(f"{mode} did not complete the registered common fit budget")
    outcome = {
        "dataset": case["name"], "family": case["family"], "seed": seed,
        "source_sha256": sha(frame_path), "development_splits_sha256": public_hashes[0],
        "sandbox_check": "sources, held labels and network denied" if macos else "not exercised",
        "shortlist_changed": changed, "same_predictions": np.array_equal(reference, selected),
        "gain": (candidate["metric_value"] - control["metric_value"]) * (1 if task.higher else -1),
        "paired_95_interval": interval, "reports": reports,
    }
    write(output / "comparison.json", outcome)
    return outcome


def summarize(rows):
    changed = [row for row in rows if row["shortlist_changed"]]
    families = {row["family"] for row in changed}
    positive = [
        family for family in sorted(families)
        if all(row["paired_95_interval"] and row["paired_95_interval"][0] > 0
               for row in changed if row["family"] == family)
    ]
    losses = [f'{row["dataset"]}:{row["seed"]}' for row in changed
              if row["paired_95_interval"] and row["paired_95_interval"][1] < 0]
    preservation = all(row["same_predictions"] for row in rows if not row["shortlist_changed"])
    return {"changed": len(changed), "positively_confirmed_families": positive, "credible_losses": losses,
            "unchanged_shortlists_preserved_predictions": preservation,
            "promote": len(positive) >= 2 and not losses and preservation}


def run(protocol, cache, output, macos, workers):
    register = read(protocol)
    output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for case in register["cases"]:
        name = case["name"]
        frame, task = load_source(name, cache)
        if case.get("calendar_only"):
            task = replace(task, features=task.calendar)
        # Preserve feature dtypes from the pinned input when converting it to CSV.
        categorical = feature_frame(frame, task).select_dtypes(include=["object", "string", "category"])
        if not task.text:
            task = replace(task, categorical=tuple(categorical.columns))
        directory = output / name
        directory.mkdir()
        csv = directory / "source.csv"
        frame.to_csv(csv, index=False)
        jobs.extend((case, seed, register["search"], register["modes"], directory / str(seed),
                     csv, task, cache / FILES[name]["filename"], macos) for seed in register["seeds"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(compare, jobs))
    return {"protocol_sha256": sha(protocol), "summary": summarize(rows), "comparisons": rows,
            "workers": workers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--macos-sandbox", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    result = run(args.protocol, args.cache, args.output, args.macos_sandbox, args.workers)
    write(args.output / "report.json", result)


if __name__ == "__main__":
    main()
