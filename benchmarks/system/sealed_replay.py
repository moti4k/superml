"""Compare the registered and legacy sealed workflows on the fixed C22 suite."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from ml_system.fit_budget import sha
from ml_system.runner import paired_interval
from ml_system.sealed import prepare, read, task_from, write

from .run import FILES, load_source


def sandbox(output, private_paths):
    """Build the policy used on a macOS benchmark host."""
    rules = ["(version 1)", "(allow default)", "(deny network*)"]
    for path in private_paths:
        rules.append(f"(deny file-read* (subpath {json.dumps(str(path.resolve()))}))")
    pol = output / "fit.sb"
    pol.write_text("\n".join(rules) + "\n")
    return ["/usr/bin/sandbox-exec", "-f", str(pol)]


def run_command(arguments, isolate=()):
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    start = perf_counter()
    subprocess.run([*isolate, sys.executable, "-m", "ml_system.sealed", *map(str, arguments)],
                   check=True, env=env)
    return perf_counter() - start


def assert_isolation(isolate, paths):
    if not isolate:
        return
    probe = """
from pathlib import Path
import socket
import sys
for filename in sys.argv[1:]:
    try:
        Path(filename).read_bytes()
    except PermissionError:
        pass
    else:
        raise RuntimeError(f"Sensitive path readable: {filename}")
try:
    socket.create_connection(("127.0.0.1", 9), timeout=1)
except PermissionError:
    pass
else:
    raise RuntimeError("The network restriction did not activate")
"""
    subprocess.run([*isolate, sys.executable, "-c", probe, *map(str, paths)], check=True)


def legacy_copy(source, destination):
    shutil.copytree(source, destination)
    registration_path = destination / "public" / "registration.json"
    old = read(registration_path)
    for key in ("format_version", "development_splits_sha256"):
        old.pop(key)
    registration_path.unlink()
    write(registration_path, old)
    (destination / "public" / "development-splits.json").unlink()


def fit_count_legacy(location, receipt):
    records = [json.loads(row) for row in (location / "search" / "events.jsonl").read_text().splitlines()]
    cv = sum(row["phase"] == "development" for row in records)
    nested = sum(row["phase"] == "final_refit" for row in records)
    return {"cv_attempts": cv, "unused_nested_refits": nested,
            "export_refits": len(receipt["sealed"]["recipes"]),
            "attempts": cv + nested + len(receipt["sealed"]["recipes"])}


def evaluate(name, csv, contract, sources, output, protocol, use_sandbox):
    location = output / name
    location.mkdir()
    registered, legacy = (location / name for name in ("registered", "legacy"))
    prepare(contract, csv, registered)
    legacy_copy(registered, legacy)
    private = [directory / "private" for directory in (registered, legacy)]
    isolate = sandbox(location, [csv, *sources, *private]) if use_sandbox else ()
    assert_isolation(isolate, [csv, *sources, *(path / "targets.parquet" for path in private)])
    reports = {}
    for mode, directory in (("legacy", legacy), ("registered", registered)):
        elapsed = run_command(("fit", directory), isolate)
        verify = location / f"{mode}-export-check.json"
        run_command(("verify-export", directory, "--out", verify), isolate)
        grade = location / f"{mode}-grade.json"
        run_command(("grade", directory, "--out", grade))
        result = read(grade)
        result["fit_seconds_wall"] = elapsed
        result["export_replay"] = read(verify)
        if mode == "legacy":
            result["legacy_fit_count"] = fit_count_legacy(directory, result)
        reports[mode] = result
    assert reports["legacy"]["population_sha256"] == reports["registered"]["population_sha256"]
    assert reports["legacy"]["targets_sha256"] == reports["registered"]["targets_sha256"]
    task = task_from(contract)
    targets = pd.read_parquet(registered / "private/targets.parquet")
    labels = reports["registered"]["sealed"]["class_order"]
    predictions = [pd.read_parquet(directory / "sealed/predictions.parquet") for directory in (registered, legacy)]
    if not all(table.index.equals(targets.index) and table.columns.equals(predictions[0].columns)
               for table in predictions):
        raise ValueError("Both workflows must score exactly the same rows and class order")
    chosen, prior = (table.to_numpy() if task.classification else table.iloc[:, 0].to_numpy() for table in predictions)
    delta = (reports["registered"]["metric_value"] - reports["legacy"]["metric_value"]) * (1 if task.higher else -1)
    return {
        "scope": protocol["scopes"][name], "csv_sha256": sha(csv), "contract": contract,
        "registered_vs_legacy_gain": delta,
        "registered_vs_legacy_95_interval": paired_interval(
            task, targets["target"].to_numpy(), chosen, prior, np.array(labels) if labels is not None else None,
            targets["unit"].to_numpy(), contract["search"]["seed"],
        ),
        "sandbox_check": "labels, source files and network denied" if use_sandbox else "not exercised",
        "reports": reports,
    }


def run(protocol, electricity, cache, output, use_sandbox):
    register = read(protocol)
    output.mkdir(parents=True, exist_ok=False)
    generated = output / "generated"
    generated.mkdir()
    if sha(electricity) != register["electricity"]["csv_sha256"]:
        raise ValueError("Electricity CSV does not match the registered conversion")
    options = register["search"]
    inputs = [("electricity", electricity, register["electricity"]["task"], [])]
    for name in register["archived_cases"]:
        frame, task = load_source(name, cache)
        csv = generated / f"{name}.csv"
        frame.to_csv(csv, index=False)
        inputs.append((name, csv, asdict(task), [cache / FILES[name]["filename"]]))
    cases = {}
    for name, csv, task, files in inputs:
        contract = {"task": task, "search": options}
        cases[name] = evaluate(name, csv, contract, files, output, register, use_sandbox)
        write(output / f"{name}-receipt.json", cases[name])
    return {"protocol_sha256": sha(protocol), "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("electricity", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--macos-sandbox", action="store_true")
    args = parser.parse_args()
    report = run(args.protocol, args.electricity, args.cache, args.output, args.macos_sandbox)
    write(args.output / "report.json", report)


if __name__ == "__main__":
    main()
