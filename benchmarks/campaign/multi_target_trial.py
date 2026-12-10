"""Measure multi-target workflow selection on two pinned grouped regression tasks."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from .mle_nomad_trial import split_group
from ml_system.fit_budget import FitBudget, sha
from ml_system.runner import write_json
from ml_system.sealed import read, task_from
from ml_system.task import regression_errors
from ml_system.workflow import run


def prepare(name, config, source, out):
    if sha(source) != config["source_sha256"]:
        raise ValueError(f"{name} source does not match the preregistered bytes")
    frame = pd.read_csv(source) if name == "energy" else pd.read_parquet(source)
    if len(frame) != config["rows"]:
        raise ValueError(f"{name} source row count differs")
    if name == "energy":
        frame["building_shape"] = frame["X1"]
        if frame["building_shape"].nunique() != 12:
            raise ValueError("Unexpected building shape count")
    else:
        frame["composition"] = split_group(frame)
    frame.to_csv(out, index=False)


def extract(location, result, task, recipes, maximum):
    attempts = FitBudget(location / "search" / "attempts", maximum)
    truth = task.target_values(pd.read_parquet(location / "public" / "train.parquet"))
    folds = read(location / "public" / "development-splits.json")
    rows = np.concatenate([fold["evaluate"] for fold in folds])
    selection = read(location / "search" / "selection.json")["development"]
    scores = {}
    for recipe in recipes:
        events = [entry for entry in attempts.records() if entry["recipe"] == recipe]
        parts = sorted((entry for entry in events if entry["phase"] == "development" and entry["status"] == "ok"),
                       key=lambda entry: entry["fold"])
        if [entry["fold"] for entry in parts] != list(range(len(folds))):
            raise ValueError(f"Incomplete development forecasts for {recipe}")
        predictions = np.concatenate([np.load(attempts.directory / entry["artifact"], allow_pickle=False)
                                      for entry in parts])
        metrics = regression_errors(task, truth[rows], predictions)
        if not np.isclose(metrics.mean(), selection["pooled_oof"][recipe], atol=1e-14, rtol=0):
            raise ValueError("Independent calculation disagrees with development selection")
        scores[recipe] = {
            "mean": float(metrics.mean()),
            "targets": dict(zip(task.targets, metrics.tolist(), strict=True)),
            "fold_prediction_sha256": [entry["artifact_sha256"] for entry in parts],
            "fit_attempts": len(events),
            "fit_seconds": sum(entry.get("seconds", 0) for entry in events),
        }
    return {
        "development": scores, "selection": selection, "result": result,
        "public_data": read(location / "public" / "registration.json")["panels"],
        "split_sha256": sha(location / "public" / "development-splits.json"),
        "research_sha256": sha(location / "search" / "research.json"),
    }


def trial(protocol, energy, nomad, output, masks):
    spec = read(protocol)
    output.mkdir(parents=True)
    results = {}
    recipes = [spec["control"], spec["candidate"]]
    for name, source in (("energy", energy), ("nomad", nomad)):
        config = spec["tasks"][name]
        inputs = output / f"{name}.csv"
        prepare(name, config, source, inputs)
        held_copies = {source.resolve(), *masks}
        results[name] = {}
        for seed in spec["seeds"]:
            contract = deepcopy(config["contract"])
            contract["search"] = {**spec["search"], "seed": seed}
            config_file = output / f"{name}-{seed}.json"
            write_json(config_file, contract)
            location = output / f"{name}-{seed}"
            result = run(config_file, inputs, location, isolation="macos", held_copies=sorted(held_copies))
            results[name][str(seed)] = extract(location, result, task_from(contract), recipes,
                                               spec["search"]["max_fits"])
            # A different seed's public training panel can contain this seed's held labels.
            held_copies.update((location / "public" / "train.parquet", location / "private" / "targets.parquet"))
    write_json(output / "comparison.json", {
        "experiment": spec["experiment"], "protocol_sha256": sha(protocol),
        "trial_sha256": sha(Path(__file__)), "results": results,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "energy", "nomad", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mask", type=Path, action="append", default=[])
    args = parser.parse_args()
    trial(args.protocol, args.energy, args.nomad, args.output, [p.resolve() for p in args.mask])


if __name__ == "__main__":
    main()
