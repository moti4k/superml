"""Fit and independently grade the preregistered C28 calendar ablation."""

import argparse
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.campaign.blind import digest
from ml_system.fit_budget import FitBudget, sha
from ml_system.runner import RECIPES, predict_file
from ml_system.recipes import build
from ml_system.sealed import prepare, prepared, read, task_from, write
from ml_system.task import digest_indices, feature_frame, score

from .run import FILES, load_source


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "evidence-vs-guided-20261210-results.json"


def register(protocol_path, spec, cache, out):
    source_manifest = ROOT / "data.json"
    if (sha(source_manifest) != spec["source_manifest_sha256"]
            or sha(REFERENCE) != spec["reference_report_sha256"]):
        raise ValueError("The source manifest or prior comparison changed")
    out.mkdir(parents=True, exist_ok=False)
    cases = {}
    for case in spec["contexts"]:
        name = case["name"]
        frame, task = load_source(name, cache)
        task = replace(task, features=tuple(spec["common_inputs"]))
        csv = out / f"{name}.csv"
        frame.to_csv(csv, index=False)
        prepare({"task": asdict(task), "search": spec["split"]}, csv, out / name)
        _, registration = prepared(out / name)
        dates = frame[task.time]
        split_date = np.unique(dates)[-max(1, dates.nunique() // 4)]
        cases[name] = {
            "source_archive_sha256": FILES[name]["sha256"], "registration_sha256": digest(registration),
            "first_held_date": str(split_date), "last_held_date": str(dates.max()),
        }
    write(out / "registration.json", {"protocol_sha256": sha(protocol_path), "cases": cases})


def fit(spec, out, registration):
    if len(spec["arms"]) != spec["max_fits_per_context"]:
        raise ValueError("Register exactly one fit per arm")
    for name, context in registration["cases"].items():
        location = out / name
        public, case = prepared(location)
        if digest(case) != context["registration_sha256"]:
            raise ValueError(f"Prepared data do not match C28 registration: {name}")
        task = task_from(case["contract"])
        train = pd.read_parquet(public / "train.parquet")
        held = pd.read_parquet(public / "holdout.parquet")
        x, test = (feature_frame(frame, task) for frame in (train, held))
        y = train[task.target].to_numpy()
        budget = FitBudget(location / "attempts", spec["max_fits_per_context"])
        receipts = {}
        predictions = {}
        with threadpool_limits(limits=1):
            for arm, choice in spec["arms"].items():
                recipe = RECIPES[choice["recipe"]]
                interaction = choice.get("interaction")
                if interaction == "hour_by_workingday":
                    recipe = replace(recipe, engineering="hour_profile")
                elif interaction is not None:
                    raise ValueError(f"Unregistered calendar interaction: {interaction}")

                def train_and_save(path):
                    model = build(task, recipe, spec["split"]["seed"]).fit(x, y)
                    joblib.dump({"task": task, "models": [model], "labels": None, "features": list(x.columns)},
                                path, compress=3)

                model_path = budget.attempt(phase="refit", recipe=arm, fold=None,
                                            suffix=".joblib", produce=train_and_save)
                if model_path is None:
                    raise RuntimeError(f"Registered fit failed for {name}/{arm}")
                bundle = joblib.load(model_path)
                values = bundle["models"][0].predict(test)
                replay = predict_file(test, model_path)[task.target]
                if not np.isfinite(values).all() or not np.array_equal(values, replay):
                    raise ValueError(f"Native and exported predictions differ for {name}/{arm}")
                predictions[arm] = values
                receipts[arm] = {"model_sha256": sha(model_path), "recipe": choice,
                                 "model_inputs": list(x.columns), "export_check": "exact"}
        destination = location / "predictions.parquet"
        pd.DataFrame(predictions, index=held.index).to_parquet(destination)
        write(location / "prediction-receipt.json", {
            "registration_sha256": digest(case), "predictions_sha256": sha(destination), "models": receipts,
            "attempts_sha256": digest(budget.records()), "budget": budget.summary(),
            "versions": {package: version(package) for package in ("numpy", "pandas", "scikit-learn", "pyarrow")},
        })


def paired_results(task, truth, predictions, contrasts, config):
    y = truth["target"].to_numpy()
    values = predictions.to_numpy()
    native_scores = {key: score(task, y, predictions[key].to_numpy()) for key in predictions}
    if task.metric == "rmsle":
        values = np.log1p(np.maximum(values, 0))
        y = np.log1p(y)
    elif task.metric != "rmse":
        raise ValueError("The paired ablation supports RMSE and RMSLE")
    squared = (values - y[:, None]) ** 2
    _, blocks = np.unique(truth["unit"], return_inverse=True)
    weights = np.bincount(blocks)
    if len(weights) < 2:
        raise ValueError("Two held time blocks are needed")
    sums = np.column_stack([np.bincount(blocks, weights=column) for column in squared.T])
    rng = np.random.default_rng(config["seed"])
    sample = rng.integers(len(weights), size=(config["draws"], len(weights)))
    replicates = np.sqrt(sums[sample].sum(axis=1) / weights[sample].sum(axis=1)[:, None])
    points = np.array(list(native_scores.values()))
    results = {}
    for contrast, coefficients in contrasts.items():
        if set(coefficients) - set(predictions):
            raise ValueError(f"Unknown prediction arm in contrast: {contrast}")
        vector = np.array([coefficients.get(arm, 0) for arm in predictions])
        bounds = np.quantile(replicates @ vector, [.025, .975])
        results[contrast] = {"gain": float(points @ vector), "paired_95_interval": bounds.tolist()}
    return native_scores, results, len(weights)


def grade(spec, out, registration):
    if sha(REFERENCE) != spec["reference_report_sha256"]:
        raise ValueError("The reference report changed")
    reference = {
        row["dataset"]: row for row in read(REFERENCE)["comparisons"] if row["seed"] == spec["split"]["seed"]
    }
    cases = {}
    for context in spec["contexts"]:
        name = context["name"]
        location = out / name
        public, case = prepared(location)
        receipt = read(location / "prediction-receipt.json")
        prediction_path = location / "predictions.parquet"
        truth_path = location / "private" / "targets.parquet"
        if (receipt["registration_sha256"] != registration["cases"][name]["registration_sha256"]
                or receipt["registration_sha256"] != digest(case)
                or sha(prediction_path) != receipt["predictions_sha256"]
                or sha(truth_path) != case["targets_sha256"]):
            raise ValueError(f"Unregistered evaluation artifacts for {name}")
        task = task_from(case["contract"])
        truth, predictions = (pd.read_parquet(path) for path in (truth_path, prediction_path))
        holdout = pd.read_parquet(public / "holdout.parquet")
        if (list(predictions) != list(spec["arms"]) or not predictions.index.equals(truth.index)
                or not holdout.index.equals(truth.index)
                or digest_indices(truth.index) != case["panels"]["holdout"]["ids_sha256"]):
            raise ValueError(f"Row order or prediction columns differ for {name}")
        budget = FitBudget(location / "attempts", spec["max_fits_per_context"])
        attempts = budget.records()
        if (receipt["attempts_sha256"] != digest(attempts) or receipt["budget"] != budget.summary()
                or set(receipt["models"]) != set(spec["arms"])
                or {item["recipe"] for item in attempts} != set(spec["arms"])
                or receipt["budget"]["attempts"] != spec["max_fits_per_context"]
                or receipt["budget"]["refit"]["ok"] != spec["max_fits_per_context"]):
            raise ValueError(f"Unmatched fit budget for {name}")
        for item in attempts:
            expected = receipt["models"][item["recipe"]]["model_sha256"]
            if expected != item["artifact_sha256"] or expected != sha(budget.directory / item["artifact"]):
                raise ValueError(f"Model hash differs from the frozen fit: {name}/{item['recipe']}")
        population = digest({"source_sha256": case["source_sha256"], "ids_sha256": digest_indices(truth.index)})
        if context.get("expected_reference") == "C23":
            prior = reference[name]["reports"]["guided"]
            if (prior["population_sha256"] != population or prior["targets_sha256"] != case["targets_sha256"]):
                raise ValueError(f"The C23 population was not reproduced for {name}")
        scores, contrasts, blocks = paired_results(task, truth, predictions, spec["contrasts"], spec["bootstrap"])
        slices = {}
        for flag, label in ((0, "nonworking_day"), (1, "working_day")):
            mask = holdout["workingday"] == flag
            slices[label] = {"rows": int(mask.sum()), "scores": {
                arm: score(task, truth.loc[mask, "target"].to_numpy(), column[mask].to_numpy())
                for arm, column in predictions.items()
            }}
        cases[name] = {
            "scope": context["scope"], "metric": task.metric, "held_rows": len(truth), "time_blocks": blocks,
            "development_rows": case["panels"]["train"]["rows"], "population_sha256": population,
            "held_target_sha256": case["targets_sha256"], "source_csv_sha256": case["source_sha256"],
            "c23_population_reproduced": context.get("expected_reference") == "C23",
            "scores": scores, "contrasts": contrasts, "slices": slices, "prediction_receipt": receipt,
        }
    supported = [contrast for contrast in spec["contrasts"] if
                 all(case["contrasts"][contrast]["paired_95_interval"][0] > 0 for case in cases.values())]
    return {"experiment": spec["experiment"], "registration": registration, "cases": cases,
            "consistent_positive_contrasts": supported, "grader_sha256": sha(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit", "grade"))
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    spec = read(args.protocol)
    if args.phase == "prepare":
        if args.cache is None:
            parser.error("--cache is required during prepare")
        args.cache.mkdir(parents=True, exist_ok=True)
        register(args.protocol, spec, args.cache, args.output)
        return
    registration = read(args.output / "registration.json")
    if registration["protocol_sha256"] != sha(args.protocol):
        raise ValueError("The C28 protocol changed after preparation")
    if args.phase == "fit":
        fit(spec, args.output, registration)
    else:
        write(args.output / "report.json", grade(spec, args.output, registration))


if __name__ == "__main__":
    main()
