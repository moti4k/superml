"""Test fit-only blend policies on previously unused binary dataset families."""

import argparse
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from ml_system.runner import paired_interval, write_json
from ml_system.task import digest_indices, make_splits, score

from .assessment import promote
from .blind import digest
from .tabular_search import BASE, LINEAR, configure_frame, fit_predict


def percentile(calibration, prediction):
    reference = np.sort(calibration)
    if not len(reference) or not np.isfinite(reference).all() or not np.isfinite(prediction).all():
        raise ValueError("The reference and predictions must contain finite values")
    left = np.searchsorted(reference, prediction, side="left")
    right = np.searchsorted(reference, prediction, side="right")
    return (left + right) / (2 * len(reference))


def choose_weight(predictions, target, weights, minimum_gain):
    a, b = predictions
    with_scores = [(weight, float(roc_auc_score(target, weight * a + (1 - weight) * b)))
                   for weight in weights]
    best_weight, best_score = max(with_scores, key=lambda pair: pair[1])
    control_weight, control_score = with_scores[0]
    weight = best_weight if best_score - control_score >= minimum_gain else control_weight
    return weight, with_scores


def evaluate(frame, spec, seed, registration, policy_sha, evaluator_sha):
    frame, task, x = configure_frame(frame, spec)
    _, held, inner = make_splits(frame, task, seed)
    fit, calibration = inner[0]
    target = frame[task.target].to_numpy()
    labels = np.unique(target)
    evaluation = x.iloc[np.concatenate([calibration, held])]
    groups = frame[task.group].to_numpy()[held] if task.group else held
    with threadpool_limits(limits=1):
        predictions = [fit_predict(task, recipe, x, x.iloc[fit], target[fit], evaluation, spec, seed, 1)
                       for recipe in (BASE, LINEAR)]
    cal_scores = [values[:len(calibration)] for values in predictions]
    raw = [values[len(calibration):] for values in predictions]
    if "weight_grid" in registration:
        weights = registration["weight_grid"]
        weight, cal_results = choose_weight(
            cal_scores, target[calibration] == labels[1], weights, registration["minimum_calibration_gain"],
        )
        reference = weights[0] * raw[0] + (1 - weights[0]) * raw[1]
        candidate = weight * raw[0] + (1 - weight) * raw[1]
        calibration_details = {"tree_weight": weight, "tree_weight_and_auc": cal_results}
    else:
        ranked = [percentile(cal, prediction) for cal, prediction in zip(cal_scores, raw, strict=True)]
        reference, candidate = [np.mean(components, axis=0) for components in (raw, ranked)]
        calibration_details = {"kind": "empirical-percentile"}
    candidate, reference = (np.column_stack((1 - p, p)) for p in (candidate, reference))
    y = target[held]
    population_sha = digest({"dataset_sha256": spec["sha256"], "indices_sha256": digest_indices(held)})

    def receipt(recipe, prediction):
        prediction_sha = sha256(np.asarray(prediction, dtype="<f8").tobytes()).hexdigest()
        return {
            "task": task.name, "metric": "roc_auc", "direction": "max", "precision": 12,
            "evidence": "independent_source_holdout", "test_population_sha256": population_sha,
            "evaluator_sha256": evaluator_sha, "prediction_sha256": prediction_sha,
            "artifact_sha256": digest({"recipe": recipe, "prediction_sha256": prediction_sha}),
            "score": score(task, y, prediction, labels),
            "average_precision": float(average_precision_score(y == labels[1], prediction[:, 1])),
        }

    return {
        "task": task.name, "family": spec["family"], "seed": seed, "policy_sha256": policy_sha,
        "split": task.split, "labels": [str(label) for label in labels], "held_units": len(np.unique(groups)),
        "partitions": {
            name: {"rows": len(rows), "indices_sha256": digest_indices(rows)}
            for name, rows in (("fit", fit), ("calibration", calibration), ("held", held))
        },
        "candidate": receipt(registration["variants"]["candidate"], candidate),
        "control": receipt(registration["variants"]["control"], reference),
        "calibration": calibration_details,
        "paired_gain_interval": paired_interval(
            task, y, candidate, reference, labels, groups, seed, trials=registration["bootstrap_trials"],
        ),
    }


def run(registration, data_dir):
    import arff

    policy_sha = digest(registration)
    environment = {name: version(name) for name in ("lightgbm", "scikit-learn", "numpy", "pandas", "liac-arff")}
    sources = registration["sources"]
    seeds = registration["seeds"]
    if registration["metric"] != "roc_auc" or not sources or not seeds:
        raise ValueError("Register an AUC experiment with independent datasets and seeds")
    if "weight_grid" in registration:
        weights = registration["weight_grid"]
        if not weights or len(set(weights)) != len(weights) or not all(0 <= weight <= 1 for weight in weights):
            raise ValueError("The fixed control and alternatives must be distinct blend weights in [0, 1]")
        if not 0 < registration["minimum_calibration_gain"] <= 1:
            raise ValueError("Require a positive improvement on the calibration partition")
    policy = {
        "candidate_sha256": policy_sha,
        "development_families": registration.get("development_families", ["kaggle-fraud-synthetic"]),
        "confirmation_families": sorted({source["family"] for source in sources}),
        "minimum_positive_families": registration["minimum_positive_families"],
        "confirmations": [{"task": source["name"], "family": source["family"], "seed": seed}
                          for source in sources for seed in seeds],
    }
    package = Path(__file__).resolve().parents[1]
    modules = ("task.py", "runner.py", "recipes.py", "campaign/blend_transfer.py", "campaign/tabular_search.py")
    evaluator_sha = digest({"modules": {name: sha256((package / name).read_bytes()).hexdigest() for name in modules},
                            "environment": environment})
    trials = []
    for spec in sources:
        path = data_dir / f'{spec["id"]}.arff'
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
                raise ValueError(f"Dataset source digest differs for {spec['name']}")
        with path.open(encoding="utf-8") as stream:
            source = arff.load(stream)
        frame = pd.DataFrame(source["data"], columns=[name for name, _ in source["attributes"]])
        for seed in seeds:
            trials.append(evaluate(frame, spec, seed, registration, policy_sha, evaluator_sha))
    return {"technique": registration.get("technique", "rank-transform"), "recipe_scope": registration["variants"],
            "registration_sha256": policy_sha, "environment": environment, "policy": policy,
            "trials": trials, "promotion": promote(policy, trials)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report path for each execution")
    result = run(json.loads(args.registration.read_text()), args.data_dir)
    write_json(args.out, result)
    print(json.dumps(result["promotion"], indent=2))


if __name__ == "__main__":
    main()
