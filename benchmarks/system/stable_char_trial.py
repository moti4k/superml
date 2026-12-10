"""Compare a deterministic character cap on fixed held text splits."""

import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.campaign.blind import digest
from ml_system.campaign.code_snapshot import verify
from ml_system.fit_budget import sha
from ml_system.recipes import build
from ml_system.runner import RECIPES, paired_interval, predictions
from ml_system.sealed import read, task_from, write
from ml_system.task import feature_frame, score


def fit(protocol, data, out):
    out.mkdir(parents=True, exist_ok=False)
    for name, spec in protocol["cases"].items():
        task = task_from({"task": spec["task"]})
        train, held = (pd.read_parquet(verify(data / name / file, spec["files"][file]))
                       for file in ("public/train.parquet", "public/holdout.parquet"))
        verify(data / name / "public/registration.json", spec["files"]["public/registration.json"])
        folder = out / name
        folder.mkdir()
        x, y = feature_frame(train, task), train[task.target].to_numpy()
        labels = np.unique(y)
        records = {}
        for recipe in protocol["recipes"]:
            started = perf_counter()
            with threadpool_limits(limits=1):
                model = build(task, RECIPES[recipe], protocol["seed"]).fit(x, y)
                forecast = predictions(model, held, task, labels)
                encoder = model["columntransformer"].named_transformers_[RECIPES[recipe].encoding]
                terms = encoder.get_feature_names_out().tolist()
                artifact = folder / f"{recipe}.joblib"
                joblib.dump(model, artifact, compress=3)
                if not np.array_equal(forecast, predictions(joblib.load(artifact), held, task, labels)):
                    raise ValueError("An exported vocabulary or model did not reproduce its held predictions")
            target = folder / f"{recipe}.parquet"
            pd.DataFrame(forecast, index=held.index).to_parquet(target)
            records[recipe] = {"feature_count": len(terms), "ordered_terms_sha256": digest(terms),
                               "export_sha256": sha(artifact), "predictions_sha256": sha(target),
                               "fit_and_export_seconds": perf_counter() - started, "export_matches": True}
        write(folder / "fit.json", {"recipes": records, "class_order": labels.tolist()})


def grade(protocol, data, out):
    for name, spec in protocol["cases"].items():
        folder = out / name
        task = task_from({"task": spec["task"]})
        file = "private/targets.parquet"
        targets = pd.read_parquet(verify(data / name / file, spec["files"][file]))
        receipt = read(folder / "fit.json")
        ys, labels = targets["target"].to_numpy(), np.array(receipt["class_order"])
        fingerprints, values = receipt["recipes"], {}
        for recipe in protocol["recipes"]:
            forecast = pd.read_parquet(verify(folder / f"{recipe}.parquet", fingerprints[recipe]["predictions_sha256"]))
            if not forecast.index.equals(targets.index):
                raise ValueError("The scored populations do not match in held row order")
            values[recipe] = forecast.to_numpy()
        control, stable = [values[recipe] for recipe in protocol["recipes"]]
        write(folder / "grade.json", {
            "metric": task.metric, "scores": {recipe: score(task, ys, p, labels) for recipe, p in values.items()},
            "held_rows": len(ys), "paired_95_interval": paired_interval(task, ys, stable, control, labels,
                                                                      targets["unit"].to_numpy(), protocol["seed"]),
            "within_host_prediction_max_difference": float(np.abs(control - stable).max()),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "grade"))
    parser.add_argument("protocol", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = {"fit": fit, "grade": grade}[args.phase]
    run(read(args.protocol), args.data, args.output)


if __name__ == "__main__":
    main()
