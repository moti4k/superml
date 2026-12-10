"""Refit a frozen SuperML blend on complete development and export on all training rows."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ml_system.runner import write_json
from ml_system.task import Task, digest_indices, feature_frame, make_splits

from .blind import digest
from .tabular_search import Recipe, configure_frame, fit_predict, read_table


def run(archive, parent, output, threads):
    from sklearn.metrics import average_precision_score, roc_auc_score

    parent, output = Path(parent), Path(output)
    registration = json.loads((parent / "registration.json").read_text())
    frozen = json.loads((parent / "frozen.json").read_text())
    previous = json.loads((parent / "report.json").read_text())
    with Path(archive).open("rb") as file:
        archive_sha = file_digest(file, "sha256").hexdigest()
    if registration["archive_sha256"] != archive_sha or frozen["registration_sha256"] != digest(registration):
        raise ValueError("Frozen search receipt or source does not match")
    spec, seed = registration["task"], registration["seed"]
    frame, task, x = configure_frame(read_table(archive, spec["train_file"]), spec)
    y = (frame[task.target].to_numpy() == sorted(frame[task.target].unique())[1]).astype(np.int8)
    dev, hold, _ = make_splits(frame, task, seed, folds=3)
    if digest_indices(hold) != registration["holdout_sha256"]:
        raise ValueError("Holdout differs from the original split")
    selection = frozen["selected"]
    if not selection or any(weight <= 0 for weight in selection.values()) or not np.isclose(sum(selection.values()), 1):
        raise ValueError("A frozen blend must have positive normalized weights")
    recipes = {name: Recipe(**frozen["recipes"][name]) for name in selection}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "registration.json", {"parent": digest(registration), "frozen": digest(frozen),
                                              "control_fit_rows": frozen["refit_rows"], "scaled_fit_rows": len(dev),
                                              "export_fit_rows": len(x), "holdout_rows": len(hold)})
    started = perf_counter()
    with threadpool_limits(limits=threads):
        held = sum(weight * fit_predict(task, recipes[name], x, x.iloc[dev], y[dev], x.iloc[hold], spec, seed, threads)
                   for name, weight in selection.items())
        local_auc = float(roc_auc_score(y[hold], held))
        local_ap = float(average_precision_score(y[hold], held))
        test = read_table(archive, spec["test_file"])
        sample = read_table(archive, spec["sample_file"])
        id_name = spec["submission_id"]
        if list(sample.columns) != [id_name, spec["target"]] or not np.array_equal(test[id_name], sample[id_name]):
            raise ValueError("Official sample and test IDs differ")
        available = feature_frame(test, Task(task.name, task.target, "auc", "iid",
                                             features=tuple(x.columns), categorical=task.categorical))
        prediction = sum(weight * fit_predict(task, recipes[name], x, x, y, available, spec, seed, threads)
                         for name, weight in selection.items())
    if not np.isfinite(prediction).all() or np.any((prediction < 0) | (prediction > 1)):
        raise ValueError("Final predictions are invalid")
    sample[spec["target"]] = prediction
    submission = output / "submission.csv"
    sample.to_csv(submission, index=False)
    with submission.open("rb") as file:
        checksum = file_digest(file, "sha256").hexdigest()
    result = {"task": spec["name"], "evidence": spec["evidence"], "metric": "roc_auc", "seed": seed,
              "archive_sha256": archive_sha, "selected": selection, "holdout_rows": len(hold),
              "capped_auc": previous["selected_auc"], "scaled_auc": local_auc, "scaled_ap": local_ap,
              "capped_fit_rows": frozen["refit_rows"], "scaled_fit_rows": len(dev),
              "local_prediction_artifact": {"rows": len(sample), "sha256": checksum, "fit_rows": len(x)},
              "seconds": round(perf_counter() - started, 3)}
    write_json(output / "report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Provide a positive CPU thread count")
    print(json.dumps(run(args.archive, args.parent, args.output, args.threads), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
