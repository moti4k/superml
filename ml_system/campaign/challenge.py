"""Matched XGBoost ablation for a registered tabular competition."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ml_system.runner import event, paired_interval, write_json
from ml_system.task import Task, digest_indices, feature_frame, make_splits

from .blind import digest
from .tabular_search import MIN_GAIN, cap_fit, configure_frame, prepare_categories, read_table
from .target_encoding import add_target_stats

PARAMS = {"n_estimators": 500, "max_depth": 4, "learning_rate": .05, "min_child_weight": 20,
          "subsample": .9, "colsample_bytree": .9, "tree_method": "hist", "enable_categorical": True}


def fit_predict(x, fit, y, valid, groups, fields, spec, seed, threads):
    from xgboost import XGBClassifier
    fit, valid = prepare_categories(x, fit, valid, "native", spec)
    if fields:
        fit, valid = add_target_stats(fit, y, valid, fields,
                                      groups=groups, seed=seed, alpha=35)
    return XGBClassifier(**PARAMS, random_state=seed, n_jobs=threads).fit(fit, y).predict_proba(valid)[:, 1]


def run(archive, spec, fields, output, previous, seed=42, threads=2):
    from sklearn.metrics import average_precision_score, roc_auc_score

    output = Path(output)
    old = json.loads(Path(previous).read_text())
    with Path(archive).open("rb") as file:
        archive_sha = file_digest(file, "sha256").hexdigest()
    if old["archive_sha256"] != archive_sha or spec != old["task"] or seed != old["seed"]:
        raise ValueError("The matched run requires the parent archive, task and seed")
    if not fields or threads < 1:
        raise ValueError("Register feature keys and a positive CPU count")
    frame, task, x = configure_frame(read_table(archive, spec["train_file"]), spec)
    labels = sorted(frame[task.target].unique())
    y = (frame[task.target].to_numpy() == labels[1]).astype(np.int8)
    dev, hold, cv = make_splits(frame, task, seed, folds=3)
    fit_cap = old["fit_row_cap"]
    fitted = [cap_fit(fit, y, fit_cap, seed + fold) for fold, (fit, _) in enumerate(cv)]
    if old["holdout_sha256"] != digest_indices(hold) or any(
        old["folds"][fold]["fit"] != digest_indices(rows)
        or old["folds"][fold]["valid"] != digest_indices(cv[fold][1])
        for fold, rows in enumerate(fitted)
    ):
        raise ValueError("A split changed after the parent run")
    groups = frame[task.group].to_numpy() if task.group else None
    output.mkdir(parents=True, exist_ok=False)
    registration = {"task": spec, "archive_sha256": archive_sha, "seed": seed, "threads": threads,
                    "parent_registration_sha256": digest(old), "test_receipt": old["holdout_sha256"],
                    "model": PARAMS, "target_encoding": {"keys": fields, "alpha": 35, "folds": 4}}
    write_json(output / "registration.json", registration)
    trace = output / "events.jsonl"
    eval_y = np.concatenate([y[valid] for _, valid in cv])
    trial = {}
    with threadpool_limits(limits=threads):
        for name, keys in (("xgb_raw", ()), ("xgb_crossfit", fields)):
            event(trace, phase="trial_registered", name=name)
            started = perf_counter()
            per_fold = [fit_predict(x, x.iloc[fit], y[fit], x.iloc[valid],
                                    groups[fit] if groups is not None else None, keys, spec, seed + fold, threads)
                        for fold, (fit, (_, valid)) in enumerate(zip(fitted, cv, strict=True))]
            trial[name] = {"pooled_auc": float(roc_auc_score(eval_y, np.concatenate(per_fold))),
                           "fold_auc": [float(roc_auc_score(y[idx], pred)) for (_, idx), pred
                                        in zip(cv, per_fold, strict=True)],
                           "seconds": round(perf_counter() - started, 3)}
            event(trace, phase="development_measured", name=name, **trial[name])
        a, b = trial["xgb_crossfit"], trial["xgb_raw"]
        wins = sum(m > n for m, n in zip(a["fold_auc"], b["fold_auc"], strict=True))
        selected = "xgb_crossfit" if a["pooled_auc"] - b["pooled_auc"] > MIN_GAIN and wins >= 2 else "xgb_raw"
        write_json(output / "frozen.json", {"selected": selected, "parent": digest(registration),
                                            "minimum_gain": MIN_GAIN})
        fit = cap_fit(dev, y, fit_cap, seed)
        held = {name: fit_predict(x, x.iloc[fit], y[fit], x.iloc[hold], groups[fit] if groups is not None else None,
                                 keys, spec, seed, threads)
                for name, keys in (("xgb_raw", ()), ("xgb_crossfit", fields))}
        test_path = None
        if spec.get("test_file") and spec.get("sample_file"):
            test, sample = read_table(archive, spec["test_file"]), read_table(archive, spec["sample_file"])
            id_col = spec["submission_id"]
            if list(sample.columns) != [id_col, spec["target"]] or not np.array_equal(test[id_col], sample[id_col]):
                raise ValueError("Sample and test ID order differ")
            available = feature_frame(test, Task(task.name, task.target, "auc", "iid",
                                                 features=tuple(x.columns), categorical=task.categorical))
            prediction = fit_predict(x, x.iloc[dev], y[dev], available, groups[dev] if groups is not None else None,
                                     fields if selected == "xgb_crossfit" else (), spec, seed, threads)
            if not np.isfinite(prediction).all() or np.any((prediction < 0) | (prediction > 1)):
                raise ValueError("Invalid prediction")
            sample[spec["target"]] = prediction
            test_path = output / "submission.csv"
            sample.to_csv(test_path, index=False)
    target_labels = np.array([0, 1])
    raw, encoded = held["xgb_raw"], held["xgb_crossfit"]
    units = groups[hold] if groups is not None else hold
    report = {"task": spec["name"], "evidence": spec["evidence"], "metric": "roc_auc", "seed": seed,
              "archive_sha256": archive_sha, "development": trial, "selected": selected,
              "holdout_auc": {name: float(roc_auc_score(y[hold], pred)) for name, pred in held.items()},
              "holdout_selected_ap": float(average_precision_score(y[hold], held[selected])),
              "holdout_rows": len(hold),
              "paired_gain_interval": paired_interval(task, y[hold], np.column_stack((1 - encoded, encoded)),
                                                       np.column_stack((1 - raw, raw)), target_labels, units,
                                                       seed, trials=160)}
    if test_path:
        with test_path.open("rb") as file:
            report["local_prediction_artifact"] = {"rows": len(sample), "sha256": file_digest(file, "sha256").hexdigest(),
                                                   "fit_rows": len(dev)}
    write_json(output / "report.json", report)
    event(trace, phase="complete", report_sha256=digest(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("fields", type=Path)
    parser.add_argument("parent", type=Path, help="Parent registration.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    fields = tuple(tuple(keys) for keys in json.loads(args.fields.read_text()))
    print(json.dumps(run(args.archive, json.loads(args.spec.read_text()), fields,
                         args.output, args.parent, threads=args.threads), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
