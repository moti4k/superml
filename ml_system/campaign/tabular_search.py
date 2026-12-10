"""A two-generation binary tabular search with fold-local transforms and a sealed holdout."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from ml_system.recipes import BANK, build
from ml_system.runner import event, paired_interval, write_json
from ml_system.task import Task, audit, digest_indices, feature_frame, make_splits, score

from .blind import digest


@dataclass(frozen=True)
class Recipe:
    family: str
    encoding: str
    leaves: int
    rounds: int


BASE = Recipe("lightgbm", "native", 31, 300)
LINEAR = Recipe("logistic", "native", 0, 0)
MIN_GAIN = .0005
MAX_CSV_BYTES = 500 * 1024 * 1024


def read_table(archive, member):
    with ZipFile(archive) as source:
        info = source.getinfo(member)
        if info.file_size > MAX_CSV_BYTES:
            raise ValueError(f"{member} exceeds the local CSV size cap")
        with source.open(info) as file:
            return pd.read_csv(file, low_memory=False)


def configure_frame(frame, task_spec):
    target = task_spec["target"]
    dropped = tuple(task_spec.get("drop", ()))
    declared = tuple(task_spec.get("categorical", ()))
    task = Task(task_spec["name"], target, "auc", "iid", drop=dropped, categorical=declared)
    task.validate(frame)
    x = feature_frame(frame, task)
    fingerprints = pd.util.hash_pandas_object(x, index=False).to_numpy()
    if np.unique(fingerprints).size != len(frame):
        frame = frame.assign(_row_group=fingerprints)
        task = Task(task_spec["name"], target, "auc", "group", drop=dropped, categorical=declared,
                    group="_row_group")
    if len(frame[target].unique()) != 2:
        raise ValueError("This runner expects exactly two target labels")
    missing_features = set(task_spec.get("ratings", ())) - set(x.columns)
    if missing_features:
        raise ValueError(f"Unknown declared rating fields: {sorted(missing_features)}")
    if task_spec.get("hour") and task_spec["hour"] not in x:
        raise ValueError("The declared hour field is missing")
    return frame, task, x


def prepare_categories(x, fit, evaluation, encoding, spec):
    train = fit.copy()
    valid = evaluation.copy()
    for col in x.select_dtypes(exclude=np.number).columns:
        categories = pd.Index(train[col].dropna().unique())
        if encoding == "frequency":
            counts = train[col].value_counts(normalize=True)
            train[f"_frequency_{col}"] = train[col].map(counts).fillna(0.0).astype(float)
            valid[f"_frequency_{col}"] = valid[col].map(counts).fillna(0.0).astype(float)
        train[col] = pd.Categorical(train[col], categories=categories)
        valid[col] = pd.Categorical(valid[col], categories=categories)
    if encoding == "row_features":
        numeric = list(x.select_dtypes(include=np.number).columns)
        ratings = spec.get("ratings", ())
        for part in (train, valid):
            if numeric:
                part["_missing_numeric"] = part[numeric].isna().sum(axis=1)
            if ratings:
                values = part[list(ratings)]
                part["_service_mean"] = values.mean(axis=1)
                part["_service_max"] = values.max(axis=1)
                part["_service_min"] = values.min(axis=1)
                part["_service_dispersion"] = values.std(axis=1, ddof=0)
                part["_service_zero"] = (values == 0).sum(axis=1)
            if spec.get("hour"):
                period = 2 * np.pi * pd.to_numeric(part[spec["hour"]], errors="coerce") / 24
                part["_hour_sin"], part["_hour_cos"] = np.sin(period), np.cos(period)
    return train, valid


def fit_predict(task, recipe, x, fit, target, valid, spec, seed, threads):
    if recipe.family == "logistic":
        model = build(task, BANK[0], seed).fit(fit, target)
        return model.predict_proba(valid)[:, 1]
    from lightgbm import LGBMClassifier
    fit, valid = prepare_categories(x, fit, valid, recipe.encoding, spec)
    model = LGBMClassifier(n_estimators=recipe.rounds, num_leaves=recipe.leaves,
                           learning_rate=.055, min_child_samples=35, random_state=seed,
                           n_jobs=threads, verbosity=-1, deterministic=True, force_col_wise=True)
    return model.fit(fit, target).predict_proba(valid)[:, 1]


def cap_fit(rows, target, limit, seed):
    if len(rows) <= limit:
        return rows
    return train_test_split(rows, train_size=limit, stratify=target[rows], random_state=seed)[0]


def run(archive, spec, output, *, seed=42, threads=2, max_fit_rows=200000, export_test=False):
    if threads < 1 or max_fit_rows < 100:
        raise ValueError("Provide positive CPU threads and a fit cap of at least 100 rows")
    output = Path(output)
    frame, task, x = configure_frame(read_table(archive, spec["train_file"]), spec)
    labels = sorted(frame[task.target].unique())
    target = (frame[task.target].to_numpy() == labels[1]).astype(np.int8)
    development, holdout, cv = make_splits(frame, task, seed, folds=3)
    target_labels = np.array([0, 1])
    validation_rows = np.concatenate([valid for _, valid in cv])
    group = frame[task.group].to_numpy() if task.group else None
    fit_folds = [cap_fit(fit, target, max_fit_rows, seed + fold)
                 for fold, (fit, _) in enumerate(cv)]
    with Path(archive).open("rb") as file:
        archive_sha = file_digest(file, "sha256").hexdigest()
    if spec.get("zip_sha256") and spec["zip_sha256"] != archive_sha:
        raise ValueError("Input archive digest differs from its registration")
    output.mkdir(parents=True, exist_ok=False)
    trace = output / "events.jsonl"
    profile = audit(x, target, task, development, holdout)
    first = {"base": BASE, "logistic": LINEAR}
    if profile["categorical_columns"]:
        first["frequency"] = Recipe("lightgbm", "frequency", BASE.leaves, BASE.rounds)
    if profile["missing_fractions"] or spec.get("ratings") or spec.get("hour"):
        first["row_features"] = Recipe("lightgbm", "row_features", BASE.leaves, BASE.rounds)
    initial = {"task": spec, "archive_sha256": archive_sha, "seed": seed, "threads": threads,
               "fit_row_cap": max_fit_rows, "local_split": task.split, "profile": profile,
               "holdout_sha256": digest_indices(holdout),
               "folds": [{"fit": digest_indices(rows), "valid": digest_indices(valid),
                          "fit_rows": len(rows), "valid_rows": len(valid)}
                         for rows, (_, valid) in zip(fit_folds, cv, strict=True)],
               "registered": {name: asdict(recipe) for name, recipe in first.items()},
               "minimum_gain": MIN_GAIN, "max_rounds": 2}
    write_json(output / "registration.json", initial)
    predictions, fold_scores, scores, recipes = {}, {}, {}, dict(first)

    def auc(rows, values):
        return score(task, target[rows], np.column_stack((1 - values, values)), target_labels)

    def record(name, pieces, stage, started):
        pooled = np.concatenate(pieces)
        value = auc(validation_rows, pooled)
        splits = [auc(rows, values) for (_, rows), values in zip(cv, pieces, strict=True)]
        predictions[name], fold_scores[name], scores[name] = pieces, splits, value
        event(trace, phase="development_measured", round=stage, name=name, pooled_auc=value,
              fold_auc=splits, seconds=round(perf_counter() - started, 3))

    def measure(name, recipe, stage):
        started = perf_counter()
        event(trace, phase="trial_registered", round=stage, name=name, recipe=asdict(recipe))
        pieces = [fit_predict(task, recipe, x, x.iloc[fit], target[fit], x.iloc[valid], spec,
                              seed + fold, threads)
                  for fold, (fit, (_, valid)) in enumerate(zip(fit_folds, cv, strict=True))]
        record(name, pieces, stage, started)

    def improves(challenger, incumbent):
        advances = sum(a > b for a, b in zip(fold_scores[challenger], fold_scores[incumbent], strict=True))
        return scores[challenger] - scores[incumbent] > MIN_GAIN and advances >= 2

    final_fit = cap_fit(development, target, max_fit_rows, seed)
    with threadpool_limits(limits=threads):
        for name, recipe in first.items():
            measure(name, recipe, 1)
        tree_candidates = [name for name, recipe in recipes.items() if recipe.family == "lightgbm"]
        parent = max(tree_candidates, key=scores.get)
        if parent != "base" and not improves(parent, "base"):
            parent = "base"
        grown = Recipe("lightgbm", recipes[parent].encoding, 63, BASE.rounds)
        recipes["grown"] = grown
        event(trace, phase="generation_registered", round=2, parent=parent, change="num_leaves")
        measure("grown", grown, 2)
        tree = "grown" if improves("grown", parent) else parent
        single = "logistic" if improves("logistic", tree) else tree
        blend_weights = {single: .75, ("logistic" if single != "logistic" else tree): .25}
        event(trace, phase="trial_registered", round=2, name="blend", weights=blend_weights)
        blend_components = [predictions[name] for name in blend_weights]
        parts = [sum(weight * values for weight, values in zip(blend_weights.values(), pieces, strict=True))
                 for pieces in zip(*blend_components, strict=True)]
        record("blend", parts, 2, perf_counter())
        selected = blend_weights if improves("blend", single) else {single: 1.0}
        frozen = {"selected": selected, "parent": parent,
                  "recipes": {name: asdict(recipe) for name, recipe in recipes.items()},
                  "registration_sha256": digest(initial), "refit_rows": len(final_fit)}
        write_json(output / "frozen.json", frozen)
        needed = set(selected) | {"base"}
        held = {name: fit_predict(task, recipes[name], x, x.iloc[final_fit], target[final_fit],
                                  x.iloc[holdout], spec, seed, threads) for name in sorted(needed)}
        candidate = sum(weight * held[name] for name, weight in selected.items())
        control = held["base"]
        units = group[holdout] if group is not None else holdout
        report = {"task": task.name, "source": spec["source"], "evidence": spec["evidence"],
                  "metric": "roc_auc", "seed": seed, "holdout_rows": len(holdout),
                  "baseline_auc": auc(holdout, control), "selected_auc": auc(holdout, candidate),
                  "selected_ap": float(average_precision_score(target[holdout], candidate)),
                  "holdout_gain_interval": paired_interval(
                      task, target[holdout], np.column_stack((1 - candidate, candidate)),
                      np.column_stack((1 - control, control)), target_labels, units, seed, trials=160),
                  "development_auc": scores, "selected": selected, "best_development_tree_parent": parent}
        if export_test:
            test = read_table(archive, spec["test_file"])
            sample = read_table(archive, spec["sample_file"])
            submission_id = spec["submission_id"]
            if list(sample.columns) != [submission_id, spec["target"]] or not np.array_equal(
                test[submission_id].to_numpy(), sample[submission_id].to_numpy()
            ):
                raise ValueError("Test order or columns differ from the official sample")
            available = feature_frame(test, Task(task.name, task.target, "auc", "iid",
                                                 features=tuple(x.columns), categorical=task.categorical))
            result = sum(weight * fit_predict(task, recipes[name], x, x.iloc[development], target[development],
                                              available, spec, seed, threads) for name, weight in selected.items())
            if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
                raise ValueError("Non-finite or out-of-range submission predictions")
            sample[spec["target"]] = result
            submission = output / "submission.csv"
            sample.to_csv(submission, index=False)
            with submission.open("rb") as file:
                report["local_prediction_artifact"] = {"rows": len(sample), "sha256": file_digest(file, "sha256").hexdigest(),
                                                       "fit_rows": len(development)}
    write_json(output / "report.json", report)
    event(trace, phase="complete", report_sha256=digest(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-fit-rows", type=int, default=200000)
    parser.add_argument("--export-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.archive, json.loads(args.spec.read_text()), args.output, seed=args.seed,
                         threads=args.threads, max_fit_rows=args.max_fit_rows, export_test=args.export_test),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
