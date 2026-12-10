"""Paired native-boosting representation trial on a pinned contest train mirror."""

import argparse
from importlib.metadata import version
from pathlib import Path
import shutil

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ml_system.campaign.blind import digest
from ml_system.campaign.tabular_search import cap_fit
from ml_system.fit_budget import FitBudget, sha
from ml_system.sealed import prepare, prepared, read, stage_directory, task_from, write
from ml_system.task import digest_indices, feature_frame


def load_source(spec, root):
    data = {}
    for name, receipt in spec["files"].items():
        path = root / name
        if sha(path) != receipt["sha256"]:
            raise ValueError(f"CSV checksum changed: {name}")
        table = pd.read_csv(path)
        if len(table) != receipt["rows"] or not table["id"].is_unique:
            raise ValueError(f"CSV row or ID count changed: {name}")
        data[name] = table
    train, test, sample = (data[key] for key in ("train.csv", "test.csv", "sample_submission.csv"))
    target = spec["contract"]["task"]["target"]
    if (list(train.drop(columns=target)) != list(test) or list(sample) != ["id", target]
            or not test["id"].equals(sample["id"]) or train["id"].isin(test["id"]).any()
            or target in test or train[target].dtype != np.dtype("bool")):
        raise ValueError("Unexpected contest schema, class order or test ID population")
    return train, test


def register(spec, raw, location):
    train, test = load_source(spec, raw)
    task = task_from(spec["contract"])
    x = feature_frame(train, task)
    if x.duplicated().any():
        raise ValueError("Registered IID protocol requires distinct labeled feature rows")
    if set(spec["service_block"]) - set(x.select_dtypes(include=np.number)):
        raise ValueError("The paired encoding needs the declared numeric rating block")
    prepare(spec["contract"], raw / "train.csv", location)
    write(location / "public" / "trial.json", {"protocol_sha256": digest(spec),
          "train_labeled_rows": len(train), "test_ids_sha256": digest_indices(test["id"].to_numpy()),
          "columns": list(x), "missing_training": {k: int(v) for k, v in x.isna().sum().items() if v},
          "exact_training_feature_duplicates": 0})


def load_split(spec, location):
    public, registration = prepared(location)
    trial = read(public / "trial.json")
    if (registration["contract_sha256"] != digest(spec["contract"]) or trial["protocol_sha256"] != digest(spec)
            or registration["source_sha256"] != spec["files"]["train.csv"]["sha256"]):
        raise ValueError("Mismatch between protocol and frozen split")
    return public, registration


def transform(frame, vocab):
    transformed = frame.copy()
    for name, categories in vocab.items():
        transformed[name] = pd.Categorical(transformed[name], categories=categories)
    transformed.columns = [f"feature_{i}" for i in range(len(transformed.columns))]
    return transformed


def learn(x, y, spec, recipe):
    categories = list(x.select_dtypes(exclude=np.number))
    if recipe == "categorical":
        categories += spec["service_block"]
    vocab = {name: x[name].dropna().sort_values().unique().tolist() for name in categories}
    model = lgb.LGBMClassifier(**spec["learner"], random_state=spec["contract"]["search"]["seed"],
                               deterministic=True, force_col_wise=True, verbosity=-1)
    model.fit(transform(x, vocab), y)
    return model.booster_, vocab


def predict(model, x, vocab):
    p = model.predict(transform(x, vocab), num_threads=1, validate_features=True)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Predictions must be finite probabilities")
    return p


def choose(spec, development):
    delta = np.diff(np.asarray([development[name] for name in spec["recipes"]]), axis=0).ravel()
    advances = delta.mean() >= spec["min_mean_auc_gain"] and (delta > 0).sum() >= spec["minimum_winning_folds"]
    return spec["recipes"][int(advances)]


def fit(spec, location):
    public, registration = load_split(spec, location)
    task = task_from(spec["contract"])
    raw = pd.read_parquet(public / "train.parquet")
    held = pd.read_parquet(public / "holdout.parquet")
    if list(held) != read(public / "trial.json")["columns"]:
        raise ValueError("Unexpected held feature schema")
    x, y = feature_frame(raw, task), raw[task.target].to_numpy(dtype=np.int8)
    folds = read(public / "development-splits.json")
    budget = FitBudget(location / "fit-attempts", spec["max_fits"])
    dev = {recipe: [] for recipe in spec["recipes"]}
    for fold, part in enumerate(folds):
        train, valid = (np.asarray(part[key]) for key in ("fit", "evaluate"))
        capped = cap_fit(train, y, spec["screen_fit_rows"], spec["contract"]["search"]["seed"] + fold)
        for recipe in dev:
            def screen(path):
                model, vocab = learn(x.iloc[capped], y[capped], spec, recipe)
                write(path, {"auc": float(roc_auc_score(y[valid], predict(model, x.iloc[valid], vocab))),
                             "fit_ids_sha256": digest_indices(x.index.to_numpy()[capped])})
            saved = budget.attempt(phase="development", recipe=recipe, fold=fold, suffix=".score.json", produce=screen)
            if saved is None:
                raise RuntimeError(f"Screening failed for {recipe} on fold {fold}")
            dev[recipe].append(read(saved)["auc"])
    selected = choose(spec, dev)

    def complete(out):
        out.mkdir()
        scores = pd.DataFrame(index=held.index)
        models = {}
        for recipe in spec["recipes"]:
            def refit(path):
                model, vocab = learn(x, y, spec, recipe)
                write(path, {"model": model.model_to_string(), "vocab": vocab})
            saved = budget.attempt(phase="refit", recipe=recipe, fold=None, suffix=".model.json", produce=refit)
            if saved is None:
                raise RuntimeError(f"Outer refit failed for {recipe}")
            artifact = out / f"{recipe}.json"
            shutil.copyfile(saved, artifact)
            record = read(artifact)
            scores[recipe] = predict(lgb.Booster(model_str=record["model"]), held, record["vocab"])
            models[recipe] = sha(artifact)
        predictions = out / "predictions.parquet"
        scores.to_parquet(predictions)
        write(out / "receipt.json", {"protocol_sha256": digest(spec), "source_sha256": registration["source_sha256"],
              "held_ids_sha256": registration["panels"]["holdout"]["ids_sha256"],
              "development": dev, "selected": selected, "budget": budget.summary(), "models": models,
              "predictions_sha256": sha(predictions), "implementation_sha256": sha(Path(__file__)),
              "environment": {name: version(name) for name in ("lightgbm", "scikit-learn", "numpy", "pandas", "pyarrow")}})

    stage_directory(location, "sealed", complete)


def prediction_receipt(spec, location):
    public, registration = load_split(spec, location)
    sealed = location / "sealed"
    receipt = read(sealed / "receipt.json")
    predictions = sealed / "predictions.parquet"
    if (receipt["protocol_sha256"] != digest(spec) or receipt["implementation_sha256"] != sha(Path(__file__))
            or receipt["source_sha256"] != registration["source_sha256"]
            or receipt["held_ids_sha256"] != registration["panels"]["holdout"]["ids_sha256"]
            or receipt["selected"] != choose(spec, receipt["development"])
            or sha(predictions) != receipt["predictions_sha256"]):
        raise ValueError("Cannot verify frozen forecasts")
    return public, registration, sealed, receipt, pd.read_parquet(predictions)


def verify(spec, location):
    public, _, sealed, receipt, scores = prediction_receipt(spec, location)
    held = pd.read_parquet(public / "holdout.parquet")
    if not scores.index.equals(held.index) or set(scores) != set(receipt["models"]):
        raise ValueError("Unexpected exported prediction population")
    for recipe, model_hash in receipt["models"].items():
        path = sealed / f"{recipe}.json"
        data = read(path)
        if sha(path) != model_hash or not np.array_equal(
            predict(lgb.Booster(model_str=data["model"]), held, data["vocab"]), scores[recipe],
        ):
            raise ValueError("Reloaded model did not reproduce the frozen forecasts")
    write(location / "verify.json", {"prediction_sha256": receipt["predictions_sha256"], "models": receipt["models"]})


def grade(spec, location, output):
    _, registration, _, receipt, scores = prediction_receipt(spec, location)
    path = location / "private" / "targets.parquet"
    y = pd.read_parquet(path)
    replay = read(location / "verify.json")
    if (sha(path) != registration["targets_sha256"] or not y.index.equals(scores.index)
            or digest_indices(y.index) != receipt["held_ids_sha256"]
            or replay != {"prediction_sha256": receipt["predictions_sha256"], "models": receipt["models"]}):
        raise ValueError("Forecasts, export replay and held targets have different support")
    values = {recipe: float(roc_auc_score(y["target"], scores[recipe])) for recipe in scores}
    write(output, {"case": spec["case"], "evaluation_scope": spec["evidence"], "frozen": receipt,
                   "source": spec["source"], "blind_plan_sha256": spec["blind_plan_sha256"],
                   "held": {"rows": len(y), "positive": int(y["target"].sum()), "auc": values},
                   "prepared": registration, "test": read(location / "public" / "trial.json")})


def export(spec, raw, location, output):
    _, _, _, receipt, _ = prediction_receipt(spec, location)
    train, test = load_source(spec, raw)
    task = task_from(spec["contract"])
    x, x_test = feature_frame(train, task), feature_frame(test, task)
    model, vocab = learn(x, train[task.target].to_numpy(dtype=np.int8), spec, receipt["selected"])
    output.mkdir()
    artifact = output / "model.json"
    write(artifact, {"model": model.model_to_string(), "vocab": vocab})
    replay = read(artifact)
    scores = predict(model, x_test, vocab)
    if not np.array_equal(scores, predict(lgb.Booster(model_str=replay["model"]), x_test, replay["vocab"])):
        raise ValueError("Full-data export failed exact reload")
    submission = output / "submission.csv"
    pd.DataFrame({"id": test["id"], task.target: scores}).to_csv(submission, index=False)
    write(output / "receipt.json", {"selected": receipt["selected"], "extra_refit": 1, "refit_rows": len(x),
          "rows": len(test), "ids_sha256": digest_indices(test["id"].to_numpy()), "sha256": sha(submission),
          "model_sha256": sha(artifact), "screen_receipt_sha256": sha(location / "sealed" / "receipt.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    for fn, paths in ((register, ("raw", "location")), (fit, ("location",)), (verify, ("location",)),
                      (grade, ("location", "output")), (export, ("raw", "location", "output"))):
        command = commands.add_parser(fn.__name__)
        for name in paths:
            command.add_argument(name, type=Path)
        command.set_defaults(function=fn, paths=paths)
    args = parser.parse_args()
    args.function(read(args.protocol), *(getattr(args, name).resolve() for name in args.paths))


if __name__ == "__main__":
    main()
