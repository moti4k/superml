"""Measure selection of a binary probability aggregator on nested development splits."""

import argparse
from contextlib import closing
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import sqlite3
from time import perf_counter
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, TimeSeriesSplit
from threadpoolctl import threadpool_limits

from benchmarks.campaign.conditional_transfer import load_source
from ml_system.fit_budget import FitBudget, sha
from ml_system.recipes import build
from ml_system.runner import RECIPES, paired_interval, predictions, write_json
from ml_system.sealed import read, write
from ml_system.sealed_search import implementation_sha256
from ml_system.stacking import ensemble_values, fit_head, member_logits
from ml_system.task import Task, digest_indices, feature_frame, score
from ml_system.workflow import ISOLATION_PROBE, command, sandbox_command


MEANS = ("probability_mean", "logit_mean")
STACK = "logit_stack"


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen artifact differs: {path.name}")
    return path


def panels(frame, task, seed, folds):
    if task.split == "time":
        times = frame[task.time].to_numpy()
        units = np.unique(times)
        return [(np.flatnonzero(np.isin(times, units[a])), np.flatnonzero(np.isin(times, units[b])))
                for a, b in TimeSeriesSplit(n_splits=folds, gap=task.gap).split(units)]
    return list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(
        frame, frame[task.target], frame[task.group]))


def eligible(frame, task, fit, evaluate):
    if not len(fit) or not len(evaluate) or np.intersect1d(fit, evaluate).size:
        raise ValueError("Invalid split rows")
    if task.group and np.intersect1d(frame.iloc[fit][task.group], frame.iloc[evaluate][task.group]).size:
        raise ValueError("A group crossed a fitting boundary")
    if task.time:
        times = frame[task.time].to_numpy()
        units = np.unique(times)
        gap = np.searchsorted(units, times[evaluate].min()) - np.searchsorted(units, times[fit].max()) - 1
        if gap < task.gap:
            raise ValueError("A fit reaches the evaluation gap")
    return all(frame.iloc[rows][task.target].nunique() == 2 for rows in (fit, evaluate))


def choose(scores, ordered, margin):
    """Select the simplest competitive rule using equally weighted fold scores."""
    if len(scores) < 2:
        raise ValueError("At least two independent-of-fit selection folds are required")
    average = {key: float(np.mean([row[key] for row in scores])) for key in ordered}
    if not np.isfinite(list(average.values())).all():
        raise ValueError("Nonfinite development score")
    best = max(average.values())
    return next(key for key in ordered if best - average[key] <= margin), average


def values(probabilities, members, head):
    member_logits(probabilities)  # Check all class probabilities before comparison.
    return {**dict(zip(members, probabilities, strict=True)),
            MEANS[0]: ensemble_values(probabilities),
            MEANS[1]: ensemble_values(probabilities, aggregation="logit_mean"),
            STACK: ensemble_values(probabilities, head)}


def partition(raw, source, seed):
    if source["name"] == "occupancy":
        with ZipFile(check(raw / source["file"], source["sha256"])) as archive:
            parts = [pd.read_csv(BytesIO(archive.read(name)), index_col=0)
                     for name in ("datatraining.txt", "datatest2.txt")]
        frame = pd.concat(parts, ignore_index=True)
        dates = pd.to_datetime(frame.pop("date"))
        frame["_clock"] = dates.dt.floor("6h")
        frame["_target"] = frame.pop("Occupancy").astype(int)
        fit, test = np.arange(len(parts[0])), np.arange(len(parts[0]), len(frame))
        if (dates.iloc[test].min() - dates.iloc[fit].max()).total_seconds() <= 6 * 3600:
            raise ValueError("The UCI external test is not after training")
        bootstrap = dates.dt.floor("D")
        task = Task(source["name"], "_target", "auc", "time", time="_clock", gap=1)
    else:
        frame, target, _ = load_source(raw, source)
        frame["_target"] = target
        if "time" in source:
            task = Task(source["name"], "_target", "auc", "time", time=source["time"], gap=source["gap"])
            times = frame[task.time].to_numpy()
            units = np.unique(times)
            cut = len(units) - len(units) // 4
            fit = np.flatnonzero(np.isin(times, units[:cut-task.gap]))
            test = np.flatnonzero(np.isin(times, units[cut:]))
            bootstrap = pd.Series(np.searchsorted(units, times) // 7)
        else:
            task = Task(source["name"], "_target", "auc", "group", group="_group")
            frame["_group"] = pd.util.hash_pandas_object(frame.drop(columns=task.target), index=False)
            fit, test = panels(frame, task, seed, 4)[0]
            bootstrap = frame[task.group]
    task.validate(frame)
    outer_task = replace(task, gap=0) if source["name"] == "occupancy" else task
    if not eligible(frame, outer_task, fit, test):
        raise ValueError("A class is missing at the outer evaluation boundary")
    return frame, task, fit, test, bootstrap


def prepare(protocol, raw, location):
    public, private = location / "public", location / "private"
    public.mkdir(parents=True)
    private.mkdir(mode=0o700)
    spec = read(protocol)
    for source in spec["sources"]:
        frame, task, fit, test, units = partition(raw, source, spec["seed"])
        key = source["name"]
        train = frame.iloc[fit]
        held = feature_frame(frame.iloc[test], task)
        truth = pd.DataFrame({"target": frame.iloc[test][task.target], "unit": units.iloc[test]}, index=held.index)
        paths = {part: (private if part == "truth" else public) / f"{key}-{part}.parquet"
                 for part in ("train", "held", "truth")}
        for name, table in (("train", train), ("held", held), ("truth", truth)):
            table.to_parquet(paths[name])
        splits = []
        for fit_rows, eval_rows in panels(train, task, spec["seed"] + 1, spec["folds"]):
            if not eligible(train, task, fit_rows, eval_rows):
                splits.append({"status": "class_missing", "fit": fit_rows.tolist(), "evaluate": eval_rows.tolist()})
                continue
            base = train.iloc[fit_rows]
            candidates = [(a, b) for a, b in panels(base, task, spec["seed"] + 2, 3)
                          if eligible(base, task, a, b)]
            split = {"status": "ready" if candidates else "no_valid_calibration", "fit": fit_rows.tolist(),
                     "evaluate": eval_rows.tolist()}
            if candidates:
                a, b = candidates[-1] if task.time else candidates[0]
                split.update(calibration_fit=fit_rows[a].tolist(), calibration_check=fit_rows[b].tolist())
            splits.append(split)
        if sum(row["status"] == "ready" for row in splits) < 2:
            raise ValueError(f"Insufficient eligible development panels for {key}")
        manifest = {"task": vars(task), "protocol_sha256": sha(protocol), "source_sha256": source["sha256"],
                    "artifacts": {part: sha(path) for part, path in paths.items()}, "splits": splits,
                    "fit_ids_sha256": digest_indices(train.index), "held_ids_sha256": digest_indices(held.index)}
        write(public / f"{key}.json", manifest)


def prepared(protocol, location, key):
    public = location / "public"
    receipt = read(public / f"{key}.json")
    if receipt["protocol_sha256"] != sha(protocol):
        raise ValueError("The study protocol changed")
    frames = [pd.read_parquet(check(public / f"{key}-{part}.parquet", receipt["artifacts"][part]))
              for part in ("train", "held")]
    if (digest_indices(frames[0].index) != receipt["fit_ids_sha256"]
            or digest_indices(frames[1].index) != receipt["held_ids_sha256"]
            or frames[0].index.intersection(frames[1].index).size):
        raise ValueError("Outer fit and held IDs do not match the registration")
    return receipt, *frames


def fit(protocol, location, key):
    spec = read(protocol)
    receipt, train, held = prepared(protocol, location, key)
    task = Task(**receipt["task"])
    members = spec["members"]
    seed = spec["seed"]
    x, y = feature_frame(train, task), train[task.target].to_numpy()
    labels = np.unique(y)
    output = location / "fit" / key
    output.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(output / "process-lock.sqlite3", timeout=0)) as lock, threadpool_limits(limits=1):
        lock.execute("begin immediate")
        identity = {"protocol_sha256": sha(protocol), "implementation_sha256": sha(Path(__file__)),
                    "learner_implementation_sha256": implementation_sha256(),
                    "preparation_sha256": sha(location / "public" / f"{key}.json")}
        run = output / "run.json"
        if not run.exists():
            write(run, identity)
        elif read(run) != identity:
            raise ValueError("The running configuration changed")
        if (output / "seal.json").exists():
            sealed(protocol, location, key)
            return
        budget = FitBudget(output / "attempts", spec["maximum_fit_attempts"])

        def fit_models(rows, role, fold):
            models = []
            for name in members:
                def train_member(path):
                    model = build(task, RECIPES[name], seed + (fold or 0)).fit(x.iloc[rows], y[rows])
                    joblib.dump(model, path, compress=3)
                artifact = budget.attempt(phase=role, recipe=name, fold=fold, suffix=".joblib", produce=train_member)
                if artifact is None:
                    raise RuntimeError(f"Fit failed for {name} in {role} fold {fold}")
                models.append(joblib.load(artifact))
            return models

        def predict_models(models, frame):
            return np.stack([predictions(model, frame, task, labels) for model in models])

        def train_head(probs, rows, name, fold):
            def save(path):
                model = fit_head(probs, y[rows], labels, seed)
                joblib.dump(model, path, compress=3)
            artifact = budget.attempt(phase="development", recipe=name, fold=fold, suffix=".joblib", produce=save)
            if artifact is None:
                raise RuntimeError(f"Head fit failed: {name} {fold}")
            return joblib.load(artifact)

        oof, oof_indices, fold_scores = [], [], []
        for idx, split in enumerate(receipt["splits"]):
            if split["status"] == "class_missing":
                continue
            a, b = (np.array(split[name]) for name in ("fit", "evaluate"))
            if not eligible(train, task, a, b):
                raise ValueError("The base fit partition is incompatible with its selection evaluation")
            fold_probs = predict_models(fit_models(a, "development", idx), x.iloc[b])
            oof.append(fold_probs)
            oof_indices.append(b)
            if split["status"] == "no_valid_calibration":
                continue
            c, d = (np.array(split[name]) for name in ("calibration_fit", "calibration_check"))
            if not np.isin(np.concatenate((c, d)), a).all() or not eligible(train, task, c, d):
                raise ValueError("The head calibration crossed the nested selection boundary")
            calibrated = predict_models(fit_models(c, "development", spec["folds"] + idx), x.iloc[d])
            head = train_head(calibrated, d, "selection_head", idx)
            fold_preds = values(fold_probs, members, head)
            scores = {name: score(task, y[b], pp, labels) for name, pp in fold_preds.items()}
            fold_scores.append({"fold": idx, "scores": scores})
        chosen, average = choose([row["scores"] for row in fold_scores], [*members, *MEANS, STACK], spec["minimum_gain"])
        single = max(members, key=average.get)
        decisions = {"selected": chosen, "best_development_single": single,
                     "selection_fold_scores": fold_scores, "mean_selection_auc": average}
        write_json(output / "selection.json", decisions)
        indices = np.concatenate(oof_indices)
        if len(np.unique(indices)) != len(indices):
            raise ValueError("An evaluation row appears twice in the final OOF head")
        head = train_head(np.concatenate(oof, axis=1), indices, "final_oof_head", None)
        models = fit_models(np.arange(len(train)), "refit", None)
        start = perf_counter()
        all_predictions = values(predict_models(models, held), members, head)
        inference = perf_counter() - start
        prediction_path, model_path = output / "predictions.parquet", output / "models.joblib"
        pd.DataFrame({name: pp[:, 1] for name, pp in all_predictions.items()}, index=held.index).to_parquet(prediction_path)
        joblib.dump({"models": models, "head": head, "classes": labels, "members": members}, model_path, compress=3)
        write_json(output / "seal.json", {**identity, "prediction_sha256": sha(prediction_path),
                   "models_sha256": sha(model_path), "selection_sha256": sha(output / "selection.json"),
                   "ordered_oof_ids_sha256": digest_indices(train.index[indices]), "oof_rows": len(indices),
                   "prediction_seconds": inference, "attempts_sha256": sha_budget(budget), "budget": budget.summary()})


def sha_budget(budget):
    from ml_system.campaign.blind import digest

    return digest(budget.records())


def sealed(protocol, location, key):
    path = location / "fit" / key
    record = read(path / "seal.json")
    if record["protocol_sha256"] != sha(protocol) or record["preparation_sha256"] != sha(
            location / "public" / f"{key}.json"):
        raise ValueError("Export does not match the protocol and split registration")
    for filename, field in (("predictions.parquet", "prediction_sha256"), ("models.joblib", "models_sha256"),
                            ("selection.json", "selection_sha256")):
        check(path / filename, record[field])
    budget = FitBudget(path / "attempts", read(protocol)["maximum_fit_attempts"])
    if record["attempts_sha256"] != sha_budget(budget) or record["budget"] != budget.summary():
        raise ValueError("Export does not match fit attempts")
    return path, record


def verify(protocol, location, key):
    path, record = sealed(protocol, location, key)
    receipt, _, held = prepared(protocol, location, key)
    task = Task(**receipt["task"])
    with threadpool_limits(limits=1):
        bundle = joblib.load(path / "models.joblib")
        probabilities = np.stack([predictions(model, held, task, bundle["classes"]) for model in bundle["models"]])
        actual = pd.DataFrame({k: v[:, 1] for k, v in values(probabilities, bundle["members"], bundle["head"]).items()},
                              index=held.index)
    frozen = pd.read_parquet(path / "predictions.parquet")
    if not actual.equals(frozen):
        raise ValueError("Refits and saved head do not reproduce exported predictions")
    write_json(path / "verified.json", {"predictions": sha(path / "predictions.parquet"), "recipes": list(actual),
                                       "held_rows": len(actual), "seal_sha256": sha(path / "seal.json")})


def grade(protocol, location, output):
    spec = read(protocol)
    reports = {}
    for case in spec["sources"]:
        key = case["name"]
        path, seal = sealed(protocol, location, key)
        verified = read(path / "verified.json")
        isolation = read(path / "isolation.json")
        if (verified["seal_sha256"] != sha(path / "seal.json")
                or verified["predictions"] != seal["prediction_sha256"]
                or not isolation["denials_probed"]):
            raise ValueError(f"Export or isolation was not verified for {key}")
        receipt = read(location / "public" / f"{key}.json")
        truth = pd.read_parquet(check(location / "private" / f"{key}-truth.parquet", receipt["artifacts"]["truth"]))
        predicted = pd.read_parquet(path / "predictions.parquet")
        if not truth.index.equals(predicted.index) or digest_indices(truth.index) != receipt["held_ids_sha256"]:
            raise ValueError("The held targets do not match prediction row order")
        task = Task(**receipt["task"])
        y, units = truth["target"].to_numpy(), truth["unit"].to_numpy()
        labels = np.unique(y)
        arrays = {name: np.column_stack((1 - pp, pp)) for name, pp in predicted.items()}
        scores = {name: score(task, y, pp, labels) for name, pp in arrays.items()}
        selected = read(path / "selection.json")
        winner = selected["selected"]
        comparators = {"single": selected["best_development_single"], "mean": MEANS[0],
                       "logit_mean": MEANS[1], "stack": STACK}
        deltas = {role: {"method": name, "delta": scores[winner] - scores[name],
                         "paired_95_interval": paired_interval(task, y, arrays[winner], arrays[name],
                                                               labels, units, spec["seed"])}
                  for role, name in comparators.items()}
        reports[key] = {"role": case["role"], "family": case["family"], "held_rows": len(y),
                        "bootstrap_units": len(np.unique(units)), "selection": selected,
                        "held_auc": scores, "comparisons": deltas, "export": seal, "isolation": isolation,
                        "verified": verified, "split_sha256": seal["preparation_sha256"],
                        "targets_sha256": receipt["artifacts"]["truth"]}
    intervals = [[row["comparisons"][name]["paired_95_interval"] for name in ("single", "stack")]
                 for row in reports.values() if row["role"] == "confirmation"]
    passed = sum(all(bound and bound[0] > 0 for bound in pair) for pair in intervals)
    regressed = sum(any(bound and bound[1] < 0 for bound in pair) for pair in intervals)
    write(output, {"experiment": spec["experiment"], "protocol_sha256": sha(protocol),
                   "evaluator_sha256": sha(Path(__file__)), "metric_implementation_sha256": sha(
                       Path(__file__).resolve().parents[2] / "ml_system" / "task.py"),
                   "cases": reports, "confirmation_families_passing": passed, "credible_regressions": regressed,
                   "promote": passed >= 2 and not regressed, "scope": spec["scope"]})


def run(protocol, raw, location, extra_masks=()):
    for source in read(protocol)["sources"]:
        key = source["name"]
        output = location / "fit" / key
        masked = [location / "private", raw.resolve(), *(raw / c["file"] for c in read(protocol)["sources"]),
                  *extra_masks, *(p for p in (location / "public").glob("*-train.parquet") if p.name != f"{key}-train.parquet")]
        masks = sorted({path.resolve() for path in masked})
        prefix = sandbox_command(masks)
        command(["-c", ISOLATION_PROBE, *masks], prefix=prefix)
        base = ["-m", "benchmarks.campaign.aggregation_transfer", protocol]
        fit_seconds = command([*base, "fit", location, key], prefix=prefix)
        verify_seconds = command([*base, "verify", location, key], prefix=prefix)
        if not (output / "isolation.json").exists():
            write(output / "isolation.json", {"mode": "macos", "denials_probed": True,
                                              "fit_seconds": fit_seconds, "verify_seconds": verify_seconds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "run"):
        op = sub.add_parser(name)
        op.add_argument("raw", type=Path)
        op.add_argument("location", type=Path)
        if name == "run":
            op.add_argument("--hide-held-copy", type=Path, action="append", default=[])
    for name, argument, cast in (("fit", "key", str), ("verify", "key", str), ("grade", "output", Path)):
        op = sub.add_parser(name)
        op.add_argument("location", type=Path)
        op.add_argument(argument, type=cast)
    args = parser.parse_args()
    protocol, location = args.protocol.resolve(), args.location.resolve()
    if args.action == "prepare":
        prepare(protocol, args.raw.resolve(), location)
    elif args.action == "run":
        run(protocol, args.raw.resolve(), location, args.hide_held_copy)
    elif args.action == "grade":
        grade(protocol, location, args.output)
    else:
        (fit if args.action == "fit" else verify)(protocol, location, args.key)


if __name__ == "__main__":
    main()
