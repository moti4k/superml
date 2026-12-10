"""Reproduce the MLE-bench Spaceship Titanic holdout with separated fitting and grading."""

import argparse
from hashlib import file_digest, md5
from importlib import import_module
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.runner import RECIPES, paired_interval, predictions, run, write_json
from ml_system.recipes import build
from ml_system.task import Task, feature_frame

from .blind import digest


ID = "PassengerId"
TARGET = "Transported"
GROUP = "PassengerGroup"
POLICIES = ("baseline", "neutral", "guided")


def verify(directory, checksums):
    observed = {}
    for name, checksum in checksums.items():
        with (directory / name).open("rb") as stream:
            found = file_digest(stream, lambda: md5(usedforsecurity=False)).hexdigest()
            stream.seek(0)
            observed[name] = file_digest(stream, "sha256").hexdigest()
        if found != checksum:
            raise ValueError(f"{directory.name}/{name} differs from the published MLE-bench checksum")
    return observed


def official(reference, recipe, module):
    revision = subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(
        ["git", "-C", str(reference), "status", "--porcelain", "--", "mlebench"], text=True,
    )
    if revision != recipe["mlebench_commit"] or changes:
        raise ValueError("Check out the exact unmodified MLE-bench revision")
    sys.path.insert(0, str(reference.resolve()))
    path = f'mlebench.competitions.{recipe["task"]}.{module}'
    source = import_module(path)
    if not Path(source.__file__).resolve().is_relative_to(reference.resolve()):
        raise ValueError("The benchmark code was imported from a different checkout")
    return source


def prepare(reference, recipe, csv, output):
    prepare_module = official(reference, recipe, "prepare")
    output.mkdir(parents=True, exist_ok=False)
    raw, public, private = (output / name for name in ("raw", "public", "private"))
    for directory in (raw, public, private):
        directory.mkdir()
    shutil.copyfile(csv, raw / "train.csv")
    prepare_module.prepare(raw, public, private)
    result = {key: verify(directory, recipe["prepared_md5"][key])
              for key, directory in (("public", public), ("private", private))}
    write_json(output / "prepared.json", result)
    return result


def with_groups(frame):
    if not frame[ID].is_unique or not frame[ID].str.fullmatch(r"[0-9]{4}_[0-9]{2}").all():
        raise ValueError("Unexpected or repeated PassengerId")
    return frame.assign(PassengerGroup=frame[ID].str.split("_").str[0])


def group_posterior(probabilities, training, test, strength):
    stats = training.groupby(GROUP)[TARGET].agg(["sum", "count"])
    aligned = stats.reindex(test[GROUP]).fillna(0)
    counts = aligned["count"].to_numpy()
    updated = (strength * probabilities + aligned["sum"].to_numpy()) / (strength + counts)
    return np.where(counts > 0, updated, probabilities), counts > 0


def fit_public(recipe, public, output):
    hashes = verify(public, recipe["prepared_md5"]["public"])
    train, test = [with_groups(pd.read_csv(public / name)) for name in ("train.csv", "test.csv")]
    if TARGET in test or train[TARGET].dtype != bool or not len(test):
        raise ValueError("A labeled public training table and unlabeled benchmark test are required")
    task = Task(recipe["task"], TARGET, "accuracy", "group", group=GROUP, drop=(ID, "Name"), spaceship=True)
    output.mkdir(parents=True, exist_ok=False)
    spec = {key: recipe[key] for key in ("seed", "folds", "slots", "finalists", "minimum_gain")}
    development = run(train, task, output / "public-selection", exclude=(recipe["task"],), **spec)
    selected = {name: development["frozen_holdout_recipes"][name] for name in POLICIES}
    x, query = feature_frame(train, task), feature_frame(test, task)
    y = train[TARGET].to_numpy()
    labels = np.unique(y)
    with threadpool_limits(limits=1):
        components = {
            name: predictions(build(task, RECIPES[name], recipe["seed"]).fit(x, y), query, task, labels)[:, 1]
            for name in dict.fromkeys(model for models in selected.values() for model in models)
        }
    pool = {arm: np.mean([components[model] for model in models], axis=0) for arm, models in selected.items()}
    pool["guided_group_posterior"], overlap = group_posterior(pool["guided"], train, test, recipe["group_prior_strength"])
    receipt = {"development_policy": selected, "seed": recipe["seed"], "registration_sha256": digest(recipe),
               "public_files_sha256": hashes, "held_rows": len(test), "seen_group_rows": int(overlap.sum()),
               "predictions": {}}
    for arm, prediction in pool.items():
        path = output / f"{arm}.csv"
        pd.DataFrame({ID: test[ID], TARGET: prediction > .5}).to_csv(path, index=False)
        with path.open("rb") as stream:
            receipt["predictions"][arm] = file_digest(stream, "sha256").hexdigest()
    write_json(output / "frozen.json", receipt)
    return receipt


def grade_frozen(reference, recipe, data, predictions_dir):
    grader = official(reference, recipe, "grade")
    frozen = json.loads((predictions_dir / "frozen.json").read_text())
    public = verify(data / "public", recipe["prepared_md5"]["public"])
    private = verify(data / "private", recipe["prepared_md5"]["private"])
    if frozen["registration_sha256"] != digest(recipe) or frozen["public_files_sha256"] != public:
        raise ValueError("Frozen submissions were trained on a different registration or dataset")
    answers = with_groups(pd.read_csv(data / "private" / "test.csv")).set_index(ID, drop=False)
    train = with_groups(pd.read_csv(data / "public" / "train.csv"))
    known = answers[GROUP].isin(train[GROUP]).to_numpy()
    labels = answers[TARGET].to_numpy()
    outcomes, scores = {}, {}
    for arm in (*POLICIES, "guided_group_posterior"):
        path = predictions_dir / f"{arm}.csv"
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != frozen["predictions"][arm]:
                raise ValueError(f"Frozen submission digest changed: {arm}")
        frame = pd.read_csv(path)
        scores[arm] = {"all": float(grader.grade(frame, answers.reset_index(drop=True)))}
        values = frame.set_index(ID)[TARGET].reindex(answers.index).to_numpy()
        correct = values == labels
        scores[arm].update({name: float(correct[mask].mean()) if mask.any() else None
                            for name, mask in (("seen_group", known), ("unseen_group", ~known))})
        outcomes[arm] = np.column_stack((~values, values))
    metric_task = Task(recipe["task"], TARGET, "accuracy", "group", group=GROUP)
    comparisons = {}
    for candidate, control in (("guided", "baseline"), ("guided", "neutral"), ("guided_group_posterior", "guided")):
        comparisons[f"{candidate}_vs_{control}"] = paired_interval(
            metric_task, labels, outcomes[candidate], outcomes[control], np.unique(labels),
            answers[GROUP].to_numpy(), recipe["seed"], trials=recipe["bootstrap_trials"],
        )
    with Path(grader.__file__).open("rb") as source:
        grader_hash = file_digest(source, "sha256").hexdigest()
    return {**frozen, "evidence": "mlebench_standard_holdout", "benchmark_commit": recipe["mlebench_commit"],
            "grader_sha256": grader_hash, "private_files_sha256": private,
            "held_groups": int(answers[GROUP].nunique()), "subgroup_rows": {
                "seen_group": int(known.sum()), "unseen_group": int((~known).sum()),
            }, "accuracy": scores, "group_paired_intervals": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for stage, names in (("prepare", ("reference", "csv", "out")),
                         ("fit", ("public", "out")), ("grade", ("reference", "data", "predictions", "out"))):
        command = commands.add_parser(stage)
        command.add_argument("registration", type=Path)
        for name in names:
            command.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output")
    recipe = json.loads(args.registration.read_text())
    if args.command == "prepare":
        result = prepare(args.reference, recipe, args.csv, args.out)
    elif args.command == "fit":
        result = fit_public(recipe, args.public, args.out)
    else:
        result = grade_frozen(args.reference, recipe, args.data, args.predictions)
        write_json(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
