"""A descriptor-only representation ablation on the official MLE-bench Leaf split."""

import argparse
from pathlib import Path
import re
from tarfile import open as tar_open
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from benchmarks.campaign.mle_spooky_trial import verified_board
from ml_system.campaign.blind import digest
from ml_system.campaign.mle_replay import official, verify
from ml_system.fit_budget import sha
from ml_system.sealed import read, write


BLOCKS = ("margin", "shape", "texture")
FEATURES = [f"{block}{i}" for block in BLOCKS for i in range(1, 65)]


def prepare(spec, upstream, archive_path, output):
    if sha(archive_path) != spec["archive"]["sha256"]:
        raise ValueError("The Leaf data mirror has a different SHA256")
    module = official(upstream, spec, "prepare")
    output.mkdir()
    raw, public, private = (output / name for name in ("raw", "public", "private"))
    for directory in (raw, public, private):
        directory.mkdir()
    with (tar_open(archive_path, "r:gz") as source, ZipFile(raw / "train.csv.zip", "w") as train,
          ZipFile(raw / "images.zip", "w") as images):
        for member in source:
            relative = member.name.partition("/")[2]
            if member.isfile() and relative == "train.csv":
                train.writestr(relative, source.extractfile(member).read())
            elif member.isfile() and re.fullmatch(r"images/[1-9][0-9]*\.jpg", relative):
                images.writestr(relative, source.extractfile(member).read())
    module.prepare(raw, public, private)
    panels = {name: verify(output / name, checksums) for name, checksums in spec["prepared_md5"].items()}
    write(output / "prepared.json", {"protocol_sha256": digest(spec), "files": panels,
                                     "prepare_sha256": sha(Path(module.__file__))})


def histogram_root(values):
    blocks = values.reshape(len(values), len(BLOCKS), -1)
    if not np.isfinite(blocks).all() or (blocks < 0).any():
        raise ValueError("The square-root map requires finite nonnegative features")
    totals = blocks.sum(axis=-1, keepdims=True)
    return np.sqrt(blocks / np.where(totals > 0, totals, 1)).reshape(values.shape)


def forecast(spec, recipe, x, labels, other, classes, seed):
    if recipe == "root-rbf":
        x, other = histogram_root(x), histogram_root(other)
    else:
        scaler = StandardScaler().fit(x)
        x, other = scaler.transform(x), scaler.transform(other)
    if recipe == "standard-logit":
        estimator = LogisticRegression(C=spec["logit_C"], max_iter=500, random_state=seed).fit(x, labels)
        return estimator.predict_proba(other)[:, np.searchsorted(estimator.classes_, classes)]
    squared = cdist(x, x, "sqeuclidean")
    gamma = 1 / np.median(squared[squared > 0])
    kernel = np.exp(-gamma * squared)
    kernel.flat[::len(x)+1] += spec["ridge_penalty"]
    targets = (labels[:, None] == classes[None, :]).astype(float)
    weights = solve(kernel, targets, assume_a="pos")
    logits = np.exp(-gamma * cdist(other, x, "sqeuclidean")) @ weights
    return softmax(logits * spec["rbf_softmax_scale"], axis=1)


def fit(spec, public, output, seed):
    start = perf_counter()
    if seed not in spec["seeds"] or set(spec["recipes"]) != {"standard-logit", "standard-rbf", "root-rbf"}:
        raise ValueError("The fit diverges from the registered seed or recipe set")
    files = verify(public, spec["prepared_md5"]["public"])
    train, test, example = (pd.read_csv(public / name)
                            for name in ("train.csv", "test.csv", "sample_submission.csv"))
    classes = example.columns[1:].to_numpy()
    if "species" in test or set(classes) != set(train["species"]) or not example["id"].equals(test["id"]):
        raise ValueError("Public train/test schema mismatch")
    columns = [c for c in train if c not in {"id", "species"}]
    if columns != FEATURES:
        raise ValueError("Descriptor columns do not match the preregistered blocks")
    x, y = train[columns].to_numpy(), train["species"].to_numpy()
    inner, validation = next(StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y))
    with threadpool_limits(limits=1):
        outcomes = {r: float(log_loss(y[validation], forecast(spec, r, x[inner], y[inner],
                          x[validation], classes, seed), labels=classes)) for r in spec["recipes"]}
        finalist = min(outcomes, key=outcomes.get)
        estimates = forecast(spec, finalist, x, y, test[columns].to_numpy(), classes, seed)
    output.mkdir()
    destination = output / "submission.csv"
    pd.DataFrame(estimates, columns=classes).assign(id=test["id"])[list(example)].to_csv(destination, index=False)
    write(output / "frozen.json", {
        "seed": seed, "selected": finalist, "development_log_loss": outcomes, "fits": len(outcomes) + 1,
        "public_files_sha256": files, "submission_sha256": sha(destination), "protocol_sha256": digest(spec),
        "seconds": perf_counter() - start, "training_rows": len(train), "held_rows": len(test),
    })


def grade(spec, upstream, data, runs, output, board):
    module = official(upstream, spec, "grade")
    from mlebench.grade_helpers import Grader
    from mlebench.utils import load_answers, read_csv

    board = verified_board(upstream, spec, board)
    leaderboard = pd.read_csv(board)
    registration = read(data / "prepared.json")
    files = {path: verify(data / path, checksums) for path, checksums in spec["prepared_md5"].items()}
    if registration["protocol_sha256"] != digest(spec) or files != registration["files"]:
        raise ValueError("Preparation receipt changed")
    predictions = {}
    for seed in spec["seeds"]:
        run = runs / str(seed)
        receipt = read(run / "frozen.json")
        candidate = run / "submission.csv"
        if (receipt["seed"] != seed or receipt["protocol_sha256"] != digest(spec) or receipt["fits"] != 4
                or receipt["public_files_sha256"] != files["public"] or receipt["submission_sha256"] != sha(candidate)
                or receipt["selected"] != min(receipt["development_log_loss"], key=receipt["development_log_loss"].get)):
            raise ValueError("Submission or recipe selection changed")
        predictions[seed] = receipt, candidate
    grader = Grader("multi-class-log-loss", f"mlebench.competitions.{spec['task']}.grade:grade")
    answers = load_answers(data / "private/test.csv")
    results = {}
    for seed, (receipt, candidate) in predictions.items():
        forecast_frame = read_csv(candidate)
        if not forecast_frame["id"].equals(answers["id"]):
            raise ValueError("Submission is not for the frozen ordered IDs")
        loss = grader(forecast_frame, answers)
        if loss is None or not np.isfinite(loss):
            raise ValueError("The benchmark grader rejected the submission")
        medals = grader.rank_score(loss, leaderboard)
        results[seed] = {**receipt, "log_loss": loss, **medals,
                         "any_medal": any(medals[name] for name in ("gold_medal", "silver_medal", "bronze_medal"))}
    write(output, {"competition": spec["task"], "split": spec["split"], "seeds": results, "prepared": registration,
                   "mlebench_commit": spec["mlebench_commit"], "grader_sha256": sha(Path(module.__file__)),
                   "board_sha256": sha(board), "scope": spec["scope"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, paths in (("prepare", ("upstream", "archive", "output")), ("fit", ("public", "output")),
                          ("grade", ("upstream", "prepared", "runs", "output", "board"))):
        command = commands.add_parser(action)
        for key in paths:
            command.add_argument(key, type=Path)
        if action == "fit":
            command.add_argument("--seed", required=True, type=int)
        command.set_defaults(paths=paths, function={"prepare": prepare, "fit": fit, "grade": grade}[action])
    args = parser.parse_args()
    args.function(read(args.protocol), *(getattr(args, key).resolve() for key in args.paths),
                  **({"seed": args.seed} if args.action == "fit" else {}))
