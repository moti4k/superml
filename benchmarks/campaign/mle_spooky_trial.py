"""Compare literature-derived text recipes on the pinned MLE-bench Spooky split."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from ml_system.campaign.blind import digest
from ml_system.campaign.mle_replay import official, verify
from ml_system.fit_budget import sha
from ml_system.sealed import link_profile, read, write


CLASSES = ["EAP", "HPL", "MWS"]
RECIPES = {"binary-logit", "tfidf-logit", "nb-log-ratios"}


def prepare(spec, reference, training, output):
    if sha(training) != spec["raw_training"]["sha256"]:
        raise ValueError("Unexpected raw training file digest")
    adapter = official(reference, spec, "prepare")
    output.mkdir()
    raw, public, private = (output / name for name in ("raw", "public", "private"))
    for directory in (raw, public, private):
        directory.mkdir()
    with ZipFile(raw / "train.zip", "w") as archive:
        archive.write(training, "train.csv")
    adapter.prepare(raw, public, private)
    panels = {name: verify(output / name, checksums) for name, checksums in spec["prepared_md5"].items()}
    write(output / "prepared.json", {"protocol_sha256": digest(spec), "files": panels,
                                     "prepare_sha256": sha(Path(adapter.__file__))})


def text_groups(values):
    return values.str.casefold().str.split().str.join(" ")


def encode(training, evaluation, options):
    vectorizers = [
        CountVectorizer(ngram_range=(1, 2), max_features=options["word_max_features"],
                        min_df=options["min_df"], binary=True),
        CountVectorizer(analyzer="char", ngram_range=(3, 5), max_features=options["char_max_features"],
                        min_df=options["min_df"], binary=True),
    ]
    fit = [model.fit_transform(training) for model in vectorizers]
    predict = [model.transform(evaluation) for model in vectorizers]
    return hstack(fit, format="csr"), hstack(predict, format="csr")


def fractions(matrix):
    counts = np.asarray(matrix.sum(axis=0)).ravel() + 1
    return counts / counts.sum()


def forecast(recipe, train, labels, test, options, seed):
    if recipe not in RECIPES:
        raise ValueError(f"Unknown text recipe: {recipe}")

    def logistic():
        return LogisticRegression(C=options["C"], max_iter=options["max_iter"], random_state=seed)

    if recipe == "tfidf-logit":
        transformer = TfidfTransformer().fit(train)
        train, test = transformer.transform(train), transformer.transform(test)
    if recipe != "nb-log-ratios":
        model = logistic().fit(train, labels)
        return model.predict_proba(test)[:, np.searchsorted(model.classes_, CLASSES)]
    columns = []
    for label in CLASSES:
        positive = labels == label
        ratio = np.log(fractions(train[positive]) / fractions(train[~positive]))
        model = logistic().fit(train.multiply(ratio).tocsr(), positive)
        columns.append(model.predict_proba(test.multiply(ratio).tocsr())[:, 1])
    probabilities = np.column_stack(columns)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def fit(spec, public, output, seed):
    start = perf_counter()
    if (seed not in spec["seeds"] or set(spec["recipes"]) != RECIPES
            or len(spec["recipes"]) + 1 > spec["max_fits_per_seed"]):
        raise ValueError("Unsupported seed or recipe budget")
    files = verify(public, spec["prepared_md5"]["public"])
    train, test, sample = (pd.read_csv(public / name)
                           for name in ("train.csv", "test.csv", "sample_submission.csv"))
    if ("author" in test or train["author"].isna().any() or set(train["author"]) != set(CLASSES)
            or not sample["id"].equals(test["id"]) or list(sample) != ["id", *CLASSES]):
        raise ValueError("The public data do not match the author classification contract")
    output.mkdir()
    profile = spec["research"]
    research = link_profile(profile, spec["task"], profile["traits"], None, None, ())
    write(output / "research.json", research)
    groups = text_groups(train["text"])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    inner, validation = next(splitter.split(train, train["author"], groups))
    inner_labels = train["author"].iloc[inner].to_numpy()
    with threadpool_limits(limits=1):
        inputs, checks = encode(train["text"].iloc[inner], train["text"].iloc[validation], spec["vectorizer"])
        scores, seconds = {}, {}
        for recipe in spec["recipes"]:
            started = perf_counter()
            values = forecast(recipe, inputs, inner_labels, checks, spec["logit"], seed)
            scores[recipe] = float(log_loss(train["author"].iloc[validation], values, labels=CLASSES))
            seconds[recipe] = perf_counter() - started
        selected = min(spec["recipes"], key=scores.get)
        training, held = encode(train["text"], test["text"], spec["vectorizer"])
        values = forecast(selected, training, train["author"].to_numpy(), held, spec["logit"], seed)
    if not np.isfinite(values).all() or not np.allclose(values.sum(axis=1), 1):
        raise ValueError("Non-finite or invalid fitted probabilities")
    predictions = output / "submission.csv"
    pd.DataFrame(values, columns=CLASSES).assign(id=test["id"])[["id", *CLASSES]].to_csv(predictions, index=False)
    elapsed = perf_counter() - start
    if elapsed > spec["wall_seconds_per_seed"]:
        raise RuntimeError("The registered per-seed wall-time budget was exceeded")
    write(output / "frozen.json", {
        "seed": seed, "selected": selected, "development_log_loss": scores, "recipe_fit_seconds": seconds,
        "public_files_sha256": files, "protocol_sha256": digest(spec), "submission_sha256": sha(predictions),
        "research_sha256": sha(output / "research.json"), "development_ids_sha256": digest(train["id"].iloc[validation].tolist()),
        "fit_recipe_count": len(scores) + 1, "training_rows": len(train), "validation_rows": len(validation),
        "held_rows": len(test), "matching_normalized_held_rows": int(text_groups(test["text"]).isin(groups).sum()),
        "elapsed_seconds": elapsed,
    })


def verified_board(reference, spec, path):
    relative = f"mlebench/competitions/{spec['task']}/leaderboard.csv"
    blob = subprocess.check_output(["git", "-C", str(reference), "show", f"{spec['mlebench_commit']}:{relative}"])
    pointer = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d+)\n?", blob)
    expected, size = (pointer[1].decode(), int(pointer[2])) if pointer else (sha256(blob).hexdigest(), len(blob))
    board = path or reference / relative
    if board.stat().st_size != size or sha(board) != expected:
        raise ValueError("Provide the scoreboard whose bytes match the pinned commit or its Git LFS object")
    return board


def grade(spec, reference, prepared, runs, output, leaderboard=None):
    module = official(reference, spec, "grade")
    from mlebench.grade_helpers import Grader
    from mlebench.utils import load_answers, read_csv

    board_path = verified_board(reference, spec, leaderboard)
    board = pd.read_csv(board_path)
    registration = read(prepared / "prepared.json")
    if registration["protocol_sha256"] != digest(spec):
        raise ValueError("The prepared population belongs to another protocol")
    verified = {name: verify(prepared / name, checksums) for name, checksums in spec["prepared_md5"].items()}
    if verified != registration["files"]:
        raise ValueError("The prepared population does not match the preparation receipt")
    frozen = {}
    for seed in spec["seeds"]:
        run = runs / str(seed)
        receipt = read(run / "frozen.json")
        if (receipt["seed"] != seed or receipt["protocol_sha256"] != digest(spec)
                or receipt["public_files_sha256"] != verified["public"]
                or receipt["submission_sha256"] != sha(run / "submission.csv")
                or receipt["research_sha256"] != sha(run / "research.json")
                or receipt["selected"] != min(spec["recipes"], key=receipt["development_log_loss"].get)
                or receipt["fit_recipe_count"] > spec["max_fits_per_seed"]):
            raise ValueError("An export or its development selection changed")
        frozen[seed] = receipt
    # The frozen selections are verified for every seed before reading any held labels.
    answers = load_answers(prepared / "private" / "test.csv")
    grader = Grader("multi-class-log-loss", f"mlebench.competitions.{spec['task']}.grade:grade")
    results = {}
    for seed, receipt in frozen.items():
        prediction = read_csv(runs / str(seed) / "submission.csv")
        if not prediction["id"].equals(answers["id"]):
            raise ValueError("The export changed the held ID population")
        score = grader(prediction, answers)
        if score is None or not np.isfinite(score):
            raise ValueError("The official grader rejected a frozen prediction file")
        medals = grader.rank_score(score, board)
        results[seed] = {**receipt, "log_loss": score, **medals,
                         "any_medal": any(medals[name] for name in ("gold_medal", "silver_medal", "bronze_medal"))}
    write(output, {"competition": spec["task"], "split": spec["split"], "mlebench_commit": spec["mlebench_commit"],
                   "grader_sha256": sha(Path(module.__file__)), "medal_grader_sha256": sha(Path(reference) / "mlebench/grade_helpers.py"),
                   "board_sha256": sha(board_path), "prepared": registration, "seeds": results,
                   "scope": "one official v1 Lite task at a separately reported CPU budget"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    subcommands = parser.add_subparsers(dest="action", required=True)
    layout = {"prepare": ("reference", "training", "output"), "fit": ("public", "output"),
              "grade": ("reference", "prepared", "runs", "output")}
    for action, paths in layout.items():
        command = subcommands.add_parser(action)
        for path in paths:
            command.add_argument(path, type=Path)
        if action == "fit":
            command.add_argument("--seed", type=int, required=True)
        if action == "grade":
            command.add_argument("--leaderboard", type=Path)
    args = parser.parse_args()
    function = {"prepare": prepare, "fit": fit, "grade": grade}[args.action]
    options = {}
    if args.action == "fit":
        options["seed"] = args.seed
    elif args.action == "grade":
        options["leaderboard"] = args.leaderboard
    function(read(args.protocol), *(getattr(args, name).resolve() for name in layout[args.action]), **options)
