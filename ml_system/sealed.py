"""Prepare, fit and grade a contract with independently stored holdout labels."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .campaign.blind import digest
from .campaign.ideas import load_catalog, search as search_ideas
from .campaign.transfer import recommend
from .recipes import build
from .runner import RECIPES, predict_file, run
from .task import Task, digest_indices, feature_frame, make_splits, score


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def task_from(contract):
    info = dict(contract["task"])
    for name in ("drop", "features", "categorical", "calendar"):
        if name in info:
            info[name] = tuple(info[name])
    return Task(**info)


def splits_options(contract):
    return {"seed": contract.get("search", {}).get("seed", 42),
            "folds": contract.get("search", {}).get("folds", 3)}


def stage_directory(location, name, produce):
    output = location / name
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=location) as staging:
        scratch = Path(staging) / name
        produce(scratch)
        scratch.rename(output)


def prepare(contract, csv, location):
    task = task_from(contract)
    frame = pd.read_csv(csv)
    task.validate(frame)
    x = feature_frame(frame, task)
    development, holdout, _ = make_splits(frame, task, **splits_options(contract))
    chunks = frame.iloc[holdout]
    if task.group:
        units = chunks[task.group].to_numpy()
    elif task.time:
        timeline = chunks[task.time].to_numpy()
        units = np.searchsorted(np.unique(timeline), timeline) // 7
    else:
        units = holdout
    location.mkdir(parents=True, exist_ok=False)
    public = location / "public"
    private = location / "private"
    public.mkdir()
    private.mkdir(mode=0o700)
    truth = private / "targets.parquet"
    pd.DataFrame({"target": chunks[task.target].to_numpy(), "unit": units}, index=chunks.index).to_parquet(truth)
    inputs = (("train", frame.iloc[development]), ("holdout", x.iloc[holdout]))
    files = {}
    for name, part in inputs:
        path = public / f"{name}.parquet"
        part.to_parquet(path)
        files[name] = {"sha256": checksum(path), "rows": len(part), "ids_sha256": digest_indices(part.index)}
    write(public / "registration.json", {"contract": contract, "contract_sha256": digest(contract),
                                         "source_sha256": checksum(csv), "targets_sha256": checksum(truth),
                                         "panels": files})


def prepared(location):
    directory = location / "public"
    registration = read(directory / "registration.json")
    if registration["contract_sha256"] != digest(registration["contract"]):
        raise ValueError("The contract was altered after preparing the split")
    for name, receipt in registration["panels"].items():
        if checksum(directory / f"{name}.parquet") != receipt["sha256"]:
            raise ValueError(f"Prepared {name} panel hash changed")
    return directory, registration


def link_evidence(task, contract, code_index, archive_index, reports):
    profile = contract.get("research", {})
    traits = set(profile.get("traits", []))
    traits.add("text-input" if task.text else "tabular-input")
    if task.group:
        traits.add("repeated-entities")
    if task.time:
        traits.add("time-order")
    if task.metric == "auc":
        traits.add("auc-ranking-metric")
    provider, contest = profile.get("provider", "local"), profile.get("contest", task.name)
    for path in (code_index, archive_index, *reports):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    cards = recommend(traits, provider, contest, code_index, archive_index, [read(path) for path in reports])
    evidence = {"provider": provider, "contest": contest, "traits": sorted(traits), "mechanism_cards": cards,
                "code_index_sha256": checksum(code_index) if code_index else None,
                "archive_index_sha256": checksum(archive_index) if archive_index else None,
                "transfer_report_sha256": [checksum(path) for path in reports]}
    if "description" in profile:
        ideas, receipt = load_catalog()
        suggestions = search_ideas(ideas, profile["description"], traits, profile.get("unavailable", []))
        evidence["idea_lookup"] = {"catalog_sha256": receipt, **suggestions}
    return evidence


def fit(location, code_index=None, archive_index=None, reports=()):
    public, registration = prepared(location)
    contract = registration["contract"]
    task = task_from(contract)
    search_options = {
        **splits_options(contract), "slots": contract.get("search", {}).get("slots", 4),
        "finalists": contract.get("search", {}).get("finalists", 3),
        "export_policy": contract.get("search", {}).get("policy", "neutral"),
    }
    train = pd.read_parquet(public / "train.parquet")

    def fit_search(scratch):
        research = link_evidence(task, contract, code_index, archive_index, reports)
        run(train, task, scratch, index=archive_index, exclude=(research["contest"],), **search_options)
        write(scratch / "research.json", research)
        write(scratch / "seal.json", {"registration_sha256": digest(registration),
                                      "selection_sha256": checksum(scratch / "selection.json"),
                                      "research_sha256": checksum(scratch / "research.json")})

    search = location / "search"
    if not search.exists():
        stage_directory(location, "search", fit_search)
    fit_record = read(search / "seal.json")
    if (fit_record["registration_sha256"] != digest(registration)
            or fit_record["selection_sha256"] != checksum(search / "selection.json")
            or fit_record["research_sha256"] != checksum(search / "research.json")):
        raise ValueError("The resumable search does not match the fixed contract or selection")
    research = read(search / "research.json")
    for path, key in ((code_index, "code_index_sha256"), (archive_index, "archive_index_sha256")):
        if path is not None and checksum(path) != research[key]:
            raise ValueError("A resumed search must use the original evidence indexes")
    if reports and [checksum(path) for path in reports] != research["transfer_report_sha256"]:
        raise ValueError("A resumed search must use the original evidence reports")
    choices = read(search / "selection.json")["frozen_holdout_recipes"]

    def export(scratch):
        scratch.mkdir()
        target, features = train[task.target].to_numpy(), feature_frame(train, task)
        labels = np.unique(target) if task.classification else None
        policy = search_options["export_policy"]
        selected = choices[policy]
        model = scratch / "model.joblib"
        with threadpool_limits(limits=1):
            models = [build(task, RECIPES[name], search_options["seed"]).fit(features, target) for name in selected]
            joblib.dump({"task": task, "models": models, "features": list(features.columns), "labels": labels},
                        model, compress=3)
        held = pd.read_parquet(public / "holdout.parquet")
        predictions = pd.DataFrame(predict_file(held, model), index=held.index)
        predictions.to_parquet(scratch / "predictions.parquet")
        write(scratch / "receipt.json", {
            "registration_sha256": digest(registration), "selection_sha256": fit_record["selection_sha256"],
            "model_sha256": checksum(model), "predictions_sha256": checksum(scratch / "predictions.parquet"),
            "research_sha256": checksum(search / "research.json"), "policy": policy, "recipes": selected,
            "refit_rows": len(train), "prediction_rows": len(predictions),
            "class_order": labels.tolist() if labels is not None else None,
        })

    stage_directory(location, "sealed", export)


def grade(location, out):
    public, registration = prepared(location)
    holdout = registration["panels"]["holdout"]
    sealed = location / "sealed"
    receipt = read(sealed / "receipt.json")
    predicted = sealed / "predictions.parquet"
    if (receipt["registration_sha256"] != digest(registration)
            or receipt["predictions_sha256"] != checksum(predicted)
            or receipt["model_sha256"] != checksum(sealed / "model.joblib")):
        raise ValueError("The sealed artifact or prediction hash differs from its receipt")
    task = task_from(registration["contract"])
    labels = receipt["class_order"]
    predictions = pd.read_parquet(predicted)
    expected_columns = [task.target] if labels is None else [f"probability_{label}" for label in labels]
    if list(predictions.columns) != expected_columns:
        raise ValueError("Prediction columns or class order do not match the sealed model")
    truth_file = location / "private" / "targets.parquet"
    if checksum(truth_file) != registration["targets_sha256"]:
        raise ValueError("Held targets were altered after preparing the split")
    targets = pd.read_parquet(truth_file)
    if not predictions.index.equals(targets.index) or digest_indices(targets.index) != holdout["ids_sha256"]:
        raise ValueError("Held predictions do not match the frozen target row order")
    score_value = score(task, targets["target"].to_numpy(),
                        predictions.to_numpy() if task.classification else predictions.iloc[:, 0].to_numpy(),
                        np.array(labels) if labels is not None else None)
    write(out, {"task": task.name, "metric": task.metric, "metric_value": score_value,
                "higher_is_better": task.higher, "evaluation_scope": "independent_local_holdout",
                "held_rows": len(targets), "population_sha256": digest({
                    "source_sha256": registration["source_sha256"], "ids_sha256": holdout["ids_sha256"]}),
                "targets_sha256": checksum(truth_file), "evaluator_sha256": checksum(Path(__file__).with_name("task.py")),
                "sealed": receipt})
    return score_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "grade"))
    parser.add_argument("location", type=Path)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--code-index", type=Path)
    parser.add_argument("--archive-index", type=Path)
    parser.add_argument("--transfer-report", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if not (args.contract and args.csv):
            parser.error("Pass --contract and --csv")
        prepare(read(args.contract), args.csv, args.location)
    elif args.command == "fit":
        fit(args.location, args.code_index, args.archive_index, args.transfer_report)
    else:
        if not args.out:
            parser.error("Pass --out for the final report")
        print(grade(args.location, args.out))


if __name__ == "__main__":
    main()
