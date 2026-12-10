"""Fit, export and independently grade binary classification from ZIP-backed images."""

import argparse
from contextlib import closing
from importlib.metadata import version
from io import BytesIO
from hashlib import sha256
from pathlib import Path, PurePosixPath
from shutil import copyfile
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch

from . import image_classification as models
from .campaign.assessment import SHA256
from .campaign.blind import digest
from .fit_budget import FitBudget, sha
from .runner import paired_interval, write_json
from .sealed import check_evidence, link_profile, read, stage_directory, write
from .task import Task, digest_indices


BASELINE = models.RECIPES[0]
FILES = ("train.npy", "test.npy", "train.parquet", "test.parquet", "development.json")
POSITIVE = "positive_probability"
METRIC = Task("images", "target", "auc", "group", group="image_group")


def settings(contract):
    task, config = contract["task"], contract["search"]
    if (contract["adapter"] != "images" or task["metric"] != "auc" or task["split"] != "provided"
            or task["id"] == task["target"] or not all(isinstance(task[k], str) and task[k] for k in ("id", "target"))):
        raise ValueError("The image adapter requires a supplied binary AUC holdout and distinct ID and target names")
    if type(task["image_size"]) is not int or task["image_size"] not in (16, 24, 32, 48, 64):
        raise ValueError("Choose a supported square image size")
    for key, low, high in (("seed", 0, 2**31 - 1), ("development_folds", 2, 10), ("epochs", 1, 100),
                           ("batch_size", 2, 1024), ("threads", 1, 32), ("bootstrap_trials", 1, 10000)):
        if type(config[key]) is not int or not low <= config[key] <= high:
            raise ValueError(f"Invalid image search option {key}")
    recipes = config["recipes"]
    if (not isinstance(recipes, list) or not recipes or recipes[0] != BASELINE
            or not set(recipes) <= set(models.RECIPES) or len(set(recipes)) != len(recipes)
            or type(config["max_fits"]) is not int or config["max_fits"] < 2 * len(recipes)):
        raise ValueError("Register a distinct shortlist starting with the color control and reserve screening and refit budget")
    return config


def sources(contract, root):
    files = contract["data"]
    if set(files) != {"train", "test", "train_images", "test_images"}:
        raise ValueError("Provide separate training and holdout tables and ZIP files")
    paths, hashes = {}, {}
    for key, receipt in files.items():
        path = (root / receipt["file"]).resolve()
        expected = receipt["sha256"]
        if not path.is_relative_to(root) or not SHA256.fullmatch(expected) or sha(path) != expected:
            raise ValueError(f"Image source path or hash differs: {key}")
        paths[key], hashes[key] = path, expected
    if len(set(paths.values())) != len(paths):
        raise ValueError("Image source roles need distinct files")
    return paths, digest(hashes)


def read_table(path, task):
    table = pd.read_csv(path, dtype={task["id"]: "string"})
    if (table.empty or table[task["id"]].isna().any() or not table[task["id"]].is_unique
            or set(table[task["target"]]) != {0, 1}):
        raise ValueError("Binary image tables need unique IDs and both labels")
    ids = table[task["id"]].tolist()
    if any(not ident or PurePosixPath(ident).name != ident or "\\" in ident for ident in ids):
        raise ValueError("Image IDs must be basenames")
    return ids, table[task["target"]].to_numpy(dtype=np.int64)


def read_images(path, ids, size):
    images = np.empty((len(ids), size, size, 3), dtype=np.uint8)
    expected = set(ids)
    with ZipFile(path) as archive:
        members = {}
        for member in archive.infolist():
            name = PurePosixPath(member.filename).name
            if name in expected and not member.is_dir():
                if name in members or member.file_size > 16 * 1024**2:
                    raise ValueError(f"Duplicate or oversized image: {name}")
                members[name] = member
        if set(members) != expected:
            raise ValueError("The ZIP is missing required image IDs")
        for index, name in enumerate(ids):
            with Image.open(BytesIO(archive.read(members[name]))) as image:
                if image.format not in {"JPEG", "PNG"} or max(image.size) > 4096:
                    raise ValueError(f"Unsupported image size or decoder: {name}")
                images[index] = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return images


def group_ids(images):
    return [sha256(image).hexdigest() for image in images]


def prepare(contract, raw, location):
    config, task = settings(contract), contract["task"]
    files, source = sources(contract, raw)
    train_ids, labels = read_table(files["train"], task)
    test_ids, answers = read_table(files["test"], task)
    if set(train_ids).intersection(test_ids):
        raise ValueError("Training and holdout image IDs overlap")
    train = read_images(files["train_images"], train_ids, task["image_size"])
    test = read_images(files["test_images"], test_ids, task["image_size"])
    groups, held_groups = np.array(group_ids(train)), group_ids(test)
    retained = ~np.isin(groups, held_groups)
    train, labels, groups = train[retained], labels[retained], groups[retained]
    splitter = StratifiedGroupKFold(config["development_folds"], shuffle=True, random_state=config["seed"])
    inner, validation = next(splitter.split(train, labels, groups))
    if (np.intersect1d(groups[inner], groups[validation]).size
            or any(set(labels[rows]) != {0, 1} for rows in (inner, validation))):
        raise ValueError("Development needs disjoint image groups and both labels on each side")

    public, private = location / "public", location / "private"
    public.mkdir(parents=True)
    private.mkdir(mode=0o700)
    np.save(public / "train.npy", train, allow_pickle=False)
    np.save(public / "test.npy", test, allow_pickle=False)
    pd.DataFrame({"id": np.array(train_ids)[retained], "target": labels, "group": groups}).to_parquet(public / "train.parquet")
    visible = pd.DataFrame({"id": test_ids, "group": held_groups})
    visible.to_parquet(public / "test.parquet")
    visible.assign(target=answers).to_parquet(private / "targets.parquet")
    write(public / "development.json", {"fit": inner.tolist(), "evaluate": validation.tolist(),
                                        "fit_sha256": digest_indices(inner), "evaluate_sha256": digest_indices(validation)})
    if sources(contract, raw)[1] != source:
        raise ValueError("The image data changed during preparation")
    write(public / "registration.json", {"format_version": 1, "contract": contract, "contract_sha256": digest(contract),
          "source_sha256": source, "panels": {name: sha(public / name) for name in FILES},
          "targets_sha256": sha(private / "targets.parquet"), "removed_train_overlap_rows": int((~retained).sum())})


def prepared(location):
    public = location / "public"
    receipt = read(public / "registration.json")
    if (receipt["contract_sha256"] != digest(receipt["contract"]) or set(receipt["panels"]) != set(FILES)
            or any(sha(public / filename) != value for filename, value in receipt["panels"].items())):
        raise ValueError("An image preparation file or contract changed")
    return public, receipt


def implementation():
    return digest([sha(Path(__file__)), sha(Path(models.__file__)), *(version(package) for package in
                         ("Pillow", "torch", "numpy", "pandas", "pyarrow", "scikit-learn", "joblib"))])


def export_score(path, table, probabilities):
    if (probabilities.shape != (len(table),) or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError("Predictions must be one finite probability per held image")
    table[["id"]].assign(**{POSITIVE: probabilities}).to_csv(path, index=False)


def fit(location, code_index=None, archive_index=None, reports=()):
    with closing(sqlite3.connect(location / ".fit-lock.sqlite3", timeout=0)) as lock:
        lock.execute("begin immediate")
        fit_locked(location, code_index, archive_index, reports)


def fit_locked(location, code_index, archive_index, reports):
    public, registration = prepared(location)
    contract = registration["contract"]
    config = settings(contract)
    search = location / "search"

    def initialize(scratch):
        scratch.mkdir()
        profile = contract.get("research", {})
        traits = set(profile.get("traits", [])) | {"image-input", "supervised-classification", "binary-target", "auc-ranking-metric"}
        research = link_profile(profile, contract["task"]["name"], traits, code_index, archive_index, reports)
        write(scratch / "research.json", research)
        write(scratch / "plan.json", {"registration_sha256": digest(registration), "implementation": implementation(),
              "research_sha256": sha(scratch / "research.json"), "search": config})

    if not search.exists():
        stage_directory(location, "search", initialize)
    check_evidence(read(search / "research.json"), code_index, archive_index, reports)
    if (location / "sealed").exists():
        checked_export(location, registration)
        return
    plan = read(search / "plan.json")
    if (plan["registration_sha256"] != digest(registration) or plan["implementation"] != implementation()
            or plan["research_sha256"] != sha(search / "research.json") or plan["search"] != config):
        raise ValueError("The image run implementation, inputs or research changed")

    train = np.load(public / "train.npy", allow_pickle=False)
    labels = pd.read_parquet(public / "train.parquet")["target"].to_numpy()
    validation = read(public / "development.json")
    inner, evaluate = (np.array(validation[name]) for name in ("fit", "evaluate"))
    budget = FitBudget(search / "attempts", config["max_fits"])
    torch.set_num_threads(config["threads"])

    def attempt(recipe, phase, x, y):
        def produce(path):
            joblib.dump(models.fit(recipe, x, y, config), path, compress=3)
        path = budget.attempt(phase=phase, recipe=recipe, fold=None, suffix=".joblib", produce=produce)
        if path is None:
            raise RuntimeError(f"Image recipe {recipe} failed during {phase}")
        return path

    selection_path = search / "selection.json"
    with threadpool_limits(limits=1):
        if not selection_path.exists():
            scores = {}
            x, y = train[inner], labels[inner]
            for recipe in config["recipes"]:
                model = joblib.load(attempt(recipe, "development", x, y))
                scores[recipe] = float(roc_auc_score(labels[evaluate], models.predict(model, train[evaluate])))
            write_json(selection_path, {"plan_sha256": sha(search / "plan.json"), "development_auc": scores,
                                       "selected": max(scores, key=scores.get)})
        selection = read(selection_path)
        if (selection["plan_sha256"] != sha(search / "plan.json")
                or set(selection["development_auc"]) != set(config["recipes"])
                or selection["selected"] != max(config["recipes"], key=selection["development_auc"].get)):
            raise ValueError("The selection differs from the frozen image plan")

        def export(scratch):
            scratch.mkdir()
            held = np.load(public / "test.npy", allow_pickle=False)
            table = pd.read_parquet(public / "test.parquet")
            paths = {}
            for recipe in config["recipes"]:
                path = attempt(recipe, "refit", train, labels)
                model_file, forecast = f"{recipe}.joblib", f"{recipe}.csv"
                copyfile(path, scratch / model_file)
                export_score(scratch / forecast, table, models.predict(joblib.load(path), held))
                paths.update({name: sha(scratch / name) for name in (model_file, forecast)})
            write(scratch / "receipt.json", {"registration_sha256": digest(registration), "files": paths,
                  "fit_budget": budget.summary(), "attempts_sha256": digest(budget.records()),
                  "recipe": selection["selected"], **{f"{name}_sha256": sha(search / f"{name}.json")
                                                     for name in ("plan", "selection", "research")}})

        stage_directory(location, "sealed", export)


def checked_export(location, registration):
    search, sealed = location / "search", location / "sealed"
    receipt = read(sealed / "receipt.json")
    config = registration["contract"]["search"]
    budget = FitBudget(search / "attempts", config["max_fits"])
    required = {f"{recipe}.{suffix}" for recipe in config["recipes"] for suffix in ("joblib", "csv")}
    if (receipt["registration_sha256"] != digest(registration)
            or receipt["recipe"] != read(search / "selection.json")["selected"]
            or any(receipt[f"{name}_sha256"] != sha(search / f"{name}.json") for name in ("plan", "selection", "research"))
            or receipt["attempts_sha256"] != digest(budget.records()) or receipt["fit_budget"] != budget.summary()
            or set(receipt["files"]) != required
            or any(sha(sealed / name) != checksum for name, checksum in receipt["files"].items())):
        raise ValueError("The image export differs from its frozen selection or fit receipts")
    return receipt


def verify_export(location, out):
    public, registration = prepared(location)
    receipt = checked_export(location, registration)
    held = np.load(public / "test.npy", allow_pickle=False)
    table = pd.read_parquet(public / "test.parquet")
    config = registration["contract"]["search"]
    torch.set_num_threads(config["threads"])
    with TemporaryDirectory(dir=location) as directory, threadpool_limits(limits=1):
        path = Path(directory) / "forecast.csv"
        for recipe in config["recipes"]:
            model = joblib.load(location / "sealed" / f"{recipe}.joblib")
            export_score(path, table, models.predict(model, held))
            if sha(path) != receipt["files"][f"{recipe}.csv"]:
                raise ValueError(f"Reloaded image model {recipe} changed predictions")
    write(out, {"rows": len(table), "receipt_sha256": sha(location / "sealed/receipt.json"),
                "checks": dict.fromkeys(config["recipes"], "exact")})


def grade(location, out):
    public, registration = prepared(location)
    receipt = checked_export(location, registration)
    path = location / "private" / "targets.parquet"
    if sha(path) != registration["targets_sha256"]:
        raise ValueError("The held image labels changed")
    labels = pd.read_parquet(path)
    visible = pd.read_parquet(public / "test.parquet")
    if not visible.equals(labels[["id", "group"]]):
        raise ValueError("The held image labels do not match the prediction order")
    config, scores, vectors = registration["contract"]["search"], {}, {}
    y, groups = labels["target"].to_numpy(), labels["group"].to_numpy()
    for recipe in config["recipes"]:
        prediction = pd.read_csv(location / "sealed" / f"{recipe}.csv", dtype={"id": str})
        if list(prediction) != ["id", POSITIVE] or prediction["id"].tolist() != labels["id"].tolist():
            raise ValueError("The image forecast does not cover the held IDs in order")
        values = prediction[POSITIVE].to_numpy()
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("A frozen image forecast has invalid probabilities")
        scores[recipe] = float(roc_auc_score(y, values))
        vectors[recipe] = np.column_stack((1 - values, values))

    def difference(candidate, baseline):
        return paired_interval(METRIC, y, vectors[candidate], vectors[baseline], np.array([0, 1]), groups,
                               config["seed"], config["bootstrap_trials"])

    candidate = receipt["recipe"]
    matched = {}
    if {"compact-cnn-d4", "compact-cnn"} <= scores.keys():
        matched = {"d4_gain": scores["compact-cnn-d4"] - scores["compact-cnn"],
                   "d4_paired_interval": difference("compact-cnn-d4", "compact-cnn")}
    write(out, {"task": registration["contract"]["task"]["name"], "metric": "auc", "metric_value": scores[candidate],
                "baseline_metric_value": scores[BASELINE], "gain": scores[candidate] - scores[BASELINE],
                "paired_95_interval": difference(candidate, BASELINE), "recipe_scores": scores, **matched,
                "held_rows": len(labels), "held_groups": len(set(groups)), "evaluation_scope": "provided_image_holdout",
                "targets_sha256": sha(path), "grader_sha256": sha(Path(__file__)), "sealed": receipt})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "fit", "verify-export", "grade"):
        command = sub.add_parser(name)
        command.add_argument("location", type=Path)
        if name == "prepare":
            command.add_argument("--contract", type=Path, required=True)
            command.add_argument("--image-data", type=Path, required=True)
        elif name == "fit":
            command.add_argument("--code-index", type=Path)
            command.add_argument("--archive-index", type=Path)
            command.add_argument("--transfer-report", type=Path, action="append", default=[])
        else:
            command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(read(args.contract), args.image_data.resolve(), args.location)
    elif args.action == "fit":
        fit(args.location, args.code_index, args.archive_index, args.transfer_report)
    else:
        (grade if args.action == "grade" else verify_export)(args.location, args.out)


if __name__ == "__main__":
    main()
