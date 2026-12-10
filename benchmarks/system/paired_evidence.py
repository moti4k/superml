"""Replay a protected, matched evidence slot against the guided search policy."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from ml_system.fit_budget import sha
from ml_system.sealed import read, write
from ml_system.task import Task, feature_frame

from .evidence_replay import compare
from .run import FILES, load_source, normalize_text_group


ROOT = Path(__file__).resolve().parent


def extra_archive(source, cache):
    path = cache / source["filename"]
    if not path.exists():
        with urlopen(source["url"], timeout=45) as stream:
            data = stream.read(8 * 1024 * 1024 + 1)
        if len(data) > 8 * 1024 * 1024:
            raise ValueError(f"{path.name} exceeds its download limit")
        with path.open("xb") as file:
            file.write(data)
    if sha(path) != source["sha256"]:
        raise ValueError(f"Incorrect UCI archive digest: {path.name}")
    return path


def load_confirmation(name, source, cache):
    path = extra_archive(source, cache)
    with ZipFile(path) as archive:
        if name == "sentiment":
            frames = []
            for site in ("amazon_cells", "imdb", "yelp"):
                name_in_zip = f"sentiment labelled sentences/{site}_labelled.txt"
                with io.TextIOWrapper(archive.open(name_in_zip), encoding="utf-8") as file:
                    frames.append(pd.read_csv(file, sep="\t", quoting=csv.QUOTE_NONE, names=["text", "target"]))
            frame = pd.concat(frames, ignore_index=True)
            frame["text_group"] = normalize_text_group(frame["text"])
            task = Task(name, "target", "f1", "group", group="text_group", text="text")
        elif name == "adult":
            columns = ("age", "workclass", "sampling-weight", "education", "education-num", "marital-status",
                       "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
                       "hours-per-week", "native-country", "target")
            with archive.open("adult.data") as file:
                frame = pd.read_csv(file, header=None, names=list(columns), skipinitialspace=True, na_values="?")
            frame = frame.drop(columns=["sampling-weight", "race", "sex"])
            frame["feature_group"] = pd.util.hash_pandas_object(frame.drop(columns="target"), index=False)
            task = Task(name, "target", "auc", "group", group="feature_group")
        else:
            raise ValueError(f"Unknown independent benchmark source: {name}")
    if len(frame) != source["rows"]:
        raise ValueError(f"Unexpected row count for {name}: {len(frame)}")
    return frame, task, path


def audit(rows, spec):
    families = {}
    losses = []
    unchanged = []
    offered = []
    for row in rows:
        name, seed = row["dataset"], row["seed"]
        guided, paired = (row["reports"][mode] for mode in spec["modes"])
        baseline = guided["plan"]["candidates"]
        challenger = paired["plan"]["candidates"]
        if (len(baseline) != spec["search"]["slots"] or len(challenger) != len(baseline)
                or baseline[:-1] != challenger[:-1]):
            raise ValueError(f"Guided prefix or screening count changed: {name}/{seed}")
        if guided["sealed"]["fit_budget"]["development"]["ok"] != paired["sealed"]["fit_budget"]["development"]["ok"]:
            raise ValueError(f"Unequal screening and CV fits: {name}/{seed}")
        if row["role"] == "abstention":
            if row["shortlist_changed"] or not row["same_predictions"]:
                raise ValueError(f"Unsupported candidate changed the predictions: {name}/{seed}")
            unchanged.append(f"{name}:{seed}")
        else:
            planned = spec["planned_recipes"][row["family"]]
            direct = paired["paired_screen"]
            if (not row["shortlist_changed"] or challenger[-1] != planned
                    or direct is None or direct["recipe"] != planned or direct["control"] not in baseline[:-1]
                    or direct["recipe_score"] is None or direct["control_score"] is None):
                raise ValueError(f"The planned intervention did not run: {name}/{seed}")
            offered.append(f"{name}:{seed}")
        interval = row["paired_95_interval"]
        if row["role"] == "transfer":
            families.setdefault(row["family"], []).append(interval is not None and interval[0] > 0)
        if interval is not None and interval[1] < 0:
            losses.append(f"{name}:{seed}")
    positives = [name for name, outcomes in families.items() if len(outcomes) == len(spec["seeds"]) and all(outcomes)]
    return {"offered": offered, "identical_abstentions": unchanged, "credible_losses": losses,
            "confirmed_transfer_families": positives, "promote": len(positives) >= 2 and not losses}


def run(protocol, cache, external, output, macos, workers):
    spec = read(protocol)
    if sha(ROOT / "data.json") != spec["source_manifest_sha256"]:
        raise ValueError("The original dataset manifest changed")
    output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for case in spec["cases"]:
        name = case["name"]
        if name in spec["external"]:
            frame, task, archive = load_confirmation(name, spec["external"][name], external)
        else:
            frame, task = load_source(name, cache)
            archive = cache / FILES[name]["filename"]
        if case.get("calendar_only"):
            task = replace(task, features=task.calendar)
        if not task.text:
            categories = feature_frame(frame, task).select_dtypes(include=["object", "string", "category"])
            task = replace(task, categorical=tuple(categories.columns))
        directory = output / name
        directory.mkdir()
        csv_path = directory / "source.csv"
        frame.to_csv(csv_path, index=False)
        jobs.extend((case, seed, spec["search"], spec["modes"], directory / str(seed),
                     csv_path, task, archive, macos) for seed in spec["seeds"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(compare, jobs))
    for row, job in zip(rows, jobs, strict=True):
        row["role"] = job[0]["role"]
    report = {"experiment": spec["experiment"], "protocol_sha256": sha(protocol),
              "summary": audit(rows, spec), "workers": workers, "comparisons": rows}
    write(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("external", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--macos-sandbox", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.external.mkdir(parents=True, exist_ok=True)
    run(args.protocol, args.cache, args.external, args.output, args.macos_sandbox, args.workers)


if __name__ == "__main__":
    main()
