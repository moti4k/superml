"""Fit frozen crystal descriptors on MLE-bench and grade two held populations."""

import argparse
from contextlib import closing, ExitStack
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import re
import sqlite3
from tarfile import open as tar_open
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from benchmarks.campaign.mle_spooky_trial import verified_board
from ml_system.campaign.blind import digest
from ml_system.campaign import crystal
from ml_system.campaign.crystal import TARGETS, crystal_features, learn, parse_geometry
from ml_system.campaign.mle_replay import official, verify
from ml_system.fit_budget import FitBudget, sha
from ml_system.runner import write_json
from ml_system.sealed import read, write
from ml_system.task import digest_indices
from ml_system.workflow import ISOLATION_PROBE, command, sandbox_command


COMPOSITION = ["percent_atom_al", "percent_atom_ga", "percent_atom_in"]
PAIR = re.compile(r"(train|test)/([1-9][0-9]*)/geometry[.]xyz")
POPS = ("mlebench", "released_test")
POLICIES = ("tabular", "shared", "targetwise")


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Different content at {path.name}")
    return path


def unpack(archive, raw):
    tables, seen = {}, {"train": set(), "test": set()}
    with ExitStack() as stack:
        source = stack.enter_context(tar_open(archive, "r:gz"))
        geometries = {k: stack.enter_context(ZipFile(raw / f"{k}.zip", "w")) for k in seen}
        for entry in source:
            relative = entry.name.partition("/")[2]
            if not entry.isfile():
                continue
            if relative in ("train.csv", "test.csv", "labeled_test.csv"):
                if relative in tables:
                    raise ValueError("Repeated inventory file")
                tables[relative] = source.extractfile(entry).read()
            elif match := PAIR.fullmatch(relative):
                split, identity = match.groups()
                if identity in seen[split]:
                    raise ValueError("Repeated lattice ID")
                seen[split].add(identity)
                geometries[split].writestr(relative, source.extractfile(entry).read())
    if set(tables) != {"train.csv", "test.csv", "labeled_test.csv"} or tuple(map(len, seen.values())) != (2400, 600):
        raise ValueError("Competition data or lattice files are incomplete")
    released = pd.read_csv(BytesIO(tables["labeled_test.csv"]))
    released_features = released.drop(columns=TARGETS)
    candidate = pd.read_csv(BytesIO(tables["test.csv"]))
    if not candidate.drop(columns=TARGETS, errors="ignore").equals(released_features):
        raise ValueError("Labelled and released test inputs disagree")
    for name, payload in (("train", tables["train.csv"]), ("test", released_features.to_csv(index=False).encode())):
        with ZipFile(raw / f"{name}.csv.zip", "w") as archive_file:
            archive_file.writestr(f"{name}.csv", payload)
    return released


def enrich(frame, structures):
    if not frame["id"].is_unique or frame["id"].isna().any():
        raise ValueError("Invalid structure IDs in table")
    rows = []
    for identity, expected in zip(frame["id"], frame["number_of_total_atoms"], strict=True):
        cell, xyz, labels = parse_geometry(structures(int(identity)))
        if len(xyz) != expected:
            raise ValueError("Geometry and table have different atom counts")
        rows.append(crystal_features(cell, xyz, labels))
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def prepare(spec_path, upstream, archive, out):
    spec = read(spec_path)
    check(archive, spec["archive"]["sha256"])
    module = official(upstream, spec, "prepare")
    out.mkdir()
    raw, public, private = (out / n for n in ("raw", "public", "private"))
    for directory in (raw, public, private):
        directory.mkdir(mode=0o700 if directory == private else 0o755)
    released = unpack(archive, raw)
    module.prepare(raw, public, private)
    official_files = {name: verify(out / name, checks) for name, checks in spec["prepared_md5"].items()}
    released.to_csv(private / "released.csv", index=False)

    table_files = {}
    for name, file, structures in (("train", "train.csv", "train"), ("mlebench", "test.csv", "test")):
        frame = pd.read_csv(public / file)
        with threadpool_limits(limits=1):
            values = enrich(frame, lambda identity: (public / structures / str(identity) / "geometry.xyz").read_bytes())
        values.to_parquet(public / f"{name}.parquet", index=False)
        table_files[name] = sha(public / f"{name}.parquet")
    with ZipFile(raw / "test.zip") as zipped, threadpool_limits(limits=1):
        values = enrich(released.drop(columns=TARGETS), lambda identity: zipped.read(f"test/{identity}/geometry.xyz"))
    values.to_parquet(public / "released_test.parquet", index=False)
    table_files["released_test"] = sha(public / "released_test.parquet")
    write(public / "registration.json", {"protocol_sha256": sha(spec_path), "source_sha256": sha(archive),
          "preparer_sha256": sha(Path(module.__file__)), "geometry_code_sha256": sha(Path(crystal.__file__)),
          "official_files": official_files, "prepared_tables": table_files,
          "author_test_sha256": sha(private / "released.csv")})


def panels(spec_path, data):
    public = data / "public"
    receipt = read(public / "registration.json")
    if (receipt["protocol_sha256"] != sha(spec_path)
            or receipt["geometry_code_sha256"] != sha(Path(crystal.__file__))):
        raise ValueError("Prepared data, geometry implementation and protocol differ")
    frames = {name: pd.read_parquet(check(public / f"{name}.parquet", checksum))
              for name, checksum in receipt["prepared_tables"].items()}
    if set(frames) != {"train", *POPS} or any(not frames[n]["id"].is_unique for n in frames):
        raise ValueError("Unexpected feature panels or duplicate IDs")
    if set(TARGETS) - set(frames["train"]) or any(set(TARGETS) & set(frames[n]) for n in POPS):
        raise ValueError("Held inputs must exclude all outcome columns")
    return frames


def split_group(frame):
    return frame[COMPOSITION].round(2).astype(str).agg("|".join, axis=1).to_numpy()


def property_errors(actual, estimates):
    if not np.isfinite(estimates).all() or (estimates < 0).any():
        raise ValueError("Predictions must be finite and nonnegative")
    return np.sqrt(np.mean((np.log1p(actual) - np.log1p(estimates)) ** 2, axis=0))


def choose(components, actual, recipes):
    losses = {recipe: property_errors(actual, components[recipe]).tolist() for recipe in recipes}
    shared = min(recipes, key=lambda recipe: np.mean(losses[recipe]))
    targetwise = [min(recipes, key=lambda recipe: losses[recipe][i]) for i in range(len(TARGETS))]
    return losses, {"tabular": ["tabular"] * len(TARGETS), "shared": [shared] * len(TARGETS), "targetwise": targetwise}


def publish(out, panel, features, choices, models):
    components = {recipe: model.predict(features) for recipe, model in models.items()}
    files = {}
    for policy, variants in choices.items():
        values = np.column_stack([components[recipe][:, i] for i, recipe in enumerate(variants)])
        dest = out / f"{panel}-{policy}.csv"
        pd.DataFrame(values, columns=TARGETS).assign(id=features["id"])[["id", *TARGETS]].to_csv(dest, index=False)
        files[dest.name] = sha(dest)
    return files


def frozen(spec_path, data, out, seed):
    spec = read(spec_path)
    receipt = read(out / "frozen.json")
    budget = FitBudget(out / "attempts", spec["max_fits_per_seed"])
    if (receipt["seed"] != seed or receipt["protocol_sha256"] != sha(spec_path)
            or receipt["preparation_sha256"] != sha(data / "public" / "registration.json")
            or receipt["attempts_sha256"] != digest(budget.records()) or receipt["budget"] != budget.summary()):
        raise ValueError("Frozen experiment does not match protocol, preparation or fit attempts")
    for name, digest_value in {**receipt["exports"], **receipt["models"]}.items():
        check(out / name, digest_value)
    expected = {f"{panel}-{policy}.csv" for panel in POPS for policy in POLICIES}
    if set(receipt["exports"]) != expected:
        raise ValueError("Missing predicted task or policy")
    return receipt


def fit(spec_path, data, out, seed):
    spec = read(spec_path)
    if seed not in spec["seeds"]:
        raise ValueError("Seed is outside the preregistered study")
    out.mkdir(exist_ok=True)
    with closing(sqlite3.connect(out / ".lock", timeout=0)) as lock, threadpool_limits(limits=1):
        lock.execute("begin immediate")
        if (out / "frozen.json").exists():
            frozen(spec_path, data, out, seed)
            return
        identity = {"protocol_sha256": sha(spec_path), "implementation_sha256": sha(Path(__file__)),
                    "geometry_code_sha256": sha(Path(crystal.__file__)),
                    "preparation_sha256": sha(data / "public" / "registration.json"), "seed": seed,
                    "versions": {package: version(package) for package in ("numpy", "pandas", "scipy", "scikit-learn", "joblib")}}
        if (out / "run.json").exists():
            if read(out / "run.json") != identity:
                raise ValueError("Prepared panels, code or environment changed during the search")
        else:
            write(out / "run.json", identity)
        data_frames = panels(spec_path, data)
        train = data_frames["train"]
        groups = split_group(train)
        folds = list(GroupKFold(spec["folds"], shuffle=True, random_state=seed).split(train, groups=groups))
        if not np.array_equal(np.sort(np.concatenate([test for _, test in folds])), np.arange(len(train))):
            raise ValueError("Development folds are not an exact holdout partition")
        budget = FitBudget(out / "attempts", spec["max_fits_per_seed"])
        recipes = spec["recipes"]
        components = {}
        for name, recipe in recipes.items():
            pooled = np.full((len(train), len(TARGETS)), np.nan)
            for i, (tr, va) in enumerate(folds):
                if np.intersect1d(groups[tr], groups[va]).size:
                    raise ValueError("Composition groups crossed a development partition")
                def generate(path):
                    model = learn(train.iloc[tr], recipe, spec["kernel_ridge_penalty"])
                    np.save(path, model.predict(train.iloc[va]), allow_pickle=False)

                path = budget.attempt(phase="development", recipe=name, fold=i, suffix=".npy", produce=generate)
                if path is None:
                    raise RuntimeError(f"Fit failed: {name} fold {i}")
                pooled[va] = np.load(path, allow_pickle=False)
            components[name] = pooled
        errors, choices = choose(components, train[TARGETS].to_numpy(), recipes)
        names = sorted({name for value in choices.values() for name in value})
        models, model_hashes = {}, {}
        for name in names:
            def save(path):
                joblib.dump(learn(train, recipes[name], spec["kernel_ridge_penalty"]), path, compress=3)

            path = budget.attempt(phase="refit", recipe=name, fold=None, suffix=".joblib", produce=save)
            if path is None:
                raise RuntimeError(f"Full refit failed: {name}")
            models[name] = joblib.load(path)
            model_hashes[str(path.relative_to(out))] = sha(path)
        exports = {}
        for name in POPS:
            exports.update(publish(out, name, data_frames[name], choices, models))
        write_json(out / "frozen.json", {**identity, "oof_property_rmsle": errors, "choices": choices,
          "exports": exports, "models": model_hashes, "budget": budget.summary(), "attempts_sha256": digest(budget.records()),
          "training_rows": len(train), "development_groups": len(np.unique(groups)),
          "folds": [{"fit_ids": digest_indices(train.iloc[tr]["id"]), "held_ids": digest_indices(train.iloc[va]["id"])}
                    for tr, va in folds]})


def verify_export(spec_path, data, out, seed):
    spec = read(spec_path)
    receipt = frozen(spec_path, data, out, seed)
    budget = FitBudget(out / "attempts", spec["max_fits_per_seed"])
    models = {event["recipe"]: joblib.load(out / "attempts" / event["artifact"])
              for event in budget.records() if event["phase"] == "refit" and event["status"] == "ok"}
    frames = panels(spec_path, data)
    with TemporaryDirectory(dir=out) as directory, threadpool_limits(limits=1):
        fresh = {}
        for name in POPS:
            fresh.update(publish(Path(directory), name, frames[name], receipt["choices"], models))
    if fresh != receipt["exports"]:
        raise ValueError("Reloaded checkpoints did not reproduce CSV bytes")
    write_json(out / "verified.json", {"frozen_sha256": sha(out / "frozen.json"), "prediction_files": fresh})


def run(spec_path, archive, data, runs, masks):
    spec = read(spec_path)
    runs.mkdir(exist_ok=True)
    probes = [archive, data / "private" / "test.csv", data / "private" / "released.csv",
              data / "raw" / "train.csv" / "train.csv", *masks]
    denied = [archive, data / "private", data / "raw", *masks]
    prefix = sandbox_command(denied)
    command(["-c", ISOLATION_PROBE, *probes], prefix=prefix)
    for seed in spec["seeds"]:
        route = ["-m", "benchmarks.campaign.mle_nomad_trial", spec_path]
        out = runs / str(seed)
        command([*route, "fit", data, out, "--seed", seed], prefix=prefix)
        command([*route, "verify_export", data, out, "--seed", seed], prefix=prefix)
    write_json(runs / "isolation.json", {"mode": "macos", "denied_paths_probed": len(set(probes)),
               "network_denied": True, "protocol_sha256": sha(spec_path)})


def interval(actual, control, candidate, groups, seed, trials):
    rng = np.random.default_rng(seed)
    _, group = np.unique(groups, return_inverse=True)
    rows = [np.flatnonzero(group == i) for i in range(max(group) + 1)]
    c0, c1 = [(np.log1p(actual) - np.log1p(value)) ** 2 for value in (control, candidate)]
    values = []
    for _ in range(trials):
        sample = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        values.append(float(np.sqrt(c1[sample].mean(axis=0)).mean() - np.sqrt(c0[sample].mean(axis=0)).mean()))
    return np.quantile(values, [.025, .975]).tolist()


def grade(spec_path, upstream, data, runs, board_path, output):
    spec = read(spec_path)
    module = official(upstream, spec, "grade")
    from mlebench.grade_helpers import Grader

    board = pd.read_csv(verified_board(upstream, spec, board_path))
    receipt = read(data / "public" / "registration.json")
    isolation = read(runs / "isolation.json")
    if isolation["protocol_sha256"] != sha(spec_path) or not isolation["network_denied"]:
        raise ValueError("Missing fit isolation evidence")
    verified_official = {name: verify(data / name, checksums) for name, checksums in spec["prepared_md5"].items()}
    if verified_official != receipt["official_files"]:
        raise ValueError("Benchmark files differ from preparation receipt")
    exported = {}
    for seed in spec["seeds"]:
        out = runs / str(seed)
        exported[seed] = frozen(spec_path, data, out, seed)
        verified = read(out / "verified.json")
        if (verified["frozen_sha256"] != sha(out / "frozen.json")
                or verified["prediction_files"] != exported[seed]["exports"]):
            raise ValueError("The frozen predictions lack an exact export check")
    grader = Grader(spec["metric"], f"mlebench.competitions.{spec['task']}.grade:grade")
    answers = {"mlebench": pd.read_csv(data / "private" / "test.csv"),
               "released_test": pd.read_csv(check(data / "private" / "released.csv", receipt["author_test_sha256"]))}
    results = {}
    for seed, row in exported.items():
        scores = {}
        for panel, truth in answers.items():
            guesses = {}
            for policy in POLICIES:
                pred = pd.read_csv(runs / str(seed) / f"{panel}-{policy}.csv")
                if not pred["id"].equals(truth["id"]) or list(pred) != ["id", *TARGETS]:
                    raise ValueError("Predictions and expected row order differ")
                official_score = grader(pred, truth)
                values = pred[TARGETS].to_numpy()
                losses = property_errors(truth[TARGETS].to_numpy(), values)
                if official_score is None or round(float(losses.mean()), 5) != official_score:
                    raise ValueError("Official evaluator disagrees with audited target metrics")
                guesses[policy] = values
                scores.setdefault(panel, {})[policy] = {"rmsle": official_score, "by_property": losses.tolist()}
                if panel == "mlebench":
                    medals = grader.rank_score(official_score, board)
                    scores[panel][policy]["mlebench_thresholds"] = medals
                    scores[panel][policy]["any_medal"] = any(medals[k] for k in ("gold_medal", "silver_medal", "bronze_medal"))
            group = split_group(truth)
            for name in ("shared", "targetwise"):
                scores[panel][name]["paired_95_interval_vs_tabular"] = interval(truth[TARGETS].to_numpy(),
                   guesses["tabular"], guesses[name], group, seed, spec["bootstrap_trials"])
        results[str(seed)] = {**row, "evaluations": scores}
    gate = all(row["evaluations"][panel]["targetwise"]["paired_95_interval_vs_tabular"][1] < 0
               for row in results.values() for panel in POPS)
    write(output, {"experiment": spec["experiment"], "task": spec["task"], "split": spec["split"],
       "protocol_sha256": sha(spec_path), "mlebench_commit": spec["mlebench_commit"],
       "grader_sha256": sha(Path(module.__file__)), "board_sha256": sha(board_path),
       "preparation": receipt, "held_rows": {name: len(frame) for name, frame in answers.items()},
       "holdout_composition_groups": {name: len(np.unique(split_group(frame))) for name, frame in answers.items()},
       "kaggle_final_rank": None, "kaggle_final_rank_scope": "500-row leaderboard subset identities unavailable",
       "results": results, "fit_isolation": isolation, "consistent_geometry_selection_gain": gate, "scope": spec["scope"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    commands = {
        prepare: ("upstream", "archive", "out"), fit: ("data", "out"), verify_export: ("data", "out"),
        run: ("archive", "data", "runs"), grade: ("upstream", "data", "runs", "board", "output")
    }
    for task, fields in commands.items():
        op = sub.add_parser(task.__name__)
        op.set_defaults(function=task, fields=fields)
        for name in fields:
            op.add_argument(name, type=Path)
        if task in (fit, verify_export):
            op.add_argument("--seed", type=int, required=True)
        if task is run:
            op.add_argument("--hide-held-copy", type=Path, action="append", default=[])
    args = parser.parse_args()
    extra = {"seed": args.seed} if args.function in (fit, verify_export) else (
        {"masks": [p.resolve() for p in args.hide_held_copy]} if args.function is run else {})
    args.function(args.protocol.resolve(), *(getattr(args, field).resolve() for field in args.fields), **extra)


if __name__ == "__main__":
    main()
