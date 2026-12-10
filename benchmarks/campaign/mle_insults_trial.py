"""Measure transport normalization and count weighting on the official Insults test."""

import argparse
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from benchmarks.campaign.mle_spooky_trial import verified_board
from ml_system.campaign import insults
from ml_system.campaign.blind import digest
from ml_system.campaign.mle_replay import official, verify
from ml_system.fit_budget import FitBudget, sha
from ml_system.runner import paired_interval, write_json
from ml_system.sealed import read, write
from ml_system.task import Task, digest_indices
from ml_system.workflow import ISOLATION_PROBE, command, sandbox_command


TARGET = "Insult"
TEXT = "Comment"
METRIC = Task("detecting-insults-in-social-commentary", TARGET, "auc", "group", group="normalized_text")


def verify_files(spec, output):
    return {name: verify(output / name, checks) for name, checks in spec["prepared_md5"].items()}


def prepare(protocol, reference, source, output):
    spec = read(protocol)
    adapter = official(reference, spec, "prepare")
    output.mkdir()
    raw, public, private = (output / name for name in ("raw", "public", "private"))
    for directory in (raw, public, private):
        directory.mkdir(mode=0o700 if directory != public else 0o755)
    for name, info in spec["raw"].items():
        incoming = source / name
        if sha(incoming) != info["sha256"]:
            raise ValueError(f"{name} does not match the pinned raw input")
        data = incoming.read_bytes()
        if info["line_endings"] == "crlf":
            data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        (raw / name).write_bytes(data)
    adapter.prepare(raw, public, private)
    write(output / "prepared.json", {"protocol_sha256": sha(protocol), "files": verify_files(spec, output),
                                     "prepare_sha256": sha(Path(adapter.__file__))})


def panels(spec, data):
    public = data / "public"
    hashes = verify(public, spec["prepared_md5"]["public"])
    train, test = (pd.read_csv(public / name) for name in ("train.csv", "test.csv"))
    if (list(train) != [TARGET, "Date", TEXT] or list(test) != ["Date", TEXT] or set(train[TARGET]) != {0, 1}
            or train[TEXT].isna().any() or test[TEXT].isna().any()):
        raise ValueError("The verified features do not match the binary text contract")
    return train, test, hashes


def predict_file(test, model_path, destination):
    model = joblib.load(model_path)
    probabilities = model.predict(test[TEXT].tolist())
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Invalid binary prediction")
    test.assign(Insult=probabilities)[[TARGET, "Date", TEXT]].to_csv(destination, index=False)
    return sha(destination)


def frozen(protocol, spec, data, out, seed):
    receipt = read(out / "frozen.json")
    budget = FitBudget(out / "attempts", spec["max_fits_per_seed"])
    identity = read(out / "run.json")
    if (identity != receipt["identity"] or identity["protocol_sha256"] != sha(protocol)
            or identity["seed"] != seed or identity["public_sha256"] != verify(data / "public", spec["prepared_md5"]["public"])
            or receipt["attempts_sha256"] != digest(budget.records()) or receipt["budget"] != budget.summary()
            or receipt["selection"] != max(spec["recipes"], key=receipt["development_auc"].get)
            or set(receipt["exports"]) != set(spec["recipes"]) or set(receipt["models"]) != set(spec["recipes"])):
        raise ValueError("The frozen run differs from the protocol, inputs or fit budget")
    for recipe, digest_value in receipt["exports"].items():
        artifact = receipt["models"][recipe]
        if sha(out / f"{recipe}.csv") != digest_value or sha(out / "attempts" / artifact["file"]) != artifact["sha256"]:
            raise ValueError("An exported forecast or model changed")
    return receipt


def fit(protocol, data, out, seed):
    spec = read(protocol)
    if seed not in spec["seeds"]:
        raise ValueError("Use a registered replication seed")
    out.mkdir(exist_ok=True)
    with closing(sqlite3.connect(out / ".lock", timeout=0)) as lock, threadpool_limits(limits=1):
        lock.execute("begin immediate")
        if (out / "frozen.json").is_file():
            frozen(protocol, spec, data, out, seed)
            return
        train, test, hashes = panels(spec, data)
        identity = {"seed": seed, "protocol_sha256": sha(protocol), "public_sha256": hashes,
                    "trial_sha256": sha(Path(__file__)), "text_code_sha256": sha(Path(insults.__file__)),
                    "versions": {package: version(package) for package in
                                 ("joblib", "numpy", "pandas", "scikit-learn", "scipy")}}
        if (out / "run.json").is_file():
            if read(out / "run.json") != identity:
                raise ValueError("The frozen fit implementation or inputs changed")
        else:
            write(out / "run.json", identity)
        text, labels = train[TEXT], train[TARGET].to_numpy()
        groups = text.map(insults.text_group).to_numpy()
        folds = list(StratifiedGroupKFold(spec["folds"], shuffle=True, random_state=seed).split(text, labels, groups))
        if (not np.array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(len(text)))
                or any(np.intersect1d(groups[t], groups[v]).size for t, v in folds)):
            raise ValueError("Development groups overlap or do not cover the training rows")
        budget = FitBudget(out / "attempts", spec["max_fits_per_seed"])
        oof, fold_scores, models, exports = {}, {}, {}, {}
        for name, recipe in spec["recipes"].items():
            predictions = np.full(len(text), np.nan)
            for index, (train_rows, valid_rows) in enumerate(folds):
                def screen(path):
                    model = insults.learn(text.iloc[train_rows].tolist(), labels[train_rows], recipe, spec, seed)
                    np.save(path, model.predict(text.iloc[valid_rows].tolist()), allow_pickle=False)

                path = budget.attempt(phase="development", recipe=name, fold=index, suffix=".npy", produce=screen)
                if path is None:
                    raise RuntimeError(f"Unable to fit {name} fold {index}")
                predictions[valid_rows] = np.load(path, allow_pickle=False)
            oof[name] = float(roc_auc_score(labels, predictions))
            fold_scores[name] = [float(roc_auc_score(labels[v], predictions[v])) for _, v in folds]

        selected = max(spec["recipes"], key=oof.get)
        # Refit every declared comparison once. Grade only after all seeds have frozen exports.
        for name, recipe in spec["recipes"].items():
            def refit(path):
                model = insults.learn(text.tolist(), labels, recipe, spec, seed)
                joblib.dump(model, path, compress=3)

            path = budget.attempt(phase="refit", recipe=name, fold=None, suffix=".joblib", produce=refit)
            if path is None:
                raise RuntimeError(f"Unable to refit {name}")
            models[name] = {"file": path.name, "sha256": sha(path)}
            exports[name] = predict_file(test, path, out / f"{name}.csv")
        write_json(out / "frozen.json", {
            "identity": identity, "selection": selected, "development_auc": oof, "fold_auc": fold_scores,
            "development_groups": len(set(groups)), "fold_ids_sha256": [digest_indices(v) for _, v in folds],
            "exports": exports, "models": models, "attempts_sha256": digest(budget.records()),
            "budget": budget.summary(),
        })


def verify_export(protocol, data, out, seed):
    spec = read(protocol)
    receipt = frozen(protocol, spec, data, out, seed)
    _, test, _ = panels(spec, data)
    with TemporaryDirectory(dir=out) as directory, threadpool_limits(limits=1):
        for recipe, artifact in receipt["models"].items():
            replay = predict_file(test, out / "attempts" / artifact["file"], Path(directory) / "replay.csv")
            if replay != receipt["exports"][recipe]:
                raise ValueError(f"The reloaded {recipe} model did not reproduce CSV bytes")
    write_json(out / "verified.json", {"frozen_sha256": sha(out / "frozen.json"), "exports": receipt["exports"]})


def run(protocol, source, data, output, masks):
    spec = read(protocol)
    output.mkdir(exist_ok=True)
    covers = [source, data / "raw", data / "private", *masks]
    prefix = sandbox_command(covers)
    probes = [source / "test_with_solutions.csv", data / "raw" / "test_with_solutions.csv",
              data / "private" / "test.csv", *masks]
    command(["-c", ISOLATION_PROBE, *probes], prefix=prefix)
    for seed in spec["seeds"]:
        for phase in ("fit", "verify_export"):
            command(["-m", "benchmarks.campaign.mle_insults_trial", protocol, phase, data, output / str(seed),
                     "--seed", seed], prefix=prefix)
    write_json(output / "isolation.json", {"mode": "macos", "network_denied": True, "probed_paths": len(set(probes)),
                                          "protocol_sha256": sha(protocol)})


def grade(protocol, reference, data, runs, board_path, output):
    spec = read(protocol)
    module = official(reference, spec, "grade")
    from mlebench.grade_helpers import Grader

    board = pd.read_csv(verified_board(reference, spec, board_path))
    prepared = read(data / "prepared.json")
    isolation = read(runs / "isolation.json")
    if (prepared["protocol_sha256"] != sha(protocol) or verify_files(spec, data) != prepared["files"]
            or isolation["protocol_sha256"] != sha(protocol) or not isolation["network_denied"]):
        raise ValueError("The prepared data or isolation does not match the protocol")
    registrations = {}
    for seed in spec["seeds"]:
        directory = runs / str(seed)
        receipt = frozen(protocol, spec, data, directory, seed)
        if read(directory / "verified.json") != {"frozen_sha256": sha(directory / "frozen.json"),
                                                  "exports": receipt["exports"]}:
            raise ValueError("Missing or stale independent export verification")
        registrations[seed] = receipt

    # Held labels become visible only to this process after every recipe is frozen.
    answers = pd.read_csv(data / "private" / "test.csv")
    train = pd.read_csv(data / "public" / "train.csv")
    y = answers[TARGET].to_numpy()
    units = answers[TEXT].map(insults.text_group)
    overlap = units.isin(train[TEXT].map(insults.text_group)).to_numpy()
    segments = {name: rows.to_numpy() for name, rows in (
        ("original-public", answers["Usage"].eq("PublicTest")),
        ("original-private", answers["Usage"].eq("PrivateTest")),
    )}
    segments["without-normalized-train-overlap"] = ~overlap
    grader = Grader("auc-roc", f"mlebench.competitions.{spec['task']}.grade:grade")
    results = {}
    for seed, receipt in registrations.items():
        scores, probabilities = {}, {}
        for recipe in spec["recipes"]:
            prediction = pd.read_csv(runs / str(seed) / f"{recipe}.csv")
            if not prediction[TEXT].equals(answers[TEXT]) or list(prediction) != [TARGET, "Date", TEXT]:
                raise ValueError("Forecast order or identifiers do not match the benchmark test")
            if (prediction.groupby(TEXT)[TARGET].nunique() > 1).any():
                raise ValueError("Repeated comments must share a score for the comment-keyed grader")
            probabilities[recipe] = prediction[TARGET].to_numpy()
            scores[recipe] = {"auc": grader(prediction, answers)}
            if scores[recipe]["auc"] != round(float(roc_auc_score(y, probabilities[recipe])), 5):
                raise ValueError("The official scorer differs from the audited AUC")
            scores[recipe]["subsets"] = {
                name: float(roc_auc_score(y[mask], probabilities[recipe][mask]))
                for name, mask in segments.items()
            }
        selected, control = receipt["selection"], spec["control"]
        candidate, baseline = (np.column_stack((1 - probabilities[name], probabilities[name]))
                               for name in (selected, control))
        interval = paired_interval(METRIC, y, candidate, baseline, np.array([0, 1]), units.to_numpy(),
                                   seed, trials=spec["bootstrap_trials"])
        medals = grader.rank_score(scores[selected]["auc"], board)
        results[str(seed)] = {**receipt, "held": scores, "selected_mlebench_thresholds": medals,
                              "selected_vs_control_paired_interval": interval}

    gate = all(
        r["held"][r["selection"]]["auc"] > r["held"][spec["control"]]["auc"]
        and r["selected_vs_control_paired_interval"][0] > 0 for r in results.values()
    )
    write(output, {"experiment": spec["experiment"], "task": spec["task"], "protocol_sha256": sha(protocol),
                   "mlebench_commit": spec["mlebench_commit"], "grader_sha256": sha(Path(module.__file__)),
                   "board_sha256": sha(board_path), "prepared": prepared, "isolation": isolation,
                   "held": {"rows": len(answers), "groups": units.nunique(), "normalized_train_overlap": int(overlap.sum()),
                            "repeated_exact_comment_rows_after_first": int(answers[TEXT].duplicated().sum()),
                            "subset_rows": {name: int(mask.sum()) for name, mask in segments.items()}},
                   "results": results, "positive_transfer_gate": gate, "kaggle_final_rank": None, "scope": spec["scope"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    operations = {
        prepare: ("reference", "source", "output"), fit: ("data", "out"), verify_export: ("data", "out"),
        run: ("source", "data", "output"), grade: ("reference", "data", "runs", "board", "output"),
    }
    for task, fields in operations.items():
        op = sub.add_parser(task.__name__)
        op.set_defaults(function=task, fields=fields)
        for arg in fields:
            op.add_argument(arg, type=Path)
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
