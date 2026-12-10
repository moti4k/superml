"""Run the registered OOF stacking comparison through the production workflow."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from benchmarks.campaign.conditional_transfer import load_source
from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.runner import predictions as model_predictions
from ml_system.sealed import check_sealed, prepared as sealed_prepared, read, stack_head_path, task_from, write
from ml_system.stacking import checked_splits
from ml_system.task import digest_indices, score
from ml_system.workflow import run as workflow


def prepare(spec_path, raw, output):
    spec = read(spec_path)
    output.mkdir()
    panels = {}
    for source in spec["sources"]:
        x, y, positive = load_source(raw, source)
        if "rows_cap" in source:
            selected, _ = train_test_split(np.arange(len(y)), train_size=source["rows_cap"], stratify=y,
                                            random_state=source["sample_seed"])
            idx = np.sort(selected)
            x, y = x.iloc[idx].copy(), y[idx]
        task = {"name": source["name"], "target": "_target", "metric": spec["metric"]}
        if "time" in source:
            task.update(split="time", time=source["time"], gap=source["gap"])
            days = np.sort(x[source["time"]].unique())
        else:
            task.update(split="group", group="_group")
            x["_group"] = pd.util.hash_pandas_object(x, index=False)
        x["_target"] = y
        for index, seed in enumerate(spec["seeds"]):
            key = f'{source["name"]}-{seed}'
            path = output / f"{key}.csv"
            if "time" in source:
                days_available = days[:round(len(days) * source["prefixes"][index])]
                frame = x[x[source["time"]].isin(days_available)]
            else:
                frame = x
            frame.to_csv(path, index=False)
            contract = output / f"{key}.json"
            write(contract, {"task": task, "search": {
                "policy": "oof_stack", "members": spec["members"], "folds": spec["folds"],
                "seed": seed, "max_fits": spec["max_fits"],
            }, "research": {"description": "Compare fixed means with a binary OOF logit stacking head",
                            "traits": ["matched-oof-predictions", "independent-outer-holdout"],
                            "contest": source["name"]}})
            panels[key] = {"role": source["role"], "family": source["family"], "csv_sha256": sha(path),
                           "contract_sha256": digest(read(contract)), "rows": len(frame),
                           "positive_source_class": positive, "raw_sha256": source["sha256"],
                           "raw_file": source["file"], "seed": seed, "split": task["split"]}
    write(output / "registration.json", {"protocol_sha256": sha(spec_path), "panels": panels})


def run(spec_path, raw, prepared, runs, *, isolation="macos", hide_held_copy=()):
    registered = read(prepared / "registration.json")
    if registered["protocol_sha256"] != sha(spec_path):
        raise ValueError("The fixed stacking panel protocol changed")
    raw_paths = {name: (raw / name).resolve() for name in {row["raw_file"] for row in registered["panels"].values()}}
    completed = []
    for key, panel in registered["panels"].items():
        if sha(raw_paths[panel["raw_file"]]) != panel["raw_sha256"]:
            raise ValueError("The recorded source bytes changed")
        csv, contract = prepared / f"{key}.csv", prepared / f"{key}.json"
        if sha(csv) != panel["csv_sha256"] or digest(read(contract)) != panel["contract_sha256"]:
            raise ValueError("Prepared study data changed")
        other_sources = sorted(path for path in prepared.glob("*.csv") if path != csv)
        aliases = [*raw_paths.values(), *other_sources, *hide_held_copy]
        for other in completed:
            aliases.extend((other / "public" / "train.parquet", other / "private" / "targets.parquet"))
        location = runs / key
        workflow(contract, csv, location, isolation=isolation, held_copies=aliases)
        completed.append(location)


def audit_oof(directory, source, spec):
    public, registration = sealed_prepared(directory)
    receipt = check_sealed(directory, registration)
    task = task_from(registration["contract"])
    train = pd.read_parquet(public / "train.parquet")
    held = pd.read_parquet(public / "holdout.parquet")
    train_ids = train.index.to_numpy()
    if np.intersect1d(train_ids, held.index).size:
        raise ValueError(f"An outer held row entered development: {directory.name}")
    original = pd.read_csv(source)
    if task.group and np.intersect1d(original.iloc[train_ids][task.group], original.loc[held.index, task.group]).size:
        raise ValueError("An outer held group reached the OOF data")
    if task.time and train[task.time].max() >= original.loc[held.index, task.time].min():
        raise ValueError("Outer training reaches the held period")
    inner, evaluate = checked_splits(task, train, read(public / "development-splits.json"))
    selection = read(directory / "search" / "selection.json")
    bundle = joblib.load(stack_head_path(directory / "search", selection))
    expected_folds = np.repeat(np.arange(len(inner)), [len(rows) for _, rows in inner])
    if (bundle["members"] != spec["members"] or not np.array_equal(bundle["oof_folds"], expected_folds)
            or not np.array_equal(bundle["oof_rows"], train_ids[evaluate])
            or digest_indices(bundle["oof_rows"]) != receipt["stack"]["ordered_oof_ids_sha256"]):
        raise ValueError("The OOF stack has mismatched rows, order or members")
    attempts_dir = directory / "search" / "attempts"
    attempts = [read(path) for path in sorted(attempts_dir.glob("*.json")) if path.stem.isdecimal()]
    outputs = {(row["recipe"], row["fold"]): row for row in attempts
               if row["phase"] == "development" and row["status"] == "ok" and row["fold"] is not None}
    for member, probabilities in zip(spec["members"], bundle["oof_probabilities"], strict=True):
        blocks = []
        for fold in range(len(inner)):
            attempt = outputs[member, fold]
            path = attempts_dir / attempt["artifact"]
            if sha(path) != attempt["artifact_sha256"]:
                raise ValueError(f"OOF cache mismatch for {member} fold {fold}")
            blocks.append(np.load(path, allow_pickle=False))
        if not np.array_equal(probabilities, np.concatenate(blocks)):
            raise ValueError(f"The head used different OOF values for {member}")
    if not np.array_equal(bundle["class_order"], np.unique(train[task.target])):
        raise ValueError("The stack class order differs from the frozen fit class order")
    selected = joblib.load(directory / "sealed" / "model.joblib")
    baseline = joblib.load(directory / "sealed" / "model-baseline.joblib")
    refits = {row["recipe"]: row for row in attempts if row["phase"] == "refit" and row["status"] == "ok"}
    held_predictions = {}
    with threadpool_limits(1):
        for member, stack_model, mean_model in zip(spec["members"], selected["models"], baseline["models"], strict=True):
            attempt = refits[member]
            path = attempts_dir / attempt["artifact"]
            if sha(path) != attempt["artifact_sha256"]:
                raise ValueError(f"Refit checkpoint mismatch for {member}")
            checkpoint = model_predictions(joblib.load(path), held, task, bundle["class_order"])
            held_predictions[member] = checkpoint
            for exported in (stack_model, mean_model):
                if not np.array_equal(checkpoint, model_predictions(exported, held, task, bundle["class_order"])):
                    raise ValueError(f"Exported member predictions do not match the same refit: {member}")
    head = bundle["head"]
    weights = head.named_steps["logisticregression"].coef_[0] / head.named_steps["standardscaler"].scale_
    labels = bundle["class_order"]
    development_y = train[task.target].to_numpy()
    oof_scores = {member: score(task, development_y[evaluate], probabilities, labels)
                  for member, probabilities in zip(spec["members"], bundle["oof_probabilities"], strict=True)}
    winner = max(oof_scores, key=oof_scores.get)
    targets_path = directory / "private" / "targets.parquet"
    truth = pd.read_parquet(targets_path)
    if sha(targets_path) != registration["targets_sha256"] or not truth.index.equals(held.index):
        raise ValueError("The audit does not match the held targets")
    diagnostic = {"oof_member_auc": oof_scores, "member_chosen_by_pooled_oof": winner,
                  "held_auc_of_oof_single_choice": score(task, truth["target"].to_numpy(), held_predictions[winner], labels)}
    return {"oof_rows": len(evaluate), "development_rows": len(train), "held_rows": len(held),
            "oof_model_attempts_verified": len(outputs), "identical_member_predictions_from_refit": True,
            "coefficients_on_unscaled_logits": dict(zip(spec["members"], weights.tolist(), strict=True)),
            "posthoc_single_member_diagnostic": diagnostic}


def report(spec_path, prepared, runs, output):
    spec = read(spec_path)
    registered = read(prepared / "registration.json")
    if registered["protocol_sha256"] != sha(spec_path):
        raise ValueError("The fixed stacking panel protocol changed")
    panels, decisions = {}, {}
    for key, panel in registered["panels"].items():
        run_dir = runs / key
        path = run_dir / "result.json"
        result = read(path)
        grade = result["evaluation"]
        sealed = grade["sealed"]
        if (result["inputs"]["source_sha256"] != panel["csv_sha256"]
                or result["inputs"]["contract_sha256"] != panel["contract_sha256"]
                or result["export"]["checks"] != dict.fromkeys(("selected", "baseline", "logit_mean"), "exact")
                or not result["isolation"]["filesystem_and_network_denials_probed"]
                or sealed["recipes"] != spec["members"]
                or sealed["fit_budget"]["attempts"] > spec["max_fits"]):
            raise ValueError(f"Unverified row population, stack, controls or isolation for {key}")
        intervals = (grade["paired_95_interval"], grade["equal_logit_mean"]["paired_95_interval"])
        if panel["role"] == "confirmation":
            decisions.setdefault(panel["family"], []).append(intervals)
        panels[key] = {"panel": panel, "result_sha256": sha(path), "isolation": result["isolation"]["mode"],
                        "export": result["export"], "evaluation": grade, "phase_seconds": result["phase_wall_seconds"],
                        "oof_audit": audit_oof(run_dir, prepared / f"{key}.csv", spec)}
    passes = {key: len(rows) == len(spec["seeds"]) and all(interval and interval[0] > 0
               for panels in rows for interval in panels) for key, rows in decisions.items()}
    negatives = sum(bool(interval and interval[1] < 0)
                    for family in decisions.values() for case in family for interval in case)
    write(output, {"experiment": spec["experiment"], "protocol_sha256": sha(spec_path),
                   "registration_sha256": sha(prepared / "registration.json"), "cases": panels,
                   "passing_families": passes, "negative_comparisons": negatives,
                   "promote": sum(passes.values()) >= spec["minimum_positive_families"] and negatives == 0,
                   "scope": spec["scope"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    for fn, paths in ((prepare, ("raw", "output")), (run, ("raw", "prepared", "runs")),
                      (report, ("prepared", "runs", "output"))):
        command = commands.add_parser(fn.__name__)
        for name in paths:
            command.add_argument(name, type=Path)
        if fn is run:
            command.add_argument("--isolation", choices=("macos", "linux"), default="macos")
            command.add_argument("--hide-held-copy", type=Path, action="append", default=[])
        command.set_defaults(function=fn, paths=paths)
    args = parser.parse_args()
    args.function(args.protocol, *(getattr(args, name).resolve() for name in args.paths),
                  **({"isolation": args.isolation, "hide_held_copy": args.hide_held_copy} if args.action == "run" else {}))


if __name__ == "__main__":
    main()
