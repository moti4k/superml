"""Measure nonnegative OOF logit stacking with shared, verified base predictions."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.runner import paired_interval, predictions
from ml_system.sealed import check_sealed, prepared, read, stack_head_path, task_from, write
from ml_system.stacking import ensemble_values, fit_head
from ml_system.task import Task, feature_frame, score
from ml_system.workflow import run as workflow


def source_panel(path, spec):
    if sha(path) != spec["sha256"]:
        raise ValueError(f"Data source digest changed: {path.name}")
    with ZipFile(path) as archive, archive.open(spec["member"]) as member:
        frame = pd.read_csv(member)

    name = spec["name"]
    task = {"name": name, "target": "_target", "metric": "auc"}
    if name == "shoppers":
        target = frame.pop("Revenue")
        if not pd.api.types.is_bool_dtype(target) or target.isna().any():
            raise ValueError("The Shoppers label is not a complete binary field")
        features = frame.drop(columns="PageValues")
        features["_group"] = pd.util.hash_pandas_object(features, index=False)
        features["_target"] = target.astype(int)
        task.update(split="group", group="_group", categorical=["Month", "VisitorType"])
        return features, task

    if name == "appliances":
        times = pd.to_datetime(frame["date"])
        target = frame["Appliances"]
        features = frame.loc[:, ["Appliances", "lights", *[f"T{i}" for i in range(1, 10)],
                                  *[f"RH_{i}" for i in range(1, 10)]]].copy()
    elif name == "beijing":
        times = pd.to_datetime(frame[["year", "month", "day", "hour"]])
        target = frame["pm2.5"]
        features = frame.loc[:, ["pm2.5", "DEWP", "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir", "month", "hour"]].copy()
        task["categorical"] = ["cbwd"]
    else:
        raise ValueError(f"Unknown experiment source: {name}")
    if not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError(f"The source does not preserve the published time order: {name}")
    lead = spec["horizon_rows"]
    outcome = target.shift(-lead)
    elapsed_seconds = (times.shift(-lead) - times).dt.total_seconds()
    supported = outcome.notna() & (elapsed_seconds == spec["horizon_hours"] * 3600)
    features["_date"] = times.dt.strftime("%Y-%m-%d")
    features["_target"] = (outcome >= spec["threshold"]).astype(int)
    task.update(split="time", time="_date", gap=spec["gap_days"])
    return features.loc[supported], task


def prepare(protocol, raw, output):
    spec = read(protocol)
    output.mkdir()
    panels = {}
    for source in spec["sources"]:
        frame, task = source_panel(raw / source["file"], source)
        for prefix in source["prefixes"]:
            key = f'{source["name"]}-{round(prefix * 100)}'
            panel = frame
            if task["split"] == "time":
                days = np.sort(frame[task["time"]].unique())
                cutoff = days[round(prefix * len(days)) - 1]
                panel = frame[frame[task["time"]] <= cutoff]
            csv = output / f"{key}.csv"
            panel.to_csv(csv, index=False)
            contracts = {}
            for head in spec["heads"]:
                path = output / f"{key}-{head}.json"
                write(path, {"task": task, "search": {"seed": spec["seed"], "folds": spec["folds"],
                    "policy": "oof_stack", "members": spec["members"], "stack_head": head,
                    "max_fits": spec["max_fits_per_arm"]},
                    "research": {"description": "Evaluate sign-constrained OOF logits with fixed base estimators",
                                 "contest": key, "traits": ["matched-oof-predictions", "independent-outer-holdout"]}})
                contracts[head] = digest(read(path))
            panels[key] = {"csv_sha256": sha(csv), "contracts": contracts, "rows": len(panel),
                           "raw_sha256": source["sha256"], "raw_file": source["file"],
                           "family": source["family"], "prefix": prefix}
    write(output / "registration.json", {"protocol_sha256": sha(protocol), "panels": panels})


def registration(protocol, data):
    fixed = read(data / "registration.json")
    if fixed["protocol_sha256"] != sha(protocol):
        raise ValueError("The preregistered protocol changed")
    spec = read(protocol)
    expected = {f'{source["name"]}-{round(prefix * 100)}': (source, prefix)
                for source in spec["sources"] for prefix in source["prefixes"]}
    if fixed["panels"].keys() != expected.keys():
        raise ValueError("The registered measurement panel is incomplete or unexpected")
    for key, row in fixed["panels"].items():
        source, prefix = expected[key]
        if (row["raw_sha256"] != source["sha256"] or row["raw_file"] != source["file"]
                or row["family"] != source["family"] or row["prefix"] != prefix
                or row["contracts"].keys() != set(spec["heads"])):
            raise ValueError(f"Unexpected source or head variants for {key}")
    return fixed


def run(protocol, raw, data, runs, *, isolation, masks):
    fixed = registration(protocol, data)
    completed = []
    for key, row in fixed["panels"].items():
        if sha(raw / row["raw_file"]) != row["raw_sha256"]:
            raise ValueError(f"Source bytes changed for {key}")
        csv = data / f"{key}.csv"
        if sha(csv) != row["csv_sha256"]:
            raise ValueError(f"Prepared data changed for {key}")
        for head, expected in row["contracts"].items():
            contract = data / f"{key}-{head}.json"
            if digest(read(contract)) != expected:
                raise ValueError(f"Prepared contract changed for {key} {head}")
            other_csv = [p for p in data.glob("*.csv") if p != csv]
            aliases = [p for run in completed for p in (run / "public" / "train.parquet",
                       run / "private" / "targets.parquet", run / "result.json")]
            location = runs / f"{key}-{head}"
            workflow(contract, csv, location, isolation=isolation,
                     held_copies=[*raw.glob("*.zip"), *other_csv, *aliases, *masks])
            completed.append(location)


def matched_panel(runs, key, panel, spec):
    roots = {kind: runs / f"{key}-{kind}" for kind in spec["heads"]}
    stamps, bundles, metadata = {}, {}, {}
    for kind, root in roots.items():
        public, fixed = prepared(root)
        receipt = check_sealed(root, fixed)
        report = read(root / "result.json")
        if (report["evaluation"]["sealed"] != receipt or fixed["contract_sha256"] != panel["contracts"][kind]
                or fixed["source_sha256"] != panel["csv_sha256"] or fixed["contract"]["search"]["stack_head"] != kind
                or receipt["stack"]["head_variant"] != kind or receipt["recipes"] != spec["members"]
                or receipt["fit_budget"]["attempts"] != spec["max_fits_per_arm"]
                or not report["isolation"]["filesystem_and_network_denials_probed"]
                or report["export"]["checks"] != dict.fromkeys(("selected", "baseline", "logit_mean"), "exact")):
            raise ValueError(f"Invalid target, budget, identity or export receipt: {key} {kind}")
        choice = read(root / "search" / "selection.json")
        bundles[kind] = joblib.load(stack_head_path(root / "search", choice))
        stamps[kind] = (fixed, receipt, public)
        metadata[kind] = {"result_sha256": sha(root / "result.json"), "receipt": receipt, "export": report["export"],
                          "phase_wall_seconds": report["phase_wall_seconds"],
                          "isolation": report["isolation"], "head_weights": bundles[kind]["head"].weights.tolist()}
    a, b = bundles["signed"], bundles["nonnegative"]
    shared = ("oof_rows", "oof_folds", "oof_probabilities", "class_order", "members")
    if not all(np.array_equal(a[field], b[field]) for field in shared) or np.any(b["head"].weights < 0):
        raise ValueError("The head comparison used different OOF inputs or violated the coefficient bound")

    fixed, receipt, public = stamps["signed"]
    competitor, alternative, _ = stamps["nonnegative"]
    if (fixed["targets_sha256"] != competitor["targets_sha256"]
            or fixed["development_splits_sha256"] != competitor["development_splits_sha256"]
            or fixed["panels"] != competitor["panels"]
            or receipt["baseline"]["predictions_sha256"] != alternative["baseline"]["predictions_sha256"]
            or receipt["stack"]["logit_mean_sha256"] != alternative["stack"]["logit_mean_sha256"]):
        raise ValueError("The base refits, control predictions or held populations are not matched")
    held = pd.read_parquet(public / "holdout.parquet")
    development = pd.read_parquet(public / "train.parquet")
    truth_path = roots["signed"] / "private" / "targets.parquet"
    if sha(truth_path) != fixed["targets_sha256"]:
        raise ValueError("The grading labels changed")
    truth = pd.read_parquet(truth_path)
    if not truth.index.equals(held.index):
        raise ValueError("The held rows do not match truth")
    task = task_from(fixed["contract"])
    labels, targets, units = a["class_order"], truth["target"].to_numpy(), truth["unit"].to_numpy()
    oof = development.loc[a["oof_rows"], task.target].to_numpy()
    valid_folds = np.unique(a["oof_folds"])
    dev_scores = {}
    streams = {}
    models = [joblib.load(root / "sealed" / "model-baseline.joblib")["models"] for root in roots.values()]
    with threadpool_limits(limits=1):
        for i, member in enumerate(spec["members"]):
            prob = a["oof_probabilities"][i]
            fold_values = [score(task, oof[a["oof_folds"] == fold], prob[a["oof_folds"] == fold], labels)
                           for fold in valid_folds]
            dev_scores[member] = float(np.mean(fold_values))
            aa, bb = [predictions(model[i], held, task, labels) for model in models]
            if not np.array_equal(aa, bb):
                raise ValueError(f"Shared refit predictions differ for {member}")
            streams[member] = aa
    best = max(dev_scores, key=dev_scores.get)
    for name, root, filename in (
            ("signed", roots["signed"], "predictions.parquet"),
            ("nonnegative", roots["nonnegative"], "predictions.parquet"),
            ("probability_mean", roots["signed"], "predictions-baseline.parquet"),
            ("logit_mean", roots["signed"], "predictions-logit-mean.parquet")):
        prediction = pd.read_parquet(root / "sealed" / filename)
        if not prediction.index.equals(truth.index):
            raise ValueError("A prediction stream differs from the frozen rows")
        streams[name] = prediction.to_numpy()
    auc = {name: score(task, targets, values, labels) for name, values in streams.items()}
    y = (targets == labels[1]).astype(int)
    log_loss = dict((name, float(-np.log(np.clip(values[np.arange(len(y)), y], np.finfo(float).eps, 1)).mean()))
                    for name, values in streams.items())
    comparisons = {}
    for control in dict.fromkeys(("signed", "logit_mean", "probability_mean", best)):
        comparisons[control] = {"gain": auc["nonnegative"] - auc[control],
                                "paired_95_interval": paired_interval(task, targets, streams["nonnegative"],
                                    streams[control], labels, units, spec["seed"])}
    return {"panel": panel, "held_rows": len(held), "held_bootstrap_units": len(np.unique(units)),
            "best_development_single": best, "development_single_auc": dev_scores,
            "both_legs_verified": True, "matched_oof_rows": len(oof), "verified_matched_members": spec["members"],
            "auc": auc, "log_loss": log_loss, "comparisons": comparisons, "arms": metadata}


def report(protocol, data, runs, output, stress=None):
    spec = read(protocol)
    panels = {key: matched_panel(runs, key, panel, spec)
              for key, panel in registration(protocol, data)["panels"].items()}
    family = {}
    for panel in panels.values():
        family.setdefault(panel["panel"]["family"], []).append(panel)

    def gain(panel, arm):
        interval = panel["comparisons"][arm]["paired_95_interval"]
        return interval is not None and interval[0] > 0

    passed = {name: all(gain(panel, arm) for panel in cases for arm in ("signed", "logit_mean"))
              for name, cases in family.items()}
    regressions = [{"panel": key, "control": arm} for key, panel in panels.items()
                   for arm in ("signed", "logit_mean", panel["best_development_single"])
                   if (interval := panel["comparisons"][arm]["paired_95_interval"]) is not None and interval[1] < 0]
    write(output, {"experiment": spec["experiment"], "protocol_sha256": sha(protocol),
                   "prepared_sha256": sha(data / "registration.json"), "evaluator_sha256": sha(Path(__file__)),
                   "cases": panels, "passing_families": passed, "credible_regressions": regressions,
                   "promote": sum(passed.values()) >= 2 and not regressions,
                   "stress_diagnostic": read(stress) if stress else None, "scope": spec["scope"]})


def stress_replay(protocol, original, source_receipt, output):
    spec = read(protocol)
    reg = spec["stress_source"]
    if sha(source_receipt) != reg["c43_report_sha256"]:
        raise ValueError("The retrospective source receipt changed")
    key, fold = reg["key"], reg["fold"]
    frozen = original / "fit" / key
    published = read(source_receipt)["cases"][key]
    if sha(frozen / "seal.json") != published["verified"]["seal_sha256"]:
        raise ValueError("The retrospective fit differs from C43")
    manifest = original / "public" / f"{key}.json"
    if sha(manifest) != published["split_sha256"]:
        raise ValueError("The retrospective split differs from C43")
    metadata = read(manifest)
    path = original / "public" / f"{key}-train.parquet"
    if sha(path) != metadata["artifacts"]["train"]:
        raise ValueError("The retrospective input changed")
    task = Task(**metadata["task"])
    train = pd.read_parquet(path)
    split = metadata["splits"][fold]
    x, y = feature_frame(train, task), train[task.target].to_numpy()
    cal, evaluate = np.array(split["calibration_check"]), np.array(split["evaluate"])
    labels = np.unique(y)
    folder = frozen / "attempts"
    attempts = [read(f) for f in folder.glob("*.json") if f.stem.isdecimal()]
    by_key = {(a["recipe"], a["fold"]): a for a in attempts if a["status"] == "ok" and a["phase"] == "development"}
    original_folds = len(metadata["splits"])

    def read_model(name, index):
        event = by_key[name, index]
        bundle = folder / event["artifact"]
        if sha(bundle) != event["artifact_sha256"]:
            raise ValueError("Retrospective checkpoint hash differs")
        return joblib.load(bundle)

    with threadpool_limits(limits=1):
        calibration = np.stack([predictions(read_model(name, original_folds + fold), x.iloc[cal], task, labels)
                                for name in spec["members"]])
        testing = np.stack([predictions(read_model(name, fold), x.iloc[evaluate], task, labels)
                            for name in spec["members"]])
        old = ensemble_values(testing, read_model("selection_head", fold))
        recorded = next(row for row in published["selection"]["selection_fold_scores"] if row["fold"] == fold)
        if score(task, y[evaluate], old, labels) != recorded["scores"]["logit_stack"]:
            raise ValueError("Cannot reproduce the prior failure under frozen data")
        variants = {}
        for variant in spec["heads"]:
            head = fit_head(calibration, y[cal], labels, spec["seed"], variant=variant)
            variants[variant] = {"weights": head.weights.tolist(),
                                 "auc": score(task, y[evaluate], ensemble_values(testing, head), labels)}
        comparison = {method: score(task, y[evaluate], ensemble_values(testing, aggregation=mode), labels)
                      for method, mode in (("probability_mean", None), ("logit_mean", "logit_mean"))}
    write(output, {"scope": "retrospective_c43_occupancy_selection_window", "fold": fold,
                   "c43_report_sha256": sha(source_receipt), "exact_old_auc": score(task, y[evaluate], old, labels),
                   "held_control_auc": comparison, "variants": variants, "rows": len(evaluate)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    for function, args in (
            (prepare, ("raw", "data")), (run, ("raw", "data", "runs")),
            (report, ("data", "runs", "output")), (stress_replay, ("original", "source_receipt", "output"))):
        command = sub.add_parser(function.__name__)
        command.set_defaults(function=function, paths=args)
        for argument in args:
            command.add_argument(argument, type=Path)
        if function is run:
            command.add_argument("--isolation", choices=("macos", "linux"), default="macos")
            command.add_argument("--hide-held-copy", type=Path, action="append", default=[])
        if function is report:
            command.add_argument("--stress", type=Path)
    args = parser.parse_args()
    additional = ({"isolation": args.isolation, "masks": args.hide_held_copy} if args.function is run else
                  {"stress": args.stress} if args.function is report else {})
    args.function(args.protocol, *(getattr(args, name).resolve() for name in args.paths), **additional)


if __name__ == "__main__":
    main()
