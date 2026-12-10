"""Prepare, fit and grade a contract with independently stored holdout labels."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import sqlite3
import tempfile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .campaign.blind import digest
from .campaign.ideas import runtime_catalog, search as search_ideas
from .campaign.research_index import profile_lookup
from .campaign.transfer import recommend
from .fit_budget import FitBudget, sha as checksum
from .recipes import base_model_features, build
from .runner import RECIPES, paired_interval, predict_file, run
from .sealed_search import create_plan, implementation_sha256, manifest, select
from .stacking import STACK_POLICY
from .task import Task, digest_indices, feature_frame, make_splits, regression_errors, score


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


def truth_columns(task):
    return [f"target_{i}" for i in range(len(task.targets))] if task.multi_target else ["target"]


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
    declared_strings = {col: "string" for col in (*task.categorical, task.text) if col is not None}
    frame = pd.read_csv(csv, dtype=declared_strings)
    task.validate(frame)
    x = feature_frame(frame, task)
    development, holdout, inner = make_splits(frame, task, **splits_options(contract))
    local_row = np.full(len(frame), -1)
    local_row[development] = np.arange(len(development))
    development_splits = manifest([(local_row[fit], local_row[evaluate]) for fit, evaluate in inner])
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
    labels = task.target_values(chunks)
    pd.DataFrame(labels, columns=truth_columns(task), index=chunks.index).assign(unit=units).to_parquet(truth)
    inputs = (("train", frame.iloc[development]), ("holdout", x.iloc[holdout]))
    files = {}
    for name, part in inputs:
        path = public / f"{name}.parquet"
        part.to_parquet(path)
        files[name] = {"sha256": checksum(path), "rows": len(part), "ids_sha256": digest_indices(part.index)}
    write(public / "development-splits.json", development_splits)
    write(public / "registration.json", {"format_version": 2, "contract": contract, "contract_sha256": digest(contract),
                                         "development_splits_sha256": checksum(public / "development-splits.json"),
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
    if registration.get("format_version") == 2:
        if checksum(directory / "development-splits.json") != registration["development_splits_sha256"]:
            raise ValueError("The prepared development splits changed")
    return directory, registration


def link_evidence(task, contract, code_index, archive_index, reports, train=None):
    profile = contract.get("research", {})
    traits = set(profile.get("traits", []))
    traits.add("text-input" if task.text else "tabular-input")
    traits.add("supervised-classification" if task.classification else "supervised-regression")
    if task.multi_target:
        traits.update(("multiple-targets", "fully-observed-targets"))
    if train is not None and not task.text:
        base = base_model_features(feature_frame(train, task), task)
        categorical = base.select_dtypes(exclude=np.number)
        # Bind executable category probes only to the observed, usable features.
        traits.discard("high-cardinality-input")
        if (categorical.nunique() >= 32).any():
            traits.add("high-cardinality-input")
    if task.group:
        traits.add("repeated-entities")
    if task.time:
        traits.add("time-order")
    if task.metric == "auc":
        traits.add("auc-ranking-metric")
    return link_profile(profile, task.name, traits, code_index, archive_index, reports)


def link_profile(profile, name, traits, code_index, archive_index, reports):
    provider, contest = profile.get("provider", "local"), profile.get("contest", name)
    for path in (code_index, archive_index, *reports):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    cards = recommend(traits, provider, contest, code_index, archive_index, [read(path) for path in reports])
    evidence = {"provider": provider, "contest": contest, "traits": sorted(traits), "mechanism_cards": cards,
                "code_index_sha256": checksum(code_index) if code_index else None,
                "archive_index_sha256": checksum(archive_index) if archive_index else None,
                "transfer_report_sha256": [checksum(path) for path in reports]}
    ideas, receipt = runtime_catalog()
    description = profile.get("description", "")
    unavailable = profile.get("unavailable", [])
    if "description" in profile:
        suggestions = search_ideas(ideas, description, traits, unavailable, exclude=(contest,))
        evidence["idea_lookup"] = {"catalog_sha256": receipt, **suggestions}
    index_references = profile_lookup(profile, traits, contest)
    if index_references is not None:
        evidence["research_index"] = index_references
    papers = search_ideas(ideas, description, traits, unavailable, exclude=(contest,), source="paper")
    evidence["paper_lookup"] = {"catalog_sha256": receipt, **papers}
    return evidence


def fit(location, code_index=None, archive_index=None, reports=()):
    with sqlite3.connect(location / ".fit-lock.sqlite3", timeout=0) as lock:
        lock.execute("begin immediate")
        public, registration = prepared(location)
        if registration.get("format_version") == 2:
            fit_registered(location, public, registration, code_index, archive_index, reports)
        else:
            fit_legacy(location, public, registration, code_index, archive_index, reports)


def fit_legacy(location, public, registration, code_index, archive_index, reports):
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
    check_evidence(research, code_index, archive_index, reports)
    choices = read(search / "selection.json")["frozen_holdout_recipes"]

    def export(scratch):
        scratch.mkdir()
        target, features = task.target_values(train), feature_frame(train, task)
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


def check_evidence(research, code_index, archive_index, reports):
    for path, key in ((code_index, "code_index_sha256"), (archive_index, "archive_index_sha256")):
        if path is not None and checksum(path) != research[key]:
            raise ValueError("A resumed search must use the original evidence indexes")
    if reports and [checksum(path) for path in reports] != research["transfer_report_sha256"]:
        raise ValueError("A resumed search must use the original evidence reports")


def fit_registered(location, public, registration, code_index, archive_index, reports):
    contract = registration["contract"]
    task = task_from(contract)
    train = pd.read_parquet(public / "train.parquet")
    held = pd.read_parquet(public / "holdout.parquet")
    splits = read(public / "development-splits.json")

    def initialize(scratch):
        research = link_evidence(task, contract, code_index, archive_index, reports, train)
        plan = create_plan(train, held, task, contract.get("search", {}), splits, registration, research, archive_index)
        scratch.mkdir()
        write(scratch / "research.json", research)
        write(scratch / "plan.json", plan)

    search = location / "search"
    if not search.exists():
        stage_directory(location, "search", initialize)
    research = read(search / "research.json")
    check_evidence(research, code_index, archive_index, reports)
    if (location / "sealed").exists():
        check_sealed(location, registration)
        return
    plan = read(search / "plan.json")
    if (plan["registration_sha256"] != digest(registration)
            or plan["research_sha256"] != digest(research) or plan["splits_sha256"] != digest(splits)
            or plan["implementation_sha256"] != implementation_sha256()
            or any(version(package) != saved for package, saved in plan["versions"].items())):
        raise ValueError("The search implementation, inputs, or dependencies changed")
    choices, frozen = select(search, task, train, splits, plan)
    budget = FitBudget(search / "attempts", plan["max_fits"])
    selected, baseline = choices["frozen_holdout_recipes"], choices["baseline"]
    seed = plan["options"]["seed"]
    use_stack = plan["options"]["policy"] == STACK_POLICY
    baseline_members = selected if use_stack else [baseline]

    def export(scratch):
        scratch.mkdir()
        target, features = task.target_values(train), feature_frame(train, task)
        labels = np.unique(target) if task.classification else None
        fitted = {}
        with threadpool_limits(limits=1):
            for name in dict.fromkeys([*selected, *baseline_members]):
                def refit(path, recipe=name):
                    joblib.dump(build(task, RECIPES[recipe], seed).fit(features, target), path, compress=3)

                fit_path = budget.attempt(phase="refit", recipe=name, fold=None, suffix=".joblib", produce=refit)
                if fit_path is None:
                    raise RuntimeError(f"Refit failed for the frozen recipe {name}. See the attempt receipt.")
                fitted[name] = joblib.load(fit_path)
        exports = {}
        stack_receipt = {}
        for role, names in (("selected", selected), ("baseline", baseline_members)):
            suffix = "" if role == "selected" else "-baseline"
            model_path = scratch / f"model{suffix}.joblib"
            prediction_path = scratch / f"predictions{suffix}.parquet"
            bundle = {"task": task, "models": [fitted[name] for name in names],
                      "features": list(features.columns), "labels": labels}
            if use_stack and role == "selected":
                head = joblib.load(stack_head_path(search, choices))
                if (head["members"] != selected or not np.array_equal(head["class_order"], labels)
                        or head.get("variant", "legacy") != choices["stack"].get("head_variant", "legacy")
                        or digest_indices(head["oof_rows"]) != choices["stack"]["ordered_oof_ids_sha256"]):
                    raise ValueError("The stacking head does not match the ordered base members or OOF rows")
                bundle["stacking_head"] = head["head"]
            joblib.dump(bundle, model_path, compress=3)
            pd.DataFrame(predict_file(held, model_path), index=held.index).to_parquet(prediction_path)
            exports[role] = {"model_sha256": checksum(model_path), "predictions_sha256": checksum(prediction_path)}
        if use_stack:
            path = scratch / "predictions-logit-mean.parquet"
            mean = predict_file(held, scratch / "model-baseline.joblib", aggregation="logit_mean")
            pd.DataFrame(mean, index=held.index).to_parquet(path)
            stack_receipt = {"stack": {**choices["stack"], "logit_mean_sha256": checksum(path)}}
        write(scratch / "receipt.json", {
            "format_version": 2, "registration_sha256": digest(registration),
            "selection_sha256": frozen["selection_sha256"], "plan_sha256": frozen["plan_sha256"],
            "research_sha256": checksum(search / "research.json"), **exports["selected"],
            "baseline": {"recipe": baseline, **exports["baseline"]}, "policy": plan["options"]["policy"],
            "recipes": selected, "refit_rows": len(train), "prediction_rows": len(held),
            "class_order": labels.tolist() if labels is not None else None, "fit_budget": budget.summary(),
            "attempts_sha256": digest(budget.records()), **stack_receipt,
        })

    stage_directory(location, "sealed", export)


def stack_head_path(search, selection):
    record = selection["stack"]
    model = (search / record["head_bundle"]).resolve()
    if not model.is_relative_to(search.resolve()) or checksum(model) != record["head_bundle_sha256"]:
        raise ValueError("The frozen OOF stacking artifact changed")
    return model


def check_sealed(location, registration):
    sealed, search = location / "sealed", location / "search"
    receipt = read(sealed / "receipt.json")
    if (receipt["registration_sha256"] != digest(registration)
            or receipt["predictions_sha256"] != checksum(sealed / "predictions.parquet")
            or receipt["model_sha256"] != checksum(sealed / "model.joblib")):
        raise ValueError("The sealed artifact or prediction hash differs from its receipt")
    if registration.get("format_version") != 2:
        return receipt
    if receipt.get("format_version") != 2:
        raise ValueError("Expected the registered format for this evaluation")
    frozen = read(search / "seal.json")
    if (receipt["plan_sha256"] != frozen["plan_sha256"] or receipt["plan_sha256"] != checksum(search / "plan.json")
            or receipt["selection_sha256"] != frozen["selection_sha256"]
            or receipt["selection_sha256"] != checksum(search / "selection.json")
            or receipt["research_sha256"] != checksum(search / "research.json")):
        raise ValueError("Export is not linked to the frozen search")
    plan, selection = read(search / "plan.json"), read(search / "selection.json")
    baseline = receipt["baseline"]
    if (receipt["policy"] != plan["options"]["policy"] or receipt["recipes"] != selection["frozen_holdout_recipes"]
            or baseline["recipe"] != selection["baseline"]
            or baseline["model_sha256"] != checksum(sealed / "model-baseline.joblib")
            or baseline["predictions_sha256"] != checksum(sealed / "predictions-baseline.parquet")):
        raise ValueError("The selected recipe or its matched control changed after export")
    if receipt["policy"] == STACK_POLICY:
        stack_head_path(search, selection)
        logit_sha = checksum(sealed / "predictions-logit-mean.parquet")
        if receipt.get("stack") != {**selection["stack"], "logit_mean_sha256": logit_sha}:
            raise ValueError("The stacking comparison does not match the frozen OOF or logit control")
    budget = FitBudget(search / "attempts", plan["max_fits"])
    if (receipt["attempts_sha256"] != digest(budget.records()) or receipt["fit_budget"] != budget.summary()
            or receipt["fit_budget"]["attempts"] > plan["max_fits"]):
        raise ValueError("The export does not match the recorded fit budget")
    return receipt


def verify_export(location, out):
    """Reload locally fitted, trusted joblib models without opening the held labels."""
    public, registration = prepared(location)
    receipt = check_sealed(location, registration)
    held = pd.read_parquet(public / "holdout.parquet")
    roles = {"selected": ""}
    if "baseline" in receipt:
        roles["baseline"] = "-baseline"
    for role, suffix in roles.items():
        sealed = location / "sealed"
        model_path = sealed / f"model{suffix}.joblib"
        expected = pd.read_parquet(sealed / f"predictions{suffix}.parquet")
        actual = pd.DataFrame(predict_file(held, model_path), index=held.index)
        if not actual.equals(expected):
            raise ValueError(f"{role} callback differs from frozen predictions")
    checks = dict.fromkeys(roles, "exact")
    if "stack" in receipt:
        mean = predict_file(held, sealed / "model-baseline.joblib", aggregation="logit_mean")
        expected = pd.read_parquet(sealed / "predictions-logit-mean.parquet")
        if not pd.DataFrame(mean, index=held.index).equals(expected):
            raise ValueError("Equal logit mean differs from its frozen predictions")
        checks["logit_mean"] = "exact"
    write(out, {"registration_sha256": digest(registration), "receipt_sha256": checksum(location / "sealed/receipt.json"),
                "checks": checks, "rows": len(held)})

def grade(location, out):
    public, registration = prepared(location)
    holdout = registration["panels"]["holdout"]
    sealed = location / "sealed"
    receipt = check_sealed(location, registration)
    predicted = sealed / "predictions.parquet"
    task = task_from(registration["contract"])
    labels = receipt["class_order"]
    predictions = pd.read_parquet(predicted)
    expected_columns = list(task.targets) if labels is None else [f"probability_{label}" for label in labels]
    if list(predictions.columns) != expected_columns:
        raise ValueError("Prediction columns or class order do not match the sealed model")
    truth_file = location / "private" / "targets.parquet"
    if checksum(truth_file) != registration["targets_sha256"]:
        raise ValueError("Held targets were altered after preparing the split")
    targets = pd.read_parquet(truth_file)
    if not predictions.index.equals(targets.index) or digest_indices(targets.index) != holdout["ids_sha256"]:
        raise ValueError("Held predictions do not match the frozen target row order")
    y = targets[truth_columns(task)].to_numpy() if task.multi_target else targets["target"].to_numpy()
    native_labels = np.array(labels) if labels is not None else None
    wide_predictions = task.classification or task.multi_target
    chosen = predictions.to_numpy() if wide_predictions else predictions.iloc[:, 0].to_numpy()
    score_value = score(task, y, chosen, native_labels)
    result = {"task": task.name, "metric": task.metric, "metric_value": score_value,
              "higher_is_better": task.higher, "evaluation_scope": "independent_local_holdout",
                "held_rows": len(targets), "population_sha256": digest({
                    "source_sha256": registration["source_sha256"], "ids_sha256": holdout["ids_sha256"]}),
                "targets_sha256": checksum(truth_file), "evaluator_sha256": checksum(Path(__file__).with_name("task.py")),
                "sealed": receipt}
    if task.multi_target:
        result["target_metrics"] = {
            "aggregation": "mean_of_target_metrics", "target_order": expected_columns,
            "selected": dict(zip(task.targets, regression_errors(task, y, chosen).tolist(), strict=True)),
        }
    if "baseline" in receipt:
        baseline = pd.read_parquet(sealed / "predictions-baseline.parquet")
        if not baseline.index.equals(predictions.index) or list(baseline.columns) != expected_columns:
            raise ValueError("Baseline predictions do not match the registered rows and columns")
        control = baseline.to_numpy() if wide_predictions else baseline.iloc[:, 0].to_numpy()
        control_score = score(task, y, control, native_labels)
        result["baseline_metric_value"] = control_score
        result["gain"] = (score_value - control_score) * (1 if task.higher else -1)
        result["paired_95_interval"] = paired_interval(
            task, y, chosen, control, native_labels, targets["unit"].to_numpy(),
            splits_options(registration["contract"])["seed"],
        )
        result["grader_sha256"] = checksum(Path(__file__))
        if task.multi_target:
            result["target_metrics"]["baseline"] = dict(
                zip(task.targets, regression_errors(task, y, control).tolist(), strict=True)
            )
    if "stack" in receipt:
        mean = pd.read_parquet(sealed / "predictions-logit-mean.parquet")
        if not mean.index.equals(targets.index) or list(mean.columns) != expected_columns:
            raise ValueError("Equal logit mean has a different held population")
        direction = 1 if task.higher else -1
        mean_values = mean.to_numpy()
        mean_score = score(task, y, mean_values, native_labels)
        result["equal_logit_mean"] = {"metric_value": mean_score, "gain": direction * (score_value - mean_score),
            "paired_95_interval": paired_interval(task, y, chosen, mean_values, native_labels,
                targets["unit"].to_numpy(), splits_options(registration["contract"])["seed"])}
        result["held_log_loss"] = {
            label: float(-np.log(np.clip(values[np.arange(len(y)), (y == native_labels[1]).astype(int)],
                                         np.finfo(float).eps, 1)).mean())
            for label, values in (("stack", chosen), ("probability_mean", control), ("logit_mean", mean_values))
        }
    write(out, result)
    return score_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "verify-export", "grade"))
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
            parser.error("Pass --out for the verification or grading receipt")
        if args.command == "verify-export":
            verify_export(args.location, args.out)
        else:
            print(grade(args.location, args.out))


if __name__ == "__main__":
    main()
