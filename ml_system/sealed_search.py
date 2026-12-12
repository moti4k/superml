"""Development-only selection for the sealed workflow."""

from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .campaign.blind import digest
from .fit_budget import FitBudget, sha
from .planner import plan
from .recipes import base_model_features, build
from .runner import RECIPES, predictions, select_policy, write_json
from .screening import POLICY as DISTINCT, distinct
from .stacking import HEAD_VARIANTS, MEAN_CONTROL, STACK_POLICY, checked_splits, fit_head
from .task import audit, digest_indices, feature_frame, score


def implementation_sha256():
    root = Path(__file__).parent
    dependencies = (
        "sealed.py", "sealed_search.py", "screening.py", "fit_budget.py", "runner.py",
        "recipes.py", "task.py", "planner.py", "stacking.py", "evidence.json", "campaign/ideas.py", "campaign/research_index.py",
    )
    return digest({name: sha(root / name) for name in dependencies})


def manifest(inner):
    return [{"fit": train.tolist(), "evaluate": test.tolist(),
             "fit_sha256": digest_indices(train), "evaluate_sha256": digest_indices(test)}
            for train, test in inner]


def reserve_evidence_slot(proposal, research):
    """Offer one local recipe that implements a ready idea, preserving the control."""
    names = proposal["screen"]["guided"]
    if len(names) < 2:
        return names, {"status": "control_only"}
    lookup = research.get("idea_lookup", {})
    for card in lookup.get("ready", []):
        binding = card.get("execution", {})
        for recipe in binding.get("recipes", []):
            if recipe in proposal["recipes"] and recipe not in names:
                return [*names[:-1], recipe], {
                    "status": "changed", "idea": card["id"], "recipe": recipe, "replaced": names[-1],
                    "catalog_sha256": lookup["catalog_sha256"], "adaptation": binding["adaptation"],
                }
    return names, {"status": "no_distinct_compatible_recipe", "catalog_sha256": lookup.get("catalog_sha256")}


def reserve_paired_slot(proposal, research):
    """Keep the guided prefix and screen an idea next to its same-learner control."""
    names = proposal["screen"]["guided"]
    lookup = research.get("idea_lookup", {})
    receipt = {"catalog_sha256": lookup.get("catalog_sha256"), "protected": names[:-1]}
    if len(names) < 3:
        return names, {**receipt, "status": "no_exploratory_slot", "protected": names}
    recipes = proposal["recipes"]
    for card in lookup.get("ready", []):
        binding = card.get("execution", {})
        for name in binding.get("paired_recipes", []):
            candidate = recipes.get(name)
            if candidate is None or name in names:
                continue
            control = candidate["control"]
            if control in names[:-1] and recipes[control]["model"] == candidate["model"]:
                return [*names[:-1], name], {
                    **receipt, "status": "changed", "idea": card["id"], "recipe": name,
                    "matched_control": control, "replaced": names[-1],
                    "adaptation": binding["paired_adaptation"],
                }
    return names, {**receipt, "status": "no_applicable_matched_recipe"}


def create_plan(train, held, task, raw_options, splits, registration, research, index):
    options = {
        "seed": 42, "folds": 3, "slots": 4, "finalists": 3, "policy": "neutral", "minimum_gain": .001,
        **raw_options,
    }
    for key, minimum in (("folds", 2), ("slots", 1), ("finalists", 1)):
        if type(options[key]) is not int or options[key] < minimum:
            raise ValueError(f"Invalid search option {key!r}")
    if (options["policy"] not in {"guided", "diverse", "neutral", "evidence", "paired_evidence", "registered", DISTINCT, STACK_POLICY}
            or not options["minimum_gain"] >= 0):
        raise ValueError("Invalid search policy or blend margin")
    if "candidates" in raw_options and options["policy"] not in {"registered", DISTINCT}:
        raise ValueError("Explicit candidates require registered or distinct_forecasts")
    if "stack_head" in raw_options and options["policy"] != STACK_POLICY:
        raise ValueError("A stack head requires the OOF stacking policy")

    x = feature_frame(train, task)
    y = task.target_values(train)
    joined = pd.concat([x, held], ignore_index=True)
    profile = audit(joined, y, task, np.arange(len(train)), np.arange(len(train), len(joined)))
    base_categories = base_model_features(x, task).select_dtypes(exclude=np.number)
    profile["base_categorical_max_cardinality"] = (
        int(base_categories.nunique().max()) if len(base_categories.columns) else 0
    )
    proposal = plan(task, x, profile, options["slots"], index, (research["contest"],),
                    include_diverse=options["policy"] == "diverse",
                    include_paired=options["policy"] in {"paired_evidence", "registered", DISTINCT})
    rationale = None
    if options["policy"] == STACK_POLICY:
        options.setdefault("stack_head", "legacy")
        if options["stack_head"] not in HEAD_VARIANTS:
            raise ValueError("Unknown OOF stacking head")
        names = options.get("members")
        if (not task.classification or len(np.unique(y)) != 2 or not isinstance(names, list)
                or not 2 <= len(names) <= 3 or not all(isinstance(name, str) for name in names)
                or len(set(names)) != len(names) or not set(names) <= set(proposal["recipes"])):
            raise ValueError("OOF stacking needs a binary task and two or three distinct compatible members")
        checked_splits(task, train, splits)
    elif options["policy"] == DISTINCT and "candidates" not in options:
        names = proposal["screen"]["guided"]
    elif options["policy"] in {"registered", DISTINCT}:
        names = options.get("candidates")
        if (not isinstance(names, list) or len(names) != options["slots"] or names[0] != proposal["baseline"]
                or not all(isinstance(name, str) and name in proposal["recipes"] for name in names)
                or len(set(names)) != len(names)):
            raise ValueError("Registered candidates must fill the slots with distinct compatible recipes, baseline first")
    elif options["policy"] == "evidence":
        names, rationale = reserve_evidence_slot(proposal, research)
    elif options["policy"] == "paired_evidence":
        names, rationale = reserve_paired_slot(proposal, research)
    else:
        names = proposal["screen"][options["policy"]]
    finalists = min(options["finalists"], len(names))
    refit_allowance = min(len(names), min(3, finalists) + 1)
    worst_case = len(names) + finalists * (len(splits) - 1) + refit_allowance
    baseline = proposal["baseline"]
    if options["policy"] == STACK_POLICY:
        refit_allowance = len(names)
        worst_case = len(names) * len(splits) + refit_allowance + 1
        baseline = MEAN_CONTROL
    maximum = options.get("max_fits", worst_case)
    if type(maximum) is not int or maximum < worst_case:
        raise ValueError(f"max_fits must cover up to {worst_case} fits, including the control and export")
    return {
        "registration_sha256": digest(registration), "research_sha256": digest(research),
        "splits_sha256": digest(splits),
        "implementation_sha256": implementation_sha256(),
        "versions": {package: version(package) for package in
                     ("joblib", "numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "threadpoolctl")},
        "task": asdict(task), "options": options, "profile": profile,
        "max_fits": maximum, "max_planned_fits_without_interruptions": worst_case, "refit_allowance": refit_allowance,
        "baseline": baseline, "recipes": proposal["recipes"], "candidates": names,
        "planner_reasons": proposal["reasons"], "evidence_slot": rationale,
    }


def stack_selection(search, members, run_fold, train, y, labels, inner, rows, budget, seed, variant):
    oof = []
    for member in members:
        blocks = [run_fold(member, fold) for fold in range(len(inner))]
        if any(block is None or block.shape != (len(evaluate), 2)
               for block, (_, evaluate) in zip(blocks, inner, strict=True)):
            raise RuntimeError(f"Incomplete OOF probabilities for {member}")
        oof.append(np.concatenate(blocks))
    identities = train.index.to_numpy()[rows]
    fold_ids = np.repeat(np.arange(len(inner)), [len(evaluate) for _, evaluate in inner])
    probabilities = np.stack(oof)

    def save(path):
        head = fit_head(probabilities, y[rows], labels, seed, variant=variant)
        joblib.dump({"head": head, "variant": variant, "members": members, "class_order": labels,
                     "oof_rows": identities, "oof_folds": fold_ids, "oof_probabilities": probabilities},
                    path, compress=3)

    local = budget.attempt(phase="development", recipe="logistic_stack", fold=None, suffix=".joblib", produce=save)
    if local is None:
        raise RuntimeError("The OOF stacking head failed to fit")
    return {"frozen_holdout_recipes": members, "baseline": MEAN_CONTROL,
            "stack": {"head_variant": variant, "head_bundle": str(local.relative_to(search)),
                      "head_bundle_sha256": sha(local),
                      "ordered_oof_ids_sha256": digest_indices(identities), "rows": len(rows),
                      "base_folds": [{"fit_ids_sha256": digest_indices(train.index.to_numpy()[a]),
                                      "evaluate_ids_sha256": digest_indices(train.index.to_numpy()[b]),
                                      "fit_rows": len(a), "evaluate_rows": len(b)} for a, b in inner]}}


def select(search, task, train, splits, plan_record):
    selection = search / "selection.json"
    frozen = search / "seal.json"
    if frozen.is_file():
        receipt = json.loads(frozen.read_bytes())
        if receipt["plan_sha256"] != sha(search / "plan.json") or receipt["selection_sha256"] != sha(selection):
            raise ValueError("The frozen development selection differs from its receipt")
        return json.loads(selection.read_bytes()), receipt

    x = feature_frame(train, task)
    y = task.target_values(train)
    labels = np.unique(y) if task.classification else None
    inner = [(np.array(item["fit"]), np.array(item["evaluate"])) for item in splits]
    budget = FitBudget(search / "attempts", plan_record["max_fits"])
    options = plan_record["options"]
    seed = options["seed"]
    use_stack = options["policy"] == STACK_POLICY
    if use_stack:
        inner, oof_rows = checked_splits(task, train, splits)

    def run_fold(name, fold):
        fit, evaluate = inner[fold]

        def predict_to(path):
            model = build(task, RECIPES[name], seed + fold).fit(x.iloc[fit], y[fit])
            values = predictions(model, x.iloc[evaluate], task, labels)
            score(task, y[evaluate], values, labels)
            np.save(path, values, allow_pickle=False)

        path = budget.attempt(phase="development", recipe=name, fold=fold, suffix=".npy", produce=predict_to)
        return np.load(path, allow_pickle=False) if path is not None else None

    with threadpool_limits(limits=1):
        if use_stack:
            payload = stack_selection(search, plan_record["candidates"], run_fold, train, y, labels, inner, oof_rows,
                                      budget, seed, options["stack_head"])
        else:
            selector = distinct if options["policy"] == DISTINCT else select_policy
            chosen = selector(plan_record["candidates"], run_fold, inner, task, y, labels,
                              options["finalists"], options["minimum_gain"])
            payload = {"development": chosen, "frozen_holdout_recipes": chosen["selected"],
                       "baseline": plan_record["baseline"]}
    reservation = plan_record.get("evidence_slot") or {}
    if "matched_control" in reservation:
        screen = payload["development"]["screen"]
        candidate, control = reservation["recipe"], reservation["matched_control"]
        payload["development"]["paired_screen"] = {"recipe": candidate, "control": control,
                                                  "recipe_score": screen.get(candidate),
                                                  "control_score": screen.get(control)}
    write_json(selection, payload)
    receipt = {"plan_sha256": sha(search / "plan.json"), "selection_sha256": sha(selection)}
    write_json(frozen, receipt)
    return payload, receipt
