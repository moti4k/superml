"""Screen on development, select on development CV, and score one frozen holdout."""

from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .planner import plan
from .recipes import BANK, INDEPENDENT_FORESTS, PAIRED_BANK, base_model_features, build
from .stacking import ensemble_values
from .task import audit, digest_indices, feature_frame, make_splits, regression_errors, score

RECIPES = {recipe.name: recipe for recipe in (*BANK, *PAIRED_BANK, INDEPENDENT_FORESTS)}


def write_json(path, data):
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def event(path, **record):
    with path.open("a") as log:
        log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def predictions(model, x, task, labels):
    if not task.classification:
        values = model.predict(x)
        return np.maximum(values, 0) if task.multi_target and task.metric == "rmsle" else values
    if not np.array_equal(model.classes_, labels):
        raise ValueError("Model class order differs from evaluation contract")
    return model.predict_proba(x)


def paired_interval(task, y, candidate, reference, labels, units, seed, trials=300):
    """Resample independent groups or contiguous time blocks, preserving prediction pairing."""
    _, inverse = np.unique(units, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1)
    if len(groups) < 2:
        return None
    rng = np.random.default_rng(seed)
    values = []
    direction = 1 if task.higher else -1
    for _ in range(trials):
        sample = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if task.classification and len(np.unique(y[sample])) != len(labels):
            continue
        a = score(task, y[sample], candidate[sample], labels)
        b = score(task, y[sample], reference[sample], labels)
        values.append(direction * (a - b))
    return [float(v) for v in np.quantile(values, [.025, .975])] if values else None


def select_policy(names, run_fold, inner, task, y, labels, finalists, minimum_gain):
    direction = 1 if task.higher else -1
    screen = {}
    for name in names:
        prediction = run_fold(name, 0)
        if prediction is not None:
            screen[name] = score(task, y[inner[0][1]], prediction, labels)
    if not screen:
        raise RuntimeError("Every screening candidate failed; see events.jsonl")
    ranked = sorted(screen, key=lambda name: -direction * screen[name])
    validation = {}
    scores = {}
    for name in ranked[:finalists]:
        parts = [run_fold(name, fold) for fold in range(len(inner))]
        if any(part is None for part in parts):
            continue
        validation[name] = np.concatenate(parts)
    if not validation:
        raise RuntimeError("Every finalist failed; see events.jsonl")
    rows = np.concatenate([test for _, test in inner])
    for name, prediction in validation.items():
        scores[name] = score(task, y[rows], prediction, labels)
    ranked = sorted(scores, key=lambda name: -direction * scores[name])
    single = ranked[0]
    ensemble = ranked[:min(3, len(ranked))]
    blend_score = score(task, y[rows], np.mean([validation[name] for name in ensemble], axis=0), labels)
    use_blend = len(ensemble) > 1 and direction * (blend_score - scores[single]) > minimum_gain
    if use_blend:
        offset = 0
        better_folds = 0
        for _, test in inner:
            sl = slice(offset, offset + len(test))
            offset += len(test)
            candidate = np.mean([validation[name][sl] for name in ensemble], axis=0)
            gain = direction * (score(task, y[test], candidate, labels)
                                - score(task, y[test], validation[single][sl], labels))
            better_folds += gain > 0
        use_blend = better_folds > len(inner) // 2
    return {"screen": screen, "pooled_oof": scores, "single": single,
            "tested_equal_blend": ensemble, "equal_blend_oof": blend_score,
            "selected": ensemble if use_blend else [single], "oof_rows": len(rows)}


def run(frame, task, output, *, seed=42, folds=3, slots=4, finalists=3,
        minimum_gain=.001, index=None, exclude=(), external=None, source=None, export_policy="neutral",
        include_diverse=False, profile_scope="base"):
    if folds < 2 or finalists < 1 or minimum_gain < 0:
        raise ValueError("Specify at least two folds, one finalist and a nonnegative blend margin")
    if export_policy not in {"neutral", "guided", "diverse"}:
        raise ValueError(f"Unknown export policy: {export_policy}")
    if profile_scope not in {"raw", "base"}:
        raise ValueError(f"Unknown profile scope: {profile_scope}")
    task.validate(frame)
    x = feature_frame(frame, task)
    y = task.target_values(frame)
    development, holdout, inner = make_splits(frame, task, seed, folds)
    labels = np.unique(y[development]) if task.classification else None
    profile = audit(x, y, task, development, holdout)
    base_categories = base_model_features(x.iloc[development], task).select_dtypes(exclude=np.number)
    profile["base_categorical_max_cardinality"] = int(base_categories.nunique().max()) if len(base_categories.columns) else 0
    proposal = plan(task, x, profile, slots, index, exclude, include_diverse or export_policy == "diverse",
                    profile_scope)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = [{"fit": a.tolist(), "evaluate": b.tolist(), "fit_sha256": digest_indices(a),
                 "evaluate_sha256": digest_indices(b)} for a, b in [(development, holdout), *inner]]
    write_json(output / "plan.json", {
        "task": asdict(task), "data": source, "profile": profile, "plan": proposal,
        "seed": seed, "folds": folds, "slots": slots, "finalists": finalists,
        "minimum_gain": minimum_gain, "excluded_competitions": exclude, "export_policy": export_policy,
        "split_digests": [{"fit": m["fit_sha256"], "evaluate": m["evaluate_sha256"]} for m in manifest],
        "versions": {package: version(package) for package in ("numpy", "pandas", "scikit-learn")},
    })
    write_json(output / "splits.json", manifest)
    trace = output / "events.jsonl"
    event(trace, phase="registered", task=task.name)
    fitted_folds = {}

    def run_fold(name, fold):
        key = (name, fold)
        if key in fitted_folds:
            return fitted_folds[key]
        train, test = inner[fold]
        start = perf_counter()
        try:
            model = build(task, RECIPES[name], seed + fold).fit(x.iloc[train], y[train])
            prediction = predictions(model, x.iloc[test], task, labels)
            value = score(task, y[test], prediction, labels)
        except Exception as exc:
            event(trace, phase="development", recipe=name, fold=fold, status="failed",
                  error=f"{type(exc).__name__}: {exc}", seconds=perf_counter() - start)
            fitted_folds[key] = None
        else:
            event(trace, phase="development", recipe=name, fold=fold, status="ok",
                  development_score=value, seconds=perf_counter() - start)
            fitted_folds[key] = prediction
        return fitted_folds[key]

    with threadpool_limits(limits=1):
        selections = {
            policy: select_policy(names, run_fold, inner, task, y, labels, finalists, minimum_gain)
            for policy, names in proposal["screen"].items()
        }
        baseline = proposal["baseline"]
        freeze = {"baseline": [baseline], "neutral": selections["neutral"]["selected"],
                  "guided_single": [selections["guided"]["single"]], "guided": selections["guided"]["selected"]}
        if "diverse" in selections:
            freeze["diverse"] = selections["diverse"]["selected"]
        write_json(output / "selection.json", {"development": selections, "frozen_holdout_recipes": freeze})
        event(trace, phase="frozen")
        final_predictions = {}
        final_models = {}
        for name in dict.fromkeys(name for models in freeze.values() for name in models):
            start = perf_counter()
            model = build(task, RECIPES[name], seed).fit(x.iloc[development], y[development])
            fit_seconds = perf_counter() - start
            start = perf_counter()
            final_predictions[name] = predictions(model, x.iloc[holdout], task, labels)
            event(trace, phase="final_refit", recipe=name, fit_seconds=fit_seconds,
                  predict_seconds=perf_counter() - start)
            final_models[name] = model
        pool = {key: np.mean([final_predictions[name] for name in names], axis=0)
                for key, names in freeze.items()}
        if external:
            try:
                pool["flaml"], details = external(x, y, development, holdout, inner, task, labels, seed)
                event(trace, phase="external_fit", status="ok", **details)
            except Exception as exc:
                event(trace, phase="external_fit", status="failed", error=f"{type(exc).__name__}: {exc}")

    # Holdout labels are used for reporting only after all choices have been saved and frozen.
    y_holdout = y[holdout]
    if task.split == "group":
        units = frame.iloc[holdout][task.group].to_numpy()
    elif task.split == "time":
        times = frame.iloc[holdout][task.time].to_numpy()
        units = np.searchsorted(np.unique(times), times) // 7
    else:
        units = np.arange(len(holdout))
    scores = {key: score(task, y_holdout, pred, labels) for key, pred in pool.items()}
    direction = 1 if task.higher else -1
    comparisons = {}
    for ref in ("baseline", "neutral", "guided_single", "flaml"):
        if ref not in pool:
            continue
        comparisons[ref] = {
            "gain": direction * (scores["guided"] - scores[ref]),
            "paired_95_interval": paired_interval(task, y_holdout, pool["guided"], pool[ref],
                                                  labels, units, seed),
        }
    additional = {}
    if "diverse" in pool:
        for reference in ("neutral", "guided"):
            additional[reference] = {
                "gain": direction * (scores["diverse"] - scores[reference]),
                "paired_95_interval": paired_interval(task, y_holdout, pool["diverse"],
                                                      pool[reference], labels, units, seed),
            }
    joblib.dump({"task": task, "models": [final_models[name] for name in freeze[export_policy]],
                 "features": list(x.columns), "labels": labels}, output / "model.joblib", compress=3)
    report = {"task": task.name, "metric": task.metric, "higher_is_better": task.higher,
              "scores": scores, "guided_comparisons": comparisons, "held_rows": len(holdout),
              "bootstrap_units": len(np.unique(units)), "selection": selections,
              "frozen_holdout_recipes": freeze, "source": source, "profile": profile,
              "export_policy": export_policy}
    if additional:
        report["diverse_comparisons"] = additional
    if task.multi_target:
        report["per_target"] = {
            key: dict(zip(task.targets, regression_errors(task, y_holdout, pred).tolist(), strict=True))
            for key, pred in pool.items()
        }
    write_json(output / "report.json", report)
    event(trace, phase="complete", scores=scores)
    return report


def predict_file(frame, saved_model, *, aggregation=None):
    bundle = joblib.load(saved_model)
    task, labels = bundle["task"], bundle["labels"]
    from dataclasses import replace
    x = feature_frame(frame, replace(task, features=tuple(bundle["features"])))
    with threadpool_limits(limits=1):
        values = ensemble_values([predictions(model, x, task, labels) for model in bundle["models"]],
                                 bundle.get("stacking_head"), aggregation=aggregation)
    if task.multi_target:
        return dict(zip(task.targets, values.T, strict=True))
    if labels is None:
        return {task.target: values}
    return {f"probability_{label}": values[:, col] for col, label in enumerate(labels)}
