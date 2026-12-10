"""Fit and independently grade occupancy detection in synthetic clips."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .blind import digest
from .clip_scenes import render_panel


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def verified(path, expected):
    if checksum(path) != expected:
        raise ValueError(f"Frozen artifact changed: {path.name}")
    return path


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def prepare(protocol, protocol_path, run):
    plan_path = protocol_path.parent.parent / protocol["blind_plan"]
    plan = read(plan_path)
    if plan["plan_sha256"] != digest(plan["plan"]) or plan["plan_sha256"] != protocol["blind_plan_sha256"]:
        raise ValueError("The simulation must be tied to the frozen blind plan")
    if len({panel["seed"] for panel in protocol["panels"].values()}) != len(protocol["panels"]):
        raise ValueError("The four panels must use disjoint session seeds")
    run.mkdir(parents=True, exist_ok=False)
    for name in ("public", "fit_targets", "held_targets"):
        (run / name).mkdir(mode=0o755 if name == "public" else 0o700)
    receipts = {}
    for name, spec in protocol["panels"].items():
        observed, truth = render_panel(name, spec, protocol)
        inputs = run / "public" / f"{name}.npz"
        targets = run / ("fit_targets" if name in {"train", "development"} else "held_targets") / f"{name}.npz"
        np.savez(inputs, **observed)
        np.savez(targets, **truth)
        receipts[name] = {"observations_sha256": checksum(inputs), "targets_sha256": checksum(targets),
                          "clips": len(truth["ids"]), "sessions": spec["sessions"]}
    write(run / "registration.json", {"protocol_sha256": checksum(protocol_path), "panels": receipts,
                                     "generator_sha256": checksum(Path(__file__).with_name("clip_scenes.py")),
                                     "constructor_sha256": checksum(Path(__file__))})


def registration(run, protocol_path):
    record = read(run / "registration.json")
    if record["protocol_sha256"] != checksum(protocol_path):
        raise ValueError("Protocol changed after preparation")
    return record


def load_panel(run, manifest, name, *, truth=False):
    receipt = manifest["panels"][name]
    observations = load(verified(run / "public" / f"{name}.npz", receipt["observations_sha256"]))
    if not truth:
        return observations
    role = "fit_targets" if name in {"train", "development"} else "held_targets"
    targets = load(verified(run / role / f"{name}.npz", receipt["targets_sha256"]))
    if not np.array_equal(observations["ids"], targets["ids"]):
        raise ValueError("Clip ids or label order changed")
    return observations, targets


def crop_frames(frames, roi, normalized):
    top, bottom, left, right = roi
    roi_pixels = frames[:, top:bottom, left:right].astype(np.float32)
    if not normalized:
        return roi_pixels
    outside = np.ones(frames.shape[1:], dtype=bool)
    outside[top:bottom, left:right] = False
    offsets = np.median(frames[:, outside], axis=1)
    return roi_pixels - offsets[:, None, None]


def valid_clips(observed, min_frames):
    return observed["view_known"] & (observed["valid"].sum(axis=1) >= min_frames)


def foreground_features(protocol, observed, reference, normalized):
    mask = observed["valid"] & valid_clips(observed, protocol["min_usable_frames"])[:, None]
    frames = observed["frames"][mask]
    roi = crop_frames(frames, protocol["roi"], normalized)
    foreground = np.abs(roi - reference) >= protocol["pixel_delta"]
    areas = foreground.mean(axis=(1, 2))

    def largest_component(frame):
        parts, count = ndimage.label(frame)
        return np.bincount(parts.ravel())[1:].max() / frame.size if count else 0.

    coherent = [largest_component(frame) for frame in foreground]
    return np.column_stack((areas, coherent)), mask


def learned_shape(features, labels, protocol):
    scaler = StandardScaler().fit(features)
    clf = LogisticRegression(C=protocol["shape_c"], class_weight="balanced", max_iter=500)
    clf.fit(scaler.transform(features), labels)
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "weights": clf.coef_[0].tolist(), "intercept": clf.intercept_[0].item()}


def longest_run(indicators):
    value = current = 0
    for hit in indicators:
        current = current + 1 if hit else 0
        value = max(value, current)
    return value


def clip_decisions(scores, mask, recipe, threshold, protocol):
    hits = mask & (scores >= threshold)
    required = np.ceil(mask.sum(axis=1) * protocol["clip_fraction"])
    count = hits.sum(axis=1) if recipe["pool"] == "fraction" else np.array([longest_run(row) for row in hits])
    return np.where(mask.any(axis=1), count >= required, -1).astype(np.int8)


def confusion(y, preds):
    if not np.isin(y, [-1, 0, 1]).all() or not np.isin(preds, [-1, 0, 1]).all():
        raise ValueError("Clip labels and predictions must use the registered three states")
    eligible = y >= 0
    buckets = y[eligible] * 3 + np.where(preds[eligible] < 0, 2, preds[eligible])
    return np.bincount(buckets, minlength=6).reshape(2, 3)


def macro_f1(tables):
    denominator = tables.sum(axis=-1) + tables[..., :2].sum(axis=-2)
    if np.any(denominator == 0):
        raise ValueError("Both classes are required for macro-F1")
    return (2 * np.diagonal(tables[..., :2], axis1=-2, axis2=-1) / denominator).mean(axis=-1)


def metrics(y, preds):
    counts = confusion(y, preds)
    return {"clips": len(y), "scorable": int(counts.sum()), "indeterminate": int((y < 0).sum()),
            "macro_f1": float(macro_f1(counts)), "coverage": float((preds >= 0).mean()),
            "false_clear": int(counts[1, 0]), "false_occupied": int(counts[0, 1]),
            "occupied_abstained": int(counts[1, 2]), "empty_abstained": int(counts[0, 2]),
            "confusion true_empty_and_occupied by clear_occupied_abstain": counts.tolist()}


def paired(y, candidate, baseline, sessions, protocol):
    blocks = [sessions == session for session in np.unique(sessions)]
    lookup = np.array([[confusion(y[block], pred[block]) for pred in (candidate, baseline)] for block in blocks])
    config = protocol["bootstrap"]
    rng = np.random.default_rng(config["seed"])
    samples = lookup[rng.integers(len(blocks), size=(config["draws"], len(blocks)))].sum(axis=1)
    scores = macro_f1(samples)
    bounds = np.quantile(scores[:, 0] - scores[:, 1], [.025, .975])
    return {"sessions": len(blocks), "delta": float(macro_f1(lookup[:, 0].sum(axis=0))
                                                   - macro_f1(lookup[:, 1].sum(axis=0))),
            "paired_95_interval": bounds.tolist()}


def score_frames(protocol, observed, parameters):
    frames = {}
    for reference_name, values in parameters.items():
        features, mask = foreground_features(
            protocol, observed, np.array(values["reference"]), reference_name == "normalized",
        )
        model = values["shape"]
        linear = ((features - model["mean"]) / model["scale"]) @ np.array(model["weights"]) + model["intercept"]
        clocks = {}
        for name, values in (("area", features[:, 0]), ("component", expit(linear))):
            scores = np.zeros(mask.shape)
            scores[mask] = values
            clocks[name] = scores
        frames[reference_name] = clocks, mask
    return frames


def classify(protocol, cached, weights, name):
    recipe = protocol["recipes"][name]
    signals, mask = cached[recipe["reference"]]
    return clip_decisions(signals[recipe["signal"]], mask, recipe, weights[name], protocol)


def fit(protocol, manifest, run):
    train, labels = load_panel(run, manifest, "train", truth=True)
    observed, targets = load_panel(run, manifest, "development", truth=True)
    parameters = {}
    with threadpool_limits(limits=1):
        for name in ("raw", "normalized"):
            normal = name == "normalized"
            empty = (labels["occupied"] == 0) & valid_clips(train, protocol["min_usable_frames"])
            roi = crop_frames(train["frames"][train["valid"] & empty[:, None]], protocol["roi"], normal)
            reference = np.median(roi, axis=0)
            features, mask = foreground_features(protocol, train, reference, normal)
            shape = learned_shape(features, labels["frame_occupied"][mask], protocol)
            parameters[name] = {"reference": reference.tolist(), "shape": shape, "shape_fit_frames": int(mask.sum())}
        cached = score_frames(protocol, observed, parameters)

    estimates, thresholds, predictions = {}, {}, {}
    y, ids = targets["occupied"], observed["sessions"]
    for name, recipe in protocol["recipes"].items():
        grid = "diff_thresholds" if recipe["signal"] == "area" else "probability_thresholds"
        best_score = -1.
        for value in protocol[grid]:
            prediction = classify(protocol, cached, {name: value}, name)
            result = metrics(y, prediction)
            if result["macro_f1"] > best_score:
                best_score = result["macro_f1"]
                thresholds[name], predictions[name], estimates[name] = value, prediction, result

    comparisons = {name: paired(y, pred, predictions["baseline"], ids, protocol)
                   for name, pred in predictions.items() if name != "baseline"}
    eligible = [name for name, comparison in comparisons.items() if comparison["paired_95_interval"][0] > 0]
    selected = max(eligible, key=lambda name: estimates[name]["macro_f1"]) if eligible else "baseline"
    write(run / "model.json", {
        "registration_sha256": digest(manifest), "selected": selected, "parameters": parameters,
        "thresholds": thresholds, "development_metrics": estimates, "development_comparisons": comparisons,
        "development_predictions_sha256": digest({name: row.tolist() for name, row in predictions.items()}),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
    })


def predict(protocol, manifest, run):
    model_path = run / "model.json"
    model = read(model_path)
    if model["registration_sha256"] != digest(manifest):
        raise ValueError("The model belongs to a different registration")
    files = {}
    for panel in ("held", "stress"):
        observed = load_panel(run, manifest, panel)
        with threadpool_limits(limits=1):
            cached = score_frames(protocol, observed, model["parameters"])
        result = {name: classify(protocol, cached, model["thresholds"], name) for name in protocol["recipes"]}
        path = run / f"predictions-{panel}.npz"
        with path.open("xb") as file:
            np.savez(file, ids=observed["ids"], **result)
        files[panel] = checksum(path)
    write(run / "prediction-receipt.json", {"model_sha256": checksum(model_path), "files": files})


def grade(protocol, manifest, run):
    receipt = read(run / "prediction-receipt.json")
    model = read(verified(run / "model.json", receipt["model_sha256"]))
    if model["registration_sha256"] != digest(manifest):
        raise ValueError("The prediction receipt does not reference the registered model")
    selected = model["selected"]
    contrasts = {
        "normalized": "baseline", "persistence": "baseline", "shape": "baseline",
        "normalized_persistence": "normalized", "normalized_shape": "normalized",
    }
    evaluated = {}
    passed = []
    for panel, predicted_sha in receipt["files"].items():
        if panel not in {"held", "stress"}:
            raise ValueError("Only the registered held panels can be graded")
        observed, truth = load_panel(run, manifest, panel, truth=True)
        predictions = load(verified(run / f"predictions-{panel}.npz", predicted_sha))
        if not np.array_equal(truth["ids"], predictions.pop("ids")) or set(predictions) != set(protocol["recipes"]):
            raise ValueError("Frozen predictions do not match the held ids and recipes")
        y = truth["occupied"]
        summaries = {name: metrics(y, pred) for name, pred in predictions.items()}
        slices = {}
        for condition in protocol["conditions"]:
            keep = observed["conditions"] == condition
            slices[condition] = {name: metrics(y[keep], pred[keep]) for name, pred in predictions.items()}
        comparison = paired(y, predictions[selected], predictions["baseline"], observed["sessions"], protocol)
        protected_slices = all(np.sum((y == 1) & (predictions[selected] != 1) & (observed["conditions"] == name))
                               <= np.sum((y == 1) & (predictions["baseline"] != 1) & (observed["conditions"] == name))
                               for name in ("normal", "short"))
        passed.append(comparison["paired_95_interval"][0] > 0
                      and protected_slices and summaries[selected]["coverage"] == summaries["baseline"]["coverage"])
        evaluated[panel] = {"all": summaries, "by_condition": slices, "selected_vs_baseline": comparison,
                            "protected_slices_pass": protected_slices,
                            "matched_contrasts": {name: paired(y, predictions[name], predictions[parent],
                                                              observed["sessions"], protocol)
                                                  for name, parent in contrasts.items()}}
    if set(evaluated) != {"held", "stress"}:
        raise ValueError("Both held panels are required")
    return {"experiment": protocol["experiment"], "case": protocol["case"],
            "evaluation_scope": protocol["evaluation_scope"], "scope": protocol["scope"],
            "protocol_sha256": manifest["protocol_sha256"], "evaluator_sha256": checksum(Path(__file__)),
            "registration": manifest, "prediction_receipt": receipt,
            "model_selection": {key: model[key] for key in ("selected", "thresholds", "dependencies",
                                "development_metrics", "development_comparisons", "development_predictions_sha256")},
            "shape_training_fits": len(model["parameters"]), "evaluation": evaluated, "promoted": all(passed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "predict", "grade"))
    parser.add_argument("protocol", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    protocol = read(args.protocol)
    if args.command == "prepare":
        prepare(protocol, args.protocol, args.run)
        return
    manifest = registration(args.run, args.protocol)
    if args.command == "fit":
        fit(protocol, manifest, args.run)
    elif args.command == "predict":
        predict(protocol, manifest, args.run)
    else:
        write(args.run / "report.json", grade(protocol, manifest, args.run))


if __name__ == "__main__":
    main()
