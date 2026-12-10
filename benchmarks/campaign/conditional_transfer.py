"""Compare class-conditional tabular scores with matched-size tree ensembles."""

import argparse
from importlib.metadata import version
from pathlib import Path
from statistics import NormalDist

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from threadpoolctl import threadpool_limits

from ml_system.campaign.blind import digest
from ml_system.campaign.tabular_search import cap_fit
from ml_system.conditional_tables import ConditionalTables
from ml_system.fit_budget import FitBudget, sha
from ml_system.sealed import read, stage_directory, write
from ml_system.task import digest_indices

ARMS = ("tree", "second-tree", "independent", "conditional-tree")
LABEL = "_label"


def panels(spec):
    return {f'{source["name"]}-{seed}': (source, seed) for source in spec["sources"] for seed in spec["seeds"]}


def load_source(raw, source):
    path = raw / source["file"]
    if sha(path) != source["sha256"]:
        raise ValueError(f"Source digest mismatch: {path.name}")
    if path.suffix == ".csv":
        data = pd.read_csv(path, low_memory=False)
    else:
        import arff

        with path.open(encoding="utf-8") as file:
            table = arff.load(file)
        data = pd.DataFrame(table["data"], columns=[name for name, _ in table["attributes"]])
    target = data.pop(source["target"])
    classes = sorted(target.dropna().unique())
    if target.isna().any() or len(classes) != 2 or LABEL in data:
        raise ValueError("This benchmark requires a complete binary target and reserved label name")
    return data.drop(columns=source["drop"]), (target == classes[1]).to_numpy(dtype=np.int8), str(classes[1])


def quarter(y, groups, rows, seed):
    if not groups.iloc[rows].is_unique:
        groups = groups.to_numpy()[rows]
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        train, valid = next(splitter.split(rows, y[rows], groups))
        return rows[train], rows[valid]
    return train_test_split(rows, test_size=.25, random_state=seed, stratify=y[rows])


def prepare(spec, raw, location):
    public, private = location / "public", location / "private"
    public.mkdir(parents=True)
    private.mkdir(mode=0o700)
    outcomes = {}
    for source in spec["sources"]:
        x, y, positive = load_source(raw, source)
        groups = pd.util.hash_pandas_object(x, index=False)
        for seed in spec["seeds"]:
            key = f'{source["name"]}-{seed}'
            development, held = quarter(y, groups, np.arange(len(y)), seed)
            fit, calibration = quarter(y, groups, development, seed + 1)
            fit = cap_fit(fit, y, spec["max_fit_rows"], seed)
            parts = (fit, calibration, held)
            support = [set(groups.iloc[idx]) for idx in parts]
            if any(not item for item in support) or any(np.unique(y[idx]).size != 2 for idx in parts):
                raise ValueError(f"Both classes must be represented in all three partitions: {key}")
            if support[0] & support[1] or support[0] & support[2] or support[1] & support[2]:
                raise ValueError(f"A feature fingerprint occurs in multiple partitions: {key}")
            files = {}
            for name, rows in zip(("fit", "calibration", "held"), parts, strict=True):
                table = x.iloc[rows].copy()
                if name == "fit":
                    table[LABEL] = y[rows]
                path = public / f"{key}-{name}.parquet"
                table.to_parquet(path)
                files[name] = {"sha256": sha(path), "rows": len(table), "ids_sha256": digest_indices(table.index)}
            truth = private / f"{key}.parquet"
            pd.DataFrame({LABEL: y[held]}, index=held).to_parquet(truth)
            outcomes[key] = {"positive_class": positive, "family": source["family"], "role": source["role"],
                             "total_rows": len(y), "duplicate_feature_rows": int(groups.duplicated().sum()),
                             "source_sha256": source["sha256"], "truth_sha256": sha(truth), "panels": files}
    write(public / "registration.json", {"protocol_sha256": digest(spec), "panels": outcomes})


def implementation():
    root = Path(__file__).parents[2]
    paths = ("benchmarks/campaign/conditional_transfer.py", "benchmarks/campaign/airline_s6e10.py",
             "ml_system/conditional_tables.py", "ml_system/fit_budget.py", "ml_system/campaign/tabular_search.py")
    return digest({name: sha(root / name) for name in paths})


def registration(spec, location):
    public = location / "public"
    registered = read(public / "registration.json")
    if registered["protocol_sha256"] != digest(spec) or set(registered["panels"]) != set(panels(spec)):
        raise ValueError("Could not verify the preregistered panels")
    return public, registered["panels"]


def panel_file(public, key, name, receipt):
    path = public / f"{key}-{name}.parquet"
    if sha(path) != receipt["sha256"]:
        raise ValueError(f"Panel was changed: {path.name}")
    frame = pd.read_parquet(path)
    if len(frame) != receipt["rows"] or digest_indices(frame.index) != receipt["ids_sha256"]:
        raise ValueError("Panel order or population does not match the registration")
    return frame


def raw_scores(model, frame):
    if model["vocab"] is None:
        return model["estimator"].predict_proba(frame)[:, 1]
    from benchmarks.campaign.airline_s6e10 import predict

    return predict(model["estimator"], frame, model["vocab"])


def train_model(arm, spec, x, y, calibration, seed):
    if arm in {"tree", "second-tree"}:
        import lightgbm as lgb

        from benchmarks.campaign.airline_s6e10 import transform

        seed += 1 if arm == "second-tree" else 0
        vocab = {name: x[name].dropna().sort_values().unique().tolist() for name in x.select_dtypes(exclude=np.number)}
        model = lgb.LGBMClassifier(**spec["trees"], random_state=seed,
                                  deterministic=True, force_col_wise=True, verbosity=-1)
        estimator = model.fit(transform(x, vocab), y).booster_
    else:
        vocab = None
        estimator = ConditionalTables(
            use_tree=arm == "conditional-tree", numeric_bins=spec["numeric_bins"],
            category_cap=spec["category_cap"], parent_prior_strength=spec["parent_prior_strength"],
        ).fit(x, y)
    export = {"estimator": estimator, "vocab": vocab}
    export["reference"] = np.sort(raw_scores(export, calibration))
    return export


def fixed_rank(scores, reference):
    lower = np.searchsorted(reference, scores, side="left")
    upper = np.searchsorted(reference, scores, side="right")
    return (lower + upper) / (2 * len(reference))


def collect_predictions(model_paths, held):
    predictions, ranks = {}, {}
    for arm, path in model_paths.items():
        artifact = joblib.load(path)
        scores = raw_scores(artifact, held)
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("An exported model returned invalid probabilities")
        predictions[arm] = scores
        ranks[arm] = fixed_rank(scores, artifact["reference"])
    for arm in ARMS[1:]:
        predictions[f"blend-{arm}"] = (ranks["tree"] + ranks[arm]) / 2
    return pd.DataFrame(predictions, index=held.index)


def fit(spec, location):
    public, registered = registration(spec, location)
    for key, (_, seed) in panels(spec).items():
        panel = registered[key]["panels"]
        directory = location / key
        directory.mkdir(exist_ok=True)
        if (directory / "sealed").exists():
            checked_bundle(spec, directory, registered[key])
            continue
        train = panel_file(public, key, "fit", panel["fit"])
        calibration = panel_file(public, key, "calibration", panel["calibration"])
        held = panel_file(public, key, "held", panel["held"])
        y = train.pop(LABEL).to_numpy()
        if list(calibration) != list(train) or list(held) != list(train):
            raise ValueError("Non-fit inputs must contain the same feature-only schema")
        budget = FitBudget(directory / "attempts", spec["max_fits_per_panel"])
        paths = {}
        for arm in ARMS:
            def produce(path):
                model = train_model(arm, spec, train, y, calibration, seed)
                joblib.dump(model, path, compress=3)
            artifact = budget.attempt(phase="refit", recipe=arm, fold=None, suffix=".joblib", produce=produce)
            if artifact is None:
                raise RuntimeError(f"Training failed for {key} {arm}")
            paths[arm] = artifact

        def freeze(scratch):
            scratch.mkdir()
            prediction = scratch / "predictions.parquet"
            collect_predictions(paths, held).to_parquet(prediction)
            write(scratch / "receipt.json", {
                "protocol_sha256": digest(spec), "registration_sha256": digest(registered[key]),
                "implementation_sha256": implementation(), "predictions_sha256": sha(prediction),
                "models": {arm: {"path": str(path.relative_to(directory)), "sha256": sha(path)}
                           for arm, path in paths.items()},
                "attempts": budget.summary(), "attempt_detail": budget.records(),
                "environment": {pkg: version(pkg) for pkg in ("lightgbm", "numpy", "pandas", "pyarrow", "scikit-learn")},
            })

        stage_directory(directory, "sealed", freeze)
        print(f"{key} frozen", flush=True)


def checked_bundle(spec, directory, registered):
    sealed = directory / "sealed"
    receipt = read(sealed / "receipt.json")
    if (receipt["protocol_sha256"] != digest(spec) or receipt["implementation_sha256"] != implementation()
            or receipt["registration_sha256"] != digest(registered)
            or receipt["predictions_sha256"] != sha(sealed / "predictions.parquet")
            or set(receipt["models"]) != set(ARMS)):
        raise ValueError("The frozen predictions refer to other inputs or code")
    paths = {}
    for arm, model in receipt["models"].items():
        path = (directory / model["path"]).resolve()
        if not path.is_relative_to(directory.resolve()) or sha(path) != model["sha256"]:
            raise ValueError(f"Exported model changed: {arm}")
        paths[arm] = path
    predictions = pd.read_parquet(sealed / "predictions.parquet")
    panel = registered["panels"]["held"]
    if len(predictions) != panel["rows"] or digest_indices(predictions.index) != panel["ids_sha256"]:
        raise ValueError("Held predictions have a different population")
    return receipt, paths, predictions


def verify(spec, location):
    public, registered = registration(spec, location)
    for key, panel in registered.items():
        directory = location / key
        receipt, paths, predictions = checked_bundle(spec, directory, panel)
        held = panel_file(public, key, "held", panel["panels"]["held"])
        if not collect_predictions(paths, held).equals(predictions):
            raise ValueError(f"Reloaded models disagree with frozen scores: {key}")
        out = directory / "verify.json"
        if not out.exists():
            write(out, {"predictions_sha256": receipt["predictions_sha256"], "models": receipt["models"]})


def pairwise_components(y, scores):
    pos, neg = scores[y == 1], scores[y == 0]
    a = fixed_rank(pos, np.sort(neg))
    b = 1 - fixed_rank(neg, np.sort(pos))
    return a, b


def delong_difference(y, candidate, control):
    pos, neg = pairwise_components(y, candidate)
    ref_pos, ref_neg = pairwise_components(y, control)
    pos, neg = pos - ref_pos, neg - ref_neg
    center = float(pos.mean())
    sd = np.sqrt(pos.var(ddof=1) / len(pos) + neg.var(ddof=1) / len(neg))
    width = NormalDist().inv_cdf(.975) * sd
    return {"auc_difference": center, "ci_95": [float(center - width), float(center + width)]}


def grade(spec, location, output):
    _, registered = registration(spec, location)
    results, factor_pass = {}, {}
    for key, panel in registered.items():
        directory = location / key
        receipt, _, scores = checked_bundle(spec, directory, panel)
        if read(directory / "verify.json") != {"predictions_sha256": receipt["predictions_sha256"], "models": receipt["models"]}:
            raise ValueError("The export reload was not verified")
        path = location / "private" / f"{key}.parquet"
        targets = pd.read_parquet(path)
        if sha(path) != panel["truth_sha256"] or not targets.index.equals(scores.index):
            raise ValueError("Held targets do not address the same ordered rows")
        y = targets[LABEL].to_numpy()
        auc = {arm: float(roc_auc_score(y, scores[arm])) for arm in scores}
        comparisons = {}
        for arm in ("independent", "conditional-tree"):
            challenger = f"blend-{arm}"
            comparisons[arm] = delong_difference(y, scores[challenger].to_numpy(), scores["blend-second-tree"].to_numpy())
            if not np.isclose(comparisons[arm]["auc_difference"], auc[challenger] - auc["blend-second-tree"], atol=1e-12):
                raise ValueError("Pairwise and independent AUC disagree")
        results[key] = {"registration": panel, "receipt": receipt, "auc": auc,
                        "brier": {arm: float(np.mean((scores[arm] - y)**2)) for arm in ARMS},
                        "pairwise_vs_two_boosters": comparisons}
        if panel["role"] == "confirmation":
            factor_pass.setdefault(panel["family"], []).append(comparisons["conditional-tree"]["ci_95"])
    positive = sum(all(a > 0 for a, _ in values) for values in factor_pass.values())
    regressions = sum(b < 0 for values in factor_pass.values() for _, b in values)
    write(output, {"experiment": spec["experiment"], "protocol_sha256": digest(spec), "cases": results,
                   "scope": spec["scope"], "positive_confirmation_families": positive, "regressions": regressions,
                   "promotion": positive >= spec["promotion_minimum_families"] and regressions == 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    for fn, paths in ((prepare, ("raw", "location")), (fit, ("location",)), (verify, ("location",)),
                      (grade, ("location", "output"))):
        command = commands.add_parser(fn.__name__)
        for name in paths:
            command.add_argument(name, type=Path)
        command.set_defaults(function=fn, paths=paths)
    args = parser.parse_args()
    with threadpool_limits(1):
        args.function(read(args.protocol), *(getattr(args, name).resolve() for name in args.paths))


if __name__ == "__main__":
    main()
