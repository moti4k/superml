"""Compare source support, source labels and a label-permutation control on fixed data."""

import argparse
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from benchmarks.campaign.airline_s6e10 import learn, predict
from benchmarks.campaign.conditional_transfer import LABEL, delong_difference, panel_file, quarter
from ml_system.campaign.blind import digest
from ml_system.campaign.tabular_search import cap_fit
from ml_system.fit_budget import FitBudget, sha
from ml_system.runner import paired_interval
from ml_system.sealed import read, stage_directory, write
from ml_system.source_lookups import SourceLookups
from ml_system.task import Task, digest_indices
from ml_system.workflow import ISOLATION_PROBE, command, sandbox_command


CONTRASTS = {"counts_vs_raw": ("counts", "raw"), "rates_vs_raw": ("rates", "raw"),
             "rates_vs_counts": ("rates", "counts"), "rates_vs_permuted": ("rates", "permuted")}
AUC = Task("source-lookups", "target", "auc", "group", group="groups")


def load_table(raw, contract, target, positive):
    path = raw / contract["file"]
    if sha(path) != contract["sha256"]:
        raise ValueError(f"Data hash changed: {path.name}")
    if "entry" in contract:
        with ZipFile(path) as archive, archive.open(contract["entry"]) as stream:
            data = pd.read_csv(stream)
    else:
        data = pd.read_csv(path)
    labels = data.pop(target)
    if len(labels) != contract["rows"] or set(labels) != {0, 1} or LABEL in data:
        raise ValueError(f"Invalid source population: {path.name}")
    if "id" in contract and not data.pop(contract["id"]).is_unique:
        raise ValueError(f"Source IDs are not unique: {path.name}")
    return data, (labels == positive).to_numpy(dtype=np.int8)


def aligned(target, external):
    if set(target) != set(external):
        raise ValueError("Shared columns must be explicitly aligned before an experiment")
    numeric = list(target.select_dtypes(include=np.number))
    categorical = list(target.columns.difference(numeric, sort=False))
    result = []
    for frame in (target, external):
        frame = frame[target.columns].copy()
        frame[numeric] = frame[numeric].astype(np.float64)
        frame[categorical] = frame[categorical].astype("string")
        result.append(frame)
    return result


def implementation():
    root = Path(__file__).parents[2]
    paths = ("benchmarks/campaign/source_lookup_transfer.py", "benchmarks/campaign/conditional_transfer.py",
             "benchmarks/campaign/airline_s6e10.py", "ml_system/source_lookups.py", "ml_system/fit_budget.py",
             "ml_system/workflow.py", "ml_system/runner.py")
    return digest({name: sha(root / name) for name in paths})


def save_panel(table, public, name):
    path = public / f"{name}.parquet"
    table.to_parquet(path)
    return {"rows": len(table), "sha256": sha(path), "ids_sha256": digest_indices(table.index)}


def prepare(spec, raw, location):
    public, private = location / "public", location / "private"
    public.mkdir(parents=True)
    private.mkdir(mode=0o700)
    panels = {}
    for family in spec["sources"]:
        name = family["name"]
        x, y = load_table(raw, family["contest_train"], family["target"], family["positive"])
        source, labels = load_table(raw, family["external"], family["target"], family["positive"])
        x, source = aligned(x, source)
        groups = pd.util.hash_pandas_object(x, index=False)
        overlap = pd.util.hash_pandas_object(source, index=False).isin(groups).to_numpy()
        if set(labels[~overlap]) != {0, 1}:
            raise ValueError("No complete source remains after the overlap check")
        source_file = save_panel(source.loc[~overlap].assign(**{LABEL: labels[~overlap]}),
                                 public, f"{name}-source")
        for seed in spec["seeds"]:
            key = f"{name}-{seed}"
            train, held = quarter(y, groups, np.arange(len(y)), seed)
            fit = cap_fit(train, y, spec["max_fit_rows"], seed)
            if set(groups.iloc[fit]).intersection(groups.iloc[held]):
                raise ValueError("A feature group appears in fit and holdout")
            files = {part: save_panel(frame, public, f"{key}-{part}") for part, frame in {
                "fit": x.iloc[fit].assign(**{LABEL: y[fit]}), "held": x.iloc[held],
            }.items()}
            truth = private / f"{key}.parquet"
            pd.DataFrame({LABEL: y[held], "group": groups.iloc[held]}, index=held).to_parquet(truth)
            panels[key] = {"family": name, "seed": seed, "panels": files, "truth_sha256": sha(truth),
                           "external": source_file, "external_overlap_rows_removed": int(overlap.sum()),
                           "external_positive": int(labels[~overlap].sum()),
                           "training_duplicates": int(groups.duplicated().sum()), "population_rows": len(x)}
    write(public / "registration.json", {"protocol_sha256": digest(spec), "implementation": implementation(),
                                         "panels": panels})


def registration(spec, location):
    public = location / "public"
    receipt = read(public / "registration.json")
    if receipt["protocol_sha256"] != digest(spec) or receipt["implementation"] != implementation():
        raise ValueError("Source lookup protocol or implementation changed")
    return public, receipt


def augment(lookup, frame):
    return frame if lookup is None else lookup.transform(frame)


def forecasts(models, frame):
    result = {}
    for arm, path in models.items():
        state = joblib.load(path)
        result[arm] = predict(state["booster"], augment(state["lookup"], frame), state["vocab"])
    return pd.DataFrame(result, index=frame.index)


def fit(spec, location, seeds):
    public, receipt = registration(spec, location)
    for key, panel in receipt["panels"].items():
        seed = panel["seed"]
        if seeds and seed not in seeds:
            continue
        out = location / key
        out.mkdir(exist_ok=True)
        if (out / "sealed").exists():
            continue
        fit_rows, held = (panel_file(public, key, part, panel["panels"][part]) for part in ("fit", "held"))
        source = panel_file(public, panel["family"], "source", panel["external"])
        y, source_y = fit_rows.pop(LABEL).to_numpy(), source.pop(LABEL).to_numpy()
        shuffled = np.random.default_rng(seed).permutation(source_y)
        fit_options = {"learner": spec["learner"], "contract": {"search": {"seed": seed}}}
        options = {"smoothing": spec["smoothing"], "min_support": spec["min_support"]}
        budget = FitBudget(out / "attempts", spec["max_fits_per_panel"])
        paths = {}
        for arm in spec["arms"]:
            def produce(path):
                labels = {"rates": source_y, "permuted": shuffled}.get(arm)
                lookup = None if arm == "raw" else SourceLookups.fit(source, labels, **options)
                booster, vocab = learn(augment(lookup, fit_rows), y, fit_options, "ordered")
                joblib.dump({"lookup": lookup, "booster": booster, "vocab": vocab}, path, compress=3)

            path = budget.attempt(phase="refit", recipe=arm, fold=None, suffix=".joblib", produce=produce)
            if path is None:
                raise RuntimeError(f"Fit failed for {key}/{arm}")
            paths[arm] = path

        def freeze(scratch):
            scratch.mkdir()
            prediction = scratch / "predictions.parquet"
            forecasts(paths, held).to_parquet(prediction)
            write(scratch / "receipt.json", {"registration": digest(panel), "budget": budget.summary(),
                  "predictions_sha256": sha(prediction), "models": {arm: {"file": str(path.relative_to(out)),
                  "sha256": sha(path)} for arm, path in paths.items()}})

        stage_directory(out, "sealed", freeze)


def verify_and_grade(spec, location, seeds):
    public, registered = registration(spec, location)
    result = {}
    for key, panel in registered["panels"].items():
        if seeds and panel["seed"] not in seeds:
            continue
        out = location / key
        receipt = read(out / "sealed/receipt.json")
        path = out / "sealed/predictions.parquet"
        paths = {arm: out / model["file"] for arm, model in receipt["models"].items()}
        if (receipt["registration"] != digest(panel) or receipt["predictions_sha256"] != sha(path)
                or set(paths) != set(spec["arms"]) or not all(sha(paths[arm]) == model["sha256"]
                                                             for arm, model in receipt["models"].items())):
            raise ValueError("The frozen source lookup experiment changed")
        predicted = pd.read_parquet(path)
        held = panel_file(public, key, "held", panel["panels"]["held"])
        if not forecasts(paths, held).equals(predicted):
            raise ValueError("Export replay changed the predictions")
        truth = location / "private" / f"{key}.parquet"
        labels = pd.read_parquet(truth)
        if sha(truth) != panel["truth_sha256"] or not labels.index.equals(predicted.index):
            raise ValueError("The protected labels are for a different population")
        y = labels[LABEL].to_numpy()
        scores = {arm: float(roc_auc_score(y, predicted[arm])) for arm in predicted}
        differences = {}
        for contrast, (candidate, control) in CONTRASTS.items():
            first, second = predicted[candidate].to_numpy(), predicted[control].to_numpy()
            delta = delong_difference(y, first, second)
            if not labels["group"].is_unique:
                delta["group_bootstrap_95"] = paired_interval(
                    AUC, y, np.column_stack((1 - first, first)), np.column_stack((1 - second, second)),
                    np.array([0, 1]), labels["group"].to_numpy(), panel["seed"], spec["bootstrap_trials_if_grouped"])
            if not np.isclose(delta["auc_difference"], scores[candidate] - scores[control], atol=1e-12):
                raise ValueError("Paired AUC difference disagrees with independent scoring")
            differences[contrast] = delta
        lookup = joblib.load(paths["counts"])["lookup"]
        coverage = {name: float(held[name].isin(counts.index).mean()) for name, counts in lookup.counts.items()}
        result[key] = {"panel": panel, "receipt": receipt, "held_positives": int(y.sum()), "auc": scores,
                       "average_precision": {arm: float(average_precision_score(y, predicted[arm]))
                                             for arm in predicted}, "source_value_coverage": coverage,
                       "paired": differences, "reload_exact": True}
    return result


def trial(protocol, raw, output):
    spec = read(protocol)
    output.mkdir(exist_ok=True)
    masked = {str((raw / source[role]["file"]).resolve()) for source in spec["sources"]
              for role in ("contest_train", "external")}
    measured, repeated = (output / name for name in ("measured", "repeated"))
    for location, seeds in ((measured, ()), (repeated, spec["replay_seeds"])):
        if not location.exists():
            prepare(spec, raw, location)
        private = location / "private"
        denied = sorted(masked | {str(private)} | ({str(measured)} if seeds else set()))
        prefix = sandbox_command(denied)
        probe = next(private.glob("*.parquet"))
        command(("-c", ISOLATION_PROBE, *sorted(masked), probe, *((measured / "public/registration.json",) if seeds else ())),
                prefix=prefix)
        command(("-m", "benchmarks.campaign.source_lookup_transfer", str(protocol), str(raw), str(location),
                 "--fit-worker", *(str(seed) for seed in seeds)), prefix=prefix)
    outcomes = verify_and_grade(spec, measured, ())
    replay = verify_and_grade(spec, repeated, spec["replay_seeds"])
    matches = {key: replay[key]["receipt"]["predictions_sha256"] == outcomes[key]["receipt"]["predictions_sha256"]
               and replay[key]["receipt"]["models"] == outcomes[key]["receipt"]["models"] for key in replay}
    if not all(matches.values()):
        raise ValueError("Frozen source lookup replay differed")
    pass_gate = all(
        min(gap.get("group_bootstrap_95", gap["ci_95"])) > 0
        for outcome in outcomes.values() for name, gap in outcome["paired"].items() if name.startswith("rates_vs_")
    )
    write(output / "comparison.json", {"experiment": spec["experiment"], "scope": spec["scope"],
          "protocol_sha256": sha(protocol), "implementation": implementation(),
          "environment": {pkg: version(pkg) for pkg in ("pandas", "numpy", "lightgbm", "scikit-learn", "joblib", "pyarrow")},
          "isolation": "macos fit denied raw archives, held labels, previous fit on replay and network",
          "cases": outcomes, "byte_exact_replay": matches, "promotion_gate_met": pass_gate,
          "official_rank": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "raw", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fit-worker", nargs="*", type=int)
    args = parser.parse_args()
    protocol, raw, output = (path.resolve() for path in (args.protocol, args.raw, args.output))
    if args.fit_worker is None:
        trial(protocol, raw, output)
    else:
        fit(read(protocol), output, args.fit_worker)


if __name__ == "__main__":
    main()
