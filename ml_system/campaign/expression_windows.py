"""Reproduce the external C30 chromosome-held expression-window ablation."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml_system.fit_budget import FitBudget, sha
from ml_system.sealed import read, write

from .blind import digest


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Digest changed: {path.name}")
    return path


def count_windows(archive_path, spec):
    source = spec["source"]
    verify(archive_path, source["archive_sha256"])
    arrays = []
    with ZipFile(archive_path) as archive:
        index_digest = None
        for mark in spec["marks"]:
            name = f"counts/{source['cell']}-{mark}_counts.txt"
            with archive.open(name) as file:
                table = pd.read_csv(file, sep="\t", header=None, names=["chr", "start", "end", "bin", "count"])
            index = pd.util.hash_pandas_object(table.drop(columns="count"), index=False).to_numpy(dtype="<u8")
            current = sha256(index.tobytes()).hexdigest()
            if index_digest is None:
                bins = spec["bins"]
                ordered = table["bin"].to_numpy().reshape(-1, bins)
                base = table.iloc[::bins]["bin"].str.rsplit("_", n=1).str[0].to_numpy(dtype=str)
                suffix = np.char.add("_", np.arange(1, bins + 1).astype(str))
                if not np.array_equal(ordered, np.char.add(base[:, None], suffix)):
                    raise ValueError("Some genes have missing or unordered bins")
                chromosome = table.iloc[::bins]["chr"].to_numpy(dtype=str)
                if not (table["chr"].to_numpy().reshape(-1, bins) == chromosome[:, None]).all():
                    raise ValueError("A genomic window spans chromosome names")
                width = spec["width_bp"]
                if not (table["end"].to_numpy() - table["start"].to_numpy() == width).all():
                    raise ValueError("Unexpected count-bin width")
                steps = np.diff(table["start"].to_numpy().reshape(-1, bins), axis=1)
                if not ((steps == width).all(axis=1) | (steps == -width).all(axis=1)).all():
                    raise ValueError("Noncontiguous genomic bins")
                coords = {"ascending": int((steps[:, 0] > 0).sum()), "descending": int((steps[:, 0] < 0).sum())}
                genes = np.array([gene.split(".", maxsplit=1)[0] for gene in base])
                if len(np.unique(genes)) != len(genes):
                    raise ValueError("Version-stripped count keys are not unique")
                index_digest = current
            elif current != index_digest:
                raise ValueError(f"Count window coordinates differ for {mark}")
            count = table["count"].to_numpy(dtype=np.float32).reshape(-1, spec["bins"])
            if not np.isfinite(count).all() or (count < 0).any():
                raise ValueError(f"Counts must be finite and nonnegative for {mark}")
            arrays.append(count)
        with archive.open(source["expression_path"]) as file:
            expression = pd.read_csv(file, sep="\t", usecols=["gene_id", source["cell"]], index_col=False)
    if not expression["gene_id"].str.fullmatch("ENSG[0-9]+").all() or expression["gene_id"].duplicated().any():
        raise ValueError("RNA quantification keys are not unique gene IDs")
    values = expression.set_index("gene_id")[source["cell"]].reindex(genes).to_numpy(dtype=float)
    if np.any(values[np.isfinite(values)] < 0):
        raise ValueError("E047 expression values must be nonnegative")
    autosomal = np.isin(chromosome, [f"chr{i}" for i in range(1, 23)])
    keep = autosomal & np.isfinite(values)
    audit = {"count_rows": len(genes), "expression_rows": len(expression), "count_coordinate_sha256": index_digest,
             "coordinate_direction": coords, "non_autosomal": int((~autosomal).sum()),
             "autosomal_without_expression": int((autosomal & ~np.isfinite(values)).sum()),
             "matched_autosomal": int(keep.sum())}
    return np.stack(arrays, axis=-1)[keep], chromosome[keep], genes[keep], values[keep], audit


def prepare(archive, protocol, spec, out):
    x, chrom, genes, expression, audit = count_windows(archive, spec)
    out.mkdir(parents=True, exist_ok=False)
    folds = []
    for fold, (train, held) in enumerate(GroupKFold(spec["fitting"]["folds"]).split(x, groups=chrom)):
        base = out / f"fold-{fold}"
        private = base / "private"
        private.mkdir(parents=True, mode=0o700)
        cutoff = float(np.median(expression[train]))
        if np.intersect1d(chrom[train], chrom[held]).size:
            raise ValueError("A chromosome appears on both sides")
        for name, rows in (("train", train), ("held", held)):
            panel = {"x": x[rows], "genes": genes[rows], "chrom": chrom[rows]}
            if name == "train":
                panel["y"] = expression[rows] > cutoff
            np.savez(base / f"{name}.npz", **panel)
        np.savez(private / "targets.npz", y=expression[held] > cutoff, genes=genes[held])
        folds.append({
            "fold": fold, "fit_gene_count": len(train), "held_gene_count": len(held), "cutoff_fit_rpkm": cutoff,
            "fit_chromosomes": sorted(set(chrom[train])), "held_chromosomes": sorted(set(chrom[held])),
            "train_sha256": sha(base / "train.npz"), "held_sha256": sha(base / "held.npz"),
            "targets_sha256": sha(private / "targets.npz"),
        })
    write(out / "registration.json", {"protocol_sha256": sha(protocol), "source_sha256": sha(archive),
                                     "data_audit": audit, "folds": folds})


def features(counts, windows, representation):
    values = np.log1p(counts)
    raw = values.reshape(len(counts), -1)
    if representation == "raw":
        return raw
    center = values[:, slice(*windows["center"])]
    inner, outer = (np.concatenate([values[:, slice(*part)] for part in windows[name]], axis=1)
                    for name in ("inner", "outer"))
    return np.column_stack((raw, center.mean(axis=1), inner.mean(axis=1), outer.mean(axis=1)))


def fit(spec, out, record):
    fitting = spec["fitting"]
    if len(fitting["arms"]) != fitting["max_fits_per_fold"]:
        raise ValueError("The fit limit must cover each arm exactly once")
    base = out / f"fold-{record['fold']}"
    with (
        np.load(verify(base / "train.npz", record["train_sha256"]), allow_pickle=False) as train,
        np.load(verify(base / "held.npz", record["held_sha256"]), allow_pickle=False) as held,
    ):
        y, genes = train["y"], held["genes"]
        counts, held_counts = train["x"], held["x"]
        if len(y) != record["fit_gene_count"] or len(genes) != record["held_gene_count"]:
            raise ValueError("Fold sizes differ from the registration")
        predictors = {
            form: (features(counts, spec["windows"], form), features(held_counts, spec["windows"], form))
            for form in ("raw", "summary")
        }
    budget = FitBudget(base / "attempts", fitting["max_fits_per_fold"])
    models, predictions = {}, {}
    with threadpool_limits(limits=fitting["threads"]):
        for arm, recipe in fitting["arms"].items():
            x, held_x = predictors[recipe["features"]]
            learner = recipe["recipe"]
            estimator = (LogisticRegression(**fitting[learner]) if learner == "linear"
                         else HistGradientBoostingClassifier(**fitting[learner]))
            pipeline = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                     estimator)

            def fit_and_export(path):
                pipeline.fit(x, y)
                native = pipeline.predict_proba(held_x)[:, 1]
                joblib.dump({
                    "model": pipeline, "feature_form": recipe["features"], "windows": spec["windows"],
                    "native_predictions_sha256": sha256(native.tobytes()).hexdigest(),
                }, path, compress=3)

            saved = budget.attempt(phase="refit", recipe=arm, fold=record["fold"],
                                   suffix=".joblib", produce=fit_and_export)
            if saved is None:
                raise RuntimeError(f"Failed registered fit: {arm}")
            bundle = joblib.load(saved)
            replay_x = features(held_counts, bundle["windows"], bundle["feature_form"])
            values = bundle["model"].predict_proba(replay_x)[:, 1]
            if not np.isfinite(values).all() or sha256(values.tobytes()).hexdigest() != bundle["native_predictions_sha256"]:
                raise ValueError("The model export does not reproduce the held probabilities")
            predictions[arm] = values
            models[arm] = {"artifact": saved.name, "sha256": sha(saved), "export_check": "exact",
                           "features": x.shape[1]}
    with (base / "predictions.npz").open("xb") as file:
        np.savez(file, genes=genes, **predictions)
    write(base / "prediction-receipt.json", {
        "fold_sha256": digest(record), "predictions_sha256": sha(base / "predictions.npz"),
        "models": models, "fit_budget": budget.summary(), "attempts_sha256": digest(budget.records()),
        "versions": {package: version(package) for package in ("numpy", "pandas", "scikit-learn")},
    })


def aucs(y, predictions):
    if len(np.unique(y)) < 2:
        return {name: None for name in predictions}
    return {name: float(roc_auc_score(y, values)) for name, values in predictions.items()}


def grade(spec, out, registration):
    names = list(spec["fitting"]["arms"])
    by_chromosome, folds, targets = {}, [], []
    pools = {arm: [] for arm in names}
    used = set()
    for record in registration["folds"]:
        base = out / f"fold-{record['fold']}"
        receipt = read(base / "prediction-receipt.json")
        budget = FitBudget(base / "attempts", spec["fitting"]["max_fits_per_fold"])
        if (receipt["fold_sha256"] != digest(record) or set(receipt["models"]) != set(names)
                or receipt["attempts_sha256"] != digest(budget.records())
                or receipt["fit_budget"] != budget.summary() or budget.summary()["refit"]["ok"] != len(names)):
            raise ValueError("Fold, model list or compute receipt changed")
        for model in receipt["models"].values():
            verify(budget.directory / model["artifact"], model["sha256"])
        with (
            np.load(verify(base / "predictions.npz", receipt["predictions_sha256"]), allow_pickle=False) as result,
            np.load(verify(base / "held.npz", record["held_sha256"]), allow_pickle=False) as held,
            np.load(verify(base / "private/targets.npz", record["targets_sha256"]), allow_pickle=False) as truth,
        ):
            if (not np.array_equal(result["genes"], truth["genes"]) or not np.array_equal(held["genes"], truth["genes"])
                    or set(result.files) != {"genes", *names}):
                raise ValueError("Held keys or prediction recipe names differ")
            y, chromosome = truth["y"], held["chrom"]
            labels = set(chromosome)
            if used & labels or labels != set(record["held_chromosomes"]) or labels & set(record["fit_chromosomes"]):
                raise ValueError("A held chromosome was omitted, duplicated or seen in fitting")
            used.update(labels)
            targets.append(y)
            predictions = {arm: result[arm] for arm in names}
        folds.append({"fold": record["fold"], "positives": int(y.sum()), "auc": aucs(y, predictions),
                      "prediction_receipt": receipt})
        for arm, values in predictions.items():
            pools[arm].append(values)
        for group in sorted(labels):
            mask = chromosome == group
            by_chromosome[group] = {
                "rows": int(mask.sum()), "positives": int(y[mask].sum()),
                "auc": aucs(y[mask], {arm: values[mask] for arm, values in predictions.items()}),
            }
    if len(folds) != spec["fitting"]["folds"] or used != {f"chr{i}" for i in range(1, 23)}:
        raise ValueError("The held folds fail to cover the 22 autosomes exactly once")
    supported = [line["auc"] for line in by_chromosome.values() if all(value is not None for value in line["auc"].values())]
    points = np.array([[line[arm] for arm in names] for line in supported])
    rng = np.random.default_rng(spec["bootstrap"]["seed"])
    samples = points[rng.integers(len(points), size=(spec["bootstrap"]["draws"], len(points)))].mean(axis=1)
    contrasts = {}
    for key, (candidate, baseline) in spec["predeclared_contrasts"].items():
        c, b = names.index(candidate), names.index(baseline)
        contrasts[key] = {"gain": float((points[:, c] - points[:, b]).mean()),
                          "paired_interval": np.quantile(samples[:, c] - samples[:, b], [.025, .975]).tolist()}
    return {"case": spec["case"], "evaluation_scope": spec["evaluation_scope"],
            "protocol_sha256": registration["protocol_sha256"], "registration": registration,
            "grader_sha256": sha(Path(__file__)), "scorable_chromosomes": len(supported),
            "macro_chromosome_auc": dict(zip(names, points.mean(axis=0).tolist(), strict=True)),
            "pooled_oof_auc_diagnostic": aucs(np.concatenate(targets),
                                              {arm: np.concatenate(parts) for arm, parts in pools.items()}),
            "by_chromosome": by_chromosome, "folds": folds, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit", "grade"))
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--fold", type=int)
    args = parser.parse_args()
    spec = read(args.protocol)
    if args.phase == "prepare":
        if args.archive is None:
            parser.error("--archive is required during prepare")
        prepare(args.archive, args.protocol, spec, args.output)
        return
    registration = read(args.output / "registration.json")
    if registration["protocol_sha256"] != sha(args.protocol):
        raise ValueError("The C30 protocol changed")
    if args.phase == "fit":
        if args.fold is None or not 0 <= args.fold < len(registration["folds"]):
            parser.error("--fold must be within the registered range")
        fit(spec, args.output, registration["folds"][args.fold])
    else:
        write(args.output / "report.json", grade(spec, args.output, registration))


if __name__ == "__main__":
    main()
