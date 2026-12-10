"""Controlled nonlinear additive challenger for a frozen boosting/logistic blend."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from ml_system.runner import event, write_json
from ml_system.task import Task, digest_indices, feature_frame, make_splits

from .blind import digest
from .tabular_search import BASE, LINEAR, MIN_GAIN, cap_fit, configure_frame, fit_predict, read_table


def additive(fit, y, valid, seed):
    numeric = list(fit.select_dtypes(include=np.number).columns)
    categorical = list(fit.select_dtypes(exclude=np.number).columns)
    spline_columns = []
    for col in numeric:
        values = fit[col].dropna()
        if values.nunique() >= 16 and (np.diff(np.quantile(values, np.linspace(0, 1, 6))) > 0).all():
            spline_columns.append(col)
    branches = [
        ("raw", make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                              StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value="__missing__",
                                                     keep_empty_features=True),
                                      OneHotEncoder(handle_unknown="ignore")), categorical),
    ]
    if spline_columns:
        branches.append(("splines", make_pipeline(
            SimpleImputer(strategy="median"),
            SplineTransformer(n_knots=6, degree=3, knots="quantile", include_bias=False, sparse_output=True)
        ), spline_columns))
    model = make_pipeline(ColumnTransformer(branches, sparse_threshold=1.0),
                          LogisticRegression(C=1, max_iter=1000, random_state=seed))
    return model.fit(fit, y).predict_proba(valid)[:, 1], spline_columns


def run(archive, parent, output, threads):
    from sklearn.metrics import roc_auc_score

    parent, output = Path(parent), Path(output)
    old = json.loads((parent / "registration.json").read_text())
    frozen = json.loads((parent / "frozen.json").read_text())
    if frozen["registration_sha256"] != digest(old) or frozen["selected"] != {"base": .75, "logistic": .25}:
        raise ValueError("This controlled challenger requires the frozen 75/25 boosting and logistic recipe")
    spec, seed = old["task"], old["seed"]
    with Path(archive).open("rb") as file:
        archive_sha = file_digest(file, "sha256").hexdigest()
    if archive_sha != old["archive_sha256"]:
        raise ValueError("Source archive differs from the control")
    frame, task, x = configure_frame(read_table(archive, spec["train_file"]), spec)
    y = (frame[task.target].to_numpy() == sorted(frame[task.target].unique())[1]).astype(np.int8)
    dev, hold, cv = make_splits(frame, task, seed, folds=3)
    fit_folds = [cap_fit(rows, y, old["fit_row_cap"], seed + fold) for fold, (rows, _) in enumerate(cv)]
    if digest_indices(hold) != old["holdout_sha256"] or any(
        old["folds"][fold]["fit"] != digest_indices(fit) or old["folds"][fold]["valid"] != digest_indices(valid)
        for fold, (fit, (_, valid)) in enumerate(zip(fit_folds, cv, strict=True))
    ):
        raise ValueError("Folds differ from the control")
    output.mkdir(parents=True, exist_ok=False)
    registration = {"parent": digest(old), "frozen_control": digest(frozen), "model": "six-knot cubic splines",
                    "holdout_sha256": digest_indices(hold), "fold_fit_row_cap": old["fit_row_cap"],
                    "decision": {"minimum_gain": MIN_GAIN, "minimum_winning_folds": 2}}
    write_json(output / "registration.json", registration)
    trace = output / "events.jsonl"
    raw_pieces, spline_pieces, solo_pieces = [], [], []
    y_oof = np.concatenate([y[valid] for _, valid in cv])
    with threadpool_limits(limits=threads):
        for fold, (fit, (_, valid)) in enumerate(zip(fit_folds, cv, strict=True)):
            started = perf_counter()
            train, test = x.iloc[fit], x.iloc[valid]
            tree = fit_predict(task, BASE, x, train, y[fit], test, spec, seed + fold, threads)
            raw = fit_predict(task, LINEAR, x, train, y[fit], test, spec, seed + fold, threads)
            extended, columns = additive(train, y[fit], test, seed + fold)
            raw_pieces.append(.75 * tree + .25 * raw)
            spline_pieces.append(.75 * tree + .25 * extended)
            solo_pieces.append(extended)
            event(trace, phase="development_measured", fold=fold, spline_columns=columns,
                  seconds=round(perf_counter() - started, 3),
                  raw_auc=float(roc_auc_score(y[valid], raw_pieces[-1])),
                  spline_auc=float(roc_auc_score(y[valid], spline_pieces[-1])))
        control_auc = float(roc_auc_score(y_oof, np.concatenate(raw_pieces)))
        challenger_auc = float(roc_auc_score(y_oof, np.concatenate(spline_pieces)))
        solo_auc = float(roc_auc_score(y_oof, np.concatenate(solo_pieces)))
        wins = sum(roc_auc_score(y[valid], challenger) > roc_auc_score(y[valid], control)
                   for (_, valid), challenger, control in zip(cv, spline_pieces, raw_pieces, strict=True))
        selected = challenger_auc - control_auc > MIN_GAIN and wins >= 2
        write_json(output / "frozen.json", {"spline_selected": selected, "development_control_auc": control_auc,
                                            "development_challenger_auc": challenger_auc})
        train, test = x.iloc[dev], x.iloc[hold]
        tree = fit_predict(task, BASE, x, train, y[dev], test, spec, seed, threads)
        raw = fit_predict(task, LINEAR, x, train, y[dev], test, spec, seed, threads)
        extended, columns = additive(train, y[dev], test, seed)
        result = {"task": spec["name"], "evidence": spec["evidence"], "metric": "roc_auc", "seed": seed,
                  "holdout_rows": len(hold), "holdout_fit_rows": len(dev), "spline_selected": selected,
                  "development_control_auc": control_auc, "development_challenger_auc": challenger_auc,
                  "development_spline_only_auc": solo_auc, "development_winning_folds": wins,
                  "holdout_control_auc": float(roc_auc_score(y[hold], .75 * tree + .25 * raw)),
                  "holdout_challenger_auc": float(roc_auc_score(y[hold], .75 * tree + .25 * extended)),
                  "holdout_spline_only_auc": float(roc_auc_score(y[hold], extended)), "spline_columns": columns}
        if selected:
            test = read_table(archive, spec["test_file"])
            sample = read_table(archive, spec["sample_file"])
            id_column = spec["submission_id"]
            if list(sample.columns) != [id_column, spec["target"]] or not np.array_equal(test[id_column], sample[id_column]):
                raise ValueError("Sample submission order differs")
            inference = feature_frame(test, Task(task.name, task.target, "auc", "iid",
                                                 features=tuple(x.columns), categorical=task.categorical))
            tree = fit_predict(task, BASE, x, x, y, inference, spec, seed, threads)
            spline, _ = additive(x, y, inference, seed)
            predictions = .75 * tree + .25 * spline
            if not np.isfinite(predictions).all():
                raise ValueError("Non-finite test predictions")
            sample[spec["target"]] = predictions
            path = output / "submission.csv"
            sample.to_csv(path, index=False)
            with path.open("rb") as file:
                checksum = file_digest(file, "sha256").hexdigest()
            result["local_prediction_artifact"] = {"rows": len(sample), "sha256": checksum, "fit_rows": len(x)}
    write_json(output / "report.json", result)
    event(trace, phase="complete", report_sha256=digest(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Provide a positive CPU thread count")
    print(json.dumps(run(args.archive, args.parent, args.output, args.threads), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
