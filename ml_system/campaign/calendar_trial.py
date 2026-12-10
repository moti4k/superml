"""Reproduce the registered Bike Sharing calendar ablation from the UCI ZIP."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


def trial(registration, archive):
    with ZipFile(archive) as source, source.open("hour.csv") as stream:
        raw = pd.read_csv(stream)
    series = raw.assign(timestamp=pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h"))
    series = series.set_index("timestamp", verify_integrity=True).sort_index()
    index = series.index
    target = registration["target"]
    controls, calendar = registration["control_features"], registration["candidate_features"]
    features = series[calendar].assign(hour=index.hour, day_of_week=index.dayofweek,
                                       elapsed_days=(index - index.min()).days)
    origins = pd.date_range(registration["origin_start"], periods=registration["origins"],
                            freq=f"{registration['origin_stride_days']}D")
    lag_hours = registration["lags"]
    horizon_hours = registration["horizon_hours"]
    if min(lag_hours) < horizon_hours:
        raise ValueError("Direct forecasting requires every target lag to come from observed history")
    lag_columns = [f"lag_{hours}" for hours in lag_hours]
    paired = []
    summaries = []
    for origin in origins:
        end = origin + timedelta(hours=horizon_hours)
        fit = index[index < origin]
        evaluation = index[(index >= origin) & (index < end)]
        past = series.loc[fit, target]
        window = features.loc[index < end].copy()
        for hours, name in zip(lag_hours, lag_columns, strict=True):
            lookup = window.index - timedelta(hours=hours)
            window[name] = past.reindex(lookup).to_numpy()
        predictions = {}
        for label, inputs in (("control", controls), ("calendar", [*controls, *calendar])):
            columns = inputs + lag_columns
            model = HistGradientBoostingRegressor(**registration["model"])
            with threadpool_limits(limits=1):
                model.fit(window.loc[fit, columns], past)
                predictions[label] = model.predict(window.loc[evaluation, columns])
        actual = series.loc[evaluation, target].to_numpy()
        errors = pd.DataFrame({label: preds - actual for label, preds in predictions.items()})
        errors["holiday"] = series.loc[evaluation, "holiday"].to_numpy().astype(bool)
        paired.append(errors)
        summaries.append({
            "origin": str(origin.date()), "fit_rows": len(fit), "evaluation_rows": len(evaluation),
            "control_mae": float(errors.control.abs().mean()),
            "calendar_mae": float(errors.calendar.abs().mean()),
        })
    errors = pd.concat(paired, ignore_index=True)
    by_fold = np.array([(len(part), (part.calendar.abs() - part.control.abs()).sum()) for part in paired])
    options = registration["bootstrap"]
    rng = np.random.default_rng(options["seed"])
    samples = by_fold[rng.integers(len(by_fold), size=(options["draws"], len(by_fold)))].sum(axis=1)
    interval = np.quantile(samples[:, 1] / samples[:, 0], [0.025, 0.975])
    scores = {}
    for label in ("control", "calendar"):
        residual = errors[label]
        scores[label] = {
            "mae": float(residual.abs().mean()), "rmse": float(np.sqrt((residual**2).mean())),
            "holiday_mae": float(residual[errors.holiday].abs().mean()),
            "nonholiday_mae": float(residual[~errors.holiday].abs().mean()),
        }
    return {
        "evaluation_rows": len(errors), "holiday_hours": int(errors.holiday.sum()), "scores": scores,
        "delta_mae": scores["calendar"]["mae"] - scores["control"]["mae"],
        "paired_95_ci": interval.tolist(), "outside_fit_support": bool(interval[1] < 0),
        "origins": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    protocol = args.registration.read_bytes()
    outcome = trial(json.loads(protocol), args.archive)
    result = {
        "registration_sha256": sha256(protocol).hexdigest(),
        "archive_sha256": sha256(args.archive.read_bytes()).hexdigest(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        **outcome,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
