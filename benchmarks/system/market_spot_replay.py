"""Prepare and independently grade a causal spot-market bar replay."""

import argparse
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import check_sealed, prepared, read, write
from ml_system.task import digest_indices


SECOND_US = 1_000_000
DAY_SECONDS = 86_400
TARGET = "return_bps"
COLUMNS = ["open_us", "open", "high", "low", "close", "volume", "close_us",
           "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "unused"]


def load_day(path, day):
    with ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != 1 or members[0].filename != path.stem + ".csv" or members[0].file_size > 32_000_000:
            raise ValueError(f"Unexpected candle archive layout: {path.name}")
        with archive.open(members[0]) as stream:
            bars = pd.read_csv(stream, names=COLUMNS, header=None)
    start = int(pd.Timestamp(day, tz="UTC").timestamp())
    opened = (start + np.arange(DAY_SECONDS, dtype=np.int64)) * SECOND_US
    if not (np.array_equal(bars["open_us"], opened)
            and np.array_equal(bars["close_us"], opened + SECOND_US - 1)):
        raise ValueError(f"Missing, out-of-order or incompatible one-second bars on {day}")
    price = bars[["open", "high", "low", "close"]].to_numpy(dtype=float)
    flow = bars[["volume", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]].to_numpy(dtype=float)
    if (not np.isfinite(price).all() or (price <= 0).any() or not np.isfinite(flow).all() or (flow < 0).any()
            or (flow[:, 4] > flow[:, 1] + 1e-6).any() or ((flow[:, 1] > 0) != (flow[:, 2] > 0)).any()):
        raise ValueError(f"Invalid price or trade-flow values on {day}")
    return bars


def past_features(bars, windows):
    log_close = np.log(bars["close"])
    delta = log_close.diff().fillna(0) * 10_000
    price, flow = {}, {}
    for window in windows:
        price[f"ret_{window}"] = log_close.diff(window) * 10_000
        price[f"volatility_{window}"] = delta.rolling(window).std(ddof=0)
        low = bars["low"].rolling(window).min()
        high = bars["high"].rolling(window).max()
        price[f"range_{window}"] = np.log(high / low) * 10_000
        quote = bars["quote_volume"].rolling(window).sum()
        buys = bars["taker_buy_quote"].rolling(window).sum()
        flow[f"buy_imbalance_{window}"] = 2 * buys.div(quote.where(quote > 0)).fillna(.5) - 1
        flow[f"log_turnover_{window}"] = np.log1p(quote)
        flow[f"log_trades_{window}"] = np.log1p(bars["trades"].rolling(window).sum())
    return pd.DataFrame(price), pd.DataFrame(flow)


def first_print(active, start, max_wait):
    positions = np.searchsorted(active, start)
    found = active[np.minimum(positions, len(active) - 1)]
    return np.where((positions < len(active)) & (found <= start + max_wait), found, -1)


def execution_marks(bars, decision_rows, spec):
    active = np.flatnonzero(bars["trades"].to_numpy() > 0)
    if not len(active):
        raise ValueError("No observed trades in a complete day")
    values = bars["open"].to_numpy()
    marks = {}
    for delay in spec["execution_delay_seconds"]:
        start = decision_rows + 1 + delay
        entry = first_print(active, start, spec["max_entry_wait_seconds"])
        end = entry + spec["horizon_seconds"]
        exit_ = first_print(active, end, spec["max_exit_wait_seconds"])
        priced = (entry >= 0) & (exit_ >= 0)
        marks[f"entry_{delay}"] = entry >= 0
        marks[f"move_{delay}"] = np.where(priced, np.log(values[exit_] / values[entry]) * 10_000, np.nan)
    return pd.DataFrame(marks)


def make_day(bars, day, spec):
    windows = spec["window_seconds"]
    stride, horizon = spec["stride_seconds"], spec["horizon_seconds"]
    maximum = max(spec["execution_delay_seconds"]) + horizon + spec["max_entry_wait_seconds"] + spec["max_exit_wait_seconds"]
    if maximum >= stride:
        raise ValueError("Potential execution reaches the next scheduled opportunity")
    candidates = np.arange(stride - 1, len(bars) - maximum - 1, stride)
    decisions = candidates[candidates >= max(windows)]
    price, flow = past_features(bars, windows)
    values = bars["open"].to_numpy()
    target = np.log(values[decisions + 1 + horizon] / values[decisions + 1]) * 10_000
    feature_rows = pd.concat([price, flow], axis=1).iloc[decisions].reset_index(drop=True)
    split = feature_rows.assign(utc_day=day.isoformat(), return_bps=target)
    execution = execution_marks(bars, decisions, spec).assign(
        utc_day=day.isoformat(), decision_us=bars["close_us"].iloc[decisions].to_numpy() + 1)
    return split, execution, list(price), list(flow)


def prepare(spec_path, sources_path, archive_root, output):
    spec = read(spec_path)
    sources = read(sources_path)["archives"]
    first = date.fromisoformat(spec["first_day"])
    dates = [first + timedelta(days=index) for index in range(spec["days"])]
    expected = {f"{asset}-1s-{day}.zip" for asset in spec["assets"] for day in dates}
    if set(sources) != expected or len(dates) < 16 or len(dates) % 4:
        raise ValueError("Source coverage or full-day split is inconsistent with the protocol")
    output.mkdir()
    panels = {}
    for asset in spec["assets"]:
        rows, marks = [], []
        for day in dates:
            name = f"{asset}-1s-{day}.zip"
            archive = archive_root / name
            if sha(archive) != sources[name]["sha256"]:
                raise ValueError(f"Source bytes changed: {name}")
            features, outcomes, price, flow = make_day(load_day(archive, day), day, spec)
            rows.append(features)
            marks.append(outcomes)
        frame = pd.concat(rows, ignore_index=True)
        csv, fills = output / f"{asset}.csv", output / f"{asset}-marks.parquet"
        frame.to_csv(csv, index=False)
        pd.concat(marks, ignore_index=True).to_parquet(fills)
        contracts = {}
        for variant, columns in (("price", price), ("trade-flow", price + flow)):
            path = output / f"{asset}-{variant}.json"
            write(path, {
                "task": {"name": f"{asset.lower()}-{variant}", "target": TARGET, "metric": "rmse",
                         "split": "time", "time": "utc_day", "features": columns},
                "search": spec["search"],
                "research": {"description": "Time-series prediction of short-horizon crypto spot returns and trade flow",
                             "traits": ["ordered-window-input", "time-order", "trade-prints", "lagged-cost-replay"]},
            })
            contracts[variant] = digest(read(path))
        panels[asset] = {"csv_sha256": sha(csv), "execution_marks_sha256": sha(fills),
                         "contracts": contracts, "rows": len(frame),
                         "held_days": [day.isoformat() for day in dates[-len(dates)//4:]]}
    write(output / "prepared.json", {"protocol_sha256": sha(spec_path), "sources_sha256": sha(sources_path),
                                     "panels": panels, "preparer_sha256": sha(Path(__file__))})


def simulated(positions, entered, moves, cost):
    filled = positions & entered
    resolved = filled & np.isfinite(moves)
    net = moves[resolved] - 2 * cost
    unresolved = int(filled.sum() - resolved.sum())
    return {"signals": int(positions.sum()), "entry_proxy": int(filled.sum()),
            "round_trips": int(resolved.sum()), "unpriced_exits": unresolved,
            "gross_bps_per_round_trip": float(moves[resolved].mean()) if len(net) else None,
            "net_bps_per_resolved_round_trip": float(net.mean()) if len(net) else None,
            "net_bps_per_opportunity": float(net.sum() / len(positions)) if not unresolved else None}


def scenarios(prediction, marks, spec):
    return [
        {"delay_seconds": delay, "one_way_cost_bps": cost, "threshold_bps": threshold,
         **simulated(prediction > threshold, marks[f"entry_{delay}"].to_numpy(), marks[f"move_{delay}"].to_numpy(), cost)}
        for delay in spec["execution_delay_seconds"] for threshold in spec["threshold_bps"]
        for cost in spec["one_way_cost_bps"]
    ]


def grade(spec_path, data, runs, output):
    spec = read(spec_path)
    bundle = read(data / "prepared.json")
    if bundle["protocol_sha256"] != sha(spec_path) or bundle["preparer_sha256"] != sha(Path(__file__)):
        raise ValueError("The prepared bundle was built using other assumptions or code")
    panels = {}
    for asset, registration in bundle["panels"].items():
        variants = {}
        marks_file = data / f"{asset}-marks.parquet"
        if sha(marks_file) != registration["execution_marks_sha256"]:
            raise ValueError("Execution mark digest changed")
        marks = pd.read_parquet(marks_file)
        control = None
        for variant, contract_digest in registration["contracts"].items():
            run = runs / f"{asset}-{variant}"
            _, frozen = prepared(run)
            receipt = check_sealed(run, frozen)
            result = read(run / "result.json")
            model_file = run / "sealed/predictions.parquet"
            private = run / "private/targets.parquet"
            if (frozen["contract_sha256"] != contract_digest or frozen["source_sha256"] != registration["csv_sha256"]
                    or frozen["targets_sha256"] != sha(private) or receipt["predictions_sha256"] != sha(model_file)):
                raise ValueError("Market predictions, targets and source are not linked to the frozen run")
            predictions, truth = pd.read_parquet(model_file), pd.read_parquet(private)
            panel = marks.loc[predictions.index]
            if (not predictions.index.equals(truth.index)
                    or digest_indices(predictions.index) != frozen["panels"]["holdout"]["ids_sha256"]
                    or list(panel["utc_day"].unique()) != registration["held_days"]):
                raise ValueError("The simulation and forecast score address different held rows")
            error = predictions[TARGET] - truth["target"]
            selected = predictions[TARGET].to_numpy()
            if variant == "price":
                control = error
            deltas = (error**2 - control**2).groupby(panel["utc_day"]).mean()
            variants[variant] = {
                "forecast_rmse_bps": float(np.sqrt(np.mean(error**2))),
                "zero_forecast_rmse_bps": float(np.sqrt(np.mean(truth["target"]**2))),
                "daily_mse_delta_vs_price": {day: float(value) for day, value in deltas.items()},
                "held_rows": len(truth), "budget": result["evaluation"]["sealed"]["fit_budget"],
                "prediction_sha256": sha(model_file), "evaluation_sha256": sha(run / "result.json"),
                "phase_wall_seconds": result["phase_wall_seconds"],
                "execution": scenarios(selected, panel, spec),
            }
        panels[asset] = variants
    write(output, {"schema": 1, "panels": panels, "protocol_sha256": sha(spec_path),
                   "prepared_sha256": sha(data / "prepared.json"), "evaluator_sha256": sha(Path(__file__)),
                   "scope": spec["scope"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, paths in (("prepare", ("sources", "archives", "output")), ("grade", ("prepared", "runs", "output"))):
        command = commands.add_parser(action)
        for path in paths:
            command.add_argument(path, type=Path)
        command.set_defaults(function=prepare if action == "prepare" else grade, paths=paths)
    args = parser.parse_args()
    args.function(args.protocol, *(getattr(args, path) for path in args.paths))
