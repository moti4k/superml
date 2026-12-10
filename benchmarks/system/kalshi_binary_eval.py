"""Evaluate probability lead times and calibration on a settled Kalshi panel."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from benchmarks.system.kalshi_binary_collection import schedule
from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import check_sealed, prepared, read, write
from ml_system.task import digest_indices


TARGET = "settled_yes"
BASE = ["quote_logit"]
CONTEXT = ["quote_spread", "midpoint_change", "minute_volume_log", "first_mid"]


def load_record(root, record):
    name = record["file"]
    if Path(name).name != name or sha(root / name) != record["sha256"]:
        raise ValueError(f"Market-source SHA256 changed: {name}")
    return read(root / name)


def timestamp(value):
    return datetime.fromisoformat(value).timestamp()


def historical_quotes(items, start, minutes):
    expected = [start + 60 * minute for minute in range(1, minutes + 1)]
    by_time = {item["end_period_ts"]: item for item in items}
    if set(by_time) != set(expected) or len(items) != len(expected):
        return None
    begin, latest = (by_time[key] for key in (expected[0], expected[-1]))
    endpoints = []
    for candle in (begin, latest):
        values = [candle[side]["close"] for side in ("yes_bid", "yes_ask")]
        if any(value is None for value in values):
            return None
        bid, ask = (float(value) for value in values)
        if not 0 <= bid <= ask <= 1:
            return None
        endpoints.append(((bid + ask) / 2, ask - bid))
    volumes = [float(item["volume"]) for item in items]
    if not np.isfinite(volumes).all() or min(volumes) < 0:
        return None
    first, midpoint = (values[0] for values in endpoints)
    return {"midpoint": midpoint, "first_mid": first, "quote_spread": endpoints[-1][1],
            "midpoint_change": midpoint - first, "minute_volume_log": float(np.log1p(sum(volumes)))}


def prepare_panel(protocol, root, output):
    spec = read(protocol)
    eps = spec["probability_clip"]
    if not 0 < eps < .5 or not 1 <= spec["observation_minutes"] < 15 or spec["days"] % 4:
        raise ValueError("Invalid cutoff, probability clip or split calendar")
    manifest = read(root / "sources.json")
    records, scheduled = manifest["records"], list(schedule(spec))
    if (manifest["protocol_sha256"] != sha(protocol)
            or [(row["ticker"], row["start_ts"]) for row in records] != scheduled):
        raise ValueError("The acquired events do not match the preregistered schedule")
    rows, skipped = [], Counter()
    minutes = spec["observation_minutes"]
    for record in records:
        if record.get("unavailable"):
            skipped[record["unavailable"]] += 1
            continue
        ticker, start = record["ticker"], record["start_ts"]
        market = load_record(root, record["market"])["market"]
        candles = load_record(root, record["candles"])
        close = start + 900
        if not (market["ticker"] == ticker == candles["ticker"] and timestamp(market["open_time"]) == start
                and timestamp(market["close_time"]) == close and market["market_type"] == "binary"):
            raise ValueError(f"The market or its trading period changed: {ticker}")
        result = market["result"]
        if result not in {"yes", "no"} or market["status"] != "finalized":
            skipped["no finalized binary settlement"] += 1
            continue
        if not close <= timestamp(market["settlement_ts"]) < start + 14_400:
            raise ValueError(f"Settlement was not observable by the next scheduled decision: {ticker}")
        features = historical_quotes(candles["candlesticks"], start, minutes)
        if features is None:
            skipped["incomplete observation window or invalid quote"] += 1
            continue
        day = datetime.fromtimestamp(start, tz=timezone.utc).date().isoformat()
        rows.append({"utc_day": day, "ticker": ticker, TARGET: int(result == "yes"), **features,
                     "quote_logit": float(logit(np.clip(features["midpoint"], eps, 1 - eps)))})
    frame = pd.DataFrame(rows)
    days = sorted(frame["utc_day"].unique())
    first = datetime.fromisoformat(spec["first_day"]).date()
    if days != [(first + timedelta(days=index)).isoformat() for index in range(spec["days"])]:
        raise ValueError("The fixed evaluation calendar is missing entire days")
    output.mkdir()
    frame.to_csv(output / "panel.csv", index=False)
    contracts = {}
    for variant, columns in (("calibration", BASE), ("context", BASE + CONTEXT)):
        path = output / f"{variant}.json"
        write(path, {
            "task": {"name": f"kalshi-btc15m-{variant}", "target": TARGET, "metric": "log_loss", "split": "time",
                     "time": "utc_day", "features": columns},
            "search": spec["search"],
            "research": {"description": "Calibrate pre-resolution binary market quote probabilities on a time-ordered split",
                         "traits": ["pre-resolution-quotes", "resolved-binary-markets", "time-order"]},
        })
        contracts[variant] = digest(read(path))
    write(output / "prepared.json", {
        "protocol_sha256": sha(protocol), "source_sha256": sha(root / "sources.json"),
        "panel_sha256": sha(output / "panel.csv"), "contracts": contracts,
        "held_days": days[-len(days)//4:], "scheduled": len(scheduled), "rows": len(frame),
        "skipped": dict(skipped), "rows_by_day": frame.groupby("utc_day").size().to_dict(),
    })


def probability_losses(probs, truth, eps=0):
    if (not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any()
            or not np.isin(truth, [0, 1]).all() or len(probs) != len(truth)):
        raise ValueError("Invalid binary probabilities or outcomes")
    p = np.clip(probs, max(eps, np.finfo(float).eps), 1 - max(eps, np.finfo(float).eps))
    put = np.where(truth == 1, p, 1 - p)
    return {"log_loss": -np.log(put), "brier": (probs - truth)**2}


def grade(protocol, data, runs, output):
    spec = read(protocol)
    registration = read(data / "prepared.json")
    panel_file = data / "panel.csv"
    if registration["protocol_sha256"] != sha(protocol) or registration["panel_sha256"] != sha(panel_file):
        raise ValueError("Prepared probability panel has changed")
    panel = pd.read_csv(panel_file)
    result = {}
    for variant, contract_digest in registration["contracts"].items():
        run = runs / variant
        _, frozen = prepared(run)
        receipts = check_sealed(run, frozen)
        prediction_file, outcome_file = run / "sealed/predictions.parquet", run / "private/targets.parquet"
        if (frozen["contract_sha256"] != contract_digest or frozen["source_sha256"] != registration["panel_sha256"]
                or receipts["predictions_sha256"] != sha(prediction_file) or frozen["targets_sha256"] != sha(outcome_file)):
            raise ValueError("Forecasts or targets do not belong to the frozen panel")
        forecasts, truth = pd.read_parquet(prediction_file), pd.read_parquet(outcome_file)
        if list(forecasts) != ["probability_0", "probability_1"]:
            raise ValueError("Expected predictions for the registered binary outcome")
        events = panel.loc[forecasts.index]
        if (not forecasts.index.equals(truth.index)
                or digest_indices(forecasts.index) != frozen["panels"]["holdout"]["ids_sha256"]
                or list(events["utc_day"].unique()) != registration["held_days"]):
            raise ValueError("Forecasts do not match the recorded dates and held events")
        outcomes = truth["target"].to_numpy()
        if not np.array_equal(outcomes, events[TARGET].to_numpy()):
            raise ValueError("Held labels differ from benchmark settlements")
        selection = read(run / "result.json")
        raw = probability_losses(events["midpoint"].to_numpy(), outcomes, spec["probability_clip"])
        scores = probability_losses(forecasts["probability_1"].to_numpy(), outcomes)
        result["market_midpoint"] = {name: float(values.mean()) for name, values in raw.items()}
        result[variant] = {
            **{name: float(values.mean()) for name, values in scores.items()},
            "rows": len(truth), "yes_rate": float(outcomes.mean()),
            "daily_log_loss_delta_vs_midpoint": (pd.Series(scores["log_loss"] - raw["log_loss"], index=events.index)
                                               .groupby(events["utc_day"]).mean().to_dict()),
            "prediction_sha256": receipts["predictions_sha256"],
            "evaluation_sha256": sha(run / "result.json"), "budget": selection["evaluation"]["sealed"]["fit_budget"],
        }
    write(output, {"evaluation": result, "prepared": registration, "evaluator_sha256": sha(Path(__file__)),
                   "scope": "Kalshi 15-minute BTC contracts, held calendar days, probability scores only"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, paths in (("prepare", ("input", "output")), ("grade", ("prepared", "runs", "output"))):
        command = commands.add_parser(action)
        for path in paths:
            command.add_argument(path, type=Path)
        command.set_defaults(function=prepare_panel if action == "prepare" else grade, paths=paths)
    args = parser.parse_args()
    args.function(args.protocol, *(getattr(args, path) for path in args.paths))
