"""Collect a fixed historical event-market panel from Kalshi's public REST API."""

import argparse
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo
import json

from ml_system.fit_budget import sha
from ml_system.sealed import read, write


ENDPOINT = "https://external-api.kalshi.com/trade-api/v2/historical/markets"
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()


def schedule(spec):
    first = datetime.fromisoformat(spec["first_day"]).date()
    for delta in range(spec["days"]):
        day = first + timedelta(days=delta)
        for hour in spec["utc_hours"]:
            start = datetime.combine(day, time(hour), tzinfo=timezone.utc)
            close = (start + timedelta(minutes=15)).astimezone(ZoneInfo("America/New_York"))
            ticker = f"KXBTC15M-{close:%y}{MONTHS[close.month - 1]}{close:%d%H%M}-{close:%M}"
            yield ticker, int(start.timestamp())


def get_json(url, path):
    if not path.exists():
        for attempt in range(3):
            sleep(.30)
            try:
                with urlopen(url, timeout=15) as response:
                    response_bytes = response.read(500_001)
                if len(response_bytes) > 500_000:
                    raise ValueError(f"Oversized response for {path.name}")
                json.loads(response_bytes)
                path.write_bytes(response_bytes)
                break
            except HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise
                sleep(2 * (attempt + 1))
            except (TimeoutError, URLError):
                if attempt == 2:
                    raise
                sleep(2 * (attempt + 1))
    return {"file": path.name, "sha256": sha(path), "url": url}


def collect(protocol, output):
    spec = read(protocol)
    output.mkdir(exist_ok=True)
    records = []
    for ticker, start in schedule(spec):
        market_url = f"{ENDPOINT}/{ticker}"
        params = {"start_ts": start + 60, "end_ts": start + 60 * spec["observation_minutes"], "period_interval": 1}
        record = {"ticker": ticker, "start_ts": start}
        try:
            record["market"] = get_json(market_url, output / f"{ticker}-market.json")
            record["candles"] = get_json(f"{market_url}/candlesticks?{urlencode(params)}", output / f"{ticker}-candles.json")
        except HTTPError as exc:
            if exc.code != 404:
                raise
            record["unavailable"] = "HTTP 404"
        records.append(record)
    write(output / "sources.json", {"protocol_sha256": sha(protocol), "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.protocol, args.output)
