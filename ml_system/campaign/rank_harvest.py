"""Collect paced, resumable public leaderboard prefixes for a frozen catalogue."""

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sqlite3

from .blind import digest
from .harvest import KaggleSources, RESTRICTED, SLUG, Throttled


def queue(registration, directory):
    rows = json.loads(registration.read_text())["contests"]
    names = [row["slug"] for row in rows]
    if len(set(names)) != len(names) or any(not SLUG.fullmatch(name) for name in names):
        raise ValueError("Invalid or repeated contest in frozen registration")
    directory.mkdir(parents=True, exist_ok=True)
    return rows, digest(rows)


def collect(registration, directory, request, limit, prioritize=()):
    rows, registration_hash = queue(registration, directory)
    by_slug = {row["slug"]: row for row in rows}
    if set(prioritize) - by_slug.keys():
        raise ValueError("Prioritized contests must be in the frozen registration")
    positions = {slug: idx for idx, slug in enumerate(prioritize)}
    rows.sort(key=lambda row: positions.get(row["slug"], len(positions)))
    with sqlite3.connect(directory / "collection-lock.sqlite3", timeout=0) as lock:
        lock.execute("begin immediate")
        count = 0
        captured = 0
        for row in rows:
            slug = row["slug"]
            if RESTRICTED.search(slug + " " + row["title"]):
                continue
            path = directory / f"{slug}.json"
            if path.exists():
                if json.loads(path.read_bytes())["registration_sha256"] != registration_hash:
                    raise ValueError("The collection directory belongs to another frozen registration")
                continue
            if count == limit:
                break
            try:
                submissions = request(slug)
            except Throttled as error:
                return {"processed": count, "captured": captured, "paused": str(error), "next": slug}
            teams = [{"rank": idx, "team": item.team_name, "team_id": item.team_id, "score": item.score}
                     for idx, item in enumerate(submissions or (), 1)]
            if teams and (len(teams) > 10 or len({item["team_id"] for item in teams}) != len(teams)
                          or any(not item["team"] or not item["score"] or not Decimal(item["score"]).is_finite()
                                 for item in teams)):
                raise ValueError(f"Unexpected leaderboard response for {slug}")
            payload = {"slug": slug, "source": f"https://www.kaggle.com/competitions/{slug}/leaderboard",
                       "scope": "provider_default_after_catalogue_close", "metric": row.get("metric_name"),
                       "at": datetime.now(timezone.utc).isoformat(), "registration_sha256": registration_hash,
                       "status": "captured" if teams else "no_board_response", "teams": teams}
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            temporary.replace(path)
            count += 1
            captured += bool(teams)
    return {"processed": count, "captured": captured, "registered": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--interval", type=float, default=3.0)
    parser.add_argument("--prioritize", action="append", default=[])
    args = parser.parse_args()
    if args.limit < 1 or args.interval < 0.65:
        parser.error("Use a positive collection limit and an interval of at least 0.65 seconds")
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.competitions.types.competition_api_service import ApiGetLeaderboardRequest

    with KaggleApi().build_kaggle_client() as client:
        transport = KaggleSources(client.competitions.competition_api_client, interval=args.interval)

        def fetch(slug):
            query = ApiGetLeaderboardRequest()
            query.competition_name = slug
            query.page_size = 10
            result = transport.request(transport.api.get_leaderboard, query)
            return result.submissions if result else None

        print(json.dumps(collect(args.registration, args.directory, fetch, args.limit, args.prioritize)))


if __name__ == "__main__":
    main()
