"""Read the public Meta Kaggle competition catalogue and freeze a recent cohort."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import re
import sqlite3

SOURCE = "https://www.kaggle.com/datasets/kaggle/meta-kaggle"
TIME_FIELDS = ("DeadlineDate", "TeamModelDeadlineDate", "ModelSubmissionDeadlineDate")
REQUIRED = {
    "Id", "Slug", "Title", "HostSegmentTitle", "HasLeaderboard", "FinalLeaderboardHasBeenVerified",
    "TotalTeams", "EvaluationAlgorithmName", "EvaluationAlgorithmIsMax", *TIME_FIELDS,
}


def timestamp(value):
    if not value:
        return None
    return datetime.strptime(value, "%m/%d/%Y %H:%M:%S").replace(tzinfo=timezone.utc)


def number(value):
    return int(value) if value else 0


def read_meta(csv_path):
    """Use catalogue metadata only. Overview, rules and forum text stay outside the index."""
    csv.field_size_limit(16 * 1024 * 1024)
    seen = set()
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED <= set(reader.fieldnames or ()):
            raise ValueError(f"Missing Meta Kaggle fields: {sorted(REQUIRED - set(reader.fieldnames or ()))}")
        for record in reader:
            if None in record or any(record[key] is None for key in REQUIRED):
                raise ValueError("Incomplete competition record; verify the source download")
            slug = record["Slug"]
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", slug):
                continue
            key = slug.casefold()
            if key in seen:
                raise ValueError(f"Duplicate competition slug: {slug}")
            seen.add(key)
            dates = [timestamp(record[field]) for field in TIME_FIELDS if record[field]]
            yield {
                "provider": "kaggle", "id": record["Id"], "slug": slug, "title": record["Title"],
                "url": f"https://www.kaggle.com/competitions/{slug}",
                "category": record["HostSegmentTitle"] or "Unspecified",
                "closed_at": max(dates).isoformat() if dates else None,
                "submission_deadline": timestamp(record["DeadlineDate"]).isoformat() if record["DeadlineDate"] else None,
                "leaderboard": record["HasLeaderboard"] == "True",
                "final_verified": record["FinalLeaderboardHasBeenVerified"] == "True",
                "teams": number(record["TotalTeams"]),
                "metric_metadata": record["EvaluationAlgorithmName"] or None,
                "higher_is_better_metadata": {"True": True, "False": False}.get(record["EvaluationAlgorithmIsMax"]),
            }


def freeze(rows, as_of, size=10, minimum_teams=10, deadline_field="closed_at"):
    """Fix the cohort before checking data availability or looking for author code."""
    if as_of.tzinfo is None or size < 1 or minimum_teams < 1:
        raise ValueError("Use a timezone-aware cutoff and positive cohort bounds")
    if deadline_field not in {"closed_at", "submission_deadline"}:
        raise ValueError("Choose a supported deadline field")
    eligible = [
        row for row in rows
        if row["leaderboard"] and row["final_verified"] and row["teams"] >= minimum_teams
        and row[deadline_field] and datetime.fromisoformat(row[deadline_field]) <= as_of
    ]
    ordered = sorted(eligible, key=lambda row: (row[deadline_field], int(row["id"])), reverse=True)
    if len(ordered) < size:
        raise ValueError(f"Only {len(ordered)} eligible competitions for the requested cohort")
    suite = []
    for position, row in enumerate(ordered[:size], 1):
        suite.append({"case": f"case-{position:02d}", **row})
    return {"as_of": as_of.astimezone(timezone.utc).isoformat(), "selected": suite,
            "eligible_count": len(eligible), "minimum_teams": minimum_teams,
            "deadline_field": deadline_field,
            "rule": "Latest deadline in the chosen field with a verified final leaderboard and minimum team count."}


def index(rows, destination):
    destination = Path(destination)
    with destination.open("xb"):
        pass
    try:
        with sqlite3.connect(destination) as db:
            db.execute("""
                create table competition (provider text, slug text, title text, category text,
                    closed_at text, leaderboard integer, final_verified integer, teams integer,
                    metric_name text, higher_is_better integer, url text,
                    primary key (provider, slug))
            """)
            db.executemany("insert into competition values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                tuple(row[key] for key in ("provider", "slug", "title", "category", "closed_at",
                                           "leaderboard", "final_verified", "teams", "metric_metadata",
                                           "higher_is_better_metadata", "url")) for row in rows
            ))
    except Exception:
        destination.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta_csv", type=Path)
    parser.add_argument("--as-of", required=True, help="ISO timestamp including timezone")
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--deadline-field", choices=("submission_deadline", "closed_at"),
                        default="submission_deadline")
    parser.add_argument("--minimum-teams", type=int, default=10)
    args = parser.parse_args()
    with args.meta_csv.open("rb") as stream:
        sha = file_digest(stream, "sha256").hexdigest()
    rows = list(read_meta(args.meta_csv))
    result = freeze(rows, datetime.fromisoformat(args.as_of), args.size, args.minimum_teams, args.deadline_field)
    result["catalogue"] = {"source": SOURCE, "csv_sha256": sha, "total": len(rows),
                          "by_category": dict(sorted(Counter(row["category"] for row in rows).items()))}
    if args.index:
        index(rows, args.index)
    with args.cohort.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
