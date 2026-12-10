"""Index source links and archive annotations in a caller-owned SQLite file."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

SCHEMA = {
    "competitions": (
        "competition_slug text primary key", "competition_title text", "year integer",
        "segment text", "total_teams integer", "competition_url text",
        "task_type text", "modalities text", "metric_name text", "metric_direction text",
    ),
    "solutions": (
        "writeup_id text primary key", "competition_slug text", "year integer",
        "rank integer", "rank_status text", "writeup_url text", "solution_title text",
        "writeup_kind text", "source_type text", "review_status text",
    ),
    "strategies": (
        "strategy_id text primary key", "writeup_id text", "technique_id text",
        "technique_name text", "pipeline_stage text", "usage_status text", "review_status text",
    ),
}
REAL_WRITEUP = "s.writeup_kind in ('solution_writeup', 'partial_solution')"
OFFICIAL = "s.rank_status = 'official_meta_kaggle'"
SOURCE = "https://github.com/TaeyanG4/kaggle-top-solutions-and-strategies"
PIN = "5eed0d0ccb330a4b887c0e0f773f5938265c1458"


def build(directory, database):
    """Import selected fields without storing writeup text or model-written summaries."""
    directory, database = Path(directory), Path(database)
    if database.exists():
        raise FileExistsError(f"Choose a new SQLite destination: {database}")
    # Atomic publication prevents a failed import from leaving a partial index.
    staging = database.with_name(f"{database.name}.building")
    with staging.open("xb"):
        pass
    try:
        with sqlite3.connect(staging) as db:
            db.execute("create table sources (name text primary key, sha256 text)")
            for table, fields in SCHEMA.items():
                filename = directory / f"{table}.csv"
                with filename.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                db.execute("insert into sources values (?, ?)", (filename.name, digest))
                db.execute(f"create table {table} ({','.join(fields)})")
                names = [field.split()[0] for field in fields]
                placeholders = ",".join("?" for _ in fields)
                with filename.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    missing = set(names) - set(reader.fieldnames or [])
                    if missing:
                        raise ValueError(f"{filename.name}: missing {sorted(missing)}")
                    db.executemany(f"insert into {table} values ({placeholders})",
                                   ([row[field] or None for field in names] for row in reader))
            db.execute("create index solution_competition on solutions (competition_slug, rank)")
            db.execute("create index strategy_solution on strategies (writeup_id)")
            db.execute("create index strategy_technique on strategies (technique_id)")
        # Link fails atomically if another importer has already published the destination.
        database.hardlink_to(staging)
    finally:
        staging.unlink()


def coverage(db, since, until):
    result = {"years": {}, "sources": dict(db.execute("select * from sources"))}
    for year in range(since, until + 1):
        competitions = dict(db.execute(
            "select competition_slug, total_teams from competitions where year = ?", (year,)
        ))
        where = f"""from solutions s join competitions c using (competition_slug)
                    where c.year = ? and {REAL_WRITEUP}"""
        count = db.execute(f"select count(*) {where}", (year,)).fetchone()[0]
        top = list(db.execute(f"""select distinct s.competition_slug, s.rank {where}
                          and {OFFICIAL} and s.rank between 1 and 10""", (year,)))
        per_contest = Counter(slug for slug, _ in top)
        top_slots = set(top)
        denominators = {slug: min(10, teams) if isinstance(teams, int) and teams > 0 else 10
                        for slug, teams in competitions.items()}
        result["years"][year] = {
            "competitions": len(competitions),
            "solution_writeups": count,
            "official_top10_slots": len(top),
            "potential_top10_slots": sum(denominators.values()),
            "contests_with_top10": len(per_contest),
            "complete_top10_contests": sum(
                all((slug, rank) in top_slots for rank in range(1, limit + 1))
                for slug, limit in denominators.items()
            ),
        }
    result["total"] = {key: sum(item[key] for item in result["years"].values())
                       for key in next(iter(result["years"].values()), {})}
    where = f"""from strategies t join solutions s using (writeup_id)
                join competitions c using (competition_slug)
                where c.year between ? and ? and {REAL_WRITEUP}
                and {OFFICIAL} and s.rank between 1 and 10"""
    result["official_top10_annotations_by_usage"] = dict(db.execute(
        f"select t.usage_status, count(*) {where} group by t.usage_status", (since, until)))
    return result


def search(db, modality, task, stage, technique, exclude, limit, competition=None, usage=None):
    """Return one card per distinct official rank and technique, with source attribution."""
    db.row_factory = sqlite3.Row
    condition = ["s.rank between 1 and 10", OFFICIAL, REAL_WRITEUP]
    args = []
    for field, term in (("t.pipeline_stage", stage), ("t.technique_id", technique),
                        ("s.competition_slug", competition), ("t.usage_status", usage)):
        if term:
            condition.append(f"{field} = ?")
            args.append(term)
    for field, term in (("modalities", modality), ("task_type", task)):
        if term:
            condition.append(f"exists (select 1 from json_each(coalesce(c.{field}, '[]')) where value = ?)")
            args.append(term)
    for slug in exclude:
        condition.append("s.competition_slug != ?")
        args.append(slug)
    args.append(limit)
    rows = db.execute(f"""with ranked as (
        select s.competition_slug, c.year, s.rank, s.writeup_url, t.technique_id, t.technique_name,
               case when s.rank = 1 then 1 when s.rank <= 5 then 2 else 3 end as band,
               t.pipeline_stage, t.usage_status, t.review_status,
               row_number() over (
                   partition by s.competition_slug, s.rank, t.technique_id, t.usage_status
                   order by s.writeup_id, t.strategy_id) as row_order
        from strategies t join solutions s using (writeup_id)
        join competitions c using (competition_slug)
        where {" and ".join(condition)}
    ), interleaved as (
        select *, row_number() over (
            partition by band order by year desc, rank, competition_slug, technique_id, usage_status
        ) as band_order
        from ranked where row_order = 1
    )
    select competition_slug, year, rank, writeup_url, technique_id, technique_name, pipeline_stage,
           usage_status, review_status from interleaved
    order by band_order, band limit ?""", args)
    return [dict(row) for row in rows]


def survey(db, since, until, modality=None, stage=None, limit=20):
    """Count distinct contest/rank/use observations instead of individual mentions."""
    db.row_factory = sqlite3.Row
    condition = ["c.year between ? and ?", OFFICIAL, REAL_WRITEUP, "s.rank between 1 and 10"]
    args = [since, until]
    if modality:
        condition.append("exists (select 1 from json_each(coalesce(c.modalities, '[]')) where value = ?)")
        args.append(modality)
    if stage:
        condition.append("t.pipeline_stage = ?")
        args.append(stage)
    args.append(limit)
    rows = db.execute(f"""with observations as (
        select distinct c.competition_slug, s.rank, t.technique_id, t.pipeline_stage, t.usage_status
        from strategies t join solutions s using (writeup_id)
        join competitions c using (competition_slug)
        where {" and ".join(condition)}
    )
    select pipeline_stage, technique_id, count(distinct competition_slug) as contests,
           sum(rank = 1 and usage_status = 'final_used') as winner_final_used,
           sum(rank between 2 and 5 and usage_status = 'final_used') as ranks_2_5_final_used,
           sum(rank between 6 and 10 and usage_status = 'final_used') as ranks_6_10_final_used,
           sum(usage_status in ('failed', 'tested_rejected')) as rejected_or_failed
    from observations group by pipeline_stage, technique_id
    order by contests desc, technique_id, pipeline_stage limit ?""", args)
    return [dict(row) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("build")
    ingest.add_argument("directory", type=Path)
    ingest.add_argument("database", type=Path)
    for name in ("coverage", "search", "survey"):
        command = sub.add_parser(name)
        command.add_argument("database", type=Path)
        if name in {"coverage", "survey"}:
            command.add_argument("--since", type=int, default=2016)
            command.add_argument("--until", type=int, default=2025)
        if name == "survey":
            command.add_argument("--modality")
            command.add_argument("--stage")
            command.add_argument("--limit", type=int, default=20)
        if name == "search":
            for field in ("modality", "task", "stage", "technique", "competition", "usage"):
                command.add_argument(f"--{field}")
            command.add_argument("--exclude", action="append", default=[])
            command.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if args.command == "build":
        build(args.directory, args.database)
        return
    if not args.database.is_file():
        parser.error(f"index does not exist: {args.database}")
    if args.command in {"coverage", "survey"} and args.since > args.until:
        parser.error("--since must precede --until")
    if args.command in {"search", "survey"} and args.limit < 1:
        parser.error("--limit must be positive")
    with sqlite3.connect(args.database) as db:
        if args.command == "coverage":
            rows = coverage(db, args.since, args.until)
        elif args.command == "survey":
            rows = survey(db, args.since, args.until, args.modality, args.stage, args.limit)
        else:
            rows = search(db, args.modality, args.task, args.stage, args.technique,
                          args.exclude, args.limit, args.competition, args.usage)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
