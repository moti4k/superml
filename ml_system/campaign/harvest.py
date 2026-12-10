"""Resume a bounded, stratified harvest of public Kaggle code."""

import argparse
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

from .blind import digest
from .kaggle_sources import REF
from .techniques import LIMIT

SLUG = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")
RESTRICTED = re.compile(
    r"agent.security|prompt.injection|tool.attack|jailbreak|penetration.test|offensive.cyber|"
    r"malware.generation|exploit.generation|bio.weap|bioweap|synthesis.evasion|"
    r"\bctf\b|capture.the.flag|ai.village",
    re.I,
)
PERMANENT = {"covered", "no_notebooks", "no_eligible_source"}


def plan(catalogue, as_of):
    """Cycle through year/category strata. Sort contests by teams within each stratum."""
    if as_of.tzinfo is None:
        raise ValueError("Provide a timezone-aware cutoff")
    if not Path(catalogue).is_file():
        raise FileNotFoundError(catalogue)
    groups = defaultdict(deque)
    excluded = 0
    with sqlite3.connect(catalogue) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            select slug,title,category,closed_at,teams,higher_is_better
            from competition
            where provider='kaggle' and leaderboard=1 and final_verified=1 and teams>=10
            and closed_at <= ?
            order by teams desc, closed_at desc, slug
        """, (as_of.astimezone(timezone.utc).isoformat(),))
        for row in rows:
            if not SLUG.fullmatch(row["slug"]) or RESTRICTED.search(row["slug"] + " " + row["title"]):
                excluded += 1
                continue
            key = row["closed_at"][:4], row["category"]
            groups[key].append({**dict(row), "year": int(key[0])})
    active = deque(sorted(groups, reverse=True))
    selected = []
    while active:
        key = active.popleft()
        selected.append(groups[key].popleft())
        if groups[key]:
            active.append(key)
    return {
        "as_of": as_of.astimezone(timezone.utc).isoformat(), "strategy": "year-category round robin by teams",
        "excluded": excluded, "competition_count": len(selected), "contests": selected,
    }


class Throttled(RuntimeError):
    """The provider requested a slower or later retry."""


class KaggleSources:
    def __init__(self, client, interval):
        self.api = client
        self.interval = interval
        self.ready_at = 0.0
        self.requests = 0

    def request(self, method, request):
        sleep(max(0.0, self.ready_at - monotonic()))
        self.ready_at = monotonic() + self.interval
        self.requests += 1
        try:
            return method(request)
        except Exception as error:
            response = getattr(error, "response", None)
            status = getattr(response, "status_code", None)
            if status in {401, 403, 429}:
                raise Throttled(f"Provider returned HTTP {status}") from None
            if status == 404:
                return None
            if (status and status >= 500) or type(error).__name__ in {"ConnectionError", "ReadTimeout", "Timeout"}:
                raise Throttled(f"Provider request unavailable: {status or type(error).__name__}") from None
            raise

    def list(self, slug, size):
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest, KernelsListSortType

        request = ApiListKernelsRequest()
        request.competition = slug
        request.page_size = size
        request.language = "python"
        request.sort_by = KernelsListSortType.VOTE_COUNT
        response = self.request(self.api.list_kernels, request)
        return list(response.kernels or ()) if response else []

    def get(self, ref):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

        request = ApiGetKernelRequest()
        request.user_name, request.kernel_slug = ref.split("/", 1)
        return self.request(self.api.get_kernel, request)


def capture(response, slug, cache):
    if not response or response.metadata.is_private:
        return None
    metadata = response.metadata
    if slug not in (metadata.competition_data_sources or ()) or metadata.language.lower() != "python":
        return None
    ref = metadata.ref
    if not isinstance(ref, str) or not REF.fullmatch(ref) or ref.count("/") != 1:
        return None
    code_type = {"notebook": ".ipynb", "script": ".py"}.get(response.blob.kernel_type.lower())
    if not code_type or not isinstance(response.blob.source, str):
        return None
    data = response.blob.source.encode()
    if not data or len(data) > LIMIT:
        return None
    checksum = sha256(data).hexdigest()
    filename = checksum + code_type
    destination = cache / filename
    if not destination.exists():
        with NamedTemporaryFile(dir=cache, suffix=".part", delete=False) as stream:
            stream.write(data)
            staging = Path(stream.name)
        try:
            destination.hardlink_to(staging)
        except FileExistsError:
            pass
        finally:
            staging.unlink()
    if sha256(destination.read_bytes()).hexdigest() != checksum:
        raise ValueError("The cached source byte digest changed")
    parents = sorted({item for item in (metadata.kernel_data_sources or ())
                      if isinstance(item, str) and REF.fullmatch(item) and item.lower() != ref.lower()})
    return {"provider": "kaggle", "contest": slug, "source_type": "kaggle-notebook",
            "repository": ref, "commit": checksum, "path": ref.split("/")[-1] + code_type,
            "local": filename, "sha256": checksum, "notebook_version": metadata.current_version_number,
            "rank": None, "votes": metadata.total_votes, "kernel_id": metadata.id, "parents": parents}


@contextmanager
def ledger(path, registration, per_contest):
    with sqlite3.connect(path) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            pragma foreign_keys=on;
            create table if not exists config (key text primary key, value text not null);
            create table if not exists contest (slug text primary key, status text not null, requests integer not null);
            create table if not exists source (
                slug text references contest(slug), ref text not null, digest text not null, receipt text not null,
                primary key (slug, ref), unique (slug, digest)
            );
        """)
        settings = {"registration_sha256": digest(registration), "per_contest": str(per_contest)}
        previous = dict(db.execute("select key,value from config"))
        if previous and previous != settings:
            raise ValueError("Use the registration and source limit originally recorded with this ledger")
        db.executemany("insert or ignore into config values (?,?)", settings.items())
        db.commit()
        yield db


def snapshot(directory, registration):
    """Take a consistent, read-only view of committed work during an active harvest."""
    location = (directory / "harvest.sqlite3").resolve()
    with sqlite3.connect(location.as_uri() + "?mode=ro", uri=True) as db:
        db.execute("begin")
        settings = dict(db.execute("select key,value from config"))
        fingerprint = digest(registration)
        if settings.get("registration_sha256") != fingerprint:
            raise ValueError("The ledger and registration differ")
        manifests = [json.loads(row[0]) for row in db.execute("select receipt from source order by slug,ref")]
        statuses = dict(db.execute("select status,count(*) from contest group by status"))
        requests = db.execute("select coalesce(sum(requests),0) from contest").fetchone()[0]
    return manifests, {"registration_sha256": fingerprint, "planned_contests": registration["competition_count"],
                       "statuses": statuses, "sources": len(manifests), "requests": requests,
                       "captured_at": datetime.now(timezone.utc).isoformat()}


def collect(registration, directory, source, limit, per_contest):
    directory.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(directory / "run-lock.sqlite3", timeout=0) as lock:
        try:
            lock.execute("begin immediate")
        except sqlite3.OperationalError as error:
            if "locked" not in str(error).lower():
                raise
            raise RuntimeError("The harvest ledger already has an active writer") from None
        return _collect(registration, directory, source, limit, per_contest)


def _collect(registration, directory, source, limit, per_contest):
    cache = directory / "code-cache"
    cache.mkdir(exist_ok=True)
    examined, throttled = 0, None
    with ledger(directory / "harvest.sqlite3", registration, per_contest) as db:
        done = {row["slug"] for row in db.execute("select slug,status from contest") if row["status"] in PERMANENT}
        for entry in registration["contests"]:
            if examined >= limit:
                break
            slug = entry["slug"]
            if slug in done:
                continue
            if not SLUG.fullmatch(slug) or RESTRICTED.search(slug + " " + entry.get("title", "")):
                raise ValueError("Registration contains a contest outside the collection scope")
            initial = source.requests
            rows = []
            try:
                listed = source.list(slug, min(12, 4 * per_contest + 2))
                owners, keys = set(), set()
                for candidate in listed:
                    if len(rows) >= per_contest:
                        break
                    ref = candidate.ref
                    if not isinstance(ref, str) or not REF.fullmatch(ref) or ref.count("/") != 1:
                        continue
                    owner = ref.split("/")[0].lower()
                    if owner in owners:
                        continue
                    receipt = capture(source.get(ref), slug, cache)
                    if receipt and receipt["sha256"] not in keys and receipt["repository"].lower() == ref.lower():
                        keys.add(receipt["sha256"])
                        owners.add(owner)
                        rows.append(receipt)
                status = "covered" if rows else ("no_eligible_source" if listed else "no_notebooks")
            except Throttled as error:
                status, throttled = "retryable", str(error)
            requests = source.requests - initial
            with db:
                db.execute(
                    "insert into contest values (?,?,?) on conflict(slug) do update "
                    "set status=excluded.status, requests=contest.requests+excluded.requests",
                    (slug, status, requests),
                )
                db.executemany("insert or ignore into source values (?,?,?,?)", (
                    (slug, row["repository"].lower(), row["sha256"], json.dumps(row)) for row in rows
                ))
            examined += 1
            if examined % 50 == 0:
                print(f"Checked {examined} contests in this batch.", flush=True)
            if throttled:
                break
        manifests = [json.loads(row[0]) for row in db.execute("select receipt from source order by slug,ref")]
        rows = dict(db.execute("select status,count(*) from contest group by status"))
        total_requests = db.execute("select coalesce(sum(requests),0) from contest").fetchone()[0]
    report = {"statuses": rows, "planned_contests": registration["competition_count"], "sources": len(manifests),
              "requests": total_requests, "final_status": "provider_wait" if throttled else "batch_finished",
              "provider_status": throttled}
    for path, data in ((directory / "sources.json", manifests), (directory / "report.json", report)):
        staging = path.with_suffix(".tmp")
        staging.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        staging.replace(path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("plan")
    new.add_argument("catalogue", type=Path)
    new.add_argument("out", type=Path)
    new.add_argument("--as-of", required=True)
    run = commands.add_parser("run")
    run.add_argument("registration", type=Path)
    run.add_argument("directory", type=Path)
    run.add_argument("--limit", type=int, default=120)
    run.add_argument("--per-contest", type=int, default=1)
    run.add_argument("--interval", type=float, default=.65)
    review = commands.add_parser("snapshot")
    review.add_argument("registration", type=Path)
    review.add_argument("directory", type=Path)
    review.add_argument("--sources", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        result = plan(args.catalogue, datetime.fromisoformat(args.as_of))
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)
            file.write("\n")
        print(result["competition_count"])
        return
    if args.command == "snapshot":
        sources, status = snapshot(args.directory, json.loads(args.registration.read_text()))
        if args.sources:
            with args.sources.open("x", encoding="utf-8") as file:
                json.dump(sources, file, ensure_ascii=False, indent=2)
                file.write("\n")
        print(json.dumps(status, indent=2))
        return
    if args.limit < 1 or not 1 <= args.per_contest <= 4 or args.interval < .3:
        parser.error("Provide a positive batch size, one to four sources per contest, and a paced interval")
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    with api.build_kaggle_client() as client:
        result = collect(json.loads(args.registration.read_text()), args.directory,
                         KaggleSources(client.kernels.kernels_api_client, args.interval), args.limit, args.per_contest)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
