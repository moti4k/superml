"""Discover official public catalogues and pinned competition-winning repositories."""

import argparse
from collections import Counter
from configparser import ConfigParser
from datetime import datetime, timezone
import json
from pathlib import Path
from time import sleep
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen

from .blind import digest
from .collect_sources import github_api
from .harvest import RESTRICTED, SLUG
from .techniques import COMMIT, GITHUB_REPO

CODABENCH = "https://www.codabench.org/api/competitions/public/"
DRIVENDATA = "drivendataorg/competition-winners"
PAGE_SIZE = 100


def codabench_snapshot():
    rows = {}
    count = None
    for page in range(1, 101):
        parameters = urlencode({"page": page, "page_size": PAGE_SIZE})
        with urlopen(f"{CODABENCH}?{parameters}", timeout=25) as response:
            data = json.loads(response.read(12 * 1024 * 1024))
        if count is None:
            count = data["count"]
        if data["count"] != count:
            raise RuntimeError("The live catalogue changed size during the snapshot")
        for item in data["results"]:
            key = item["id"]
            if type(key) is not int or key <= 0 or key in rows:
                raise ValueError("Invalid or repeated Codabench competition identifier")
            rows[key] = {
                "provider": "codabench", "id": key, "title": item["title"],
                "url": f"https://www.codabench.org/competitions/{key}/",
                "created_at": item["created_when"], "first_phase_start": item["first_phase_start"],
                "category": item["competition_type"] or "unspecified", "participants": item["participants_count"],
                "submissions": item["submissions_count"],
                "tags": sorted({tag["name"] for tag in (item.get("tags") or [])}),
            }
        if not data["next"]:
            break
        # The API's next URL may use its hosting domain. Reconstruct the request on the public endpoint.
        if parse_qs(urlsplit(data["next"]).query).get("page") != [str(page + 1)]:
            raise ValueError("Unexpected pagination from the public catalogue")
        sleep(.5)
    if len(rows) != count:
        raise ValueError("The Codabench snapshot is incomplete")
    return [rows[key] for key in sorted(rows)]


def drivendata_winners(commit, excluded=()):
    if not COMMIT.fullmatch(commit):
        raise ValueError("Pin the competition winners index to an immutable commit")
    archived = github_api(f"repos/{DRIVENDATA}/git/trees/{commit}")
    gitlinks = {row["path"]: row["sha"] for row in archived["tree"] if row["type"] == "commit"}
    url = f"https://raw.githubusercontent.com/{DRIVENDATA}/{commit}/.gitmodules"
    with urlopen(url, timeout=15) as response:
        modules = ConfigParser(interpolation=None)
        modules.read_string(response.read(256 * 1024).decode())
    specs = []
    seen = set()
    existing = set(excluded)
    for section in modules.sections():
        slug = modules[section]["path"]
        if slug not in gitlinks:
            continue
        if slug in seen:
            raise ValueError(f"Git submodules have a duplicate path: {slug}")
        seen.add(slug)
        remote = urlsplit(modules[section]["url"])
        repo = remote.path.strip("/").removesuffix(".git")
        revision = gitlinks[slug]
        if (slug in existing or not SLUG.fullmatch(slug) or RESTRICTED.search(slug)
                or remote.scheme != "https" or remote.netloc != "github.com"
                or not GITHUB_REPO.fullmatch(repo) or not COMMIT.fullmatch(revision)):
            continue
        specs.append({
            "provider": "drivendata", "contest": slug, "repository": repo, "commit": revision,
            "directory_ranks": True,
            "rank_source": f"https://github.com/{repo}/tree/{revision}",
            "archive_source": f"https://github.com/{DRIVENDATA}/tree/{commit}",
        })
    return sorted(specs, key=lambda spec: spec["contest"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    codabench = commands.add_parser("codabench")
    codabench.add_argument("out", type=Path)
    driven = commands.add_parser("drivendata")
    driven.add_argument("commit")
    driven.add_argument("out", type=Path)
    driven.add_argument("--exclude-manifest", action="append", type=Path, default=[])
    driven.add_argument("--exclude-slug", action="append", default=[])
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new snapshot path")
    if args.command == "codabench":
        rows = codabench_snapshot()
        report = {"source": CODABENCH, "retrieved_at": datetime.now(timezone.utc).isoformat(),
                  "by_category": dict(sorted(Counter(row["category"] for row in rows).items())),
                  "count": len(rows), "records_sha256": digest(rows)}
        artifact = {**report, "records": rows}
    else:
        existing = {row["contest"] for path in args.exclude_manifest for row in json.loads(path.read_text())
                    if row["provider"] == "drivendata"}
        existing.update(args.exclude_slug)
        artifact = drivendata_winners(args.commit, existing)
        report = {"archive_commit": args.commit, "eligible_repositories": len(artifact),
                  "registration_sha256": digest(artifact)}
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(artifact, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
