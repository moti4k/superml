"""Download a bounded set of immutable GitHub source files for static indexing."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

from .techniques import COMMIT, GITHUB_REPO, LIMIT

RANK = re.compile(r"^(\d+)(?:st|nd|rd|th)?[ _-]+place\b", re.I)


def github_api(endpoint):
    result = subprocess.run(["gh", "api", endpoint], capture_output=True, check=True, timeout=30)
    return json.loads(result.stdout)


def select_files(tree, spec, max_files):
    candidates = defaultdict(list)
    prefix = PurePosixPath(spec["path_prefix"]) if spec.get("path_prefix") else None
    if prefix and (prefix.is_absolute() or ".." in prefix.parts):
        raise ValueError("A multi-contest repository must use a relative path prefix")
    for item in tree:
        if item.get("type") != "blob" or not 0 < item.get("size", 0) <= LIMIT:
            continue
        path = PurePosixPath(item["path"])
        if prefix and not path.is_relative_to(prefix):
            continue
        if path.suffix not in {".py", ".ipynb"} or any(part.startswith(".") for part in path.parts):
            continue
        if any(part.lower() in {"test", "tests", "vendor", "vendored", "third_party", "external"} for part in path.parts):
            continue
        if item.get("path", "").endswith("__init__.py"):
            continue
        rank_match = RANK.match(path.parts[0])
        rank = spec.get("rank")
        if rank is None and rank_match and spec.get("directory_ranks"):
            rank = int(rank_match[1])
        if rank is not None and not 1 <= rank <= 10:
            continue
        candidates[rank].append(path)
    chosen = []
    for rank, paths in sorted(candidates.items(), key=lambda entry: (entry[0] is None, entry[0])):
        selected = sorted(paths, key=lambda x: (len(x.parts), x.as_posix()))[:max_files]
        chosen.extend((rank, path) for path in selected)
    return chosen


def public_commit(repository):
    """Resolve the current commit of a public repository without cloning it."""
    if not GITHUB_REPO.fullmatch(repository):
        raise ValueError("Malformed GitHub repository reference")
    metadata = github_api(f"repos/{repository}")
    if metadata.get("private") is not False:
        raise ValueError("Expected a public repository")
    commit = github_api(f"repos/{repository}/commits/HEAD")["sha"]
    if not COMMIT.fullmatch(commit):
        raise ValueError("GitHub did not return an immutable commit")
    return commit


def receipt_key(record, commit, path):
    return (record.get("provider", "kaggle"), record["contest"], record["repository"].lower(), commit, path)


def fetch(specs, cache, max_files=4, max_bytes=40 * 1024 * 1024, *, resolve_public_head=False, prior_receipts=()):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    records, failures = [], []
    total_bytes = 0
    captured = defaultdict(list)
    for row in prior_receipts:
        captured[receipt_key(row, row["commit"], row["path"])].append(row)
    for spec in specs:
        repository, commit = spec["repository"], spec.get("commit")
        if not GITHUB_REPO.fullmatch(repository):
            raise ValueError("Malformed GitHub repository reference")
        if commit is None and resolve_public_head:
            try:
                commit = public_commit(repository)
            except (OSError, KeyError, subprocess.SubprocessError, ValueError):
                failures.append({"contest": spec["contest"], "repository": repository, "kind": "head_unavailable"})
                continue
        if not isinstance(commit, str) or not COMMIT.fullmatch(commit):
            raise ValueError(f"Pin a full GitHub commit in {repository}")
        try:
            snapshot = github_api(f"repos/{repository}/git/trees/{commit}?recursive=1")
            if snapshot.get("truncated"):
                raise ValueError("GitHub truncated the repository tree")
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            failures.append({"contest": spec["contest"], "kind": type(error).__name__})
            continue
        blobs = {item["path"]: item["sha"] for item in snapshot["tree"] if item.get("type") == "blob"}
        for rank, path in select_files(snapshot["tree"], spec, max_files):
            previous = captured.get(receipt_key(spec, commit, path.as_posix()), ())
            if any(row.get("rank") == rank and row.get("rank_source") == spec.get("rank_source")
                   and all(claim in row.get("cited_in", ()) for claim in spec.get("cited_in", ()))
                   for row in previous):
                continue
            url = f"https://raw.githubusercontent.com/{repository}/{commit}/{quote(path.as_posix())}"
            name = hashlib.sha256(url.encode()).hexdigest() + path.suffix
            destination = cache / name
            try:
                if destination.exists():
                    with destination.open("rb") as stream:
                        data = stream.read(LIMIT + 1)
                else:
                    with urlopen(url, timeout=12) as response:
                        data = response.read(LIMIT + 1)
                if len(data) > LIMIT:
                    raise ValueError("Source exceeds the file cap")
                if total_bytes + len(data) > max_bytes:
                    failures.append({"kind": "byte_budget", "contest": spec["contest"]})
                    return records, failures
                git_digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
                if git_digest != blobs[path.as_posix()]:
                    raise ValueError("Git blob hash did not match the repository tree")
                if not destination.exists():
                    with NamedTemporaryFile(dir=cache, suffix=".part", delete=False) as stream:
                        staging = Path(stream.name)
                        try:
                            stream.write(data)
                            stream.close()
                            destination.hardlink_to(staging)
                        except FileExistsError:
                            # A parallel collector may already have published this verified blob.
                            pass
                        finally:
                            staging.unlink()
                total_bytes += len(data)
                record = {
                    "provider": spec.get("provider", "kaggle"), "contest": spec["contest"],
                    "repository": repository, "commit": commit, "path": path.as_posix(), "local": name,
                    "sha256": hashlib.sha256(data).hexdigest(), "rank": rank,
                    "rank_source": spec.get("rank_source") if rank is not None else None,
                }
                if spec.get("cited_in"):
                    record["cited_in"] = spec["cited_in"]
                records.append(record)
            except (OSError, ValueError) as error:
                failures.append({"contest": spec["contest"], "path": path.as_posix(),
                                 "kind": type(error).__name__})
    return records, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repositories", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--max-files-per-entry", type=int, default=4)
    parser.add_argument("--resolve-public-head", action="store_true")
    parser.add_argument("--prior-receipts", type=Path, action="append", default=[],
                        help="Skip file receipts already captured at that commit with the same attribution")
    args = parser.parse_args()
    if args.max_files_per_entry < 1:
        parser.error("Provide a positive number of files per entry")
    prior = [row for manifest in args.prior_receipts for row in json.loads(manifest.read_text())]
    records, failures = fetch(json.loads(args.repositories.read_text()), args.cache, args.max_files_per_entry,
                              resolve_public_head=args.resolve_public_head, prior_receipts=prior)
    with args.manifest.open("x", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps({"files": len(records), "failures": failures}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
