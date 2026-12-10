"""Freeze an external file-localization panel at exact repository revisions."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
import tarfile
from time import sleep
from urllib.request import urlopen

from ml_system.fit_budget import sha
from ml_system.sealed import read, write


COMMIT = re.compile(r"[a-f0-9]{40}")
REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
SECURITY_ISSUE = re.compile(
    r"\b(?:security|vulnerabilit\w*|cve-\d+|exploit\w*|injection|authentication|"
    r"authorization|sandbox escape|path traversal|remote code execution)\b", re.I
)
DIFF_PATH = re.compile(r"^diff --git a/(\S+) b/(\S+)$", re.M)


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Content digest differs from the registration: {path.name}")
    return path


def source_path(name):
    p = PurePosixPath(name)
    return (p.suffix == ".py" and p.parts and not p.is_absolute() and ".." not in p.parts
            and all(part not in {"tests", "test", "testing", "benchmarks", "examples"} for part in p.parts[:-1])
            and p.name != "conftest.py" and not p.name.startswith("test_") and not p.name.endswith("_test.py"))


def edit_paths(diff):
    changes = DIFF_PATH.findall(diff)
    if diff.count("diff --git ") != len(changes):
        return []
    if re.search(r"^(?:new|deleted) file mode", diff, re.M):
        return []
    return sorted({after for before, after in changes if before == after and source_path(after)})


def panel(spec, parquet):
    import pyarrow.parquet as pq

    source = spec["source"]
    source_columns = ["instance_id", "repo", "base_commit", "problem_statement", "patch"]
    rows = pq.read_table(verify(parquet, source["sha256"]), columns=source_columns).to_pylist()
    if len(rows) != source["rows"] or len({row["instance_id"] for row in rows}) != len(rows):
        raise ValueError("The source rows differ from the frozen Verified dataset")
    considered, excluded = defaultdict(list), Counter()
    for row in rows:
        repo, revision, query = row["repo"], row["base_commit"], row["problem_statement"]
        if repo not in source["repositories"]:
            excluded["other_repository"] += 1
            continue
        if spec["panel"]["exclude_security_related"] and SECURITY_ISSUE.search(query):
            excluded["security_related_description"] += 1
            continue
        paths = edit_paths(row["patch"])
        if not paths or not query.strip() or not COMMIT.fullmatch(revision):
            excluded["no_eligible_existing_python_edits"] += 1
            continue
        identifier = row["instance_id"]
        key = sha256(f'{spec["panel"]["selection_salt"]}\0{identifier}'.encode()).hexdigest()
        considered[repo].append((key, identifier, revision, query, paths))
    inputs, truth = [], {}
    for repo in source["repositories"]:
        eligible = sorted(considered[repo])[:spec["panel"]["max_tasks_per_repository"]]
        if not eligible:
            raise ValueError(f"No usable public issues in {repo}")
        for _, identifier, revision, query, paths in eligible:
            inputs.append({"id": identifier, "repo": repo, "revision": revision, "query": query})
            truth[identifier] = paths
    if len(inputs) > spec["context"]["max_cases"]:
        raise ValueError("Task count exceeds the registered budget")
    return inputs, truth, dict(excluded), {repo: len(rows) for repo, rows in considered.items()}


def snapshot_name(repo, revision):
    if not REPOSITORY.fullmatch(repo) or not COMMIT.fullmatch(revision) or ".." in repo:
        raise ValueError("Expected an explicit upstream repository and full commit")
    return f'{repo.replace("/", "--")}-{revision}.tar.gz'


def fetch_snapshot(repo, revision, directory, byte_limit):
    name = snapshot_name(repo, revision)
    archive = directory / name
    if not archive.is_file():
        for retry in range(3):
            try:
                with urlopen(f"https://codeload.github.com/{repo}/tar.gz/{revision}", timeout=60) as stream:
                    payload = stream.read(byte_limit + 1)
                if len(payload) > byte_limit or not payload.startswith(b"\x1f\x8b"):
                    raise ValueError("Expected a bounded gzip snapshot from codeload")
                archive.write_bytes(payload)
                break
            except OSError:
                if retry == 2:
                    raise
                sleep(2 ** retry)
    if not 0 < archive.stat().st_size <= byte_limit:
        raise ValueError(f"Snapshot exceeds its registered budget: {name}")
    return {"file": name, "sha256": sha(archive), "bytes": archive.stat().st_size}


def snapshot_sources(archive, repo, revision, context):
    expected_root = f'{repo.rsplit("/", 1)[-1]}-{revision}'
    documents = {}
    scanned_bytes = 0
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            scanned_bytes += member.size
            if scanned_bytes > context["max_scan_bytes"]:
                raise ValueError("Unpacked archive exceeds the registered scan budget")
            root, _, name = member.name.partition("/")
            if root != expected_root:
                raise ValueError("Archive member is outside the registered snapshot root")
            if not member.isfile() or not source_path(name) or member.size > context["max_python_file_bytes"]:
                continue
            if name in documents:
                raise ValueError("Duplicate Python path in the source snapshot")
            with stream.extractfile(member) as code:
                documents[name] = code.read().decode("utf-8", errors="replace")
    if not documents:
        raise ValueError("No eligible Python files in the exact repository revision")
    return dict(sorted(documents.items()))


def prepare(protocol, parquet, archives, run):
    run.mkdir(parents=True, exist_ok=False)
    archives.mkdir(parents=True, exist_ok=True)
    spec = read(protocol)
    inputs, truth, excluded, eligible = panel(spec, parquet)
    snapshots = sorted({(row["repo"], row["revision"]) for row in inputs})
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {snapshot: pool.submit(fetch_snapshot, *snapshot, archives, spec["context"]["max_snapshot_bytes"])
                   for snapshot in snapshots}
        fingerprints = {snapshot: job.result() for snapshot, job in futures.items()}
    for row in inputs:
        row["snapshot"] = fingerprints[row["repo"], row["revision"]]
    private = run / "private"
    private.mkdir()
    queries, targets = run / "inputs.json", private / "targets.json"
    write(queries, {"issues": inputs})
    write(targets, truth)
    write(run / "registration.json", {
        "protocol_sha256": sha(protocol), "source_sha256": sha(parquet), "inputs_sha256": sha(queries),
        "targets_sha256": sha(targets), "issues": len(inputs), "snapshots": len(snapshots),
        "selected_by_repository": dict(Counter(row["repo"] for row in inputs)),
        "eligible_by_repository": eligible, "excluded": excluded,
    })



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("archives", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    prepare(args.protocol, args.parquet, args.archives, args.run)


if __name__ == "__main__":
    main()
