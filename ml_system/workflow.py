"""Run or resume all registered phases of a local SuperML evaluation."""

import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from time import perf_counter

from .campaign.blind import digest
from .campaign.ideas import IDEA_SNAPSHOT_ENV, load_catalog
from .campaign.research_index import materialize, profile_index, snapshot_checksum
from .fit_budget import sha
from .runner import write_json
from .sealed import prepared, read


MACOS_SANDBOX = Path("/usr/bin/sandbox-exec")
RESEARCH_INDEX = "research-index.sqlite3"
IDEA_CATALOG = "idea-catalog.json"
INDEX_ENV = "SUPERML_RESEARCH_INDEX_PATH"
ISOLATION_PROBE = """
from pathlib import Path
import socket
import sys

for name in sys.argv[1:]:
    try:
        Path(name).read_bytes()
    except PermissionError:
        continue
    raise RuntimeError(f"Restricted input was readable: {name}")
try:
    socket.create_connection(("127.0.0.1", 9), timeout=1)
except PermissionError:
    pass
else:
    raise RuntimeError("The network restriction did not activate")
"""


LINUX_PROBE = """
import os
from pathlib import Path
import sys

if os.readlink('/proc/self/ns/net') == sys.argv[1]:
    raise RuntimeError('The child still shares the operator network namespace')
for name in sys.argv[2:]:
    try:
        Path(name).open('rb').close()
    except (PermissionError, FileNotFoundError):
        continue
    raise RuntimeError(f'Restricted input was readable: {name}')
"""


def isolation_mode(mode):
    macos_available = sys.platform == "darwin" and MACOS_SANDBOX.is_file()
    if mode == "auto":
        return "macos" if macos_available else "phases"
    if mode == "macos" and not macos_available:
        raise RuntimeError("The macOS sandbox is unavailable")
    if mode == "linux" and (sys.platform != "linux" or not shutil.which("bwrap")):
        raise RuntimeError("The Linux Bubblewrap sandbox is unavailable")
    if mode not in {"phases", "macos", "linux"}:
        raise ValueError(f"Unknown isolation mode: {mode}")
    return mode


def sandbox_command(paths):
    clauses = ["(version 1)", "(allow default)", "(deny network*)"]
    clauses.extend(f"(deny file-read* file-write* (subpath {json.dumps(str(path), ensure_ascii=False)}))"
                   for path in paths)
    return [str(MACOS_SANDBOX), "-p", "\n".join(clauses)]


def linux_command(source, private, location, mask, held_copies=()):
    source_mask = ["--tmpfs", str(source)] if source.is_dir() else ["--ro-bind", str(mask), str(source)]
    copy_masks = [arg for path in held_copies for arg in ("--ro-bind", str(mask), str(path))]
    return ["bwrap", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev", "--unshare-net",
            "--unshare-pid", "--die-with-parent", "--bind", str(location), str(location),
            *source_mask, *copy_masks, "--tmpfs", str(private), "--setenv", "TMPDIR", str(location), "--"]


def command(arguments, *, prefix=(), capture=False, environment=None):
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **(environment or {})}
    start = perf_counter()
    subprocess.run([*prefix, sys.executable, *map(str, arguments)], env=env, check=True,
                   stdout=subprocess.PIPE if capture else None)
    return perf_counter() - start


def run(contract, csv, location, *, isolation="auto", code_index=None, archive_index=None, reports=(), held_copies=()):
    contract, source, location = (Path(path).resolve() for path in (contract, csv, location))
    payload = read(contract)
    adapter = payload.get("adapter", "tabular")
    if adapter in {"retrieval", "images"}:
        if adapter == "retrieval":
            from . import sealed_retrieval as dataset

            data_option, target_name = "--retrieval-data", "targets.json"
        else:
            from . import sealed_images as dataset

            data_option, target_name = "--image-data", "targets.parquet"

        if not source.is_dir() or location.is_relative_to(source) or source.is_relative_to(location):
            raise ValueError("Keep the source directory and run directory separate")
        files, source_fingerprint = dataset.sources(payload, source)
        check_prepared, module, source_probe = dataset.prepared, dataset.__name__, files["test"]
    elif adapter == "tabular":
        check_prepared = prepared
        source_fingerprint = sha(source)
        module, data_option = "ml_system.sealed", "--csv"
        source_probe, target_name = source, "targets.parquet"
    else:
        raise ValueError(f"Unknown workflow adapter: {adapter}")
    code_index = Path(code_index).resolve() if code_index else None
    archive_index = Path(archive_index).resolve() if archive_index else None
    reports = [Path(path).resolve() for path in reports]
    isolation = isolation_mode(isolation)
    held_copies = sorted({Path(path).resolve() for path in held_copies})
    if held_copies and isolation == "phases":
        raise ValueError("Masking additional held files requires filesystem isolation")
    if any(not (path.is_file() or (isolation == "macos" and path.is_dir()))
           or path.is_relative_to(source) or path.is_relative_to(location)
           or location.is_relative_to(path) or source.is_relative_to(path)
           for path in held_copies):
        raise ValueError("Additional held copies must be separate files or macOS directories outside the source and run")
    arguments = []
    for path, option in ((code_index, "--code-index"), (archive_index, "--archive-index"),
                         *((path, "--transfer-report") for path in reports)):
        if path:
            arguments.extend((option, path))
    evidence = {
        "code_index_sha256": sha(code_index) if code_index else None,
        "archive_index_sha256": sha(archive_index) if archive_index else None,
        "transfer_report_sha256": [sha(path) for path in reports],
    }
    inputs = {
        "version": 1,
        "source_sha256": source_fingerprint,
        "contract_sha256": digest(payload),
        "isolation": isolation,
        **evidence,
    }

    if held_copies:
        inputs["masked_held_copies"] = [str(path) for path in held_copies]
    location.parent.mkdir(parents=True, exist_ok=True)
    lock_path = location.parent / f".{location.name}-workflow-lock.sqlite3"
    with closing(sqlite3.connect(lock_path, timeout=0)) as lock, ExitStack() as cleanup:
        lock.execute("begin immediate")
        seconds = {}
        input_path = location / "workflow-inputs.json"
        if not location.exists():
            index_path = profile_index(payload.get("research", {}))
            cards, catalogue_sha = load_catalog()
            with (materialize(index_path, directory=location.parent) as index,
                  tempfile.TemporaryDirectory(prefix=f".{location.name}-prepare-", dir=location.parent) as temp):
                inputs["research_index_sha256"] = snapshot_checksum(index)
                if "ballot" in payload or "planning_receipt" in payload:
                    from .ballot import verify
                    verify(payload, index)
                staging = Path(temp) / "prepared"
                seconds["prepare"] = command(("-m", module, "prepare", staging,
                                             "--contract", contract, data_option, source))
                registration = read(staging / "public" / "registration.json")
                if (registration["source_sha256"] != inputs["source_sha256"]
                        or registration["contract_sha256"] != inputs["contract_sha256"]):
                    raise ValueError("The input changed during preparation")
                if index is not None:
                    copy = staging / RESEARCH_INDEX
                    shutil.copyfile(index, copy)
                    if snapshot_checksum(copy) != inputs["research_index_sha256"]:
                        raise ValueError("The research index changed while taking a snapshot")
                catalogue = staging / IDEA_CATALOG
                write_json(catalogue, {"cards": cards, "catalog_sha256": catalogue_sha})
                inputs["idea_snapshot_sha256"] = sha(catalogue)
                write_json(staging / "workflow-inputs.json", inputs)
                staging.rename(location)

        recorded = read(input_path)
        fit_environment = {}
        if "research_index_sha256" in recorded:
            expected = recorded["research_index_sha256"]
            snapshot = location / RESEARCH_INDEX
            actual = snapshot_checksum(snapshot) if snapshot.is_file() else None
            if actual != expected:
                raise ValueError("The frozen research index is missing or changed")
            inputs["research_index_sha256"] = expected
            fit_environment[INDEX_ENV] = str(snapshot) if expected is not None else ""
        if "idea_snapshot_sha256" in recorded:
            catalogue = location / IDEA_CATALOG
            expected = recorded["idea_snapshot_sha256"]
            if not catalogue.is_file() or sha(catalogue) != expected:
                raise ValueError("The frozen idea catalogue is missing or changed")
            inputs["idea_snapshot_sha256"] = expected
            fit_environment[IDEA_SNAPSHOT_ENV] = str(catalogue)
        if recorded != inputs:
            raise ValueError("Resume requires the original contract, data, evidence and isolation mode")
        if "ballot" in payload or "planning_receipt" in payload:
            from .ballot import verify
            verify(payload, location / RESEARCH_INDEX)
        _, registration = check_prepared(location)
        if (registration["source_sha256"] != inputs["source_sha256"]
                or registration["contract_sha256"] != inputs["contract_sha256"]):
            raise ValueError("The prepared run does not match these workflow inputs")
        result_path = location / "result.json"
        previous = read(result_path) if result_path.exists() else None
        private = location / "private"
        isolation_check = {"mode": "separate_processes", "filesystem_and_network_denials_probed": False}
        prefix = []
        if isolation == "macos":
            prefix = sandbox_command((source, private, *held_copies))
            seconds["isolation_probe"] = command(("-c", ISOLATION_PROBE, source_probe, private / target_name, *held_copies),
                                                prefix=prefix)
            isolation_check = {"mode": "macos", "filesystem_and_network_denials_probed": True}

        elif isolation == "linux":
            temp = cleanup.enter_context(tempfile.TemporaryDirectory(prefix=".source-mask-", dir=location.parent))
            mask = Path(temp) / "unreadable"
            mask.touch(mode=0o000)
            prefix = linux_command(source, private, location, mask, held_copies)
            network = os.readlink("/proc/self/ns/net")
            seconds["isolation_probe"] = command(("-c", LINUX_PROBE, network, source_probe, private / target_name, *held_copies),
                                                prefix=prefix)
            isolation_check = {"mode": "linux", "filesystem_and_network_denials_probed": True}

        if held_copies:
            isolation_check["additional_held_denials_probed"] = len(held_copies)
        seconds["fit"] = command(("-m", module, "fit", location, *arguments), prefix=prefix, environment=fit_environment)
        used_evidence = read(location / "search" / "research.json")
        if any(used_evidence[key] != value for key, value in evidence.items()):
            raise ValueError("The search used a different evidence snapshot")
        if INDEX_ENV in fit_environment and (
            used_evidence.get("research_index", {}).get("sha256") != inputs["research_index_sha256"]
        ):
            raise ValueError("The search used a different research index")
        if IDEA_SNAPSHOT_ENV in fit_environment and (
            used_evidence["paper_lookup"]["catalog_sha256"] != read(catalogue)["catalog_sha256"]
        ):
            raise ValueError("The search used a different idea catalogue")
        with tempfile.TemporaryDirectory(prefix=".evaluation-", dir=location) as temp:
            verification = Path(temp) / "export.json"
            grade = Path(temp) / "grade.json"
            seconds["verify_export"] = command(("-m", module, "verify-export", location,
                                               "--out", verification), prefix=prefix)
            seconds["grade"] = command(("-m", module, "grade", location, "--out", grade), capture=True)
            result = {"inputs": inputs, "isolation": isolation_check,
                      "export": read(verification), "evaluation": read(grade),
                      "workflow_sha256": sha(Path(__file__)), "phase_wall_seconds": seconds}
            if previous is not None:
                if any(previous[key] != result[key] for key in ("inputs", "isolation", "export", "evaluation")):
                    raise ValueError("The completed workflow did not reproduce its original evidence")
                return previous
            write_json(result_path, result)
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("location", type=Path)
    parser.add_argument("--contract", type=Path, required=True)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--csv", type=Path)
    data.add_argument("--retrieval-data", type=Path)
    data.add_argument("--image-data", type=Path)
    parser.add_argument("--isolation", choices=("auto", "macos", "linux", "phases"), default="auto")
    parser.add_argument("--code-index", type=Path)
    parser.add_argument("--archive-index", type=Path)
    parser.add_argument("--transfer-report", type=Path, action="append", default=[])
    parser.add_argument("--hide-held-copy", type=Path, action="append", default=[],
                        help="Block and probe an additional file containing held labels or a peer directory on macOS")
    args = parser.parse_args()
    adapter = read(args.contract).get("adapter", "tabular")
    sources = {"tabular": args.csv, "retrieval": args.retrieval_data, "images": args.image_data}
    if not sources.get(adapter):
        parser.error("Use --csv, --retrieval-data or --image-data for the matching contract adapter")
    result = run(args.contract, sources[adapter], args.location, isolation=args.isolation,
                 code_index=args.code_index,
                 archive_index=args.archive_index, reports=args.transfer_report, held_copies=args.hide_held_copy)
    evaluation = result["evaluation"]
    print(json.dumps({key: evaluation[key] for key in
                     ("task", "metric", "metric_value", "baseline_metric_value", "gain", "paired_95_interval")},
                     indent=2))
    print(f"Result: {args.location / 'result.json'}")


if __name__ == "__main__":
    main()
