"""Snapshot public Kaggle code via the official CLI for static analysis."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from .techniques import LIMIT

RATE_LIMIT = re.compile(rb"\b429\s+(?:client error|too many requests)", re.I)
REF = re.compile(r"([a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+)(?:/(\d+))?")


def collect(entries, cache, kaggle):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    records, failures = [], []
    for entry in entries:
        ref, contest = entry["ref"], entry["contest"]
        match = REF.fullmatch(ref)
        if not match:
            raise ValueError(f"Invalid notebook reference: {ref}")
        with tempfile.TemporaryDirectory(prefix="superml-public-notebook-") as directory:
            try:
                result = subprocess.run([kaggle, "kernels", "pull", ref, "--path", directory, "--metadata"],
                                        capture_output=True, timeout=35, check=False)
                if result.returncode:
                    if RATE_LIMIT.search(result.stderr + result.stdout):
                        failures.append({"contest": contest, "ref": ref, "kind": "rate_limited",
                                         "detail": "Kaggle returned HTTP 429"})
                        break
                    raise ValueError("CLI did not return this notebook")
                root = Path(directory)
                files = list(root.glob("*.ipynb")) + list(root.glob("*.py"))
                if len(files) != 1 or files[0].is_symlink():
                    raise ValueError("Expected one public code file")
                metadata = json.loads((root / "kernel-metadata.json").read_text())
                if metadata.get("is_private") or contest not in metadata.get("competition_sources", []):
                    raise ValueError("Missing public competition source attribution")
                with files[0].open("rb") as stream:
                    code = stream.read(LIMIT + 1)
                if not code or len(code) > LIMIT:
                    raise ValueError("Code exceeds static analysis limit")
                sha = hashlib.sha256(code).hexdigest()
                name = sha + files[0].suffix
                destination = cache / name
                if not destination.exists():
                    with destination.open("xb") as file:
                        file.write(code)
                record = {
                    "provider": "kaggle", "contest": contest, "source_type": "kaggle-notebook",
                    "repository": match[1], "commit": sha, "path": files[0].name, "local": name,
                    "sha256": sha, "notebook_version": match[2], "rank": None,
                }
                if entry.get("cited_in"):
                    record["cited_in"] = entry["cited_in"]
                records.append(record)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                failures.append({"contest": contest, "ref": ref, "kind": type(error).__name__, "detail": str(error)})
    return records, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--kaggle", default="kaggle")
    args = parser.parse_args()
    records, failures = collect(json.loads(args.sources.read_text()), args.cache, args.kaggle)
    with args.manifest.open("x", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps({"files": len(records), "failures": failures}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
