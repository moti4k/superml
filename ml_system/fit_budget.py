"""Track and resume model fits against a persistent attempt budget."""

import json
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from .runner import write_json


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class FitBudget:
    """A spent attempt remains counted even if its process exits during training."""

    def __init__(self, directory, maximum):
        self.directory = Path(directory)
        self.maximum = maximum

    def records(self):
        receipts = (path for path in self.directory.glob("*.json") if path.stem.isdecimal())
        return [json.loads(path.read_bytes()) for path in sorted(receipts)]

    def attempt(self, *, phase, recipe, fold, suffix, produce):
        self.directory.mkdir(exist_ok=True)
        key = {"phase": phase, "recipe": recipe, "fold": fold}
        history = self.records()
        for row in reversed(history):
            if all(row[k] == v for k, v in key.items()) and row["status"] != "started":
                if row["status"] == "failed":
                    return None
                path = self.directory / row["artifact"]
                if sha(path) != row["artifact_sha256"]:
                    raise ValueError(f"Cached fit artifact changed: {path.name}")
                return path

        if len(history) >= self.maximum:
            raise RuntimeError(f"Fit budget exhausted after {len(history)} attempts")
        sequence = f"{len(history) + 1:08d}"
        receipt = self.directory / f"{sequence}.json"
        artifact = self.directory / f"{sequence}{suffix}"
        write_json(receipt, {**key, "status": "started"})
        start = perf_counter()
        try:
            produce(artifact)
        except Exception as exc:
            artifact.unlink(missing_ok=True)
            write_json(receipt, {**key, "status": "failed", "seconds": perf_counter() - start,
                                 "error": f"{type(exc).__name__}: {exc}"})
            return None
        write_json(receipt, {**key, "status": "ok", "seconds": perf_counter() - start,
                             "artifact": artifact.name, "artifact_sha256": sha(artifact)})
        return artifact

    def summary(self):
        records = self.records()
        report = {"max_fits": self.maximum, "attempts": len(records)}
        for name in ("development", "refit"):
            phase = [row for row in records if row["phase"] == name]
            report[name] = {state: sum(row["status"] == state for row in phase)
                            for state in ("ok", "failed", "started")}
            report[name]["seconds"] = sum(row.get("seconds", 0) for row in phase)
        return report
