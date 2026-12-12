"""Run and independently grade a frozen Kaggriculture dispatch comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
import zlib

import numpy as np
from scipy.optimize import linear_sum_assignment

from .blind import digest
from .farm_crew import CrewPolicy, summary, write
from .farm_search import paired_results, trial
from . import farm_crew, farm_search
from .orbit import reference
from ml_system.workflow import ISOLATION_PROBE, command, isolation_mode, sandbox_command


TIMING_FIELDS = {"median_seconds", "p95_seconds", "max_seconds"}
MODULE = "ml_system.campaign.farm_dispatch"


def joint_assignment(options):
    """Maximize the summed score of distinct worker and tile assignments."""
    if not options:
        return []
    workers = sorted({option[1] for option in options})
    tiles = sorted({option[2] for option in options})
    worker_rows = {worker: i for i, worker in enumerate(workers)}
    tile_columns = {tile: i for i, tile in enumerate(tiles)}
    values = np.zeros((len(workers), len(tiles) + len(workers)), dtype=np.float64)
    values[:, :len(tiles)] = -np.inf
    actions = {}
    for value, worker, tile, operation in options:
        key = worker_rows[worker], tile_columns[tile]
        if value > values[key]:
            actions[key] = (value, worker, tile, operation)
            values[key] = value
    rows, columns = linear_sum_assignment(values, maximize=True)
    return [actions[key] for key in zip(rows, columns, strict=True) if key in actions]


class JointCrew(CrewPolicy):
    def maintenance_order(self, positions, idle, jobs, nearest_shed, day, hour):
        return joint_assignment(super().maintenance_order(positions, idle, jobs, nearest_shed, day, hour))


def policy(mode, engine, spec):
    if spec["crew"].get(mode, {}).get("joint"):
        return JointCrew(mode, engine, spec)
    return farm_crew.policy(mode, engine, spec)


def match(job):
    return trial(job, policy_factory=policy, action_budget=job[1]["max_action_seconds"])


def jobs(root, spec, phase):
    for seed in spec[f"seed_{phase}"]:
        for seat in (0, 1):
            for candidate in spec["candidates"]:
                for opponent in spec[f"{phase}_opponents"]:
                    yield root, spec, seed, seat, candidate, opponent


def source_hashes():
    return {path.name: sha256(path.read_bytes()).hexdigest() for path in
            map(Path, (__file__, farm_crew.__file__, farm_search.__file__))}


def read(path):
    return json.loads(path.read_bytes())


def prepare_reference(root, spec):
    reference(root, spec)
    (root / "kaggle_environments" / "__init__.py").touch(exist_ok=True)


def receipt(path, records):
    deterministic = [{k: v for k, v in row.items() if k not in TIMING_FIELDS} for row in records]
    return {"filename": path.name, "sha256": sha256(path.read_bytes()).hexdigest(),
            "functional_sha256": digest(deterministic), "matches": len(records)}


def checked_records(path, spec, phase):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    keys = [(row["seed"], row["seat"], row["policy"], row["opponent"]) for row in rows]
    if keys != [job[2:] for job in jobs(None, spec, phase)]:
        raise ValueError(f"{phase} lacks the registered, ordered pairings")
    for row in rows:
        seat = row["seat"]
        own, rival = row["banks"][seat], row["banks"][1 - seat]
        timeout = row["over_budget_calls"]
        if (row["calls"] != 719 or not np.isfinite([own, rival, row["max_seconds"]]).all()
                or row["margin"] != own - rival or row["result"] != np.sign(own - rival)
                or not 0 <= timeout <= row["calls"]
                or bool(timeout) != (row["max_seconds"] > spec["max_action_seconds"])
                or len(row["trace_sha256"]) != 64):
            raise ValueError(f"{phase} has inconsistent settlement or callback evidence")
    return rows


def phase_summary(spec, rows):
    return {arm: summary([row for row in rows if row["policy"] == arm]) for arm in spec["candidates"]}


def select(spec, scores):
    return max(spec["candidates"], key=lambda arm: (scores[arm]["win_equivalent"], scores[arm]["mean_bank_margin"]))


def run_phase(root, spec_path, output, phase):
    spec = read(spec_path)
    prepare_reference(root, spec)
    path = output / f"{phase}.jsonl.gz"
    if path.exists():
        raise FileExistsError(path)
    if phase == "confirmation":
        verify_frozen(spec_path, output)
    with ProcessPoolExecutor(max_workers=spec["workers"]) as executor:
        rows = list(executor.map(match, jobs(root, spec, phase), chunksize=4))
    with path.open("xb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as encoded:
        for row in rows:
            encoded.write((json.dumps(row, allow_nan=False, sort_keys=True) + "\n").encode())
    checked_records(path, spec, phase)
    if phase == "development":
        scores = phase_summary(spec, rows)
        write(output / "frozen.json", {
            "selected": select(spec, scores), "protocol_sha256": sha256(spec_path.read_bytes()).hexdigest(),
            "source_sha256": source_hashes(), "development_trace": receipt(path, rows), "development": scores,
        })
    print(f"{phase}: {len(rows)} matches")


def verify_frozen(spec_path, output):
    spec = read(spec_path)
    frozen = read(output / "frozen.json")
    path = output / "development.jsonl.gz"
    rows = checked_records(path, spec, "development")
    scores = phase_summary(spec, rows)
    if (frozen["protocol_sha256"] != sha256(spec_path.read_bytes()).hexdigest()
            or frozen["source_sha256"] != source_hashes()
            or frozen["development_trace"] != receipt(path, rows)
            or frozen["development"] != scores or frozen["selected"] != select(spec, scores)):
        raise ValueError("The frozen Kaggriculture decision does not replay")
    return frozen


def by_policy(spec, rows):
    return {arm: [row for row in rows if row["policy"] == arm] for arm in spec["candidates"]}


def grade(spec_path, output):
    spec = read(spec_path)
    frozen = verify_frozen(spec_path, output)
    path = output / "confirmation.jsonl.gz"
    rows = checked_records(path, spec, "confirmation")
    held = by_policy(spec, rows)
    selected, control = frozen["selected"], spec["control"]
    contrasts = [{"candidate": arm, "control": parent, **paired_results(held[arm], held[parent], spec["bootstrap_trials"])}
                 for arm, parent in spec["contrasts"]]
    opponent_scores = {opponent: phase_summary(spec, [row for row in rows if row["opponent"] == opponent])
                       for opponent in spec["confirmation_opponents"]}
    per_opponent = {name: scores[selected]["win_equivalent"] - scores[control]["win_equivalent"]
                    for name, scores in opponent_scores.items()}
    paired = paired_results(held[selected], held[control], spec["bootstrap_trials"])
    scores = phase_summary(spec, rows)
    accepted = (selected != control and paired["win_delta_95_interval"][0] > 0
                and min(per_opponent.values()) >= -.10 and scores[selected]["over_budget_calls"] == 0)
    return {**frozen, "experiment": spec["experiment"], "task": spec["task"],
            "scope": spec["evaluation_scope"], "blind_plan_sha256": spec["blind_plan_sha256"],
            "engine_commit": spec["commit"], "engine_file_sha256": spec["files"],
            "isolation": read(output / "isolation.json"), "zlib": zlib.ZLIB_RUNTIME_VERSION,
            "confirmation_trace": receipt(path, rows), "confirmation": scores,
            "confirmation_by_opponent": opponent_scores, "preregistered_contrasts": contrasts,
            "selected_vs_control": paired, "selected_opponent_deltas": per_opponent, "promoted": accepted}


def run(root, spec_path, output):
    spec = read(spec_path)
    for name in ("seed", "opponents"):
        train, held = ((f"seed_{phase}" if name == "seed" else f"{phase}_opponents")
                       for phase in ("development", "confirmation"))
        if set(spec[train]) & set(spec[held]):
            raise ValueError("Development and confirmation pairings intersect")
    isolation_mode("macos")
    prepare_reference(root, spec)
    output.mkdir()
    prefix = sandbox_command([])
    probe = command(("-c", ISOLATION_PROBE), prefix=prefix)
    elapsed = {}
    for phase in ("development", "confirmation"):
        elapsed[phase] = command(("-m", MODULE, root, spec_path, output, "--phase", phase), prefix=prefix)
    write(output / "isolation.json", {"network_probe": True, "mode": "macos",
                                     "probe_wall_seconds": probe, "phases_wall_seconds": elapsed})
    report = grade(spec_path, output)
    write(output / "report.json", report)
    print(json.dumps({key: report[key] for key in ("selected", "selected_vs_control", "promoted")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=("development", "confirmation", "grade"))
    args = parser.parse_args()
    root, spec_path, output = (path.resolve() for path in (args.reference, args.protocol, args.output))
    if args.phase == "grade":
        print(json.dumps(grade(spec_path, output), indent=2))
    elif args.phase:
        run_phase(root, spec_path, output, args.phase)
    else:
        run(root, spec_path, output)


if __name__ == "__main__":
    main()
