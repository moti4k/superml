"""Replay a pinned AlexNot solver on the same blinded inputs as SuperML C17."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from .arc import files_digest, grid
from .arc_objects import checked_split, compare, score
from .blind import digest


WORKER = """
import json
import sys
from alexnot.main_solver import solve

request = json.load(sys.stdin)
outcome = solve(request["input"], show_reasoning=False, random_seed=request["seed"])
print("SUPERML_RECEIPT " + json.dumps(outcome["test_solutions"], separators=(",", ":")))
"""


def evaluate(task, raw, spec, env):
    nonce = sha256(f"C18/{spec['global_seed']}/{task}".encode()).digest()
    request = json.dumps({"input": raw, "seed": int.from_bytes(nonce[:2], "big")})
    started = perf_counter()
    timeout = False
    failure = None
    try:
        process = subprocess.run([sys.executable, "-c", WORKER], env=env, input=request, text=True,
                                 capture_output=True, timeout=spec["process_timeout_seconds"], check=True)
        receipt, = [line.partition(" ")[2] for line in process.stdout.splitlines()
                    if line.startswith("SUPERML_RECEIPT ")]
        attempts = json.loads(receipt)
        if len(attempts) != len(raw["test"]):
            raise ValueError("Unexpected count of AlexNot attempts")
        rows = [{key: grid(row[key]).tolist() for key in ("attempt_1", "attempt_2")} for row in attempts]
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError, KeyError) as error:
        timeout = isinstance(error, subprocess.TimeoutExpired)
        failure = type(error).__name__
        rows = [{"attempt_1": spec["default_fallback"], "attempt_2": spec["default_fallback"]}
                for _ in raw["test"]]
    for row in rows:
        row["candidates"] = [row["attempt_1"], row["attempt_2"]]
    return task, rows, {"queries": len(rows), "seconds": perf_counter() - started, "timeout": timeout,
                        "failure": failure, "seed": int.from_bytes(nonce[:2], "big")}


def infer(args, spec):
    if not args.alexnot or not args.dependencies:
        raise ValueError("Point to a pinned solver and dependency directory")
    head = subprocess.check_output(["git", "-C", str(args.alexnot), "rev-parse", "HEAD"], text=True).strip()
    modified = subprocess.check_output(["git", "-C", str(args.alexnot), "status", "--porcelain", "--", "arc/alexnot"],
                                       text=True).strip()
    if head != spec["reference_revision"] or modified:
        raise ValueError("Use the unchanged registered AlexNot source")
    env = {"PATH": os.environ["PATH"], "ALEXNOT_CONFIG": spec["author_config"],
           "PYTHONPATH": os.pathsep.join(str(path.resolve()) for path in (args.alexnot / "arc", args.dependencies)),
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
           "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
    panel = "confirmation" if args.command == "smoke" else "public_evaluation"
    inputs = args.working / "inputs" / f"{panel}.json"
    tasks = list(json.loads(inputs.read_text()).items())
    if args.command == "smoke":
        tasks = tasks[:spec["smoke_tasks_from_confirmation"]]
    rows = {}
    telemetry = {}
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=spec["workers"]) as pool:
        for idx, (task, pred, stats) in enumerate(pool.map(lambda item: evaluate(*item, spec, env), tasks), 1):
            rows[task], telemetry[task] = pred, stats
            if idx % 10 == 0 or idx == len(tasks):
                print(f"{idx}/{len(tasks)} tasks, {perf_counter() - started:.1f} s", flush=True)
    artifact = {"registration_sha256": digest(spec), "input_sha256": sha256(inputs.read_bytes()).hexdigest(),
                "prediction_sha256": digest(rows), "reference_revision": head, "predictions": rows,
                "telemetry": telemetry, "elapsed_seconds": perf_counter() - started}
    with args.output.open("x") as stream:
        json.dump(artifact, stream, separators=(",", ":"))
        stream.write("\n")


def grade(args, spec):
    if not args.c17_protocol or not args.reference or not args.predictions:
        raise ValueError("Pass the official corpus, C17 protocol and frozen AlexNot predictions")
    paths = checked_split(args.reference, json.loads(args.c17_protocol.read_text()))["public_evaluation"]
    bundle = json.loads(args.predictions.read_text())
    path = args.working / "inputs" / "public_evaluation.json"
    if (bundle["registration_sha256"] != digest(spec) or bundle["prediction_sha256"] != digest(bundle["predictions"])
            or bundle["input_sha256"] != sha256(path.read_bytes()).hexdigest()):
        raise ValueError("The frozen reference predictions do not match the panel")
    previous = json.loads((args.working / "predictions-public_evaluation.json").read_text())
    if previous["input_sha256"] != bundle["input_sha256"]:
        raise ValueError("The C17 solver and reference used different inputs")
    control = previous["arms"]["objects"]
    control_rows, reference_rows = score(paths, control), score(paths, bundle)
    report = {"registration_sha256": digest(spec), "reference_revision": spec["reference_revision"],
              "data_sha256": files_digest(paths), "control_prediction_sha256": control["prediction_sha256"],
              "reference_prediction_sha256": bundle["prediction_sha256"], "reference_failures": {
                  key: info["failure"] for key, info in bundle["telemetry"].items() if info["failure"]},
              "reference_wall_seconds": bundle["elapsed_seconds"],
              "comparison": compare(control_rows, reference_rows, 4000)}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "fit", "grade"))
    parser.add_argument("registration", type=Path)
    parser.add_argument("working", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alexnot", type=Path)
    parser.add_argument("--dependencies", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--c17-protocol", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.registration.read_text())
    if args.command == "grade":
        grade(args, spec)
    else:
        infer(args, spec)


if __name__ == "__main__":
    main()
