"""Run and compare fixed retrieval pools with the common SuperML workflow."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from benchmarks.system.retrieval_candidates import paired_effect, verify
from ml_system.fit_budget import sha
from ml_system.sealed import read, write
from ml_system.sealed_retrieval import graded_values


CONTROL = "tfidf"


def contracts(protocol, source, generated, destination):
    plan = read(protocol)
    receipt = read(generated / "receipt.json")
    if receipt["protocol_sha256"] != sha(protocol) or receipt["candidate_protocol_sha256"] != plan["candidate_protocol"]:
        raise ValueError("The candidate receipt belongs to a different experiment")
    result = {}
    for task, checksum in plan["control_contracts"].items():
        control = protocol.parent / f"retrieval-{task}-c35.json"
        original = read(verify(control, checksum))
        if original["search"]["pool_size"] != plan["candidate_limit"]:
            raise ValueError("The experiment and control declare different candidate cutoffs")
        result[task] = {CONTROL: control}
        for provider in plan["providers"]:
            candidate = receipt["panels"][task]["files"][provider]
            filename = f"candidates/{task}-{provider}.json"
            target = source / filename
            target.parent.mkdir(exist_ok=True)
            generated_file = verify(generated / candidate["file"], candidate["sha256"])
            if not target.exists():
                shutil.copyfile(generated_file, target)
            verify(target, candidate["sha256"])
            pinned = {**original, "data": {**original["data"], "candidates": {
                "file": filename, "sha256": candidate["sha256"], "provider": provider}}}
            path = destination / f"{task}-{provider}.json"
            if path.exists() and read(path) != pinned:
                raise ValueError("The pinned contract has changed")
            write(path, pinned)
            result[task][provider] = path
    return result, receipt


def compare(arms, config):
    control = arms[CONTROL]
    query_file = control / "public" / "queries.json"
    target_file = control / "private" / "targets.json"
    qrels = read(target_file)
    groups = read(query_file)["held_groups"]
    query_hash, target_hash = sha(query_file), sha(target_file)
    bootstrap = {"seed": config["seed"], "draws": config["bootstrap_draws"]}
    baseline = graded_values(read(control / "sealed" / "predictions.json"), qrels)
    result = {}
    for arm, folder in arms.items():
        run = read(folder / "result.json")
        evaluation = run["evaluation"]
        if (sha(folder / "public" / "queries.json") != query_hash
                or evaluation["targets_sha256"] != target_hash
                or sha(folder / "private" / "targets.json") != target_hash
                or not run["isolation"]["filesystem_and_network_denials_probed"]
                or run["export"]["checks"] != {"selected": "exact", "baseline": "exact"}):
            raise ValueError("The workflows did not use identical splits, isolation and exact export checks")
        verify(folder / "sealed" / "predictions.json", evaluation["sealed"]["files"]["predictions.json"])
        scores = graded_values(read(folder / "sealed" / "predictions.json"), qrels)
        if not np.isclose(scores.mean(), evaluation["metric_value"], rtol=0, atol=1e-14):
            raise ValueError("The independent comparison did not reproduce the workflow result")
        deltas, cis = paired_effect(scores[:, None], baseline[:, None], [groups[key] for key in sorted(qrels)], bootstrap)
        selection = read(folder / "search" / "selection.json")
        result[arm] = {
            "candidate_recall": evaluation["candidate_recall"],
            "candidate_order_ndcg10": evaluation["baseline_metric_value"],
            "selected_ndcg10": evaluation["metric_value"],
            "reranking_gain": evaluation["gain"],
            "reranking_paired_95_interval": evaluation["paired_95_interval"],
            "delta_vs_selected_tfidf": deltas[0],
            "paired_95_interval_vs_selected_tfidf": cis[0],
            "selection": selection,
            "fit_budget": evaluation["sealed"]["fit_budget"],
            "predictions": evaluation["sealed"]["files"],
            "source_sha256": run["inputs"]["source_sha256"],
            "contract_sha256": run["inputs"]["contract_sha256"],
            "evaluator_sha256": evaluation["evaluator_sha256"],
            "grader_sha256": evaluation["grader_sha256"],
            "isolated_export": run["export"]["checks"],
            "additional_held_denials_probed": run["isolation"].get("additional_held_denials_probed", 0),
            "phase_wall_seconds": run["phase_wall_seconds"],
        }
    panels = read(query_file)
    return {"held_queries": len(qrels), "held_text_groups": len(set(groups.values())),
            "fit_queries": len(panels["fit"]), "development_queries": len(panels["development"]),
            "query_split_sha256": query_hash, "targets_sha256": target_hash, "arms": result}


def execute(protocol, source, generated, destination, hidden, replay):
    protocol, source, generated, destination = (path.resolve() for path in (protocol, source, generated, destination))
    plan = read(protocol)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "contracts").mkdir(exist_ok=True)
    registered, receipt = contracts(protocol, source, generated, destination / "contracts")
    panels, replays = {}, {}
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    for task, candidates in registered.items():
        runs = {}
        for provider, contract in candidates.items():
            run = destination / f"{task}-{provider}"
            record = run / "workflow-inputs.json"
            if record.exists():
                denied = read(record).get("masked_held_copies", [])
            else:
                copies = {path.resolve() for path in hidden}
                copies.update(path.resolve() for path in destination.glob("*/private/targets.json"))
                denied = sorted(copies)
            args = [sys.executable, "-m", "ml_system.workflow", str(run), "--contract", str(contract),
                    "--retrieval-data", str(source), "--isolation", "linux"]
            args.extend(str(value) for path in denied for value in ("--hide-held-copy", path))
            subprocess.run(args, check=True, env=env, timeout=plan["workflow_wall_seconds_per_arm"])
            if replay:
                before = sha(run / "result.json")
                subprocess.run(args, check=True, env=env, stdout=subprocess.DEVNULL,
                               timeout=plan["workflow_wall_seconds_per_arm"])
                if sha(run / "result.json") != before:
                    raise ValueError("The completed workflow did not resume exactly")
                replays[f"{task}-{provider}"] = "unchanged published receipt"
            runs[provider] = run
        panels[task] = compare(runs, read(candidates[CONTROL])["search"])
    qualified = [provider for provider in plan["providers"] if all(
        panel["arms"][provider]["paired_95_interval_vs_selected_tfidf"][0] > 0 for panel in panels.values())]
    write(destination / "comparison.json", {"protocol_sha256": sha(protocol), "candidate_export": receipt,
                                            "comparison_code_sha256": sha(Path(__file__)), "panels": panels,
                                            "resume_checks": replays, "qualified_for_independent_test": qualified,
                                            "scope": plan["scope"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "source", "generated", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--hide-held-copy", type=Path, action="append", default=[])
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    execute(args.protocol, args.source, args.generated, args.destination, args.hide_held_copy, args.replay)
