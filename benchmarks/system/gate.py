"""Audit whether the experimental policy is ready to replace the control."""

import argparse
import json
from pathlib import Path


def summarize(protocol, runs):
    expected_seeds = protocol["seeds"]
    if len(runs) != len(expected_seeds):
        raise ValueError(f"Provide exactly {len(expected_seeds)} run directories in seed order")
    development, transfer = protocol["development_tasks"], protocol["transfer_tasks"]
    if set(development) & set(transfer):
        raise ValueError("A task occurs in both panels")
    policy, control = protocol["policy"], protocol["control"]
    if policy == control:
        raise ValueError("The policy and control must be distinct")
    tasks = {}
    for case in development + transfer:
        deltas = []
        signature = None
        for root, seed in zip(runs, expected_seeds, strict=True):
            path = root / case
            report = json.loads((path / "report.json").read_text())
            plan = json.loads((path / "plan.json").read_text())
            if report["task"] != case or plan["seed"] != seed:
                raise ValueError(f"Unexpected task or seed in {path}")
            current = (plan["task"], plan["data"], plan["plan"]["recipes"],
                       plan["folds"], plan["minimum_gain"], plan["slots"], plan["finalists"],
                       plan["plan"].get("priority_profile_scope", "raw"))
            if signature is not None and current != signature:
                raise ValueError(f"{case}: task, source, recipe or search budget changed across seeds")
            signature = current
            comparison = report[f"{policy}_comparisons"][control]
            deltas.append({"seed": seed, "held_sha256": plan["split_digests"][0]["evaluate"],
                           **comparison})
        intervals = [delta["paired_95_interval"] for delta in deltas]
        credible_win = all(ci and ci[0] > 0 for ci in intervals)
        credible_loss = all(ci and ci[1] < 0 for ci in intervals)
        wins = sum(d["gain"] > 1e-12 for d in deltas)
        losses = sum(d["gain"] < -1e-12 for d in deltas)
        tasks[case] = {"credible_win": credible_win, "credible_loss": credible_loss,
                       "direction": (wins > losses) - (wins < losses), "runs": deltas}
    requirements = protocol["requirements"]
    checks = {
        "credible_transfer_win": sum(tasks[key]["credible_win"] for key in transfer)
        >= requirements["minimum_independent_credible_wins"],
        "credible_regressions_within_limit": sum(item["credible_loss"] for item in tasks.values())
        <= requirements["maximum_credible_regressions"],
        "transfer_balance": not requirements["require_positive_transfer_balance"]
        or sum(tasks[key]["direction"] for key in transfer) > 0,
    }
    return {"protocol": protocol["id"], "promote": all(checks.values()), "checks": checks, "tasks": tasks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    print(json.dumps(summarize(protocol, args.runs), indent=2))


if __name__ == "__main__":
    main()
