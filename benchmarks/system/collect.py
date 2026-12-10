"""Collect compact run receipts from benchmark output directories."""

import argparse
import json
from pathlib import Path


def collect(roots):
    runs = []
    for root in roots:
        directories = sorted(root.glob("*/plan.json"))
        if not directories:
            raise ValueError(f"No run plans under {root}")
        for plan_path in directories:
            directory = plan_path.parent
            plan = json.loads(plan_path.read_text())
            report = json.loads((directory / "report.json").read_text())
            events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
            if events[-1]["phase"] != "complete":
                raise ValueError(f"Incomplete run: {directory}")
            runs.append({
                "seed": plan["seed"],
                **report,
                "search_budget": {key: plan[key] for key in ("folds", "slots", "finalists")},
                "profile_scope": plan["plan"].get("priority_profile_scope", "raw"),
                "split_digests": plan["split_digests"],
                "versions": plan["versions"],
                "development_events": [event for event in events if event["phase"] == "development"],
                "refit_events": [event for event in events if event["phase"] == "final_refit"],
                "external_events": [event for event in events if event["phase"] == "external_fit"],
            })
    return {"runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(collect(args.runs), indent=2, allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()
