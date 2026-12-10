"""Commit source-blind competition hypotheses using an isolated Codex evaluation."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from time import monotonic

CASE = re.compile(r"case-\d{2,4}")
BRIEF_FIELDS = {
    "case", "modality", "objective", "available_data", "metric",
    "deployment_constraints", "uncertainties",
}
TEXT = {"type": "string"}


def object_schema(fields):
    return {"type": "object", "additionalProperties": False,
            "properties": fields, "required": list(fields)}


PLAN_SCHEMA = object_schema({
    "task_summary": TEXT,
    "validation": TEXT,
    "metric_implementation_check": TEXT,
    "initial_eda": {"type": "array", "items": TEXT},
    "baseline": TEXT,
    "hypotheses": {"type": "array", "items": object_schema({
        "mechanism": TEXT, "stage": TEXT, "prerequisite": TEXT, "preprocessing": TEXT,
        "controlled_change": TEXT, "falsifier": TEXT, "budget": TEXT,
    })},
    "selection_and_ensemble": TEXT,
    "deployment_checks": {"type": "array", "items": TEXT},
    "unknowns": {"type": "array", "items": TEXT},
})

WORKFLOW = """
Write a compact ML experiment plan with three to five prioritized hypotheses. Resolve the scoring
unit, inference contract, strongest simple control, and validation appropriate to the data.
For each hypothesis articulate the specific mechanism, observable prerequisite, cheapest
falsifier, and one controlled change under a budget. Keep preprocessing, data merges and learned
weights in their allowed fit partitions. Prefer a later period or unseen entity where appropriate.
Explain how validation, training and deployment each handle missing data and known shift.
Select recipes on development data and freeze the final candidate before the held evaluator.
Report uncertainty and implementation checks. Distinguish exact metrics from useful proxies.
"""


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return sha256(canonical(value)).hexdigest()


def validate_brief(brief):
    if set(brief) != BRIEF_FIELDS or not CASE.fullmatch(brief["case"]):
        raise ValueError("An anonymous brief may contain only the registered contract fields")
    if any(not isinstance(value, str) or not value.strip() for value in brief.values()):
        raise ValueError("Brief fields must be nonempty strings")
    if re.search(r"https?://|kaggle|leaderboard rank|place solution", canonical(brief).decode(), re.I):
        raise ValueError(f"{brief['case']}: remove sources, contest identity and results")


def validate_plan(plan):
    if not isinstance(plan, dict) or set(plan) != set(PLAN_SCHEMA["properties"]):
        raise ValueError("Plan shape differs from its registered schema")
    for key, schema in PLAN_SCHEMA["properties"].items():
        value = plan[key]
        if schema["type"] == "string" and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Missing plan field: {key}")
        if schema["type"] == "array" and not isinstance(value, list):
            raise ValueError(f"Plan field should be an array: {key}")
    hypotheses = plan["hypotheses"]
    fields = set(PLAN_SCHEMA["properties"]["hypotheses"]["items"]["properties"])
    if not 3 <= len(hypotheses) <= 5:
        raise ValueError("The plan must register three to five hypotheses")
    for record in hypotheses:
        if not isinstance(record, dict) or set(record) != fields:
            raise ValueError("A hypothesis lacks its control, prerequisite or falsifier")
        if any(not isinstance(value, str) or not value.strip() for value in record.values()):
            raise ValueError("A hypothesis field is empty")
    for key in ("initial_eda", "deployment_checks", "unknowns"):
        if any(not isinstance(value, str) or not value.strip() for value in plan[key]):
            raise ValueError(f"Invalid entry in {key}")


def audit_events(stdout):
    allowed = {"agent_message", "reasoning", "plan", "todo_list", "error"}
    events, observed = 0, []
    completed = False
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError("Codex returned non-JSON data in its event stream") from error
        events += 1
        completed |= event.get("type") == "turn.completed"
        item = event.get("item")
        if item and item.get("type") not in allowed:
            observed.append(item.get("type", "unknown"))
    return {"events": events, "turn_completed": completed, "unexpected_item_types": sorted(set(observed))}


def run_case(brief, model, timeout, reasoning="low"):
    validate_brief(brief)
    basic = ("Use the anonymous task contract below as your only source for this run. "
             "Return the registered structured response and make zero tool calls. "
             "Leave missing contract details unknown. Do not name or guess the original competition.\n\n")
    prompt = basic + WORKFLOW + "\n" + canonical(brief).decode()
    receipt = {"case": brief["case"], "brief_sha256": digest(brief),
               "prompt_sha256": sha256(prompt.encode()).hexdigest(), "model": model, "reasoning": reasoning}
    started = monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="superml-blind-") as workdir:
            answer = Path(workdir) / "plan.json"
            schema_path = Path(workdir) / "schema.json"
            schema_path.write_bytes(canonical(PLAN_SCHEMA))
            command = [
                "codex", "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules",
                "--skip-git-repo-check", "--sandbox", "read-only", "--model", model, "--json",
                "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
                "-c", f"model_reasoning_effort={json.dumps(reasoning)}", "--output-last-message", str(answer),
                "--output-schema", str(schema_path), "-",
            ]
            env = {key: value for key, value in os.environ.items() if not key.startswith("KAGGLE_")}
            run = subprocess.run(command, cwd=workdir, env=env, input=prompt, text=True,
                                 capture_output=True, timeout=timeout, check=False)
            events = audit_events(run.stdout)
            receipt["tool_audit"] = events
            if run.returncode or not events["turn_completed"] or events["unexpected_item_types"]:
                raise ValueError(f"Invalid blind session (CLI exit {run.returncode})")
            plan = json.loads(answer.read_text())
            validate_plan(plan)
            receipt.update(status="committed", plan_sha256=digest(plan), plan=plan)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        receipt.update(status="failed", error_type=type(error).__name__)
    receipt["seconds"] = round(monotonic() - started, 2)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("briefs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--reasoning", choices=("low", "medium", "high"), default="low")
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    briefs = json.loads(args.briefs.read_text())
    for brief in briefs:
        validate_brief(brief)
    ids = {brief["case"] for brief in briefs}
    if len(briefs) != len(ids) or set(args.case or ()) - ids or args.timeout < 1:
        parser.error("Choose unique available cases and a positive timeout")
    args.out.mkdir(parents=True, exist_ok=True)
    for brief in briefs:
        if args.case and brief["case"] not in args.case:
            continue
        path = args.out / (brief["case"] + ".json")
        if path.exists():
            raise FileExistsError(f"An immutable blind receipt already exists for {brief['case']}")
        receipt = run_case(brief, args.model, args.timeout, args.reasoning)
        with path.open("x", encoding="utf-8") as file:
            json.dump(receipt, file, ensure_ascii=False, indent=2)
            file.write("\n")
        print(f"{brief['case']}: {receipt['status']} ({receipt['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
