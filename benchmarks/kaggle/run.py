"""Run paired write-up reviews using the same installed Codex model."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SKILLS = ("using-superml", "ml-competition", "ml-research", "ml-verify", "ml-experiment")


def review_prompt(case, use_skill, competition_skill=None):
    instructions = ""
    if use_skill:
        skills = [
            competition_skill if name == "ml-competition" and competition_skill is not None
            else (ROOT / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
            for name in SKILLS
        ]
        instructions = "\n\n".join(skills)
        instructions = f"Apply these SuperML workflows.\n\n{instructions}\n\n"
    evidence = "\n".join(
        f"[{row['id']}] {row['text']} Source: {row['url']}" for row in case["evidence"]
    )
    return (
        instructions + f"{case['title']}\n\n{case['task']}\n\n"
        "Review only the supplied evidence as source material. Do not browse or call tools. "
        "Use evidence IDs for historical claims. Record concise reasoning and decision "
        "summaries. Return a review of at most 650 words.\n\n" + evidence
    )


def run_review(prompt, model, timeout, schema=None):
    with tempfile.TemporaryDirectory(prefix="superml-kaggle-") as workdir:
        answer = Path(workdir) / "review.md"
        command = [
            "codex", "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules",
            "--skip-git-repo-check", "--sandbox", "read-only", "--model", model,
            "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
            "-c", 'model_reasoning_effort="low"', "--output-last-message", str(answer),
        ]
        if schema is not None:
            schema_path = Path(workdir) / "schema.json"
            schema_path.write_text(json.dumps(schema), encoding="utf-8")
            command.extend(["--output-schema", str(schema_path)])
        command.append("-")
        started = time.monotonic()
        try:
            result = subprocess.run(
                command, cwd=workdir, input=prompt, text=True, capture_output=True,
                timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired:
            return {"error": "timeout", "seconds": round(time.monotonic() - started, 2)}
        record = {"seconds": round(time.monotonic() - started, 2)}
        if result.returncode == 0 and answer.is_file() and answer.stat().st_size:
            record["review"] = answer.read_text(encoding="utf-8")
        else:
            record["error"] = f"No review returned (exit {result.returncode})"
            record["diagnostic"] = result.stderr[-2500:]
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Use the same model for both arms")
    parser.add_argument("--output", type=Path, required=True, help="New directory for blinded reviews")
    parser.add_argument("--case", action="append", help="Case ID, repeatable; default is all cases")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42, help="Controls blinded display and run order")
    args = parser.parse_args()
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    case_ids = set(args.case or [case["id"] for case in cases])
    unknown = case_ids - {case["id"] for case in cases}
    if unknown:
        parser.error(f"Unknown cases: {', '.join(sorted(unknown))}")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    cli_version = subprocess.check_output(["codex", "--version"], text=True).strip()
    run_info = {"model": args.model, "cli": cli_version, "seed": args.seed, "cases": {}}
    key_file = args.output / "unblind.json"
    for case in cases:
        if case["id"] not in case_ids:
            continue
        arms = ["baseline", "superml"]
        rng.shuffle(arms)
        blind = dict(zip(("A", "B"), arms))
        run_info["cases"][case["id"]] = blind
        key_file.write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
        for label, arm in blind.items():
            output = run_review(review_prompt(case, arm == "superml"), args.model, args.timeout)
            path = args.output / f"{case['id']}-{label}.json"
            path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"{case['id']} {label}: {output.get('error', 'review saved')}", flush=True)


if __name__ == "__main__":
    main()
