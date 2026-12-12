"""Verify SuperML comparisons from local results and optionally pinned MLE-bench files.

The default mode never uses the network. Supply --upstream with a Git checkout
containing LFS pointers and --cache with a separate directory for the raw files.
"""
import argparse
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import urllib.request

from benchmarks.campaign import mle_progress

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PILOT = ROOT / "benchmarks/kaggle/runs/2026-12-08"
LEDGER = ROOT / "benchmarks/campaign/reports/mle-progress-c74.json"
OUTPUT = HERE / "comparisons.json"
REVISION = "3f3a50b15ed3a7362562dd3153bae373dde8f4d5"
# First group, group directory stem, model and published main-table percentage.
GROUPS = {
    "Famou-Agent 2.0": (7, "famou-agent", "Gemini 3 Pro Preview", "64.44"),
    "AIBuildAI": (1, "aba", "Claude Opus 4.6", "63.11"),
    "MARS+": (1, "mars_plus", "Gemini 3 Pro Preview", "62.67"),
    "MLEvolve": (1, "mlevolve", "Gemini 3 Pro Preview", "61.33"),
    "Thesis": (1, "thesis", "GPT-5-Codex", "48.44"),
    "MLE-STAR-Pro-1.5": (4, "mle_star_pro", "Gemini 2.5 Pro", "44.00"),
    "R&D-Agent": (9, "rdagent", "GPT-5", "35.11"),
}
LOWER = {"multi-class-log-loss": True, "mean-column-wise-rmsle": True, "auc-roc": False}


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(pairs):
    """Pairs contain (treatment, control) scores oriented so larger is better."""
    wins = sum(a > b for a, b in pairs)
    ties = sum(a == b for a, b in pairs)
    return dict(pairs=len(pairs), wins=wins, ties=ties, losses=len(pairs) - wins - ties)


def rubric(pairs, maximum):
    require(pairs and all(0 <= v <= maximum for row in pairs for v in row), "Invalid rubric")
    return dict(superml=sum(x for x, _ in pairs), plain=sum(y for _, y in pairs),
                possible=len(pairs)*maximum, **summarize(pairs))


def reviews():
    ratings, key = read(PILOT / "ratings.json"), read(PILOT / "unblind.json")
    require(ratings.keys() == key["cases"].keys(), "Incomplete Codex assignment")
    codex = []
    for case, arms in ratings.items():
        scores = {}
        for arm, parts in arms.items():
            require(len(parts) == 4 and set(parts) <= {0, 1, 2}, "Unexpected rubric item")
            scores[key["cases"][case][arm]] = sum(parts)
        codex.append((scores["superml"], scores["baseline"]))
    text, controls = (ROOT / "TESTED_TASKS.md").read_text().split("### Negative Controls")
    def historical(block):
        rows = re.findall(r"^\| .+? \| (\d+) \| (\d+) \| ([+-]?\d+) \|",
                          block.replace("**", ""), re.M)
        require(all(int(a)-int(b) == int(d) for a, b, d in rows), "Wrong historical delta")
        return [(int(a), int(b)) for a, b, _ in rows]
    ml, other = historical(text), historical(controls)
    require((len(codex), len(ml), len(other)) == (3, 34, 4), "Review population changed")
    return dict(codex=dict(model=key["model"], **rubric(codex, 8)),
                historical_claude_ml=rubric(ml, 15), historical_claude_control=rubric(other, 15))


def numerical():
    rows = read(ROOT / "benchmarks/system/results.json")["runs"]
    require(len({(r["task"], r["seed"]) for r in rows}) == len(rows) == 14, "Unpaired task")
    comparisons = {}
    for trial, reference in [("neutral", "baseline"), ("neutral", "flaml"), ("guided", "neutral")]:
        values = []
        for r in rows:
            scores = r["scores"]
            if reference == "flaml" and scores.get(reference) is None:
                continue
            sign = 1 if r["higher_is_better"] else -1
            values.append((sign*scores[trial], sign*scores[reference]))
        comparisons[trial + "_vs_" + reference] = summarize(values)
    return comparisons


def placement(scores, value, lower):
    """All possible insertion positions, allowing arbitrary tie breaking."""
    require(scores and all(x.is_finite() for x in [*scores, value]), "Invalid score")
    better = sum(x < value if lower else x > value for x in scores)
    return [1 + better, 1 + better + scores.count(value)]


def fetch(root, cache, file, download):
    """Check all public files against Git LFS digests before parsing."""
    pointer = (root / file).read_bytes()
    if pointer.startswith(b"version https://git-lfs.github.com/spec/v1"):
        checksum = re.search(rb"^oid sha256:([a-f0-9]{64})$", pointer, re.M)[1].decode()
        path = cache / file
        if not path.exists() and download:
            url = f"https://media.githubusercontent.com/media/openai/mle-bench/{REVISION}/{file}"
            with urllib.request.urlopen(url, timeout=40) as response:
                data = response.read()
            require(hashlib.sha256(data).hexdigest() == checksum, f"Unexpected download for {file}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        data = path.read_bytes()
    else:
        data, checksum = pointer, hashlib.sha256(pointer).hexdigest()
    require(hashlib.sha256(data).hexdigest() == checksum, f"Changed file {file}")
    return data, checksum


def positions(task, data):
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    require(len(set(r["teamId"] for r in rows)) == len(rows) and
            all(r["hasScore"] == "True" for r in rows), "Unexpected board rows")
    scores = [Decimal(r["score"]) for r in rows]
    lower = LOWER[task["metric"]]
    require(scores == sorted(scores, reverse=not lower), "Unexpected score order")
    ranks = [placement(scores, Decimal(str(s["score"])), lower) for s in task["seeds"]]
    return dict(task=task["task"], sha256=task["board"], rows=len(scores), positions=ranks)


def agent_summary(name, run_reports, tasks, suite):
    _, _, model, published = GROUPS[name]
    values = {t["task"]: [] for t in tasks}
    runs, passed = [], 0
    for file, checksum, report in run_reports:
        rows = report["competition_reports"]
        by_id = {r["competition_id"]: r for r in rows}
        require(len(by_id) == len(rows) and by_id.keys() <= suite, "Unknown or duplicate task")
        medals = sum(r["any_medal"] for r in rows)
        require(medals == report["total_medals"], "Aggregate medal count differs")
        runs.append(dict(file=file, sha256=checksum, reported=len(rows), medals=medals))
        for t in tasks:
            row = by_id[t["task"]]
            require(row["is_lower_better"] == LOWER[t["metric"]], "Metric direction differs")
            require(row["valid_submission"] == (row["score"] is not None), "Invalid submission")
            passed += int(row["any_medal"])
            values[t["task"]].append(row["score"])
    overall = sum(r["medals"] for r in runs) * 100 / (len(suite)*len(runs))
    require(len(runs) == 3 and f"{overall:.2f}" == published, f"Wrong groups for {name}")
    return dict(model=model, suite_percent=published, passes_on_shared_tasks=passed,
                scores=values, files=runs)


def upstream(root, cache, download, tasks):
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    require(revision == REVISION, "Use the registered MLE-bench revision")
    suite = set((root/"experiments/splits/split75.txt").read_text().splitlines())
    require(len(suite) == 75, "Wrong split")
    boards = []
    for task in tasks:
        file = f"mlebench/competitions/{task['task']}/leaderboard.csv"
        raw, checksum = fetch(root, cache, file, download)
        require(checksum == task["board"], f"Different task board {file}")
        boards.append(positions(task, raw))
    agents = {}
    for name, (first, stem, _, _) in GROUPS.items():
        runs = []
        for n in range(first, first+3):
            file = f"runs/{stem}_group{n}/grading_report_group_{n}.json"
            raw, checksum = fetch(root, cache, file, download)
            runs.append((file, checksum, json.loads(raw)))
        agents[name] = agent_summary(name, runs, tasks, suite)
    return dict(boards=boards, agents=agents)


def build(root=None, cache=None, download=False):
    ledger = mle_progress.build()
    require(ledger == read(LEDGER) and ledger["revision"] == REVISION, "Local pilot ledger differs")
    tasks = ledger["measured"]
    refs = upstream(root, cache, download, tasks) if root else read(OUTPUT)["reference"]
    require(list(refs["agents"]) == list(GROUPS), "Wrong comparator panel")
    for board, task in zip(refs["boards"], tasks, strict=True):
        require((board["sha256"], board["task"]) == (task["board"], task["task"]), "Board mismatch")
    shared = {"SuperML pilots": {t["task"]: [s["score"] for s in t["seeds"]] for t in tasks}}
    shared.update({k: v["scores"] for k, v in refs["agents"].items()})
    medians = {}
    for name, values in shared.items():
        require(set(values) == set(shared["SuperML pilots"]), "Mismatched overlap")
        medians[name] = [median(v) if None not in v else None for v in
                         (values[t["task"]] for t in tasks)]
    return dict(revision=REVISION, pilot_sha256=hashlib.sha256(LEDGER.read_bytes()).hexdigest(),
                reviews=reviews(), numerical=numerical(), shared_task_medians=medians,
                shared_task_order=list(shared["SuperML pilots"]), reference=refs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if bool(args.upstream) != bool(args.cache) or (args.write or args.download) and not args.upstream:
        parser.error("Pass --upstream and --cache together for external checks or publication")
    result = build(args.upstream, args.cache, args.download)
    if args.write:
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    require(result == read(OUTPUT), "Comparison receipt is stale")
    print(json.dumps({k: v for k, v in result.items() if k != "reference"} |
                     {"reference_verified_against_upstream": bool(args.upstream)}, indent=2))


if __name__ == "__main__":
    main()
