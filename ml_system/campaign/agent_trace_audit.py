"""Recompute published agent experiments and compare policies on held repositories."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np


ENDPOINTS = ("working_tree_pass", "strict_submit_pass")
EPISODE_FIELDS = {
    "working_tree_pass": "pass", "strict_submit_pass": "strict_pass",
    "virtual_seconds": "virtual_seconds", "tool_calls": "tool_calls",
}


def source_rows(protocol, cache):
    cache.mkdir(parents=True, exist_ok=True)
    repository = protocol["source"].removeprefix("https://github.com/")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository) or not re.fullmatch(r"[a-f0-9]{40}", protocol["commit"]):
        raise ValueError("Expected an immutable source revision")
    for filename, registered in protocol["files"].items():
        if Path(filename).name != filename:
            raise ValueError("Invalid cache filename")
        path = cache / filename
        if path.is_file():
            payload = path.read_bytes()
        else:
            url = f'https://raw.githubusercontent.com/{repository}/{protocol["commit"]}/{quote(registered["path"])}'
            with urlopen(url, timeout=30) as stream:
                payload = stream.read(2_000_001)
        if len(payload) > 2_000_000 or sha256(payload).hexdigest() != registered["sha256"]:
            raise ValueError(f"Trace digest mismatch: {filename}")
        if not path.exists():
            path.write_bytes(payload)
        lines = payload.splitlines()
        if len(lines) != registered["rows"]:
            raise ValueError(f"Wrong row count: {filename}")
        for line in lines:
            item = json.loads(line)
            # Only keep metadata, terminal verdicts and costs. Source code and rollout text are never replayed.
            fields = (*EPISODE_FIELDS.values(), "task_id", "phase", "arm", "harness_arm",
                      "seed", "patch_submitted", "temperature", "thinking_budget")
            yield {key: item[key] for key in fields}


def prepare_panel(rows, protocol):
    panels = defaultdict(dict)
    repositories = {}
    for row in rows:
        task = row["task_id"]
        key = tuple(row[name] for name in ("phase", "arm", "harness_arm", "seed"))
        repo = re.fullmatch(r"([a-z0-9]+)[_-].+", task)
        if not repo or task in panels[key]:
            raise ValueError("Task identifier is invalid or duplicated inside an arm")
        if any(type(row[key]) is not bool for key in ("pass", "strict_pass", "patch_submitted")):
            raise ValueError("Expected boolean author verdicts")
        if row["strict_pass"] != (row["pass"] and row["patch_submitted"]):
            raise ValueError("The strict verdict differs from the declared scoring rule")
        if row["virtual_seconds"] < 0 or not np.isfinite(row["virtual_seconds"]):
            raise ValueError("Invalid recorded time")
        repositories[task] = repo.group(1)
        panels[key][task] = row
    if len(repositories) != protocol["tasks"] or len(set(repositories.values())) != protocol["repository_count"]:
        raise ValueError("Published task population differs from the registration")
    if any(set(group) != set(repositories) for group in panels.values()):
        raise ValueError("All arms must cover the same complete task set")
    if any(len({(row["temperature"], row["thinking_budget"]) for row in group.values()}) != 1
           for group in panels.values()):
        raise ValueError("A named configuration mixes different recorded serving settings")
    return dict(panels), repositories


def task_summary(rows, budget):
    return {
        "tasks": len(rows),
        "working_tree_pass": sum(row["pass"] for row in rows),
        "strict_submit_pass": sum(row["strict_pass"] for row in rows),
        "explicit_submissions": sum(row["patch_submitted"] for row in rows),
        "mean_virtual_seconds": float(np.mean([row["virtual_seconds"] for row in rows])),
        "logged_seconds_over_nominal_cap": sum(row["virtual_seconds"] > budget for row in rows),
    }


def paired(candidate, control, repositories, options, by_repo):
    if set(candidate) != set(control):
        raise ValueError("Paired comparisons require identical task ids")
    groups = defaultdict(list)
    for task in sorted(candidate):
        a, b = candidate[task], control[task]
        values = [int(a[EPISODE_FIELDS[name]]) - int(b[EPISODE_FIELDS[name]]) for name in ENDPOINTS]
        groups[repositories[task] if by_repo else task].append(values)
    clusters = np.array([[len(items), *np.sum(items, axis=0)] for items in groups.values()])
    rng = np.random.default_rng(options["seed"])
    sampled = clusters[rng.integers(len(clusters), size=(options["draws"], len(clusters)))].sum(axis=1)
    distributions = sampled[:, 1:] / sampled[:, :1]
    result = {"bootstrap_units": len(clusters), "grouping": "repository" if by_repo else "task"}
    for i, endpoint in enumerate(ENDPOINTS):
        field = EPISODE_FIELDS[endpoint]
        wins = sum(candidate[task][field] and not control[task][field] for task in candidate)
        losses = sum(control[task][field] and not candidate[task][field] for task in candidate)
        result[endpoint] = {
            "wins": wins, "losses": losses, "delta": (wins - losses) / len(candidate),
            "paired_95_interval": np.quantile(distributions[:, i], [.025, .975]).tolist(),
        }
    return result


def choose_config(arms, fit, field):
    return max(arms, key=lambda arm: sum(row[field] for row in fit[arm]))


def select_policy(panels, repositories, protocol, spec):
    arms = spec["arms"]
    select_seed, test_seed = spec["select_seed"], spec["test_seed"]
    training = {arm: panels[("phase1", arm, None, select_seed)] for arm in arms}
    test = {arm: panels[("phase1", arm, None, test_seed)] for arm in arms}
    if any(row["temperature"] != spec["temperature"] for given in (training, test)
           for rows in given.values() for row in rows.values()):
        raise ValueError("The registered routing arms have mismatched temperatures")
    control = test[spec["fixed_control"]]
    result = {"arms": arms, "select_seed": select_seed, "test_seed": test_seed, "policies": {}}
    for endpoint in protocol["primary_policy"]["policies"]:
        field = EPISODE_FIELDS[endpoint]
        prediction, choices = {}, {}
        for repo in sorted(set(repositories.values())):
            fit = {arm: [row for task, row in rows.items() if repositories[task] != repo]
                   for arm, rows in training.items()}
            selected = choose_config(arms, fit, field)
            held = {task: row for task, row in test[selected].items() if repositories[task] == repo}
            prediction.update(held)
            choices[repo] = {"selected": selected, "held_tasks": len(held)}
        result["policies"][endpoint] = {
            "choice_by_held_repository": choices,
            "score": task_summary(list(prediction.values()), protocol["author_virtual_budget_seconds"]),
            "control": task_summary(list(control.values()), protocol["author_virtual_budget_seconds"]),
            "comparison": paired(prediction, control, repositories, protocol["bootstrap"], by_repo=True),
        }
    return result


def run(protocol, cache):
    rows = list(source_rows(protocol, cache))
    panels, repositories = prepare_panel(rows, protocol)
    budget = protocol["author_virtual_budget_seconds"]
    phases = [
        {"configuration": list(key), "temperature": next(iter(panel.values()))["temperature"],
         "thinking_budget": next(iter(panel.values()))["thinking_budget"],
         **task_summary(list(panel.values()), budget)}
        for key, panel in sorted(panels.items())
    ]
    contrasts = []
    for spec in protocol["fixed_contrasts"]:
        a, b = (panels[tuple(spec[role])] for role in ("candidate", "control"))
        contrasts.append({**spec, "comparison": paired(a, b, repositories, protocol["bootstrap"], by_repo=False)})
    primary = select_policy(panels, repositories, protocol, protocol["primary_policy"])
    replication = []
    for a, b in protocol["replication_policy"]["directions"]:
        spec = {**protocol["primary_policy"], **protocol["replication_policy"], "select_seed": a, "test_seed": b}
        replication.append(select_policy(panels, repositories, protocol, spec))
    promotion = {
        endpoint: all(run["policies"][endpoint]["comparison"]["working_tree_pass"]["paired_95_interval"][0] > 0
                      for run in replication)
        for endpoint in ENDPOINTS
    }
    return {
        "experiment": protocol["experiment"], "case": protocol["case"],
        "evaluation_scope": "public_author_calibration_logs", "scope": protocol["scope"], "episodes": len(rows),
        "tasks": len(repositories), "repositories": dict(sorted(Counter(repositories.values()).items())),
        "scoring_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "phase_summaries": phases, "fixed_contrasts": contrasts, "leave_one_repository_out": primary,
        "seed_direction_replication": replication, "promoted": promotion,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    protocol_bytes = args.protocol.read_bytes()
    report = run(json.loads(protocol_bytes), args.cache)
    report["protocol_sha256"] = sha256(protocol_bytes).hexdigest()
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
