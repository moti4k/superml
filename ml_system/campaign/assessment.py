"""Track exact comparable rank and gate transferable model changes."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

SHA256 = re.compile(r"[0-9a-f]{64}")
MATCH_FIELDS = ("task", "metric", "direction", "test_population_sha256", "evaluator_sha256", "precision")
RANKABLE = {"official_private", "official_final_replay"}


def finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def auc_pair_partition(pooled_auc, folds):
    """Partition a binary pooled OOF AUC into within-fold and cross-fold pair comparisons."""
    within_counts = [fold["positives"] * (fold["exams"] - fold["positives"]) for fold in folds]
    within = sum(within_counts)
    positives = sum(fold["positives"] for fold in folds)
    negatives = sum(fold["exams"] - fold["positives"] for fold in folds)
    cross = positives * negatives - within
    if within <= 0 or cross <= 0:
        raise ValueError("AUC partition requires within-fold and cross-fold positive-negative pairs")
    concordant_within = sum(
        pairs * fold["auc"] for pairs, fold in zip(within_counts, folds, strict=True) if pairs
    )
    return {"within_pairs": within, "cross_pairs": cross,
            "within_auc": concordant_within / within,
            "cross_auc": (pooled_auc * (within + cross) - concordant_within) / cross}


def comparable(a, b):
    for field in MATCH_FIELDS:
        if field not in a or field not in b or a[field] != b[field]:
            return False
    return (a["direction"] in {"min", "max"}
            and all(isinstance(a[field], str) and SHA256.fullmatch(a[field])
                    for field in ("evaluator_sha256", "test_population_sha256"))
            and type(a["precision"]) is int and 0 <= a["precision"] <= 16)


def rank_evidence(score, board):
    """Produce an insertion interval only for comparable official held evaluation."""
    if score.get("evidence") not in RANKABLE or board.get("evidence") != "official_final_leaderboard":
        return {"status": "incomparable", "reason": "requires an official metric on the official held population"}
    if not comparable(score, board) or not finite(score.get("score")):
        return {"status": "incomparable", "reason": "task, evaluator, held population, precision or metric mismatch"}
    scores = board.get("scores")
    if not isinstance(scores, list) or not scores or any(not finite(value) for value in scores):
        raise ValueError("Leaderboard scores must be a nonempty list of finite numbers")
    if type(board.get("complete")) is not bool:
        raise ValueError("Declare whether scores include the entire final leaderboard")
    orientation = 1 if score["direction"] == "max" else -1
    sections = [orientation * round(value, score["precision"]) for value in scores]
    if sections != sorted(sections, reverse=True):
        raise ValueError("Use score-ordered official ranks or the contiguous prefix starting at rank one")
    target = orientation * round(score["score"], score["precision"])
    strictly_better = sum(value > target for value in sections)
    tied = sum(value == target for value in sections)
    worst = strictly_better + tied + 1
    complete_tie_group = board["complete"] or target > sections[-1]
    result = {"status": "comparable", "rank_from": strictly_better + 1,
              "rank_to": worst if complete_tie_group else None, "seen_teams": len(sections)}
    for cutoff in (5, 10):
        if complete_tie_group and worst <= cutoff:
            result[f"top{cutoff}"] = "within"
        elif strictly_better >= cutoff:
            result[f"top{cutoff}"] = "outside"
        else:
            result[f"top{cutoff}"] = "undetermined"
    return result


@dataclass(frozen=True)
class Direction:
    """A positive gain always means the designated candidate won."""
    metric: str
    direction: str

    def gain(self, score, control):
        return (score - control) * (1 if self.direction == "max" else -1)


def promote(policy, receipts):
    """Require independent family evidence from disjoint confirmation tasks."""
    if set(policy["development_families"]) & set(policy["confirmation_families"]):
        raise ValueError("Confirmation families must be disjoint from development")
    if type(policy["minimum_positive_families"]) is not int or policy["minimum_positive_families"] < 1:
        raise ValueError("Set a positive number of independent wins")
    allowed = set(policy["confirmation_families"])
    expected = {(item["task"], item["seed"]): item["family"] for item in policy["confirmations"]}
    if not expected or len(expected) != len(policy["confirmations"]) or set(expected.values()) != allowed:
        raise ValueError("Declare each confirmation case and seed before evaluation")
    outcomes = {}
    for trial in receipts:
        key = (trial["task"], trial["seed"])
        if key not in expected or key in outcomes or trial["family"] != expected[key]:
            raise ValueError("Unexpected or duplicate confirmation trial")
        if trial["policy_sha256"] != policy["candidate_sha256"]:
            raise ValueError("Candidate was changed after registration")
        candidate, control = trial["candidate"], trial["control"]
        if not comparable(candidate, control) or candidate["task"] != trial["task"]:
            raise ValueError("Confirmation candidate and control use different evaluation conditions")
        if candidate.get("artifact_sha256") == control.get("artifact_sha256") or not all(
            isinstance(arm.get("artifact_sha256"), str) and SHA256.fullmatch(arm["artifact_sha256"])
            and finite(arm.get("score")) for arm in (candidate, control)
        ):
            raise ValueError("Confirmation requires distinct pinned artifacts and finite scores")
        low, high = trial["paired_gain_interval"]
        if not finite(low) or not finite(high) or low > high:
            raise ValueError("Invalid paired gain interval")
        gain = Direction(candidate["metric"], candidate["direction"]).gain(candidate["score"], control["score"])
        outcomes[key] = {"family": expected[key], "positive": gain > 0 and low > 0,
                         "regression": gain < 0 and high < 0, "gain": gain}
    missing = [{"task": task, "seed": seed} for task, seed in expected.keys() - outcomes.keys()]
    missing.sort(key=lambda item: (item["task"], item["seed"]))
    wins, regressions = [], []
    for family in sorted(allowed):
        results = [outcomes[key] for key, value in expected.items() if value == family and key in outcomes]
        if len(results) != list(expected.values()).count(family):
            continue
        if all(result["positive"] for result in results):
            wins.append(family)
        if any(result["regression"] for result in results):
            regressions.append(family)
    checks = {"complete": not missing, "independent_wins": len(wins) >= policy["minimum_positive_families"],
              "no_credible_regression": not regressions}
    return {"promote": all(checks.values()), "checks": checks, "winning_families": wins,
            "regressing_families": regressions, "missing": missing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("rank", "promote"))
    parser.add_argument("registration", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    left, right = (json.loads(path.read_text()) for path in (args.registration, args.receipt))
    result = (rank_evidence(left, right) if args.command == "rank" else promote(left, right))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
