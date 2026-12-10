"""Replay a contract-driven image workflow with the MLE-bench Cactus evaluator."""

import argparse
from copy import deepcopy
from pathlib import Path

import pandas as pd

from benchmarks.campaign.mle_spooky_trial import verified_board
from ml_system.campaign.mle_replay import official, verify
from ml_system.fit_budget import sha
from ml_system.runner import write_json
from ml_system.sealed import read
from ml_system.sealed_images import POSITIVE
from ml_system.workflow import run


def trial(protocol, reference, source, board, out, masks):
    spec = read(protocol)
    adapter = official(reference, spec, "grade")
    from mlebench.grade_helpers import Grader

    verified_board(reference, spec, board)
    data = {part: verify(source / part, checks) for part, checks in spec["prepared_checks"].items()}
    workflow_mains, replayed = {}, {}
    out.mkdir(exist_ok=True)
    for replay, seeds in ((False, spec["seeds"]), (True, spec["replay_seeds"])):
        for seed in seeds:
            label = f"{'repeat' if replay else 'run'}-{seed}"
            contract = deepcopy(spec["contract"])
            contract["search"]["seed"] = seed
            path = out / f"contract-{seed}.json"
            if path.exists() and read(path) != contract:
                raise ValueError("The replicate contract changed")
            write_json(path, contract)
            location = out / label
            targets = [out / name / "private/targets.parquet" for name in (*workflow_mains, *replayed)]
            result = run(path, source, location, isolation="macos", held_copies=(board, *masks, *targets))
            if not result["isolation"]["filesystem_and_network_denials_probed"]:
                raise ValueError("Image fit lacked the required held-label isolation")
            if result["export"]["checks"] != dict.fromkeys(contract["search"]["recipes"], "exact"):
                raise ValueError("A declared recipe is missing its export verification")
            if replay:
                replayed[label] = result
            else:
                workflow_mains[label] = result

    grader = Grader("auc-roc", f"mlebench.competitions.{spec['task']}.grade:grade")
    standing = pd.read_csv(board)
    ids = pd.read_csv(source / "public/sample_submission.csv")["id"]
    answers = pd.read_csv(source / "private/test.csv")
    if not ids.equals(answers["id"]):
        raise ValueError("The sample and held labels differ in order or population")
    results = {}
    for label, workflow in workflow_mains.items():
        local = workflow["evaluation"]
        scores = {}
        for recipe, measured in local["recipe_scores"].items():
            path = out / label / "sealed" / f"{recipe}.csv"
            if sha(path) != local["sealed"]["files"][path.name]:
                raise ValueError("Predictions changed since the independent workflow grade")
            predictions = pd.read_csv(path)
            if not predictions["id"].equals(ids):
                raise ValueError("The MLE-bench export does not match the official roster")
            scores[recipe] = grader(predictions.rename(columns={POSITIVE: "has_cactus"}), answers)
            if scores[recipe] != round(measured, 5):
                raise ValueError("The official evaluator and independent AUC disagree")
        selected = local["sealed"]["recipe"]
        results[label] = {"workflow": workflow, "official_auc": scores,
                          "development": read(out / label / "search/selection.json"),
                          "selected_thresholds": grader.rank_score(scores[selected], standing)}

    checks = {}
    for label, second in replayed.items():
        original_label = label.replace("repeat-", "run-")
        first = workflow_mains[original_label]
        anchor_files = ("public/development.json", "search/plan.json", "search/research.json", "search/selection.json")
        matches = {path: sha(out / original_label / path) == sha(out / label / path) for path in anchor_files}
        exports = first["evaluation"]["sealed"]["files"]
        forecast_files = sorted(name for name in exports if name.endswith(".csv"))
        if (not all(matches.values()) or any(exports[name] != second["evaluation"]["sealed"]["files"][name]
                for name in forecast_files) or first["evaluation"]["recipe_scores"] != second["evaluation"]["recipe_scores"]):
            raise ValueError("The image development procedure or frozen forecasts changed on replay")
        checks[label] = {"matched_plans": matches, "matching_export_sha256": forecast_files,
                         "matching_model_sha256": sorted(name for name in exports if name.endswith(".joblib")
                            and exports[name] == second["evaluation"]["sealed"]["files"][name]),
                         "isolation": second["isolation"]}

    gate = all(
        r["workflow"]["evaluation"]["d4_gain"] > 0 and r["workflow"]["evaluation"]["d4_paired_interval"][0] > 0
        for r in results.values()
    )
    write_json(out / "comparison.json", {"experiment": spec["experiment"], "task": spec["task"],
               "scope": spec["scope"], "protocol_sha256": sha(protocol), "trial_sha256": sha(Path(__file__)),
               "mlebench_commit": spec["mlebench_commit"], "grader_sha256": sha(Path(adapter.__file__)),
               "leaderboard_sha256": sha(board), "official_csvs": data, "results": results, "replay": checks,
               "positive_augmentation_gate": gate, "kaggle_final_rank": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "reference", "source", "board", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--hide-held-copy", type=Path, action="append", default=[])
    args = parser.parse_args()
    trial(args.protocol, args.reference, args.source, args.board, args.out, args.hide_held_copy)


if __name__ == "__main__":
    main()
