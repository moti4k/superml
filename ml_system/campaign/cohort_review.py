"""Verify cohort membership, sealed plans, and the provenance of final ranks."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .assessment import SHA256, auc_pair_partition, rank_evidence
from .blind import digest


def relative(directory, name):
    path = (directory / name).resolve()
    if not path.is_relative_to(directory.resolve()) or not path.is_file():
        raise ValueError(f"Unknown cohort artifact: {name}")
    return path


def read(path):
    return json.loads(path.read_text())


def verify_artifacts(report_path, report, paths):
    for item in report["artifacts"].values():
        path = relative(report_path.parent, item["filename"])
        if path not in paths or sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Unverified or unregistered artifact: {item['filename']}")


def verify_expression(directory, entry, artifacts, scope, slug):
    protocol_bytes = relative(directory, entry["expression_protocol"]).read_bytes()
    protocol = json.loads(protocol_bytes)
    protocol_hash = sha256(protocol_bytes).hexdigest()
    report_path = relative(directory, entry["expression_report"])
    report = read(report_path)
    registered = report["registration"]
    if (report_path not in artifacts or protocol["case"] != slug or report["case"] != slug
            or report["evaluation_scope"] != scope or protocol["evaluation_scope"] != scope
            or protocol["blind_plan_sha256"] != entry["blind_plan_sha256"]
            or report["protocol_sha256"] != protocol_hash or registered["protocol_sha256"] != protocol_hash
            or registered["source_sha256"] != protocol["source"]["archive_sha256"]):
        raise ValueError("The expression evidence differs from its protocol or blind plan")
    verify_artifacts(report_path, report, artifacts)
    autosomes = {f"chr{i}" for i in range(1, 23)}
    held = set()
    scored = {row["fold"]: row for row in report["folds"]}
    if (len(scored) != len(report["folds"]) or len(scored) != protocol["fitting"]["folds"]
            or len(registered["folds"]) != len(scored)):
        raise ValueError("The expression report must cover the registered folds")
    for row in registered["folds"]:
        identifier = row["fold"]
        chromosomes, trained = set(row["held_chromosomes"]), set(row["fit_chromosomes"])
        receipt = scored[identifier]["prediction_receipt"]
        if (held & chromosomes or chromosomes & trained or (chromosomes | trained) != autosomes
                or receipt["fold_sha256"] != digest(row)
                or receipt["predictions_sha256"] != report["artifacts"][f"fold-{identifier}"]["sha256"]
                or set(receipt["models"]) != set(protocol["fitting"]["arms"])
                or receipt["fit_budget"]["attempts"] != protocol["fitting"]["max_fits_per_fold"]):
            raise ValueError("The expression folds or predictions do not match the registration")
        held |= chromosomes
    if (held != autosomes or set(report["by_chromosome"]) != held
            or sum(row["held_gene_count"] for row in registered["folds"]) != registered["data_audit"]["matched_autosomal"]):
        raise ValueError("The expression evaluation must account for the entire held population")


def verify_kneemri(directory, entry, artifacts, scope, slug):
    protocol_bytes = relative(directory, entry["kneemri_protocol"]).read_bytes()
    spec = json.loads(protocol_bytes)
    report_path = relative(directory, entry["kneemri_report"])
    report = read(report_path)
    registration = report["registration"]
    execution = report["execution"]
    models = {f"{arm}_{seed}" for arm in spec["arms"] for seed in spec["seeds"]}
    if (report_path not in artifacts or spec["case"] != slug or report["case"] != slug
            or spec["evaluation_scope"] != scope or report["evaluation_scope"] != scope
            or spec["blind_plan_sha256"] != entry["blind_plan_sha256"]
            or sha256(protocol_bytes).hexdigest() != registration["protocol_sha256"]
            or registration["exams"] != spec["source"]["metadata_exams"]
            or report["bootstrap_draws"] != spec["bootstrap"]["draws"]
            or not execution["prep_network_namespace_probed"]
            or not execution["fit_network_and_input_denials_probed"]
            or set(report["auc"]) != models or not all(0 <= score <= 1 for score in report["auc"].values())):
        raise ValueError("KneeMRI result differs from the frozen source, plan or scoring protocol")
    folds = report["folds"]
    if ([row["fold"] for row in folds] != list(range(spec["folds"]))
            or len(registration["folds"]) != len(folds)
            or sum(row["exams"] for row in folds) != registration["exams"]
            or sum(row["positives"] for row in folds) != report["positives"]):
        raise ValueError("KneeMRI result does not cover the registered held population")
    prediction_hashes = []
    for registered, observed in zip(registration["folds"], folds, strict=True):
        receipt = observed["prediction_receipt"]
        hashes = [receipt["predictions_sha256"], *(model["sha256"] for model in receipt["models"].values())]
        if (registered["fold"] != observed["fold"] or registered["held_exams"] != observed["exams"]
                or registered["fit_exams"] + observed["exams"] != registration["exams"]
                or receipt["fold_sha256"] != digest(registered)
                or set(receipt["models"]) != models or set(observed["auc"]) != models
                or not all(0 <= score <= 1 for score in observed["auc"].values())
                or receipt["budget"]["attempts"] != spec["fit"]["max_fits_per_fold"]
                or receipt["budget"]["refit"]["ok"] != len(models)
                or any(model["export_check"] != "exact" for model in receipt["models"].values())
                or not all(SHA256.fullmatch(value) for value in hashes)):
            raise ValueError("KneeMRI fitted model or prediction receipt differs from the registered fold")
        prediction_hashes.append(receipt["predictions_sha256"])
    binding = report["plan_binding_correction"]
    previous_reference = binding["original_plan_reference"].encode()
    recorded_reference = spec["blind_plan_sha256"].encode()
    reconstructed = protocol_bytes.replace(recorded_reference, previous_reference, 1)
    if (reconstructed == protocol_bytes or binding["original_protocol_sha256"] != sha256(reconstructed).hexdigest()
            or not binding["only_protocol_metadata_changed"] or not binding["predictions_and_grades_identical"]):
        raise ValueError("The corrected plan binding must preserve the tested KneeMRI protocol")
    replay = report["replay"]
    if (replay["predictions_sha256"] != prediction_hashes or len(set(prediction_hashes)) != len(folds)
            or replay["protocol_sha256"] != binding["original_protocol_sha256"]
            or replay["matching_model_artifacts"] != len(folds) * len(models)
            or not replay["registration_identical"] or not replay["grades_identical"]):
        raise ValueError("KneeMRI replay does not account for the original folds and grades")
    diagnostic = {key: auc_pair_partition(score, [
        {**fold, "auc": fold["auc"][key]} for fold in folds
    ]) for key, score in report["auc"].items()}
    if report["post_hoc_auc_pair_partition"] != diagnostic:
        raise ValueError("KneeMRI AUC pair diagnostic differs from the held-fold results")


def verify_localization(directory, entry, artifacts, scope, slug):
    protocol = relative(directory, entry["localization_protocol"]).read_bytes()
    spec = json.loads(protocol)
    report_path = relative(directory, entry["localization_report"])
    report = read(report_path)
    registration = report["registration"]
    scores, replay = report["scores"], report["replay"]
    references = spec["source"]["repositories"]
    arms = set(spec["retrieval"]["arms"])
    if (report_path not in artifacts or report["case"] != slug or spec["case"] != slug
            or report["evaluation_scope"] != scope or spec["evaluation_scope"] != scope
            or spec["blind_plan_sha256"] != entry["blind_plan_sha256"]
            or sha256(protocol).hexdigest() != registration["protocol_sha256"]
            or registration["source_sha256"] != spec["source"]["sha256"]
            or set(scores) != arms or set(report["by_repository"]) != set(references)
            or set(registration["selected_by_repository"]) != set(references)):
        raise ValueError("Localization scores differ from the frozen source, recipes or blind plan")
    issues = registration["issues"]
    if (not 0 < issues <= spec["context"]["max_cases"]
            or not 0 < registration["snapshots"] <= issues
            or sum(registration["selected_by_repository"].values()) != issues
            or len(report["rank_receipt"]["snapshot_profiles"]) != registration["snapshots"]
            or any(row["issues"] != issues or not 0 <= row["recall"] <= 1 for row in scores.values())
            or any(set(panel) != arms or any(row["issues"] != registration["selected_by_repository"][repo]
                                            for row in panel.values())
                   for repo, panel in report["by_repository"].items())):
        raise ValueError("Localization score support does not match the held population")
    if (not SHA256.fullmatch(report["rank_receipt"]["predictions_sha256"])
            or replay["predictions_sha256"] != report["rank_receipt"]["predictions_sha256"]
            or not replay["scores_and_registration_identical"]
            or not all(phase["truth_and_parquet_denial_probed"] and phase["network_namespace_probed"]
                       for phase in (report["execution"], replay["isolated_execution"]))):
        raise ValueError("Localization evidence lacks a verified isolated replay")


def verify_competition_mirror(directory, entry, artifacts, scope, slug):
    protocol = read(relative(directory, entry["mirror_protocol"]))
    report_path = relative(directory, entry["mirror_report"])
    report = read(report_path)
    frozen = report["frozen"]
    registration = report["prepared"]
    export = report["unlabeled_export"]
    train = protocol["files"]["train.csv"]
    test = protocol["files"]["test.csv"]
    if (report_path not in artifacts or protocol["case"] != slug or report["case"] != slug
            or protocol["evidence"] != scope or report["evaluation_scope"] != scope
            or protocol["blind_plan_sha256"] != entry["blind_plan_sha256"]
            or report["blind_plan_sha256"] != entry["blind_plan_sha256"]
            or frozen["protocol_sha256"] != digest(protocol)
            or registration["contract_sha256"] != digest(protocol["contract"])
            or frozen["source_sha256"] != train["sha256"]
            or registration["source_sha256"] != train["sha256"]):
        raise ValueError("The mirror experiment differs from its protocol, source or sealed plan")
    panels = registration["panels"]
    held = report["held"]
    if (panels["train"]["rows"] + held["rows"] != train["rows"]
            or panels["holdout"]["rows"] != held["rows"]
            or panels["holdout"]["ids_sha256"] != frozen["held_ids_sha256"]
            or not 0 < held["positive"] < held["rows"]
            or set(held["auc"]) != set(protocol["recipes"])
            or any(not 0 <= score <= 1 for score in held["auc"].values())
            or export["rows"] != test["rows"] or export["refit_rows"] != train["rows"]
            or export["selected"] != frozen["selected"]
            or export["ids_sha256"] != report["test"]["test_ids_sha256"]
            or not SHA256.fullmatch(export["sha256"])):
        raise ValueError("The mirror scores and test export do not match registered rows")
    repeat = report["repeat"]
    if (repeat["models"] != frozen["models"]
            or repeat["predictions_sha256"] != frozen["predictions_sha256"]
            or repeat["submission_sha256"] != export["sha256"]
            or repeat["export_model_sha256"] != export["model_sha256"]):
        raise ValueError("Independent repeat hashes differ from the mirror result")


def keyed(rows):
    by_slug = {row["slug"]: row for row in rows}
    if len(by_slug) != len(rows):
        raise ValueError("A competition occurs more than once")
    return by_slug


def audit(ledger_path, seal_path):
    directory = ledger_path.parent
    ledger = read(ledger_path)
    cohort = keyed(read(relative(directory, ledger["cohort"]))["selected"])
    entries = keyed(ledger["cases"])
    seals = keyed(read(seal_path))
    if (set(cohort) != set(entries) or set(cohort) != set(seals)
            or len(cohort) != ledger["frozen_case_count"]):
        raise ValueError("The audit must account for the entire frozen cohort")
    if len({receipt["receipt"] for receipt in seals.values()}) != len(cohort):
        raise ValueError("Different competitions must have distinct sealed plans")
    proofs = []
    observed_scopes = Counter()
    for slug, entry in entries.items():
        competition = cohort[slug]
        sealed = seals[slug]
        if competition["case"] != entry["case"] or sealed["receipt"] != entry["blind_receipt"]:
            raise ValueError(f"Incorrect plan or cohort mapping for {slug}")
        plan = read(relative(directory, sealed["receipt"]))
        if (plan["plan_sha256"] != digest(plan["plan"]) or plan["plan_sha256"] != entry["blind_plan_sha256"]
                or sealed["plan_sha256"] != plan["plan_sha256"] or sealed["brief_sha256"] != plan["brief_sha256"]
                or plan["status"] != "committed" or not plan["tool_audit"]["turn_completed"]
                or plan["tool_audit"]["unexpected_item_types"]):
            raise ValueError(f"Plan did not pass the blind freeze for {slug}")
        artifacts = [relative(directory, path) for path in entry["artifacts"]]
        scope = entry["measurement_scope"]
        score_ref, board_ref = entry.get("official_score_receipt"), entry.get("official_board_receipt")
        if bool(score_ref) != bool(board_ref):
            raise ValueError("Official ranking needs independent score and leaderboard receipts")
        rank = None
        if score_ref:
            score = read(relative(directory, score_ref))
            board = read(relative(directory, board_ref))
            if score.get("task") != slug or score.get("score") != entry["official_superml_score"]:
                raise ValueError("Official score receipt is not for the frozen case")
            rank = rank_evidence(score, board)
            if rank["status"] != "comparable" or rank["top5"] != entry["official_top_five"]:
                raise ValueError(f"Unexpected ranking evidence for {slug}")
        elif entry["official_superml_score"] is not None or entry["official_top_five"] is not None:
            raise ValueError("Official claims are not backed by a comparable score")
        if scope in {"train_holdout", "source_only", "organizer_open_replay", "organizer_simulator"} and not artifacts:
            raise ValueError("A numerical evidence scope needs a report")
        if scope == "external_trace_replay":
            protocol = relative(directory, entry["trace_protocol"]).read_bytes()
            protocol_hash = sha256(protocol).hexdigest()
            reports = [read(path) for path in artifacts]
            if json.loads(protocol)["case"] != slug or not any(
                report.get("case") == slug and report.get("evaluation_scope") == "public_author_calibration_logs"
                and report.get("protocol_sha256") == protocol_hash
                and report.get("episodes", 0) > 0 and report.get("tasks", 0) > 0 for report in reports
            ):
                raise ValueError("A published trace replay needs its own matching cohort receipt")
        if scope == "competition_train_mirror_holdout":
            verify_competition_mirror(directory, entry, artifacts, scope, slug)
        if scope == "external_e047_chromosome_holdout":
            verify_expression(directory, entry, artifacts, scope, slug)
        if scope == "external_kneemri_single_series_acl_holdout":
            verify_kneemri(directory, entry, artifacts, scope, slug)
        if scope == "external_swebench_snapshot_file_localization":
            verify_localization(directory, entry, artifacts, scope, slug)
        if scope == "synthetic_clip_component":
            protocol = relative(directory, entry["simulation_protocol"]).read_bytes()
            primary_path = relative(directory, entry["simulation_report"])
            primary = read(primary_path)
            if (primary_path not in artifacts or json.loads(protocol)["case"] != slug
                    or primary["case"] != slug or primary["evaluation_scope"] != scope
                    or primary["protocol_sha256"] != sha256(protocol).hexdigest()
                    or set(primary["evaluation"]) != {"held", "stress"}):
                raise ValueError("A synthetic vision result needs its registered paired held panels")
            verify_artifacts(primary_path, primary, artifacts)
            transfer_path = relative(directory, entry["transfer_report"])
            transfer = read(transfer_path)
            transfer_protocol = relative(directory, entry["transfer_protocol"]).read_bytes()
            specification = json.loads(transfer_protocol)
            if (transfer_path not in artifacts or specification["case"] != slug or transfer["case"] != slug
                    or transfer["evaluation_scope"] != specification["evaluation_scope"]
                    or transfer["registration"]["protocol_sha256"] != sha256(transfer_protocol).hexdigest()
                    or specification["synthetic_protocol_sha256"] != primary["protocol_sha256"]
                    or transfer["predictions"]["model_sha256"] != primary["artifacts"]["model.json"]["sha256"]
                    or set(transfer["videos"]) != set(specification["sources"])):
                raise ValueError("The external transfer must match its protocol and the sealed synthetic model")
            verify_artifacts(transfer_path, transfer, artifacts)
        if entry.get("access_artifact"):
            access = read(relative(directory, entry["access_artifact"]))
            if not any(row["slug"] == slug for row in access["cases"]):
                raise ValueError("The access receipt does not cover this competition")
        observed_scopes[scope] += 1
        proofs.append({"case": entry["case"], "slug": slug, "blind_plan_sha256": plan["plan_sha256"],
                       "scope": scope, "artifact_count": len(artifacts), "rank": rank})
    return {"frozen_cases": len(proofs), "verified_blind_plans": len(proofs),
            "verified_official_ranks": sum(row["rank"] is not None for row in proofs),
            "measurement_scopes": dict(sorted(observed_scopes.items())), "cases": proofs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("seals", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.ledger, args.seals), indent=2))


if __name__ == "__main__":
    main()
