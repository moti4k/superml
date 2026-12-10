"""Verify cohort membership, sealed plans, and the provenance of final ranks."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .assessment import rank_evidence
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
