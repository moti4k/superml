"""Compare frozen competition plans with source-grounded mechanism graphs."""

import argparse
from collections import defaultdict
from decimal import Decimal
from html import escape
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from .blind import digest


IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9-]*")
STAGES = {"validation", "preprocessing", "data", "features", "retrieval", "ranking", "architecture", "model",
          "training", "ensemble", "evaluation", "postprocessing", "inference"}


def mechanisms(graph):
    return {(node["stage"], node["method"]): node for node in graph["nodes"]}


def edges(graph):
    by_id = {node["id"]: (node["stage"], node["method"]) for node in graph["nodes"]}
    return {(by_id[parent], by_id[node["id"]]) for node in graph["nodes"] for parent in node["requires"]}


def verify_graph(graph):
    if not IDENTIFIER.fullmatch(graph["case"]) or not IDENTIFIER.fullmatch(graph["slug"]):
        raise ValueError("Use lowercase case and competition identifiers")
    nodes = graph["nodes"]
    keys = [node["id"] for node in nodes]
    if not keys or len(set(keys)) != len(keys) or len(mechanisms(graph)) != len(nodes):
        raise ValueError("Each graph needs distinct node and stage-method identifiers")
    if graph["role"] not in {"superml_plan", "ranked_reference"}:
        raise ValueError("Use a frozen plan or a ranked reference")
    if graph["role"] == "ranked_reference":
        if type(graph["rank"]) is not int or not 1 <= graph["rank"] <= 10:
            raise ValueError("A ranked reference needs a verified top-ten placement")
        if urlsplit(graph["rank_evidence"]).scheme != "https":
            raise ValueError("A ranked reference needs a public placement source")
    available = set(keys)
    remaining = {}
    for node in nodes:
        if not IDENTIFIER.fullmatch(node["id"]) or not IDENTIFIER.fullmatch(node["method"]):
            raise ValueError("Use stable lowercase node and method identifiers")
        if node["stage"] not in STAGES or not node["label"].strip():
            raise ValueError("Each node needs a processing stage and readable label")
        dependencies = node["requires"]
        if len(set(dependencies)) != len(dependencies) or not set(dependencies) <= available:
            raise ValueError("A dependency is repeated or missing")
        evidence = node.get("evidence")
        if not isinstance(evidence, str) or not evidence:
            raise ValueError("Each node needs its plan or source anchor")
        if graph["role"] == "ranked_reference":
            if node.get("evidence_kind") not in {"code", "author_report"} or urlsplit(evidence).scheme != "https":
                raise ValueError("Each reference node needs the type and link for its evidence")
            if node["evidence_kind"] == "code":
                resolved = urlsplit(evidence)
                git_lines = resolved.hostname == "github.com" and re.search(
                    r"/blob/[a-f0-9]{40}/[^#]+#L\d+(?:-L\d+)?$", evidence)
                digit_line = type(node.get("line")) is int and node["line"] > 0
                cell = node.get("cell")
                kaggle_snapshot = (
                    resolved.hostname == "www.kaggle.com" and resolved.path.startswith("/code/")
                    and re.fullmatch(r"[a-f0-9]{64}", node.get("snapshot_sha256", ""))
                    and digit_line and (type(cell) is int and cell > 0 or node.get("source_format") == "python")
                )
                git_notebook = (
                    resolved.hostname == "github.com"
                    and re.fullmatch(r"/[^/]+/[^/]+/blob/[a-f0-9]{40}/.+\.ipynb", resolved.path)
                    and re.fullmatch(r"[a-f0-9]{64}", node.get("snapshot_sha256", ""))
                    and digit_line and type(cell) is int and cell > 0
                )
                if not (git_lines or kaggle_snapshot or git_notebook):
                    raise ValueError("Pin code to commit lines or a hashed notebook and code cell")
        remaining[node["id"]] = set(dependencies)
    while remaining:
        ready = {node for node, parents in remaining.items() if not parents}
        if not ready:
            raise ValueError("The method graph contains a cycle")
        remaining = {node: parents - ready for node, parents in remaining.items() if node not in ready}


def verify_plan(graph, directory):
    name = f"receipts/{graph['case']}.json"
    receipt = json.loads((directory / name).read_text())
    audit = receipt["tool_audit"]
    if (receipt["case"] != graph["case"] or receipt["status"] != "committed"
            or not audit["turn_completed"] or audit["unexpected_item_types"]
            or digest(receipt["plan"]) != graph["frozen_plan_sha256"]
            or receipt["plan_sha256"] != graph["frozen_plan_sha256"]):
        raise ValueError("The plan or its source-blind audit does not match the freeze")
    for node in graph["nodes"]:
        evidence, sep, pointer = node["evidence"].partition("#/plan/")
        if evidence != name or not sep:
            raise ValueError("Each planned node must point to the sealed receipt")
        value = receipt["plan"]
        try:
            for part in pointer.split("/"):
                value = value[int(part)] if isinstance(value, list) else value[part]
        except (IndexError, ValueError, TypeError, KeyError) as error:
            raise ValueError(f"Unknown plan anchor for {node['id']}") from error


def verified_standings(plans, references, scoreboards):
    cases = {plan["case"]: plan for plan in plans}
    boards = {board["case"]: board for board in scoreboards}
    if set(cases) != set(boards) or len(boards) != len(scoreboards):
        raise ValueError("Use one scoreboard per frozen case")
    standings = {}
    for case, board in boards.items():
        teams = board["teams"]
        scores = [Decimal(team["score"]) for team in teams]
        direction = board["direction"]
        if (board["slug"] != cases[case]["slug"] or urlsplit(board["source"]).scheme != "https"
                or [team["rank"] for team in teams] != list(range(1, 11))
                or len({team["team_id"] for team in teams}) != len(teams)
                or direction not in {"min", "max"}
                or not all(score.is_finite() for score in scores)
                or scores != sorted(scores, reverse=direction == "max")):
            raise ValueError("Record the contiguous final top ten and its competition")
        standings[case] = {"reference_only": True, "metric": board["metric"], "source": board["source"],
                           "fifth_score": teams[4]["score"], "tenth_score": teams[9]["score"]}
    for reference in references:
        board = boards[reference["case"]]
        team = board["teams"][reference["rank"] - 1]
        if (reference["team"] != team["team"] or reference["slug"] != board["slug"]
                or reference["rank_evidence"] != board["source"]):
            raise ValueError("Reference team or attribution does not match the recorded standings")
    return standings


def align(plans, references):
    rows = []
    gaps = defaultdict(dict)
    cases = {plan["case"]: plan for plan in plans}
    if len(cases) != len(plans):
        raise ValueError("Use one frozen plan per case")
    used = set()
    for reference in references:
        case, rank = reference["case"], reference["rank"]
        plan = cases[case]
        if (case, rank) in used or reference["slug"] != plan["slug"]:
            raise ValueError("A reference rank is duplicated or belongs to another competition")
        used.add((case, rank))
        own, other = mechanisms(plan), mechanisms(reference)
        shared = sorted(set(own) & set(other))
        only_own, only_reference = sorted(set(own) - set(other)), sorted(set(other) - set(own))
        all_edges = edges(reference)
        own_edges = edges(plan)
        known_nodes = set(shared)
        for key in only_reference:
            observed = other[key]
            gaps[(case, *key)][rank] = observed["evidence_kind"]
        rows.append({"case": case, "rank": rank, "team": reference["team"],
                     "shared": shared, "planned_only": only_own, "reference_only": only_reference,
                     "shared_dependencies": sorted(all_edges & own_edges),
                     "different_reference_dependencies": sorted([
                         edge for edge in all_edges - own_edges if set(edge) <= known_nodes
                     ]),
                     "code_anchored_methods": sum(node["evidence_kind"] == "code" for node in other.values())})
    priority = [{"case": case, "stage": stage, "method": method,
                 "ranks": sorted(ranks), "code_anchored_ranks": sorted(rank for rank in ranks if ranks[rank] == "code")}
                for (case, stage, method), ranks in gaps.items()]
    priority.sort(key=lambda row: (-len(row["code_anchored_ranks"]), -len(row["ranks"]), row["case"], row["method"]))
    return {"comparisons": rows, "reference_gaps": priority, "score_evidence": "separate_evaluation_required"}


def render(graph):
    title = ("План SuperML" if graph["role"] == "superml_plan"
             else f'{graph["rank"]}-е место, {graph["team"]}')
    lines = [f"### {title}", "", "```mermaid", "flowchart LR"]
    ids = {node["id"]: f"n{i}" for i, node in enumerate(graph["nodes"], 1)}
    for i, node in enumerate(graph["nodes"], 1):
        lines.append(f'    {ids[node["id"]]}["{i}. {escape(node["label"], quote=True)}"]')
    for node in graph["nodes"]:
        for parent in node["requires"]:
            lines.append(f'    {ids[parent]} --> {ids[node["id"]]}')
    lines.extend(["```", ""])
    refs = []
    for index, node in enumerate(graph["nodes"], 1):
        anchor = f'[{index}]({node["evidence"]})'
        if "cell" in node:
            anchor += f' (ячейка {node["cell"]}, строка {node["line"]})'
        elif node.get("source_format") == "python":
            anchor += f' (строка {node["line"]})'
        refs.append(anchor)
    refs = ", ".join(refs)
    lines.extend([f"Источники по порядку узлов. {refs}", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scoreboards", type=Path, required=True)
    parser.add_argument("--diagrams", type=Path)
    args = parser.parse_args()
    plans, references = (json.loads(path.read_text()) for path in (args.plans, args.references))
    for records, role in ((plans, "superml_plan"), (references, "ranked_reference")):
        for graph in records:
            if graph["role"] != role:
                parser.error(f"Expected {role} records in this input")
            verify_graph(graph)
    for plan in plans:
        verify_plan(plan, args.plans.parent)
    findings = align(plans, references)
    findings["final_standings"] = verified_standings(plans, references, json.loads(args.scoreboards.read_text()))
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(findings, file, ensure_ascii=False, indent=2)
        file.write("\n")
    if args.diagrams:
        sections = ["# Графы подходов"]
        for plan in plans:
            sections.append(f'## {plan["slug"]}')
            sections.extend(render(graph).rstrip() for graph in
                            [plan, *(ref for ref in references if ref["case"] == plan["case"])])
        with args.diagrams.open("x", encoding="utf-8") as file:
            file.write("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
