"""Retrieve reproducible experiment ideas from a brief and declared data capabilities."""

import argparse
from collections import Counter
import json
from hashlib import sha256
from math import log, sqrt
from os import environ
from pathlib import Path
import re
from urllib.parse import urlsplit

from .literature import load_papers
from .method_graph import IDENTIFIER, STAGES, verify_graph

CATALOG = Path(__file__).resolve().parents[2] / "benchmarks" / "campaign" / "idea-cards.json"
IDEA_SNAPSHOT_ENV = "SUPERML_IDEA_SNAPSHOT_PATH"
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
PAPER_STOP_WORDS = set("a an and as at by for from in is of on or the to use using with и в на с для по как из мы".split())


def tags(values):
    if not isinstance(values, (list, tuple, set)) or any(
        not isinstance(value, str) or not IDENTIFIER.fullmatch(value) for value in values
    ):
        raise ValueError("Capabilities must be a list of lowercase hyphenated identifiers")
    return set(values)


def source_contests(card):
    competitions = tags(card.get("competitions", ()))
    for source in card["evidence"]:
        competitions.update(tags(source.get("competitions", ())))
        if "competition" in source:
            competitions.add(source["competition"])
    return competitions


def load_catalog(path=CATALOG):
    catalog = json.loads(path.read_bytes())
    if catalog["version"] != 1:
        raise ValueError("Unsupported idea catalog version")
    graphs = {}
    for name in catalog["graph_files"]:
        if Path(name).name != name:
            raise ValueError("Graph files must be siblings of the catalog")
        for graph in json.loads((path.parent / name).read_bytes()):
            verify_graph(graph)
            for node in graph["nodes"]:
                key = (graph["slug"], graph["rank"], node["id"])
                if key in graphs:
                    raise ValueError(f"Duplicate evidence anchor: {key}")
                graphs[key] = {
                    "competition": graph["slug"], "rank": graph["rank"],
                    "rank_evidence": graph["rank_evidence"], "node": node,
                }
    paper_catalog = catalog.get("paper_catalog")
    if paper_catalog and Path(paper_catalog).name != paper_catalog:
        raise ValueError("The paper catalogue must be a sibling of the idea catalogue")
    papers = load_papers(path.parent / paper_catalog) if paper_catalog else {}
    used_papers = set()
    ids = set()
    for card in catalog["cards"]:
        key = card["id"]
        if not IDENTIFIER.fullmatch(key) or key in ids or card["stage"] not in STAGES:
            raise ValueError(f"Invalid or duplicate idea: {key}")
        ids.add(key)
        if not all(card[name].strip() for name in ("title", "mechanism", "experiment", "scope")):
            raise ValueError(f"Incomplete idea: {key}")
        required, conflicts = tags(card["requires"]), tags(card["conflicts"])
        references = card.pop("references", [])
        if any(ref["kind"] != "primary_research" or urlsplit(ref["url"]).scheme != "https"
               or not urlsplit(ref["url"]).hostname for ref in references):
            raise ValueError(f"Invalid research evidence: {key}")
        anchors = card.pop("anchors")
        paper_ids = card.pop("papers", [])
        if (not required or required & conflicts or not (anchors or references or paper_ids)
                or not isinstance(paper_ids, list) or len(set(paper_ids)) != len(paper_ids)
                or any(paper_id not in papers for paper_id in paper_ids)):
            raise ValueError(f"Invalid capabilities or missing evidence: {key}")
        used_papers.update(paper_ids)
        card["evidence"] = [*(graphs[tuple(anchor)] for anchor in anchors),
                            *(papers[paper_id] for paper_id in paper_ids), *references]
        card["competitions"] = sorted(source_contests(card))
    if used_papers != papers.keys():
        raise ValueError("Every paper analysis needs an idea with a transfer experiment")
    # Include the resolved source nodes so a change to an evidence anchor changes the receipt.
    receipt = sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest()
    return catalog["cards"], receipt


def runtime_catalog():
    frozen = environ.get(IDEA_SNAPSHOT_ENV)
    if frozen:
        snapshot = json.loads(Path(frozen).read_bytes())
        return snapshot["cards"], snapshot["catalog_sha256"]
    return load_catalog()


def terms(value):
    return set(WORDS.findall(value.casefold()))


def search(cards, description, available=(), unavailable=(), *, mode="context", limit=5, exclude=(), source="all"):
    """Return ready ideas and explain rejected or unverified requirements."""
    if mode not in {"context", "lexical"} or limit < 1:
        raise ValueError("Use context or lexical mode and a positive result limit")
    if source not in {"all", "paper", "competition"}:
        raise ValueError("Choose all, paper or competition evidence")
    available, unavailable = tags(available), tags(unavailable)
    if available & unavailable:
        raise ValueError("A capability cannot be both available and unavailable")
    excluded = set(exclude)
    eligible = []
    for card in cards:
        if not excluded.isdisjoint(source_contests(card)):
            continue
        evidence = card["evidence"]
        if source == "paper":
            evidence = [item for item in evidence if item.get("kind") == "paper_analysis"]
        elif source == "competition":
            evidence = [item for item in evidence if "competition" in item]
        if evidence:
            eligible.append({**card, "evidence": evidence})
    cards = eligible
    query = terms(description)
    documents = [terms(" ".join((card["id"], card["title"], card["mechanism"], card["keywords"]))) for card in cards]
    if source == "paper":
        query -= PAPER_STOP_WORDS
        for document, card in zip(documents, cards, strict=True):
            for paper in card["evidence"]:
                document.update(terms(paper["title"]))
            document.difference_update(PAPER_STOP_WORDS)
    frequency = Counter(term for doc in documents for term in doc)
    weights = {term: 1 + log((1 + len(cards)) / (1 + n)) for term, n in frequency.items()}
    ranked = {"ready": [], "needs_data": [], "incompatible": []}
    for card, doc in zip(cards, documents):
        matched = sorted(query & doc)
        required = set(card["requires"])
        matched_traits = required & available
        if not matched and (query or mode == "lexical" or not matched_traits):
            continue
        overlap = sum(weights[term] for term in matched) / sqrt(max(len(doc), 1))
        missing = required - available - unavailable
        blocked = (required & unavailable) | (set(card["conflicts"]) & available)
        state = "ready"
        if mode == "context":
            if blocked:
                state = "incompatible"
            elif missing:
                state = "needs_data"
        ranked[state].append({
            "score": round(overlap or len(matched_traits) / len(required), 8),
            "matched_terms": matched,
            "matched_capabilities": sorted(matched_traits),
            "unverified_capabilities": sorted(missing),
            "blocking_capabilities": sorted(blocked),
            **card,
        })
    for name, results in ranked.items():
        ranked[name] = sorted(results, key=lambda idea: (-idea["score"], idea["id"]))[:limit]
    return ranked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="")
    parser.add_argument("--profile", type=Path, help="JSON with description, available and unavailable")
    parser.add_argument("--available", action="append", default=[])
    parser.add_argument("--unavailable", action="append", default=[])
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--mode", choices=("context", "lexical"), default="context")
    parser.add_argument("--source", choices=("all", "paper", "competition"), default="all")
    parser.add_argument("--limit", type=int, default=5)
    options = parser.parse_args()
    profile = json.loads(options.profile.read_text()) if options.profile else {}
    cards, receipt = load_catalog(options.catalog)
    result = search(cards, options.text or profile.get("description", ""),
                    [*profile.get("available", []), *options.available],
                    [*profile.get("unavailable", []), *options.unavailable],
                    mode=options.mode, limit=options.limit, source=options.source)
    print(json.dumps({"catalog_sha256": receipt, **result}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
