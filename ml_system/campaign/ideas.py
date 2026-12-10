"""Retrieve reproducible experiment ideas from a brief and declared data capabilities."""

import argparse
from collections import Counter
import json
from hashlib import sha256
from math import log, sqrt
from pathlib import Path
import re
from urllib.parse import urlsplit

from .method_graph import IDENTIFIER, STAGES, verify_graph

CATALOG = Path(__file__).resolve().parents[2] / "benchmarks" / "campaign" / "idea-cards.json"
WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def tags(values):
    if not isinstance(values, (list, tuple, set)) or any(
        not isinstance(value, str) or not IDENTIFIER.fullmatch(value) for value in values
    ):
        raise ValueError("Capabilities must be a list of lowercase hyphenated identifiers")
    return set(values)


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
        if not required or required & conflicts or not (anchors or references):
            raise ValueError(f"Invalid capabilities or missing evidence: {key}")
        card["evidence"] = [*(graphs[tuple(anchor)] for anchor in anchors), *references]
    # Include the resolved source nodes so a change to an evidence anchor changes the receipt.
    receipt = sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest()
    return catalog["cards"], receipt


def terms(value):
    return set(WORDS.findall(value.casefold()))


def search(cards, description, available=(), unavailable=(), *, mode="context", limit=5, exclude=()):
    """Return ready ideas and explain rejected or unverified requirements."""
    if mode not in {"context", "lexical"} or limit < 1:
        raise ValueError("Use context or lexical mode and a positive result limit")
    available, unavailable = tags(available), tags(unavailable)
    if available & unavailable:
        raise ValueError("A capability cannot be both available and unavailable")
    cards = [{**card, "evidence": [item for item in card["evidence"] if item.get("competition") not in exclude]}
             for card in cards]
    cards = [card for card in cards if card["evidence"]]
    query = terms(description)
    documents = [terms(" ".join((c["id"], c["title"], c["mechanism"], c["keywords"]))) for c in cards]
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
    parser.add_argument("--limit", type=int, default=5)
    options = parser.parse_args()
    profile = json.loads(options.profile.read_text()) if options.profile else {}
    cards, receipt = load_catalog(options.catalog)
    result = search(cards, options.text or profile.get("description", ""),
                    [*profile.get("available", []), *options.available],
                    [*profile.get("unavailable", []), *options.unavailable],
                    mode=options.mode, limit=options.limit)
    print(json.dumps({"catalog_sha256": receipt, **result}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
