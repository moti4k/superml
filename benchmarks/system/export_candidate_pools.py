"""Export complete query shortlists without loading relevance judgments."""

import argparse
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from benchmarks.system.retrieval_candidates import DenseEncoder, build_rankings, verify
from ml_system.campaign.retrieval_trial import table
from ml_system.fit_budget import sha
from ml_system.sealed import read, write


def export(protocol, candidate_protocol, corpus_root, model, output):
    start = perf_counter()
    plan = read(protocol)
    spec = read(verify(candidate_protocol, plan["candidate_protocol"]))
    if plan["candidate_limit"] != spec["recall_k"]:
        raise ValueError("The workflow and candidate protocol declare different cutoffs")
    output.mkdir()
    encoder = DenseEncoder(model, spec["dense"])
    panels = {}
    for name in plan["control_contracts"]:
        paths = {}
        for role in ("queries", "corpus"):
            source = spec["source"][name][role]
            path = (corpus_root / source["file"]).resolve()
            if not path.is_relative_to(corpus_root):
                raise ValueError("The input path escapes the corpus root")
            paths[role] = verify(path, source["sha256"])
        rows = table(paths["queries"])
        queries = {str(row["_id"]): row["text"] or "" for row in rows}
        if len(queries) != len(rows):
            raise ValueError("The query bank contains duplicate IDs")
        rankings, times = build_rankings(spec, dict(sorted(queries.items())), table(paths["corpus"]),
                                         encoder, include_tfidf=False)
        files = {}
        for provider in plan["providers"]:
            path = output / f"{name}-{provider}.json"
            write(path, rankings[provider])
            files[provider] = {"file": path.name, "sha256": sha(path)}
        panels[name] = {"queries": len(queries), "files": files, "timing": times}
        print(f"Exported {len(queries)} {name} queries", flush=True)
    seconds = perf_counter() - start
    if seconds > plan["candidate_wall_seconds"]:
        raise RuntimeError("The candidate export exceeded the wall-time budget")
    write(output / "receipt.json", {"protocol_sha256": sha(protocol), "candidate_protocol_sha256": sha(candidate_protocol),
                                   "exporter_sha256": sha(Path(__file__)), "panels": panels, "wall_seconds": seconds,
                                   "versions": {key: version(key) for key in ("torch", "transformers", "numpy")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "candidate_protocol", "corpus_root", "model", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.protocol, args.candidate_protocol, args.corpus_root.resolve(), args.model, args.output)
