"""Rank files for ordinary Python issues and grade localization independently."""

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path, PurePosixPath
import re
from time import perf_counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

from ml_system.fit_budget import sha
from ml_system.sealed import read, write

from .code_snapshot import snapshot_name, snapshot_sources, source_path, verify


IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]*|[0-9]+")
WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+|[A-Z]+")


def tokens(value):
    for match in IDENTIFIER.finditer(value):
        identifier = match.group()
        yield identifier.lower()
        yield from (part.lower() for part in WORD.findall(identifier) if part != identifier)


def module_path(path):
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts[0] in {"src", "lib"}:
        parts = parts[1:]
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def imports(module, path, text):
    try:
        tree = ast.parse(text, filename=path)
    except (SyntaxError, ValueError, RecursionError):
        return
    parent = module.split(".") if path.endswith("/__init__.py") else module.split(".")[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from ((name.name,) for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > len(parent) + 1:
                continue
            prefix = parent[:len(parent) - node.level + 1] if node.level else []
            module_name = ".".join([*prefix, node.module] if node.module else prefix)
            for name in node.names:
                yield ".".join(part for part in (module_name, name.name) if part), module_name


def import_graph(documents):
    modules, graph = defaultdict(list), defaultdict(set)
    for i, path in enumerate(documents):
        modules[module_path(path)].append(i)
    for i, (path, text) in enumerate(documents.items()):
        for options in imports(module_path(path), path, text):
            neighbor = next((modules[option][0] for option in options if option and len(modules.get(option, [])) == 1), i)
            if neighbor != i:
                graph[i].add(neighbor)
                graph[neighbor].add(i)
    return graph


def rank(scores):
    return np.argsort(-scores, kind="stable").tolist()


def reciprocal_merge(lexical, semantic, k):
    values = np.zeros(len(lexical))
    for order in lexical, semantic:
        values[order] += 1 / (k + 1 + np.arange(len(order)))
    return rank(values)


def graph_context(ranking, graph, keep, limit):
    anchors = ranking[:keep]
    positions = {doc: i for i, doc in enumerate(ranking)}
    weights = defaultdict(float)
    for i, seed in enumerate(anchors, 1):
        for doc in graph.get(seed, ()):
            if doc not in anchors:
                weights[doc] += 1 / i
    neighbors = sorted(weights, key=lambda doc: (-weights[doc], positions[doc]))
    return list(dict.fromkeys([*anchors, *neighbors, *ranking]))[:limit]


def count_tokens(value):
    return value


def lexical_and_semantic(documents, queries, options, context):
    started = perf_counter()
    cap = context["max_index_tokens_per_file"]
    source_tokens = [list(islice(tokens(text), cap)) for text in documents.values()]
    documents_with_paths = [
        [*list(tokens(path)) * 3, *words] for path, words in zip(documents, source_tokens, strict=True)
    ]
    vectorizer = CountVectorizer(analyzer=count_tokens, max_features=options["max_vocabulary"])
    counts = vectorizer.fit_transform(documents_with_paths).astype(np.float32).tocsr()
    query_matrix = vectorizer.transform([list(islice(tokens(q), context["max_issue_tokens"])) for q in queries])
    df = np.asarray(counts.getnnz(axis=0)).ravel()
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    norm = options["bm25_k1"] * (1 - options["bm25_b"] + options["bm25_b"] * lengths / lengths.mean())
    row_ids = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
    idf = np.log1p((counts.shape[0] - df + .5) / (df + .5)).astype(np.float32)
    saturated = counts.copy()
    saturated.data *= (options["bm25_k1"] + 1) / (saturated.data + norm[row_ids]) * idf[counts.indices]
    lexical = [rank(np.asarray(saturated[:, q.indices].sum(axis=1)).ravel()) for q in query_matrix]
    lexical_seconds = perf_counter() - started

    started = perf_counter()
    tfidf = TfidfTransformer(sublinear_tf=True)
    weighted = tfidf.fit_transform(counts)
    components = min(options["lsa_components"], min(weighted.shape) - 1)
    semantic = lexical
    if components > 0:
        transform = TruncatedSVD(n_components=components, n_iter=options["lsa_iterations"],
                                 random_state=options["lsa_seed"])
        embed = normalize(transform.fit_transform(weighted))
        query_embeddings = normalize(transform.transform(tfidf.transform(query_matrix)))
        semantic = [reciprocal_merge(base, rank(embed @ q), options["rrf_k"]) if np.any(q) else base
                    for base, q in zip(lexical, query_embeddings, strict=True)]
    semantic_seconds = perf_counter() - started
    return lexical, semantic, [len(words) for words in source_tokens], lexical_seconds, semantic_seconds


def rank_snapshot(spec, archives, issues):
    started = perf_counter()
    first = issues[0]
    revision, repo = first["revision"], first["repo"]
    frozen = first["snapshot"]
    if frozen["file"] != snapshot_name(repo, revision) or any(row["snapshot"] != frozen for row in issues):
        raise ValueError("The issued files do not map to the frozen source snapshot")
    archive = verify(archives / frozen["file"], frozen["sha256"])
    context, retrieval = spec["context"], spec["retrieval"]
    documents = snapshot_sources(archive, repo, revision, context)
    paths = list(documents)
    extract_seconds = perf_counter() - started
    lexical, fusion, file_tokens, lexical_seconds, semantic_seconds = lexical_and_semantic(
        documents, [row["query"] for row in issues], retrieval, context
    )
    started = perf_counter()
    graph = import_graph(documents)
    limit, keep = context["max_files"], retrieval["keep_top_for_graph"]
    caps = context["tokens_per_file"]
    rows = {}
    for issue, base, mixed in zip(issues, lexical, fusion, strict=True):
        variants = [base[:limit], mixed[:limit], graph_context(base, graph, keep, limit),
                    graph_context(mixed, graph, keep, limit)]
        rows[issue["id"]] = {
            name: {"paths": [paths[i] for i in slate], "context_tokens": sum(min(file_tokens[i], caps) for i in slate)}
            for name, slate in zip(retrieval["arms"], variants, strict=True)
        }
    profile = {"issues": len(issues), "files": len(paths), "graph_edges": sum(map(len, graph.values())) // 2,
               "extraction_seconds": extract_seconds, "lexical_seconds": lexical_seconds,
               "additional_lsa_seconds": semantic_seconds, "additional_graph_seconds": perf_counter() - started}
    return rows, profile


def fit(protocol, archives, run, workers):
    spec, registration = read(protocol), read(run / "registration.json")
    verify(protocol, registration["protocol_sha256"])
    inputs = read(verify(run / "inputs.json", registration["inputs_sha256"]))["issues"]
    groups = defaultdict(list)
    for row in inputs:
        groups[row["repo"], row["revision"]].append(row)
    if len(inputs) != registration["issues"] or len(groups) != registration["snapshots"]:
        raise ValueError("The accessible issue population differs from the frozen panel")
    started = perf_counter()
    forecasts, profiles = {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(rank_snapshot, spec, archives, groups[group]) for group in sorted(groups)]
        for job in jobs:
            rows, cost = job.result()
            forecasts.update(rows)
            profiles.append(cost)
    write(run / "predictions.json", {"registration_sha256": sha(run / "registration.json"), "forecasts": forecasts})
    write(run / "rank-receipt.json", {"predictions_sha256": sha(run / "predictions.json"),
          "ranker_sha256": sha(Path(__file__)), "workers": workers, "snapshot_profiles": profiles,
          "wall_seconds": perf_counter() - started})


def summarise(values):
    return {"issues": len(values), "recall": float(np.mean(values)),
            "hit_rate": float(np.mean(np.asarray(values) > 0)), "all_files_rate": float(np.mean(np.asarray(values) == 1))}


def paired_effect(values, repos, options):
    blocks = defaultdict(list)
    for value, repo in zip(values, repos, strict=True):
        blocks[repo].append(value)
    data = np.array([(len(block), sum(block)) for block in blocks.values()])
    rng = np.random.default_rng(options["seed"])
    picked = data[rng.integers(len(data), size=(options["draws"], len(data)))].sum(axis=1)
    ci = np.quantile(picked[:, 1] / picked[:, 0], [.025, .975]).tolist()
    wins = [repo for repo, block in blocks.items() if sum(block) > 0]
    return {"delta": float(np.mean(values)), "paired_95_interval": ci, "winning_repositories": wins,
            "supported": ci[0] > 0 and len(wins) >= 2}


def grade(protocol, run):
    spec, registration = read(protocol), read(run / "registration.json")
    verify(protocol, registration["protocol_sha256"])
    inputs = read(verify(run / "inputs.json", registration["inputs_sha256"]))["issues"]
    receipt = read(run / "rank-receipt.json")
    prediction = read(verify(run / "predictions.json", receipt["predictions_sha256"]))
    verify(run / "registration.json", prediction["registration_sha256"])
    targets = read(verify(run / "private" / "targets.json", registration["targets_sha256"]))
    if len(inputs) != registration["issues"] or {row["id"] for row in inputs} != set(targets) or set(targets) != set(prediction["forecasts"]):
        raise ValueError("The independent grader did not receive the registered issue IDs")
    arms, context = spec["retrieval"]["arms"], spec["context"]
    results = {arm: [] for arm in arms}
    for issue in inputs:
        labels = set(targets[issue["id"]])
        forecasts = prediction["forecasts"][issue["id"]]
        if not labels or set(forecasts) != set(arms):
            raise ValueError("Invalid target or incomplete recipe panel")
        for arm, forecast in forecasts.items():
            paths = forecast["paths"]
            if (not 0 < len(paths) == len(set(paths)) <= context["max_files"] or not all(map(source_path, paths))
                    or not 0 <= forecast["context_tokens"] <= context["tokens_per_file"] * len(paths)):
                raise ValueError("A candidate violated the fixed retrieval context")
            results[arm].append(len(labels.intersection(paths)) / len(labels))
    repos = [row["repo"] for row in inputs]
    by_repo = {repo: {arm: summarise([v for v, r in zip(values, repos, strict=True) if r == repo])
                      for arm, values in results.items()} for repo in sorted(set(repos))}
    effects = {f"{a}_vs_{b}": paired_effect(np.asarray(results[a]) - np.asarray(results[b]), repos, spec["bootstrap"])
               for a, b in ((arms[1], arms[0]), (arms[2], arms[0]), (arms[3], arms[0]),
                            (arms[3], arms[1]), (arms[3], arms[2]))}
    return {"experiment": spec["experiment"], "case": spec["case"], "evaluation_scope": spec["evaluation_scope"],
            "registration": registration, "rank_receipt": receipt, "grader_sha256": sha(Path(__file__)),
            "scores": {arm: summarise(values) for arm, values in results.items()}, "by_repository": by_repo,
            "effects": effects, "multi_file_issues": sum(len(v) > 1 for v in targets.values()),
            "edited_files": sum(map(len, targets.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "grade"))
    parser.add_argument("protocol", type=Path)
    parser.add_argument("archives", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    if args.phase == "fit":
        fit(args.protocol, args.archives, args.run, args.workers)
    else:
        write(args.run / "report.json", grade(args.protocol, args.run))


if __name__ == "__main__":
    main()
