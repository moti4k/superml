"""Compare fixed-size retrieval candidate pools on separately graded documents."""

import argparse
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from ml_system.campaign.retrieval_trial import LexicalPool, ndcg10, read_qrels, table
from ml_system.fit_budget import sha
from ml_system.sealed import read, write


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Content digest differs from the frozen source: {path.name}")
    return path


def prepare(spec_path, raw, output):
    spec = read(spec_path)
    output.mkdir(parents=True, exist_ok=False)
    (output / "private").mkdir(mode=0o700)
    panels = {}
    for name, sources in spec["source"].items():
        files = {}
        for role, record in sources.items():
            path = (raw / record["file"]).resolve()
            if not path.is_relative_to(raw):
                raise ValueError("An input path escapes the registered source root")
            files[role] = verify(path, record["sha256"])
        qrels = read_qrels(files["test"])
        queries = {str(row["_id"]): row["text"] for row in table(files["queries"])}
        if not qrels or not set(qrels) <= set(queries) or any(not any(items.values()) for items in qrels.values()):
            raise ValueError("Expected the complete held query population with at least one relevant result per query")
        query_file, target_file = output / f"{name}-queries.json", output / "private" / f"{name}-targets.json"
        write(query_file, {key: queries[key] for key in sorted(qrels)})
        write(target_file, qrels)
        corpus = output / f"{name}-corpus.parquet"
        shutil.copyfile(files["corpus"], corpus)
        verify(corpus, sources["corpus"]["sha256"])
        panels[name] = {"query_sha256": sha(query_file), "targets_sha256": sha(target_file), "queries": len(qrels),
                        "corpus_sha256": sha(corpus)}
    write(output / "registration.json", {"protocol_sha256": sha(spec_path), "panels": panels})


def document_order(scores, ids, query, limit):
    ordered = np.argsort(-scores, kind="stable")[:limit + 1]
    return [ids[i] for i in ordered if ids[i] != query][:limit]


def rrf(sparse, dense, order, options, limit):
    weights = defaultdict(float)
    for ranking, weight in zip((sparse, dense), options["input_weights"], strict=True):
        for i, document in enumerate(ranking[:options["depth"]], 1):
            weights[document] += weight / (options["rrf_k"] + i)
    return sorted(weights, key=lambda doc: (-weights[doc], order[doc]))[:limit]


class BM25:
    def __init__(self, documents, k1, b):
        self.vectorizer = CountVectorizer(dtype=np.float32)
        counts = self.vectorizer.fit_transform(documents).tocsr()
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        frequencies = np.asarray(counts.getnnz(axis=0)).ravel()
        counts_per_row = np.diff(counts.indptr)
        normalizer = np.repeat(k1 * (1 - b + b * lengths / lengths.mean()), counts_per_row)
        idf = np.log1p((counts.shape[0] - frequencies + .5) / (frequencies + .5))
        counts.data *= (k1 + 1) / (counts.data + normalizer) * idf[counts.indices]
        self.index = counts.T.tocsr()

    def scores(self, text):
        query = self.vectorizer.transform([text])
        return np.asarray(self.index[query.indices].sum(axis=0)).ravel()


class DenseEncoder:
    def __init__(self, model_path, config):
        import torch
        from transformers import AutoModel, AutoTokenizer

        expected = config["files"]
        if {path.name for path in model_path.iterdir() if path.is_file()} != set(expected):
            raise ValueError("The local embedding model directory differs from the registered release")
        for name, checksum in expected.items():
            verify(model_path / name, checksum)
        self.torch = torch
        self.device = config["device"]
        if self.device != "cuda" or config["dtype"] != "float32" or config["pooling"] != "normalized CLS":
            raise ValueError("The frozen dense comparison requires float32 CUDA and normalized CLS")
        torch.set_float32_matmul_precision("highest")
        torch.cuda.set_per_process_memory_fraction(.30)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True).to(self.device).eval()
        self.batch = config["batch"]
        self.limit = config["max_length"]

    def encode(self, texts):
        torch = self.torch
        result = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        positions = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        token_total = 0
        with torch.inference_mode():
            for i in range(0, len(positions), self.batch):
                rows = positions[i:i + self.batch]
                batch = self.tokenizer([texts[row] for row in rows], padding=True, truncation=True,
                                       max_length=self.limit, return_tensors="pt")
                token_total += int(batch["attention_mask"].sum().item())
                hidden = self.model(**batch.to(self.device)).last_hidden_state[:, 0]
                result[rows] = torch.nn.functional.normalize(hidden, dim=1).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("The frozen model produced non-finite embeddings")
        return result, token_total


def build_rankings(spec, queries, corpus, encoder, *, include_tfidf=True):
    start = perf_counter()
    ids = [str(row["_id"]) for row in corpus]
    order = {doc: i for i, doc in enumerate(ids)}
    if len(order) != len(ids):
        raise ValueError("Duplicate document ID in the registered corpus")
    limit, depth = spec["recall_k"], spec["fusion"]["depth"]
    stats, rankings = {}, {}
    if include_tfidf:
        query_rows = [{"_id": query, "text": text} for query, text in queries.items()]
        lexical = LexicalPool(corpus, query_rows, limit + 1, spec["sparse"]["tfidf_word_weight"])
        stats["tfidf_index_seconds"] = perf_counter() - start
        start = perf_counter()
        rankings["tfidf"] = {query: [doc for doc in row[1] if doc != query][:limit]
                             for query, row in lexical.rows(queries)}
        stats["tfidf_query_seconds"] = perf_counter() - start
        del lexical
    documents = [f'{row["title"] or ""} {row["text"] or ""}' for row in corpus]
    start = perf_counter()
    bm25 = BM25(documents, spec["sparse"]["bm25_k1"], spec["sparse"]["bm25_b"])
    stats["bm25_index_seconds"] = perf_counter() - start
    start = perf_counter()
    sparse = {query: document_order(bm25.scores(text), ids, query, depth) for query, text in queries.items()}
    stats["bm25_query_seconds"] = perf_counter() - start
    del bm25
    start = perf_counter()
    bank, tokens = encoder.encode(documents)
    stats.update(dense_index_seconds=perf_counter() - start, dense_document_tokens=tokens,
                 dense_index_bytes=bank.nbytes)
    start = perf_counter()
    query_vectors, tokens = encoder.encode([spec["dense"]["query_instruction"] + text for text in queries.values()])
    stats.update(dense_query_encode_seconds=perf_counter() - start, dense_query_tokens=tokens)
    start = perf_counter()
    dense = {}
    query_ids = list(queries)
    for i in range(0, len(query_ids), 32):
        similarities = query_vectors[i:i + 32] @ bank.T
        for key, scores in zip(query_ids[i:i + 32], similarities, strict=True):
            dense[key] = document_order(scores, ids, key, depth)
    stats["dense_search_seconds"] = perf_counter() - start
    start = perf_counter()
    fusion = {query: rrf(sparse[query], dense[query], order, spec["fusion"], limit) for query in queries}
    stats["fusion_seconds"] = perf_counter() - start
    return {**rankings, "bm25": {key: rank[:limit] for key, rank in sparse.items()},
            "bge": {key: rank[:limit] for key, rank in dense.items()}, "bm25_bge_rrf": fusion}, stats


def panel_files(output, name, receipt):
    queries = read(verify(output / f"{name}-queries.json", receipt["query_sha256"]))
    corpus = table(verify(output / f"{name}-corpus.parquet", receipt["corpus_sha256"]))
    if len(queries) != receipt["queries"]:
        raise ValueError("The query file does not match the pinned population")
    return queries, corpus


def rank(spec_path, model, output):
    registration = read(output / "registration.json")
    spec = read(verify(spec_path, registration["protocol_sha256"]))
    start = perf_counter()
    encoder = DenseEncoder(model, spec["dense"])
    setup = perf_counter() - start
    profiles, rankings = {}, {}
    for name, receipt in registration["panels"].items():
        queries, corpus = panel_files(output, name, receipt)
        rankings[name], profiles[name] = build_rankings(spec, queries, corpus, encoder)
        profiles[name]["documents"] = len(corpus)
        print(f"Ranked {len(queries)} {name} queries", flush=True)
    seconds = perf_counter() - start
    if seconds > spec["budget"]["ranking_wall_seconds"]:
        raise RuntimeError("The frozen retrieval budget was exceeded")
    target = output / "predictions.json"
    write(target, rankings)
    write(output / "ranking-receipt.json", {"registration_sha256": sha(output / "registration.json"),
                                           "predictions_sha256": sha(target), "wall_seconds": seconds,
                                           "model_load_seconds": setup, "profiles": profiles,
                                           "cuda_peak_bytes": encoder.torch.cuda.max_memory_reserved(),
                                           "versions": {p: version(p) for p in ("torch", "transformers", "numpy", "scikit-learn")}})


def query_metrics(rank, qrels):
    relevant = {document for document, score in qrels.items() if score > 0}
    recall = len(relevant.intersection(rank)) / len(relevant)
    oracle = sorted(rank, key=lambda doc: -qrels.get(doc, 0))
    return recall, ndcg10(rank, qrels), float(recall > 0), ndcg10(oracle, qrels)


def paired_effect(values, baseline, groups, options):
    blocks = defaultdict(list)
    for group, delta in zip(groups, values - baseline, strict=True):
        blocks[group].append(delta)
    counts = np.asarray([len(block) for block in blocks.values()])
    sum_by_group = np.asarray([np.sum(block, axis=0) for block in blocks.values()])
    rng = np.random.default_rng(options["seed"])
    selections = rng.integers(len(counts), size=(options["draws"], len(counts)))
    samples = sum_by_group[selections].sum(axis=1) / counts[selections].sum(axis=1)[:, None]
    return np.mean(values - baseline, axis=0).tolist(), np.quantile(samples, [.025, .975], axis=0).T.tolist()


def grade_panel(spec, queries, corpus, qrels, predictions):
    universe = {str(row["_id"]) for row in corpus}
    if set(queries) != set(qrels) or set(predictions) != set(spec["arms"]):
        raise ValueError("Grading received a changed query or recipe population")
    unreachable = [sum(score > 0 and (doc not in universe or doc == query)
                       for doc, score in items.items()) for query, items in qrels.items()]
    groups = [" ".join(text.casefold().split()) for text in queries.values()]
    metrics = ("recall_at_50", "ndcg10", "hit_rate", "pool_oracle_ndcg10")
    matrices = {}
    for arm, rankings in predictions.items():
        if set(rankings) != set(queries):
            raise ValueError("A candidate did not rank the complete held query set")
        for query, ranked in rankings.items():
            expected = min(spec["recall_k"], len(universe) - (query in universe))
            if (len(ranked) != expected or len(set(ranked)) != len(ranked)
                    or query in ranked or not set(ranked) <= universe):
                raise ValueError("Rankings must respect the frozen candidate budget and exclude self-matches")
        matrices[arm] = np.asarray([query_metrics(rankings[key], qrels[key]) for key in queries])
    scores = {arm: dict(zip(metrics, values.mean(axis=0).tolist(), strict=True)) for arm, values in matrices.items()}
    effects = {}
    for arm, values in matrices.items():
        if arm == "tfidf":
            continue
        delta, ci = paired_effect(values, matrices["tfidf"], groups, spec["bootstrap"])
        effects[arm] = {key: {"delta": gain, "paired_95_interval": interval}
                        for key, gain, interval in zip(metrics, delta, ci, strict=True)}
    return {"queries": len(queries), "groups": len(set(groups)), "documents": len(universe), "scores": scores,
            "no_hit": {arm: int((values[:, 2] == 0).sum()) for arm, values in matrices.items()},
            "unreachable_positive_qrels": sum(unreachable),
            "queries_with_unreachable_positives": sum(n > 0 for n in unreachable), "effects": effects}


def grade(spec_path, output):
    registration = read(output / "registration.json")
    spec = read(verify(spec_path, registration["protocol_sha256"]))
    receipt = read(output / "ranking-receipt.json")
    verify(output / "registration.json", receipt["registration_sha256"])
    forecasts = read(verify(output / "predictions.json", receipt["predictions_sha256"]))
    if set(forecasts) != set(registration["panels"]):
        raise ValueError("Missing registered comparison collections")
    panels = {}
    for name, panel in registration["panels"].items():
        queries, corpus = panel_files(output, name, panel)
        qrels = read(verify(output / "private" / f"{name}-targets.json", panel["targets_sha256"]))
        panels[name] = grade_panel(spec, queries, corpus, qrels, forecasts[name])
    supported = [arm for arm in spec["arms"] if arm != "tfidf" and
                 all(panels[name]["effects"][arm]["recall_at_50"]["paired_95_interval"][0] > 0
                     for name in ("fiqa", "arguana")) and
                 all(result["effects"][arm][key]["paired_95_interval"][1] >= 0
                     for result in panels.values() for key in ("recall_at_50", "ndcg10"))]
    write(output / "report.json", {"experiment": spec["experiment"], "source": registration,
                                   "ranking_receipt": receipt, "grader_sha256": sha(Path(__file__)),
                                   "metric_sha256": sha(Path(__file__).resolve().parents[2] / "ml_system/campaign/retrieval_trial.py"),
                                   "panels": panels, "accepted_for_workflow_comparison": supported})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "rank", "grade"))
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--model", type=Path)
    options = parser.parse_args()
    if options.phase == "prepare":
        if options.raw is None:
            parser.error("Pass --raw for preparation")
        prepare(options.protocol, options.raw.resolve(), options.output)
    elif options.phase == "rank":
        if options.model is None:
            parser.error("Pass --model for ranking")
        rank(options.protocol, options.model, options.output)
    else:
        grade(options.protocol, options.output)


if __name__ == "__main__":
    main()
