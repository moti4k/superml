"""Measure equal-budget hard-negative selection against random selection in a fixed retrieval pool."""

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .blind import digest


def read_qrels(path):
    groups = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            query, document, rating = row["query-id"], row["corpus-id"], int(row["score"])
            if rating < 0 or document in groups[query]:
                raise ValueError(f"Invalid or duplicate relevance judgment: {query}, {document}")
            groups[query][document] = rating
    return dict(groups)


def ndcg10(ranking, qrels):
    discounts = 1 / np.log2(np.arange(2, 12))
    ideal = sorted(qrels.values(), reverse=True)[:10]
    if not ideal or ideal[0] == 0:
        return 0.0
    gains = [qrels.get(document, 0) for document in ranking[:10]]
    return float(np.dot(gains, discounts[:len(gains)]) / np.dot(ideal, discounts[:len(ideal)]))


def verify_sources(directory):
    sources = json.loads((directory / "sources.json").read_text())
    for repository, receipt in sources.items():
        name = repository.rsplit("/", 1)[-1]
        for file, expected in receipt["files"].items():
            with (directory / name / Path(file).name).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Unexpected digest for {repository}/{file}")
    return sources


def table(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


class LexicalPool:
    def __init__(self, corpus, queries, pool_size, word_weight):
        self.names = [str(row["_id"]) for row in corpus]
        documents = [f'{row["title"] or ""} {row["text"] or ""}' for row in corpus]
        self.queries = {str(row["_id"]): row["text"] or "" for row in queries}
        self.position = {doc: index for index, doc in enumerate(self.names)}
        if len(self.position) != len(corpus) or len(self.queries) != len(queries):
            raise ValueError("Duplicate document or query ID")
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, dtype=np.float32)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=3, dtype=np.float32)
        self.word_index, self.char_index = (vectorizer.fit_transform(documents).T.tocsr()
                                            for vectorizer in (self.word, self.char))
        self.tokenize = re.compile(r"\b\w+\b").findall
        self.doc_tokens = [set(self.tokenize(document.lower())) for document in documents]
        self.lengths = np.log1p([len(document) for document in documents])
        self.pool_size = pool_size
        self.word_weight = word_weight

    def rows(self, query_ids, qrels=None, *, include_fit_positives=False, candidates=None):
        for query_id in sorted(query_ids):
            text = self.queries[query_id]
            positive = {self.position[doc] for doc, score in (qrels or {}).get(query_id, {}).items() if score > 0}
            if qrels is not None and not positive:
                raise ValueError(f"No relevant judgments for query: {query_id}")
            word_scores = (self.word.transform([text]) @ self.word_index).toarray().ravel()
            char_scores = (self.char.transform([text]) @ self.char_index).toarray().ravel()
            if candidates is None:
                base = self.word_weight * word_scores + (1 - self.word_weight) * char_scores
                pool = np.argsort(-base, kind="stable")[:self.pool_size]
            else:
                pool = [self.position[document] for document in candidates[query_id]]
            recall = len(set(pool) & positive) / len(positive) if positive else None
            indices = list(pool)
            if include_fit_positives:
                indices.extend(sorted(positive - set(pool)))
            tokens = set(self.tokenize(text.lower()))
            overlap = [len(tokens & self.doc_tokens[i]) / max(len(tokens), 1) for i in indices]
            features = np.column_stack([word_scores[indices], char_scores[indices], overlap, self.lengths[indices]])
            yield query_id, (features, [self.names[i] for i in indices],
                             np.array([i in positive for i in indices]), recall)


def design(directory, name, pool_size, word_weight):
    docs, queries = (table(directory / name / f"{part}-00000-of-00001.parquet") for part in ("corpus", "queries"))
    index = LexicalPool(docs, queries, pool_size, word_weight)
    fit, test = (read_qrels(directory / f"{name}-qrels" / f"{part}.tsv") for part in ("train", "test"))
    if fit.keys() & test.keys():
        raise ValueError(f"BEIR fit and test queries intersect: {name}")
    return (dict(index.rows(fit, fit, include_fit_positives=True)), dict(index.rows(test, test)), test, len(docs))


def fit_ranker(fit, pool_size, negatives, seed, hard_count):
    rng = np.random.default_rng(seed)
    x, y = [], []
    for features, _, relevant, _ in fit.values():
        available = np.flatnonzero(~relevant[:pool_size])
        if len(available) < negatives:
            raise ValueError("Both arms require the same training negatives per query")
        chosen = available[:hard_count]
        if hard_count < negatives:
            chosen = np.r_[chosen, rng.choice(available[hard_count:], size=negatives - hard_count, replace=False)]
        indices = np.r_[np.flatnonzero(relevant), chosen]
        x.extend(features[indices])
        y.extend(relevant[indices])
    result = make_pipeline(StandardScaler(), LogisticRegression(C=1, random_state=seed, max_iter=500))
    return result.fit(x, y)


def learn(fit, pool_size, negatives, seed, hard):
    return fit_ranker(fit, pool_size, negatives, seed, negatives if hard else 0)


def rank_candidates(model, rows):
    ranking = {}
    for query_id, (features, documents, _, _) in rows.items():
        order = np.argsort(-model.predict_proba(features)[:, 1], kind="stable") if model is not None else range(len(documents))
        ranking[query_id] = [documents[index] for index in order[:10]]
    return ranking


def evaluate(model, test, qrels):
    rankings = rank_candidates(model, test)
    scores = [ndcg10(documents, qrels[query]) for query, documents in rankings.items()]
    return np.array(scores), digest(rankings)


def measure(directory, name, protocol):
    pool_size = protocol["candidate_pool"]
    fit, test, qrels, corpus_size = design(directory, name, pool_size, protocol["candidate_pool_word_weight"])
    lexical, lexical_sha = evaluate(None, test, qrels)
    result = {"corpus_documents": corpus_size, "fit_queries": len(fit), "test_queries": len(test),
              "candidate_recall": float(np.mean([row[3] for row in test.values()])),
              "lexical_ndcg10": float(lexical.mean()), "lexical_ranking_sha256": lexical_sha, "seeds": []}
    for seed in protocol["seeds"]:
        arms = [learn(fit, pool_size, protocol["negatives_per_query"], seed, hard) for hard in (False, True)]
        (random, random_sha), (hard, hard_sha) = [evaluate(model, test, qrels) for model in arms]
        gains = hard - random
        rng = np.random.default_rng(seed + 5000)
        sample = rng.integers(0, len(gains), (protocol["paired_bootstrap_draws"], len(gains)))
        interval = np.quantile(gains[sample].mean(axis=1), [.025, .975]).tolist()
        result["seeds"].append({"seed": seed, "random_ndcg10": float(random.mean()),
                                "hard_ndcg10": float(hard.mean()), "delta_ndcg10": float(gains.mean()),
                                "paired_95_interval": interval, "random_ranking_sha256": random_sha,
                                "hard_ranking_sha256": hard_sha})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("registration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.registration.read_text())
    sources = verify_sources(args.data)
    results = {}
    for family in protocol["populations"]:
        results[family] = measure(args.data, family, protocol)
        print(f"{family}: {results[family]['test_queries']} held queries", flush=True)
    artifact = {"registration_sha256": digest(protocol), "implementation_sha256": digest(Path(__file__).read_text()),
                "sources": sources, "results": results, "promoted": all(
                    trial["paired_95_interval"][0] > 0 for task in results.values() for trial in task["seeds"])}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(artifact, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
