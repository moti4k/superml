"""Select and independently grade a frozen two-stage document retrieval pipeline."""

import argparse
from collections import defaultdict
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
import sqlite3

import joblib
import numpy as np
import pandas as pd

from .campaign import retrieval_trial as retrieval
from .campaign.assessment import SHA256
from .campaign.blind import digest
from .fit_budget import FitBudget, sha
from .runner import write_json
from .sealed import check_evidence, link_profile, read, stage_directory, write


FEATURES = ("word_cosine", "char_cosine", "token_coverage", "log_document_length")
ARMS = {"random", "hard", "mixed"}


def settings(contract):
    task = contract["task"]
    if contract["adapter"] != "retrieval" or task["metric"] != "ndcg10" or task["split"] != "query":
        raise ValueError("The retrieval contract scores nDCG@10 on disjoint queries")
    config = contract["search"]
    minimum = {"seed": 0, "pool_size": 10, "max_fits": 0, "negatives": 1, "bootstrap_draws": 1}
    for key, limit in minimum.items():
        if type(config[key]) is not int or config[key] < limit:
            raise ValueError(f"Invalid retrieval option: {key}")
    recipes = config["recipes"]
    if (not isinstance(recipes, list) or not set(recipes) <= ARMS or len(recipes) != len(set(recipes))
            or config["max_fits"] < len(recipes) + bool(recipes)
            or not 0 <= config["word_weight"] <= 1 or not 0 < config["development_fraction"] < 1
            or not 0 <= config["minimum_gain"] <= 1 or config["negatives"] >= config["pool_size"]):
        raise ValueError("Invalid retrieval shortlist or insufficient budget for screening and refit")
    return config


def sources(contract, root):
    files = contract["data"]
    required = {"corpus", "queries", "train", "test"}
    if files.keys() - {"candidates"} != required:
        raise ValueError("Declare the corpus, queries, train qrels and held qrels")
    paths, hashes = {}, {}
    for key, receipt in files.items():
        path = (root / receipt["file"]).resolve()
        checksum = receipt["sha256"]
        if not path.is_relative_to(root) or not SHA256.fullmatch(checksum) or sha(path) != checksum:
            raise ValueError(f"Source path or digest differs from the retrieval contract: {key}")
        paths[key], hashes[key] = path, checksum
    if len(set(paths.values())) != len(paths):
        raise ValueError("The retrieval source roles require distinct files")
    return paths, digest(hashes)


def candidate_lists(path, index):
    rankings = read(path)
    if not isinstance(rankings, dict) or rankings.keys() != index.queries.keys():
        raise ValueError("The candidate lists must cover the complete query bank")
    for query, ranking in rankings.items():
        limit = min(index.pool_size, len(index.names) - (query in index.position))
        if (not isinstance(ranking, list) or len(ranking) != limit
                or any(not isinstance(doc, str) or doc not in index.position or doc == query for doc in ranking)
                or len(set(ranking)) != limit):
            raise ValueError(f"Invalid candidate list for query {query}: expected {limit} distinct eligible documents")
    return rankings


def query_split(train, test, texts, config):
    if train.keys() & test.keys():
        raise ValueError("Train and held query IDs overlap")
    normalized = {key: " ".join(texts[key].casefold().split()) for key in (*train, *test)}
    held_groups = {normalized[key] for key in test}
    groups = sorted({normalized[key] for key in train} - held_groups,
                    key=lambda key: digest([config["seed"], key]))
    if len(groups) < 2 or not test:
        raise ValueError("The retrieval contract requires disjoint fit, development and held groups")
    count = max(1, min(len(groups) - 1, round(config["development_fraction"] * len(groups))))
    development = set(groups[:count])
    fit_groups = set(groups[count:])
    fit = [key for key in sorted(train) if normalized[key] in fit_groups]
    dev = [key for key in sorted(train) if normalized[key] in development]
    return fit, dev, {key: digest(normalized[key]) for key in sorted(test)}


def save_pool(rows, destination):
    frames = []
    for query, (values, ids, relevant, _) in rows:
        frame = pd.DataFrame(values, columns=FEATURES).assign(query=query, document=ids, relevant=relevant)
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_parquet(destination, index=False)


def load_pool(path):
    frame = pd.read_parquet(path)
    return {key: (rows[list(FEATURES)].to_numpy(), rows["document"].tolist(), rows["relevant"].to_numpy(), None)
            for key, rows in frame.groupby("query", sort=False)}


def prepare(contract, raw, location):
    config = settings(contract)
    files, source = sources(contract, raw)
    train, test = (retrieval.read_qrels(files[key]) for key in ("train", "test"))
    index = retrieval.LexicalPool(retrieval.table(files["corpus"]), retrieval.table(files["queries"]),
                                  config["pool_size"], config["word_weight"])
    for panel in train, test:
        if any(not set(items) <= index.position.keys() or not any(items.values()) for items in panel.values()):
            raise ValueError("Every judged query needs valid documents and at least one relevant result")
    fit, dev, held = query_split(train, test, index.queries, config)
    candidates = candidate_lists(files["candidates"], index) if "candidates" in files else None
    location.mkdir()
    public, private = location / "public", location / "private"
    public.mkdir()
    private.mkdir(mode=0o700)
    visible = index.rows([*fit, *dev], train, include_fit_positives=True, candidates=candidates)
    save_pool(visible, public / "visible.parquet")
    # Held candidate features carry no relevance judgments.
    save_pool(index.rows(held, candidates=candidates), public / "held.parquet")
    write(public / "queries.json", {"fit": fit, "development": dev, "held_groups": held,
                                   "removed_train_queries": len(train) - len(fit) - len(dev)})
    write(public / "development.json", {key: train[key] for key in dev})
    write(private / "targets.json", test)
    if sources(contract, raw)[1] != source:
        raise ValueError("The retrieval data changed during preparation")
    write(public / "registration.json", {
        "format_version": 1, "contract": contract, "contract_sha256": digest(contract), "source_sha256": source,
        "panels": {key: sha(public / key) for key in ("visible.parquet", "held.parquet", "queries.json", "development.json")},
        "targets_sha256": sha(private / "targets.json"), "corpus_documents": len(index.names),
    })


def prepared(location):
    public = location / "public"
    receipt = read(public / "registration.json")
    if (receipt["contract_sha256"] != digest(receipt["contract"])
            or any(sha(public / filename) != hashed for filename, hashed in receipt["panels"].items())):
        raise ValueError("The prepared retrieval contract or panel changed")
    return public, receipt


def run_fit(budget, recipe, phase, rows, config):
    negatives = config["negatives"]
    hard = {"random": 0, "hard": negatives, "mixed": negatives // 2}[recipe]

    def produce(path):
        model = retrieval.fit_ranker(rows, config["pool_size"], negatives, config["seed"], hard)
        joblib.dump(model, path, compress=3)

    return budget.attempt(phase=phase, recipe=recipe, fold=None, suffix=".joblib", produce=produce)


def lexical_cut(rows, size):
    return {key: (values[:size], documents[:size], relevant[:size], recall)
            for key, (values, documents, relevant, recall) in rows.items()}


def graded_values(rankings, qrels):
    if set(rankings) != set(qrels):
        raise ValueError("Rankings do not cover the frozen scored queries")
    return np.array([retrieval.ndcg10(rankings[key], qrels[key]) for key in sorted(qrels)])


def implementation():
    return digest([sha(Path(__file__)), sha(Path(retrieval.__file__)),
                   *[version(package) for package in ("numpy", "pandas", "pyarrow", "scikit-learn", "joblib")]])


def fit(location, code_index=None, archive_index=None, reports=()):
    with closing(sqlite3.connect(location / ".fit-lock.sqlite3", timeout=0)) as lock:
        lock.execute("begin immediate")
        fit_locked(location, code_index, archive_index, reports)


def fit_locked(location, code_index, archive_index, reports):
    public, registration = prepared(location)
    contract = registration["contract"]
    config = settings(contract)
    profile = contract.get("research", {})
    search = location / "search"

    def initialize(scratch):
        scratch.mkdir()
        traits = set(profile.get("traits", [])) | {"text-input", "retrieval", "ranking", "query-groups", "judged-relevance"}
        evidence = link_profile(profile, contract["task"]["name"], traits, code_index, archive_index, reports)
        write(scratch / "research.json", evidence)
        write(scratch / "plan.json", {"registration_sha256": digest(registration), "implementation": implementation(),
                                      "research_sha256": sha(scratch / "research.json"), "search": config})

    if not search.exists():
        stage_directory(location, "search", initialize)
    evidence = read(search / "research.json")
    check_evidence(evidence, code_index, archive_index, reports)
    if (location / "sealed").exists():
        checked_export(location, registration)
        return
    plan_path = search / "plan.json"
    plan = read(plan_path)
    if (plan["registration_sha256"] != digest(registration) or plan["implementation"] != implementation()
            or plan["research_sha256"] != sha(search / "research.json") or plan["search"] != config):
        raise ValueError("The frozen retrieval plan, implementation or dependencies changed")
    queries = read(public / "queries.json")
    visible = load_pool(public / "visible.parquet")
    inner = {key: visible[key] for key in queries["fit"]}
    dev = lexical_cut({key: visible[key] for key in queries["development"]}, config["pool_size"])
    development_qrels = read(public / "development.json")
    budget = FitBudget(search / "attempts", config["max_fits"])
    selection_file = search / "selection.json"
    baseline_recipe = "candidate_order" if "candidates" in contract["data"] else "lexical"
    if not selection_file.exists():
        controls = graded_values(retrieval.rank_candidates(None, dev), development_qrels)
        scores = {baseline_recipe: float(controls.mean())}
        for recipe in config["recipes"]:
            path = run_fit(budget, recipe, "development", inner, config)
            rankings = retrieval.rank_candidates(joblib.load(path), dev) if path else None
            scores[recipe] = float(graded_values(rankings, development_qrels).mean()) if rankings is not None else None
        qualified = [key for key in config["recipes"] if scores[key] is not None
                     and scores[key] > scores[baseline_recipe] + config["minimum_gain"]]
        write_json(selection_file, {"plan_sha256": sha(plan_path), "development_scores": scores,
                                    "selected": max(qualified, key=scores.get, default=baseline_recipe)})
    selection = read(selection_file)
    recipe = selection["selected"]
    if selection["plan_sha256"] != sha(plan_path) or recipe not in {baseline_recipe, *config["recipes"]}:
        raise ValueError("The selected retrieval recipe does not match the frozen plan")

    def export(scratch):
        scratch.mkdir()
        model = None
        if recipe != baseline_recipe:
            path = run_fit(budget, recipe, "refit", visible, config)
            if path is None:
                raise RuntimeError("The selected retrieval refit failed")
            model = joblib.load(path)
        held = load_pool(public / "held.parquet")
        joblib.dump(model, scratch / "model.joblib", compress=3)
        write(scratch / "predictions.json", retrieval.rank_candidates(model, held))
        write(scratch / "predictions-baseline.json", retrieval.rank_candidates(None, held))
        paths = {name: sha(scratch / name) for name in ("model.joblib", "predictions.json", "predictions-baseline.json")}
        write(scratch / "receipt.json", {"registration_sha256": digest(registration), "files": paths,
              "fit_budget": budget.summary(), "attempts_sha256": digest(budget.records()), "recipe": recipe,
              "plan_sha256": sha(plan_path), "selection_sha256": sha(selection_file),
              "research_sha256": sha(search / "research.json")})

    stage_directory(location, "sealed", export)


def checked_export(location, registration):
    search, sealed = location / "search", location / "sealed"
    receipt = read(sealed / "receipt.json")
    budget = FitBudget(search / "attempts", registration["contract"]["search"]["max_fits"])
    if (receipt["registration_sha256"] != digest(registration)
            or receipt["recipe"] != read(search / "selection.json")["selected"]
            or any(receipt[f"{name}_sha256"] != sha(search / f"{name}.json") for name in ("plan", "selection", "research"))
            or receipt["attempts_sha256"] != digest(budget.records()) or receipt["fit_budget"] != budget.summary()
            or budget.summary()["attempts"] > budget.maximum
            or set(receipt["files"]) != {"model.joblib", "predictions.json", "predictions-baseline.json"}
            or any(sha(sealed / name) != checksum for name, checksum in receipt["files"].items())):
        raise ValueError("The retrieval export differs from its frozen selection or fit receipts")
    return receipt


def verify_export(location, output):
    public, registration = prepared(location)
    checked_export(location, registration)
    sealed, held = location / "sealed", load_pool(public / "held.parquet")
    roles = {"selected": (joblib.load(sealed / "model.joblib"), "predictions.json"),
             "baseline": (None, "predictions-baseline.json")}
    for role, (model, filename) in roles.items():
        if retrieval.rank_candidates(model, held) != read(sealed / filename):
            raise ValueError(f"The {role} retrieval export did not reproduce its rankings")
    write(output, {"registration_sha256": digest(registration), "receipt_sha256": sha(sealed / "receipt.json"),
                   "checks": dict.fromkeys(roles, "exact"), "rows": len(held)})


def verify_rankings(rankings, held):
    if set(rankings) != set(held):
        raise ValueError("Rankings do not cover the frozen held queries")
    for query, ranking in rankings.items():
        candidates = held[query][1]
        if (len(ranking) != min(10, len(candidates)) or len(set(ranking)) != len(ranking)
                or not set(ranking) <= set(candidates)):
            raise ValueError("Ranked documents must be distinct members of the frozen candidate pool")


def grade(location, output):
    public, registration = prepared(location)
    receipt = checked_export(location, registration)
    target_path = location / "private" / "targets.json"
    if sha(target_path) != registration["targets_sha256"]:
        raise ValueError("The held retrieval targets changed")
    qrels, sealed = read(target_path), location / "sealed"
    groups = read(public / "queries.json")["held_groups"]
    rankings, baseline = (read(sealed / filename) for filename in ("predictions.json", "predictions-baseline.json"))
    held = load_pool(public / "held.parquet")
    for selected in (rankings, baseline):
        verify_rankings(selected, held)
    actual, control = graded_values(rankings, qrels), graded_values(baseline, qrels)
    config = registration["contract"]["search"]
    block = defaultdict(list)
    for query, delta in zip(sorted(qrels), actual - control, strict=True):
        block[groups[query]].append(delta)
    parts = np.array([(len(items), sum(items)) for items in block.values()])
    rng = np.random.default_rng(config["seed"])
    sampled = parts[rng.integers(len(parts), size=(config["bootstrap_draws"], len(parts)))].sum(axis=1)
    interval = np.quantile(sampled[:, 1] / sampled[:, 0], [.025, .975]).tolist()
    def recall(ranking, labels):
        relevant = {key for key, score in labels.items() if score > 0}
        return len(relevant.intersection(ranking)) / len(relevant)

    candidate_recall = float(np.mean([recall(held[query][1], labels) for query, labels in qrels.items()]))
    task = registration["contract"]["task"]
    write(output, {"task": task["name"], "metric": task["metric"], "metric_value": float(actual.mean()),
                   "baseline_metric_value": float(control.mean()), "gain": float((actual - control).mean()),
                   "paired_95_interval": interval, "candidate_recall": candidate_recall,
                   "evaluation_scope": "registered_query_holdout", "held_rows": len(qrels), "held_groups": len(block),
                   "population_sha256": digest([registration["source_sha256"], sorted(groups)]),
                   "targets_sha256": sha(target_path), "evaluator_sha256": sha(Path(retrieval.__file__)),
                   "grader_sha256": sha(Path(__file__)), "sealed": receipt})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit", "verify-export", "grade"))
    parser.add_argument("location", type=Path)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--retrieval-data", type=Path)
    parser.add_argument("--code-index", type=Path)
    parser.add_argument("--archive-index", type=Path)
    parser.add_argument("--transfer-report", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        if not (args.contract and args.retrieval_data):
            parser.error("Pass --contract and --retrieval-data")
        prepare(read(args.contract), args.retrieval_data.resolve(), args.location)
    elif args.phase == "fit":
        fit(args.location, args.code_index, args.archive_index, args.transfer_report)
    else:
        if not args.out:
            parser.error("Pass --out for the verification or grading receipt")
        action = verify_export if args.phase == "verify-export" else grade
        action(args.location, args.out)


if __name__ == "__main__":
    main()
