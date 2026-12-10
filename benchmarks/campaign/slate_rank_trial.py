"""Evaluate matched pointwise, pairwise and listwise losses on held ranking groups."""

import argparse
from datetime import timedelta
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time
from zipfile import ZipFile

import numpy as np

from ml_system.campaign.retrieval_trial import LexicalPool, read_qrels, table
from ml_system.fit_budget import sha
from ml_system.runner import write_json
from ml_system.workflow import ISOLATION_PROBE, command, isolation_mode, sandbox_command

MODULE = "benchmarks.campaign.slate_rank_trial"
IMPLEMENTATION = Path(__file__).resolve()


def read_json(path):
    return json.loads(path.read_bytes())


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Content digest differs from the registration: {path.name}")
    return path


def fields(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def scifact_panel(directory, registration, size):
    paths = {name: verify(directory / registration[name]["file"], registration[name]["sha256"])
             for name in ("corpus", "queries", "train", "test")}
    documents, queries = (table(paths[name]) for name in ("corpus", "queries"))
    fit_qrels, held_qrels = (read_qrels(paths[name]) for name in ("train", "test"))
    if (fit_qrels.keys() & held_qrels.keys()
            or any(not set(items.values()) <= {0, 1} for qrels in (fit_qrels, held_qrels) for items in qrels.values())):
        raise ValueError("SciFact requires disjoint queries with binary relevance judgments")
    pool = LexicalPool(documents, queries, size, registration["candidate_word_weight"])
    train, labels, groups = [], [], []
    for query, (features, _, positives, _) in pool.rows(fit_qrels, fit_qrels, include_fit_positives=True):
        keep = np.r_[np.flatnonzero(positives), np.flatnonzero(~positives)][:size]
        if len(keep) != size or sum(positives) > size:
            raise ValueError("The fit pool cannot preserve its registered positive candidates")
        train.append(features[keep])
        labels.append(positives[keep])
        groups.append(query)
    held, ids, grades, ideals, queries = [], [], [], [], []
    # The candidate pool receives the frozen query identities without their judgments.
    for query, (features, candidates, _, _) in pool.rows(tuple(held_qrels)):
        held.append(features)
        ids.append(candidates)
        queries.append(query)
    for query, candidates in zip(queries, ids, strict=True):
        qrel = held_qrels[query]
        grades.append([qrel.get(doc, 0) for doc in candidates])
        ideals.append(sorted(qrel.values(), reverse=True)[:10] + [0] * max(0, 10 - len(qrel)))
    return ({"x": train, "y": labels, "groups": groups},
            {"x": held, "groups": queries, "candidates": ids},
            {"y": grades, "ideal": ideals, "clusters": queries},
            {"fit_queries": len(groups), "held_queries": len(queries), "documents": len(documents),
             "held_candidate_recall": float(np.mean([sum(y) / sum(held_qrels[q].values())
                                                       for q, y in zip(queries, grades, strict=True)]))})


def bike_panel(archive, registration, size):
    import pandas as pd

    verify(archive, registration["sha256"])
    columns = ["Date", "Hour", "Holiday", "Rented Bike Count", "Functioning Day"]
    with ZipFile(archive) as source, source.open("SeoulBikeData.csv") as stream:
        rows = pd.read_csv(stream, usecols=columns, encoding="cp1252")
    dates = pd.to_datetime(rows["Date"], format="%d/%m/%Y")
    rows = rows.assign(day=dates).sort_values(["day", "Hour"])
    cutoff = pd.Timestamp(registration["held_from"])
    train, fit_labels, fit_dates, held, held_labels, held_dates, clusters = [], [], [], [], [], [], []
    skipped = 0
    for day, group in rows.groupby("day", sort=True):
        if group["Hour"].tolist() != list(range(size)) or not group["Functioning Day"].eq("Yes").all():
            skipped += 1
            continue
        hour = group["Hour"].to_numpy(dtype=float)
        cycles = (np.sin, np.cos)
        hourly = [fn(2 * np.pi * scale * hour / size) for scale in (1, 2, 3) for fn in cycles]
        calendar = [fn(2 * np.pi * day.dayofweek / 7) for fn in cycles]
        calendar += [fn(2 * np.pi * day.dayofyear / 365.25) for fn in cycles]
        calendar.append(float(group["Holiday"].iloc[0] == "Holiday"))
        feature = np.column_stack([*hourly, np.broadcast_to(calendar, (size, len(calendar)))])
        labels = group["Rented Bike Count"].to_numpy(dtype=float)
        key = day.date().isoformat()
        if day < cutoff:
            train.append(feature)
            fit_labels.append(labels)
            fit_dates.append(key)
        else:
            held.append(feature)
            held_labels.append(labels)
            held_dates.append(key)
            clusters.append((day.date() - timedelta(days=day.dayofweek)).isoformat())
    if not fit_dates or not held_dates or max(fit_dates) >= min(held_dates):
        raise ValueError("The chronological bike panels do not have a clean cutoff")
    ordered = np.sort(held_labels, axis=1)[:, -10:][:, ::-1]
    return ({"x": train, "y": fit_labels, "groups": fit_dates},
            {"x": held, "groups": held_dates, "candidates": np.tile(np.arange(size), (len(held_dates), 1))},
            {"y": held_labels, "ideal": ordered, "clusters": clusters},
            {"fit_days": len(fit_dates), "held_days": len(held_dates), "excluded_days": skipped,
             "fit_dates": [fit_dates[0], fit_dates[-1]], "held_dates": [held_dates[0], held_dates[-1]],
             "held_weeks": len(set(clusters))})


def prepare(spec_path, directory, bike, run):
    spec = read_json(spec_path)
    size = spec["recipe"]["panel_size"]
    run.mkdir()
    public = run / "public"
    private = run / "private"
    public.mkdir()
    private.mkdir(mode=0o700)
    panels = {}
    inputs = {
        "scifact": scifact_panel(directory, spec["data"]["scifact"], size),
        "seoul_bike": bike_panel(bike, spec["data"]["seoul_bike"], size),
    }
    for name, (fit, held, target, info) in inputs.items():
        if set(fit["groups"]) & set(held["groups"]):
            raise ValueError(f"Fit and held groups intersect: {name}")
        receipts = {}
        for role, base, values in (("fit", public, fit), ("held", public, held), ("targets", private, target)):
            path = base / f"{name}-{role}.npz"
            np.savez_compressed(path, **values)
            receipts[role] = sha(path)
        panels[name] = {"info": info, "files": receipts}
    spec_bytes = spec_path.read_bytes()
    (public / "protocol.json").write_bytes(spec_bytes)
    write_json(public / "registration.json", {"protocol_sha256": sha(spec_path),
                                               "implementation_sha256": sha(IMPLEMENTATION), "panels": panels})


def registered(run):
    public = run / "public"
    receipt = read_json(public / "registration.json")
    verify(IMPLEMENTATION, receipt["implementation_sha256"])
    spec = read_json(verify(public / "protocol.json", receipt["protocol_sha256"]))
    return spec, receipt["panels"]


def train_loss(torch, arm, prediction, labels, margin):
    if arm == "pointwise_mse":
        return (prediction - labels).square().mean()
    if arm == "pairwise_hinge":
        pairs = labels[:, :, None] > labels[:, None, :]
        differences = prediction[:, :, None] - prediction[:, None, :]
        return (((margin - differences).relu() * pairs).sum((1, 2))
                / pairs.sum((1, 2)).clamp_min(1)).mean()
    if arm == "listmle":
        order = labels.argsort(dim=1, descending=True, stable=True)
        ordered = prediction.gather(1, order)
        return (torch.logcumsumexp(ordered.flip(1), dim=1).flip(1) - ordered).mean()
    raise ValueError(f"Unknown objective: {arm}")


def sample_slates(fit, length, seed, recipe, *, keep_relevant):
    rng = np.random.default_rng(seed)
    targets = fit["y"]
    if keep_relevant and (np.sum(targets > 0, axis=1).max() >= length or (targets.sum(1) <= 0).any()):
        raise ValueError("The registered retrieval slate must have both positive and negative slots")
    groups = rng.integers(len(targets), size=(recipe["updates"], recipe["batch_groups"]))
    samples = rng.random((*groups.shape, targets.shape[1]))
    if keep_relevant:
        samples -= targets[groups] > 0
    candidates = np.argsort(samples, axis=2, kind="stable")[..., :length]
    order = np.argsort(rng.random(candidates.shape), axis=2, kind="stable")
    return groups, np.take_along_axis(candidates, order, axis=2)


def score_export(state, features):
    scaled = (features - state["center"]) / state["scale"]
    hidden = np.tanh(scaled @ state["hidden_weight"].T + state["hidden_bias"])
    return (hidden @ state["score_weight"].T + state["score_bias"])[..., 0]


def fit(run):
    import torch

    started = process_time()
    spec, panels = registered(run)
    recipe = spec["recipe"]
    torch.set_num_threads(recipe["cpu_threads"])
    output = run / "fit"
    output.mkdir()
    trials = []
    for name, receipt in panels.items():
        fit, held = (fields(verify(run / "public" / f"{name}-{role}.npz", receipt["files"][role]))
                     for role in ("fit", "held"))
        features, labels = fit["x"], fit["y"]
        center = features.mean(axis=(0, 1))
        std = features.std(axis=(0, 1))
        scale = np.where(std > 0, std, 1)
        fit_x = torch.as_tensor((features - center) / scale, dtype=torch.float32)
        fit_y = torch.as_tensor(labels / labels.max(), dtype=torch.float32)
        held_x = torch.as_tensor((held["x"] - center) / scale, dtype=torch.float32)
        for length in recipe["slate_lengths"]:
            for seed in recipe["seeds"]:
                group, items = sample_slates(fit, length, seed, recipe, keep_relevant=name == "scifact")
                signature = sha256(group.tobytes() + items.tobytes()).hexdigest()
                for arm in recipe["arms"]:
                    begin = process_time()
                    torch.manual_seed(seed)
                    width = recipe["hidden_width"]
                    model = torch.nn.Sequential(torch.nn.Linear(features.shape[-1], width), torch.nn.Tanh(),
                                                torch.nn.Linear(width, 1))
                    optimizer = torch.optim.Adam(model.parameters(), lr=recipe["learning_rate"])
                    for g, j in zip(group, items, strict=True):
                        p = model(fit_x[g[:, None], j])[..., 0]
                        loss = train_loss(torch, arm, p, fit_y[g[:, None], j], recipe["pairwise_margin"])
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    with torch.inference_mode():
                        native = model(held_x)[..., 0].numpy()
                    state = {"center": center, "scale": scale, "hidden_weight": model[0].weight.detach().numpy(),
                             "hidden_bias": model[0].bias.detach().numpy(), "score_weight": model[2].weight.detach().numpy(),
                             "score_bias": model[2].bias.detach().numpy()}
                    pred = score_export(state, held["x"])
                    error = float(np.max(np.abs(pred - native)))
                    np.testing.assert_allclose(pred, native, atol=2e-6, rtol=2e-5)
                    basename = f"{name}-{length}-{seed}-{arm}"
                    path, scores = output / f"{basename}.npz", output / f"{basename}.npy"
                    np.savez_compressed(path, **state)
                    np.save(scores, pred, allow_pickle=False)
                    trials.append({"panel": name, "slate": length, "seed": seed, "loss": arm,
                                   "file": path.name, "sha256": sha(path), "predictions": scores.name,
                                   "predictions_sha256": sha(scores), "sampler_sha256": signature,
                                   "updates": recipe["updates"], "candidates_seen": int(items.size),
                                   "train_cpu_seconds": process_time() - begin, "native_export_max_error": error})
                    if process_time() - started > recipe["max_fit_cpu_seconds"]:
                        raise RuntimeError("The registered fit CPU budget was exceeded")
        print(f"Fitted {name}", flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(output / "receipt.json", {"registration_sha256": sha(run / "public" / "registration.json"),
                                         "trials": trials, "fit_cpu_seconds": process_time() - started,
                                         "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
                                         "torch_version": torch.__version__})


def rank_metrics(pred, targets, name):
    y = targets["y"].astype(float)
    order = np.argsort(-pred, axis=1, kind="stable")
    top = np.take_along_axis(y, order[:, :10], axis=1)
    discount = 1 / np.log2(np.arange(2, 12))
    ideal = targets["ideal"] @ discount
    ndcg = np.divide(top @ discount, ideal, out=np.zeros(len(y)), where=ideal > 0)
    shortlist = top[:, :3].max(axis=1)
    secondary = (shortlist == 0).astype(float) if name == "scifact" else y.max(axis=1) - shortlist
    return ndcg, secondary


def paired_interval(values, clusters, config, comparisons):
    _, ids = np.unique(clusters, return_inverse=True)
    sizes = np.bincount(ids)
    totals = np.bincount(ids, weights=values)
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = rng.integers(len(sizes), size=(config["paired_bootstrap_draws"], len(sizes)))
    means = totals[draws].sum(1) / sizes[draws].sum(1)
    return {"delta": float(np.mean(values)), "paired_95": np.quantile(means, [.025, .975]).tolist(),
            "simultaneous_95": np.quantile(means, [.025 / comparisons, 1 - .025 / comparisons]).tolist()}


def grade(run):
    spec, panels = registered(run)
    output = run / "fit"
    fit_receipt = read_json(output / "receipt.json")
    verify(run / "public" / "registration.json", fit_receipt["registration_sha256"])
    recipe, config = spec["recipe"], spec["evaluation"]
    held_panels = {}
    for name, panel in panels.items():
        held = fields(verify(run / "public" / f"{name}-held.npz", panel["files"]["held"]))
        targets = fields(verify(run / "private" / f"{name}-targets.npz", panel["files"]["targets"]))
        held_panels[name] = (held, targets)
        pair_left, pair_right = np.triu_indices(held["x"].shape[1], k=1)
        grades = targets["y"]
        panel["info"]["held_label_tied_pairs_fraction"] = float(
            (grades[:, pair_left] == grades[:, pair_right]).mean())
    metric, rows, sampler = {}, [], {}
    for trial in fit_receipt["trials"]:
        name, length, seed, loss = (trial[k] for k in ("panel", "slate", "seed", "loss"))
        scope = name, length, seed
        if (trial["updates"] != recipe["updates"] or trial["candidates_seen"] != recipe["updates"] * recipe["batch_groups"] * length
                or sampler.setdefault(scope, trial["sampler_sha256"]) != trial["sampler_sha256"]
                or (*scope, loss) in metric):
            raise ValueError("Fit receipts disagree with the matched sample and update budgets")
        held, targets = held_panels[name]
        saved = np.load(verify(output / trial["predictions"], trial["predictions_sha256"]), allow_pickle=False)
        replay = score_export(fields(verify(output / trial["file"], trial["sha256"])), held["x"])
        if not np.isfinite(saved).all() or not np.array_equal(replay, saved):
            raise ValueError("The exported parameters did not exactly reproduce the frozen scores")
        values = rank_metrics(saved, targets, name)
        metric[*scope, loss] = values
        rows.append({**trial, "ndcg10": float(values[0].mean()), "shortlist_loss": float(values[1].mean())})
    alternatives = recipe["arms"][1:]
    comparisons = len(panels) * len(recipe["slate_lengths"]) * len(alternatives)
    outcome = []
    for name, (_, targets) in held_panels.items():
        clusters = targets["clusters"]
        for length in recipe["slate_lengths"]:
            for objective in alternatives:
                deltas = [np.subtract(metric[name, length, seed, objective], metric[name, length, seed, recipe["arms"][0]])
                          for seed in recipe["seeds"]]
                primary, secondary = np.asarray(deltas).mean(axis=0)
                outcome.append({"panel": name, "slate": length, "loss": objective,
                                "ndcg10": paired_interval(primary, clusters, config, comparisons),
                                "shortlist_loss": paired_interval(secondary, clusters, config, comparisons)})
    promoted = [{"slate": length, "loss": objective} for length in recipe["slate_lengths"] for objective in alternatives
                if all(row["ndcg10"]["simultaneous_95"][0] > 0 for row in outcome
                       if (row["slate"], row["loss"]) == (length, objective))]
    write_json(run / "report.json", {"experiment": spec["experiment"], "scope": "Independent local ranking panels",
                                     "registration_sha256": fit_receipt["registration_sha256"],
                                     "protocol_sha256": sha(run / "public" / "protocol.json"),
                                     "evaluator_sha256": sha(IMPLEMENTATION), "panels": panels, "versions": {
                                         pkg: version(pkg) for pkg in ("numpy", "scikit-learn", "pandas", "pyarrow", "torch")},
                                     "isolation": read_json(run / "isolation.json"), "matched_fit": rows,
                                     "fit_cpu_seconds": fit_receipt["fit_cpu_seconds"],
                                     "peak_rss_bytes": fit_receipt["peak_rss_bytes"],
                                     "comparison": outcome, "promoted": promoted})


def run_trial(spec, beir, bike, run, masks):
    isolation_mode("macos")
    prepare(spec, beir, bike, run)
    private = run / "private"
    verified = [bike, beir / "scifact-qrels/test.tsv", *sorted(private.glob("*.npz"))]
    prefix = sandbox_command([beir, bike, private, *masks])
    probe = command(("-c", ISOLATION_PROBE, *verified, *(path for path in masks if path.is_file())), prefix=prefix)
    fit_seconds = command(("-m", MODULE, "fit", run), prefix=prefix)
    write_json(run / "isolation.json", {"mode": "macos", "held_input_and_network_probed": True,
                                       "known_extra_masks": len(masks), "probe_wall_seconds": probe,
                                       "fit_wall_seconds": fit_seconds})
    command(("-m", MODULE, "grade", run))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("run", "fit", "grade"):
        sub = commands.add_parser(name)
        sub.add_argument("location", type=Path)
        if name == "run":
            for field in ("protocol", "beir", "bike"):
                sub.add_argument(f"--{field}", type=Path, required=True)
            sub.add_argument("--hide", type=Path, action="append", default=[])
    args = parser.parse_args()
    location = args.location.resolve()
    if args.action == "run":
        run_trial(args.protocol.resolve(), args.beir.resolve(), args.bike.resolve(), location,
                  [path.resolve(strict=True) for path in args.hide])
    elif args.action == "fit":
        fit(location)
    else:
        grade(location)


if __name__ == "__main__":
    main()
