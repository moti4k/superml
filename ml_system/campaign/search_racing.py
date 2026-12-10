"""Compare uniform screening with staged racing at a fixed boosting budget."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from ml_system.runner import paired_interval
from ml_system.task import Task, digest_indices

from .assessment import promote
from .blind import digest
from .tabular_search import prepare_categories

ARMS = ("uniform", "racing")
LABEL = "_binary_target"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def cases(spec):
    return {f'{source["id"]}-{seed}': (source, seed) for source in spec["sources"] for seed in spec["seeds"]}


def split(frame, source, seed, seeds):
    target = frame[LABEL].to_numpy()
    idx = np.arange(len(frame))
    if source["split"] == "chronological":
        days = np.sort(frame["date"].unique())
        days = days[:round(.82 * len(days))] if seed == seeds[0] else days
        date = frame["date"].to_numpy()
        blocks = np.split(days, [round(.60 * len(days)), round(.80 * len(days))])
        fit, valid, hold = (idx[np.isin(date, block)] for block in blocks)
        groups = date[hold]
    else:
        remainder, hold = train_test_split(idx, test_size=.20, random_state=seed, stratify=target)
        fit, valid = train_test_split(remainder, test_size=.25, random_state=seed, stratify=target[remainder])
        groups = hold
    if len(np.unique(np.concatenate([fit, valid, hold]))) != len(fit) + len(valid) + len(hold):
        raise ValueError("A partition overlaps another one")
    if any(len(np.unique(target[indices])) != 2 for indices in (fit, valid, hold)):
        raise ValueError("Both classes are required in each partition")
    return fit, valid, hold, groups


def prepare(spec, data, location):
    import arff

    public, truth = location / "public", location / "truth"
    public.mkdir(parents=True, exist_ok=False)
    truth.mkdir(exist_ok=False)
    files = {}
    for source in spec["sources"]:
        original = data / f'{source["id"]}.arff'
        if sha(original) != source["sha256"]:
            raise ValueError("OpenML data checksum changed")
        with original.open(encoding="utf-8") as stream:
            dataset = arff.load(stream)
        frame = pd.DataFrame(dataset["data"], columns=[name for name, _ in dataset["attributes"]])
        target = frame.pop(source["target"])
        labels = sorted(target.unique())
        if len(labels) != 2 or target.isna().any():
            raise ValueError("OpenML source must have two complete target classes")
        frame = frame.drop(columns=source["exclude_features"])
        frame[LABEL] = (target == labels[1]).astype(np.int8)
        for seed in spec["seeds"]:
            key = f'{source["id"]}-{seed}'
            fit, valid, hold, groups = split(frame, source, seed, spec["seeds"])
            receipt = {"label_for_one": labels[1], "population_sha256": digest({
                "dataset_sha256": source["sha256"], "indices_sha256": digest_indices(hold)}), "parts": {}}
            for name, rows in (("fit", fit), ("selection", valid), ("held", hold)):
                table = frame.iloc[rows]
                if name == "held":
                    target_file = truth / f"{key}.parquet"
                    pd.DataFrame({LABEL: table[LABEL].to_numpy(), "unit": groups}, index=rows).to_parquet(target_file)
                    receipt["targets_sha256"] = sha(target_file)
                    table = table.drop(columns=LABEL)
                filepath = public / f"{key}-{name}.parquet"
                table.to_parquet(filepath)
                receipt["parts"][name] = {"rows": len(rows), "indices_sha256": digest_indices(rows),
                                         "file_sha256": sha(filepath)}
            files[key] = receipt
    write(public / "manifest.json", {"protocol_sha256": digest(spec), "cases": files})


def budgets(spec):
    count = len(spec["candidate_grid"])
    uniform = [(spec["screen_rounds"], 1)]
    racing = [(rung["rounds"], rung["survivors"]) for rung in spec["race_policy"]]
    result = {}
    for name, stages in zip(ARMS, (uniform, racing), strict=True):
        remaining, previous, allocated = count, 0, 0
        for rounds, survivors in stages:
            if rounds <= previous or not 1 <= survivors <= remaining:
                raise ValueError("Racing requires increasing rounds and nonincreasing cohort sizes")
            allocated += (rounds - previous) * remaining
            previous, remaining = rounds, survivors
        if remaining != 1:
            raise ValueError("A screening policy must end with one winner")
        result[name] = (stages, allocated)
    if result["uniform"][1] != result["racing"][1]:
        raise ValueError("The two screening budgets must match")
    return result


def boost(train, config, seed, rounds, prior=None):
    import lightgbm as lgb

    options = {
        "objective": "binary", "num_threads": 1, "force_col_wise": True,
        "deterministic": True, "seed": seed, "verbosity": -1,
        "min_data_in_leaf": 30, **config,
    }
    return lgb.train(options, train, num_boost_round=rounds, init_model=prior)


def screen(spec, train, validate_x, validate_y, stages, seed):
    available = list(range(len(spec["candidate_grid"])))
    models = {}
    trace, spent = [], 0
    started, previous = perf_counter(), 0
    for target_rounds, survivors in stages:
        scores = {}
        for index in available:
            fitted = boost(train, spec["candidate_grid"][index], seed, target_rounds - previous, models.get(index))
            actual = fitted.current_iteration()
            prior = models[index].current_iteration() if index in models else 0
            spent += actual - prior
            scores[index] = float(roc_auc_score(validate_y, fitted.predict(validate_x, num_threads=1, validate_features=True)))
            trace.append({"configuration": index, "stage_rounds": target_rounds, "completed_rounds": actual,
                          "selection_auc": scores[index]})
            models[index] = fitted
        available = sorted(available, key=lambda index: (-scores[index], index))[:survivors]
        models = {index: models[index] for index in available}
        previous = target_rounds
    return available[0], spent, perf_counter() - started, trace


def fit(spec, location):
    import lightgbm as lgb

    allocations = budgets(spec)
    public = location / "public"
    sealed = location / "sealed"
    manifest = read(public / "manifest.json")
    if manifest["protocol_sha256"] != digest(spec):
        raise ValueError("Prepared panels do not match the registered protocol")
    sealed.mkdir(exist_ok=False)
    progress = {}
    with threadpool_limits(limits=1):
        for key, (source, seed) in cases(spec).items():
            parts = {}
            for name, receipt in manifest["cases"][key]["parts"].items():
                input_file = public / f"{key}-{name}.parquet"
                if sha(input_file) != receipt["file_sha256"]:
                    raise ValueError("Prepared panel content was altered")
                panel = pd.read_parquet(input_file)
                if digest_indices(panel.index) != receipt["indices_sha256"]:
                    raise ValueError("Prepared panel has wrong row ordering")
                parts[name] = panel
            x, valid, held = parts["fit"], parts["selection"], parts["held"]
            y, check_y = x.pop(LABEL), valid.pop(LABEL)
            values = pd.concat([valid, held])
            train_x, future_x = prepare_categories(x, x, values, "native", {})
            check_x, held_x = future_x.iloc[:len(valid)], future_x.iloc[len(valid):]
            assert LABEL not in held_x
            names = [f"feature_{index}" for index in range(train_x.shape[1])]
            train_x.columns = check_x.columns = held_x.columns = names
            train = lgb.Dataset(train_x, label=y, free_raw_data=False)
            scores = pd.DataFrame(index=held.index)
            trace = {}
            for arm, (stages, allowance) in allocations.items():
                winner, actual, measuring_time, history = screen(spec, train, check_x, check_y, stages, seed)
                started = perf_counter()
                model = boost(train, spec["candidate_grid"][winner], seed, spec["final_rounds"])
                scores[arm] = model.predict(held_x, num_threads=1, validate_features=True)
                trace[arm] = {"winner": winner, "matrix": history, "screen_seconds": measuring_time,
                              "search_round_budget": allowance, "search_rounds": actual,
                              "final_rounds": model.current_iteration(), "final_seconds": perf_counter() - started}
            prediction = sealed / f"{key}.parquet"
            scores.to_parquet(prediction)
            progress[key] = {"prediction_sha256": sha(prediction), "trace": trace}
            print(f'{source["name"]} seed {seed}: sealed {len(scores)} predictions per arm', flush=True)
    env = {lib: version(lib) for lib in ("lightgbm", "numpy", "pandas", "scikit-learn", "pyarrow")}
    write(sealed / "manifest.json", {"protocol_sha256": digest(spec), "panels_sha256": sha(public / "manifest.json"),
                                    "implementation_sha256": sha(Path(__file__)), "cases": progress, "environment": env})


def grade(spec, location, out):
    sealed, public = location / "sealed", location / "public"
    manifested = read(sealed / "manifest.json")
    panels = read(public / "manifest.json")
    registered = digest(spec)
    if (manifested["protocol_sha256"] != registered or manifested["panels_sha256"] != sha(public / "manifest.json")
            or manifested["implementation_sha256"] != sha(Path(__file__))):
        raise ValueError("The frozen predictions refer to a different experiment")
    policy = {
        "candidate_sha256": registered,
        "development_families": [],
        "confirmation_families": [s["family"] for s in spec["sources"]],
        "minimum_positive_families": 2,
        "confirmations": [{"task": s["name"], "seed": seed, "family": s["family"]} for s, seed in cases(spec).values()],
    }
    evaluator = digest({"code": sha(Path(__file__)), "environment": manifested["environment"],
                        "metric_module": sha(Path(__file__).parents[1] / "task.py")})
    trials = []
    balanced = True
    for key, (source, seed) in cases(spec).items():
        task = Task(source["name"], LABEL, "auc", "iid")
        artifact = sealed / f"{key}.parquet"
        metadata = manifested["cases"][key]
        if sha(artifact) != metadata["prediction_sha256"]:
            raise ValueError("Sealed predictions were modified")
        inputs = pd.read_parquet(artifact)
        targets = location / "truth" / f"{key}.parquet"
        panel = panels["cases"][key]
        if sha(targets) != panel["targets_sha256"]:
            raise ValueError("Held targets were modified")
        held = pd.read_parquet(targets)
        if (not inputs.index.equals(held.index) or digest_indices(held.index) !=
                panel["parts"]["held"]["indices_sha256"]):
            raise ValueError("Held predictions do not match labels in row order")
        y = held[LABEL].to_numpy()
        raw = {}
        outcomes = {}
        for arm in ARMS:
            probs = inputs[arm].to_numpy()
            if not np.isfinite(probs).all() or not ((probs >= 0) & (probs <= 1)).all():
                raise ValueError("Held probabilities must be finite and in [0, 1]")
            raw[arm] = np.column_stack([1 - probs, probs])
            recipe = metadata["trace"][arm]
            balanced &= (recipe["search_round_budget"] == recipe["search_rounds"]
                         and recipe["final_rounds"] == spec["final_rounds"])
            outcomes[arm] = {"task": source["name"], "metric": "roc_auc", "direction": "max", "precision": 12,
                             "test_population_sha256": panel["population_sha256"], "evaluator_sha256": evaluator,
                             "artifact_sha256": digest({"arm": arm, "model": recipe["winner"], "prob": probs.tolist()}),
                             "score": float(roc_auc_score(y, probs)),
                             "average_precision": float(average_precision_score(y, probs))}
        trials.append({"task": source["name"], "family": source["family"], "seed": seed,
                       "policy_sha256": registered, "partitions": panel["parts"], "trace": metadata["trace"],
                       "control": outcomes["uniform"], "candidate": outcomes["racing"],
                       "paired_gain_interval": paired_interval(task, y, raw["racing"], raw["uniform"], np.array([0, 1]),
                                                               held["unit"].to_numpy(), seed, spec["bootstrap_trials"]),
                       "prediction_sha256": metadata["prediction_sha256"]})
    decision = promote(policy, trials)
    decision["checks"]["matched_actual_iterations"] = balanced
    decision["promote"] &= balanced
    write(out, {"experiment": spec["experiment"], "technique": spec["technique"],
                "recipe_scope": spec["scope"], "registration_sha256": registered, "policy": policy, "trials": trials,
                "promotion": decision, "environment": manifested["environment"]})
    print(json.dumps(decision, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "grade"))
    parser.add_argument("registration", type=Path)
    parser.add_argument("location", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    spec = read(args.registration)
    if args.command == "prepare":
        if not args.data:
            parser.error("Pass --data with the original OpenML archive directory")
        prepare(spec, args.data, args.location)
    elif args.command == "fit":
        fit(spec, args.location)
    else:
        if not args.out:
            parser.error("Pass --out for the final measurement")
        grade(spec, args.location, args.out)


if __name__ == "__main__":
    main()
