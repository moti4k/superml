"""Screen causal crop-price policies in the pinned official Kaggriculture interpreter."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .blind import digest
from .orbit import reference


CROPS = ("WHEAT", "CARROT", "MELON")
MOVES = {(1, 0): "EAST", (-1, 0): "WEST", (0, 1): "SOUTH", (0, -1): "NORTH"}


def distance(source, target):
    return abs(source[0] - target[0]) + abs(source[1] - target[1])


def walk(source, target):
    for (dx, dy), operation in MOVES.items():
        if distance((source[0] + dx, source[1] + dy), target) < distance(source, target):
            return [operation]
    raise ValueError("A movement needs a different target cell")


def causal_quote(current, previous):
    return current if not previous else .6 * current + .4 * (sum(previous) / len(previous))


class CropPolicy:
    def __init__(self, mode, engine, spec):
        self.mode = mode
        self.crop_rules = engine.CROPS
        self.market_price = engine.market_price
        self.max_plants = spec["dense_max_plants"] if mode == "instant-dense" else spec["max_plants"]
        self.reserve = spec["cash_reserve"]
        self.fixed_crop = mode.split("-", 1)[1].upper() if mode.startswith("fixed-") else None
        self.quotes = defaultdict(lambda: deque(maxlen=2))

    def crop_score(self, crop, market, pending):
        rule = self.crop_rules[crop]
        age = rule["max_yield_day"]
        expected_units = min(rule["max_yield"], 2 + age // 2)
        spot = market["prices"][crop]
        estimate = causal_quote(spot, self.quotes[crop]) if self.mode.startswith("rolling") else spot
        if self.mode == "rolling-volume":
            inventory = market["inventory"][crop]
            offered = min(100, pending[crop] * expected_units)
            marginal = [self.market_price(crop, inventory + offered + n, market.get("params"))
                        for n in range(expected_units)]
            estimate *= min(1.0, sum(marginal) / (expected_units * spot))
        return (expected_units * estimate - rule["seed"]) / (age + 2)

    def __call__(self, observation):
        day, hour = observation["day"], observation["hour"]
        farm = observation["farms"][observation["player"]]
        private, market = observation["private"], observation["market"]
        source = tuple(farm["farmer"])
        half = len(farm["tiles"]) // 2
        shed_tiles = [(half - 1, half - 1), (half, half - 1), (half - 1, half), (half, half)]
        shed_destination = min(shed_tiles, key=lambda tile: distance(source, tile))
        inv = private["inventories"][0]
        market_orders = [["SELL", crop, private["shed"][crop]] for crop in CROPS if private["shed"][crop] > 0]
        action = ["PASS"]
        if day == 29 and inv and (hour >= 12 or source == shed_destination):
            if source != shed_destination:
                action = walk(source, shed_destination)
            elif sum(private["shed"].values()) + sum(inv.values()) <= 100:
                action = ["DROP"]
                market_orders = [["SELL", crop, private["shed"][crop] + inv.get(crop, 0)]
                                 for crop in CROPS if private["shed"][crop] + inv.get(crop, 0)]
        else:
            action, purchase = self.choose_work(farm, private, market, source, shed_tiles, day, hour)
            if purchase is not None:
                market_orders.append(["BUY_SEED", purchase, 1])
        if hour == 0:
            for crop in CROPS:
                self.quotes[crop].append(market["prices"][crop])
        return {"farmer": action, "hands": [], "market": market_orders}

    def choose_work(self, farm, private, market, source, shed_tiles, day, hour):
        pending = Counter()
        maintenance, open_tiles = [], []
        room = 23 - hour
        for y, row in enumerate(farm["tiles"]):
            for x, tile in enumerate(row):
                position = (x, y)
                distance_to_work = distance(source, position)
                if tile is None or isinstance(tile, dict) and tile.get("kind") == "WEED":
                    open_tiles.append((position, tile))
                if not isinstance(tile, dict) or tile.get("kind") != "PLANT":
                    continue
                crop = tile["crop"]
                pending[crop] += 1
                age = day - tile["planted_day"]
                rule = self.crop_rules[crop]
                maturity = rule["max_yield_day"]
                ready = age >= maturity or day == 29 and age >= rule["first_yield_day"]
                can_deposit = day < 29 or room >= distance_to_work + min(distance(position, t) for t in shed_tiles) + 2
                if ready and can_deposit and tile["yield_units"] > 0:
                    maintenance.append((90 - 3 * distance_to_work, position, ["HARVEST"]))
                if not tile["watered_today"] and day < 29 and distance_to_work <= room:
                    urgent = tile["consecutive_unwatered"] > 0
                    bonus = (maturity + 1) // 2 <= age < maturity
                    if urgent or bonus:
                        priority = 100 if urgent else 60
                        maintenance.append((priority - 3 * distance_to_work, position, ["WATER"]))
        if maintenance:
            _, position, action = max(maintenance, key=lambda item: item[0])
            return (action if source == position else walk(source, position)), None
        if not open_tiles or sum(pending.values()) >= self.max_plants or hour > 18:
            return ["PASS"], None
        allowed = [crop for crop in (self.fixed_crop,) if crop] or list(CROPS)
        viable = [crop for crop in allowed if day + self.crop_rules[crop]["max_yield_day"] <= 28 and (
            private["seeds"][crop] > 0 or farm["money"] - self.reserve >= self.crop_rules[crop]["seed"]
        )]
        if not viable:
            return ["PASS"], None
        crop = max(viable, key=lambda item: (self.crop_score(item, market, pending), private["seeds"][item]))
        if self.crop_score(crop, market, pending) <= 0:
            return ["PASS"], None
        position, tile = min(open_tiles, key=lambda item: distance(source, item[0]) + (item[1] is not None))
        if source != position:
            return walk(source, position), None
        if tile is not None:
            return ["DIG"], None
        return (["PLANT", crop], None) if private["seeds"][crop] else (["PASS"], crop)


def trial(job, *, policy_factory=CropPolicy, action_budget=None):
    root, spec, seed, seat, policy, opponent = job
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    engine = importlib.import_module("kaggle_environments.envs.kaggriculture.kaggriculture")
    configuration = {key: value["default"] if isinstance(value, dict) else value
                     for key, value in engine.specification["configuration"].items()}
    configuration["seed"] = seed
    env = SimpleNamespace(configuration=SimpleNamespace(**configuration), done=False, info={})
    state = [SimpleNamespace(observation=SimpleNamespace(step=0), action={}, status="ACTIVE", reward=0)
             for _ in range(2)]
    state = engine.interpreter(state, env)
    if env.configuration.seed is not None:
        raise ValueError("The engine exposed its random seed")
    labels = [opponent, opponent]
    labels[seat] = policy
    hooks = [engine.starter_agent if label == "starter" else policy_factory(label, engine, spec) for label in labels]
    latency, price_trace = [], []
    counts = Counter()
    orders = Counter()
    hand_actions = Counter()
    over_budget = 0
    trace = sha256()
    for step in range(configuration["episodeSteps"] - 1):
        if state[0].observation.hour == 0:
            price_trace.append({crop: state[0].observation.market["prices"][crop] for crop in CROPS})
        for index, row in enumerate(state):
            row.observation.step = step
            start = perf_counter()
            row.action = hooks[index](vars(row.observation))
            elapsed = perf_counter() - start
            if action_budget is not None and elapsed > action_budget:
                row.action = {"farmer": ["PASS"], "hands": [], "market": []}
                over_budget += index == seat
            if index == seat:
                latency.append(elapsed)
                counts[row.action["farmer"][0]] += 1
                if action_budget is not None:
                    hand_actions.update(action[0] for action in row.action["hands"])
                    orders.update(order[0] for order in row.action["market"])
        trace.update(json.dumps([row.action for row in state], sort_keys=True).encode())
        state = engine.interpreter(state, env)
    if not all(row.status == "DONE" for row in state):
        raise ValueError("The official interpreter did not settle")
    banks = [row.reward for row in state]
    if banks != [farm["money"] for farm in state[0].observation.farms] or not np.isfinite(banks).all():
        raise ValueError("The terminal rewards differ from final bank balances")
    margin = banks[seat] - banks[1 - seat]
    record = {"seed": seed, "seat": seat, "policy": policy, "opponent": opponent, "result": int(np.sign(margin)),
            "margin": margin, "banks": banks, "calls": len(latency), "operation_counts": dict(counts),
            "median_seconds": float(np.median(latency)), "p95_seconds": float(np.quantile(latency, .95)),
              "max_seconds": max(latency), "trace_sha256": trace.hexdigest(), "daily_prices": price_trace}
    if action_budget is not None:
        record.update(over_budget_calls=over_budget, hand_operation_counts=dict(hand_actions), market_orders=dict(orders))
    return record


def panel(executor, root, spec, seeds, candidates, opponents):
    jobs = ((root, spec, seed, seat, policy, opponent) for seed in seeds for seat in (0, 1)
            for policy in candidates for opponent in opponents)
    return list(executor.map(trial, jobs, chunksize=4))


def summarize(trials):
    counts = Counter(row["result"] for row in trials)
    return {"wins": counts[1], "draws": counts[0], "losses": counts[-1],
            "win_equivalent": (counts[1] + .5 * counts[0]) / len(trials),
            "mean_bank_margin": float(np.mean([row["margin"] for row in trials])),
            "max_seconds": max(row["max_seconds"] for row in trials),
            "median_of_match_p95_seconds": float(np.median([row["p95_seconds"] for row in trials]))}


def paired_results(candidate, control, iterations):
    control_index = {(row["seed"], row["seat"], row["opponent"]): row for row in control}
    delta = defaultdict(list)
    for row in candidate:
        key = row["seed"], row["seat"], row["opponent"]
        ref = control_index.pop(key)
        delta[row["seed"]].append(((row["result"] - ref["result"]) / 2, row["margin"] - ref["margin"]))
    if control_index:
        raise ValueError("Expected matched seeds, seats and opponents")
    seed_means = np.array([np.mean(rows, axis=0) for rows in delta.values()])
    idx = np.random.default_rng(42).integers(len(seed_means), size=(iterations, len(seed_means)))
    lower, upper = np.quantile(seed_means[idx].mean(axis=1), [.025, .975], axis=0)
    return {"win_equivalent_delta": seed_means[:, 0].mean().item(),
            "win_delta_95_interval": [lower[0], upper[0]], "bank_delta": seed_means[:, 1].mean().item(),
            "bank_delta_95_interval": [lower[1], upper[1]]}


def diagnose_quotes(trials, crop_rules):
    errors = defaultdict(list)
    for row in trials:
        quotes = row["daily_prices"]
        for crop in CROPS:
            horizon = crop_rules[crop]["max_yield_day"]
            values = [day[crop] for day in quotes]
            for day, actual in enumerate(values[horizon:]):
                current = values[day]
                rolling = causal_quote(current, values[max(0, day - 2):day])
                errors[crop].append((abs(current - actual), abs(rolling - actual)))
    return {crop: {"observations": len(values), "spot_mae": float(np.mean(values, axis=0)[0]),
                   "rolling_mae": float(np.mean(values, axis=0)[1])} for crop, values in errors.items()}


def run(root, spec, output, workers):
    if set(spec["seed_development"]) & set(spec["seed_confirmation"]):
        raise ValueError("Development and confirmation seeds must be disjoint")
    reference(root, spec)
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        dev = panel(executor, root, spec, spec["seed_development"], spec["candidates"], spec["development_opponents"])
        dev_scores = {key: summarize([row for row in dev if row["policy"] == key]) for key in spec["candidates"]}
        selected = max(spec["candidates"], key=lambda key: dev_scores[key]["win_equivalent"])
        frozen = {"registration_sha256": digest(spec), "selected": selected, "development": dev_scores,
                  "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
        (output / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
        # Record all preregistered arms in confirmation. The selected arm remains the primary result.
        hold = panel(executor, root, spec, spec["seed_confirmation"], spec["candidates"], spec["confirmation_opponents"])
    distinct = {key: [row for row in hold if row["policy"] == key] for key in spec["candidates"]}
    control = distinct[spec["control"]]
    sys.path.insert(0, str(root))
    engine = importlib.import_module("kaggle_environments.envs.kaggriculture.kaggriculture")
    report = {**frozen, "evidence": "pinned_official_simulator_local_opponents", "engine_commit": spec["commit"],
              "confirmation": {key: summarize(rows) for key, rows in distinct.items()},
              "confirmation_by_opponent": {
                  opponent: {key: summarize([row for row in rows if row["opponent"] == opponent])
                             for key, rows in distinct.items()} for opponent in spec["confirmation_opponents"]},
              "paired_comparisons": {arm: paired_results(rows, control, spec["bootstrap_trials"])
                                     for arm, rows in distinct.items() if arm != spec["control"]},
              "price_forecast_on_control_games": diagnose_quotes(control, engine.CROPS),
              "recorded_matches": len(dev) + len(hold)}
    for name, rows in (("development", dev), ("confirmation", hold)):
        with (output / f"{name}.jsonl").open("x", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("registration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    result = run(args.reference.resolve(), json.loads(args.registration.read_text()), args.output, args.workers)
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("selected", "development", "confirmation", "paired_comparisons")},
                     indent=2))


if __name__ == "__main__":
    main()
