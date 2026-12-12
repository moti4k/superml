"""Ablate shared routing, crew count and planting capacity in Kaggriculture C20."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from .blind import digest
from .farm_search import CROPS, CropPolicy, distance, paired_results, summarize, trial, walk
from .orbit import reference


class CrewPolicy(CropPolicy):
    """Assign nearby, distinct jobs using just the current observations and quote history."""

    def __init__(self, mode, engine, spec):
        crew = spec["crew"][mode]
        super().__init__("instant" if crew.get("spot", False) else "rolling-volume", engine, spec)
        self.max_plants = crew["plants"]
        self.target_hands = crew["hands"]
        self.fixed_crop = crew.get("crop")
        self.crops = tuple(crew.get("crops", CROPS))
        config = engine.specification["configuration"]
        self.shed_capacity = config["shedCapacity"]["default"]
        self.hire_multiplier = config["farmHandCostMult"]["default"]
        self.order_limit = config["maxMarketOrdersPerTurn"]["default"]

    def jobs(self, farm, day):
        pending, free, maintenance = Counter(), [], []
        for y, row in enumerate(farm["tiles"]):
            for x, tile in enumerate(row):
                pos = (x, y)
                if tile is None or isinstance(tile, dict) and tile["kind"] == "WEED":
                    free.append((pos, tile is not None))
                if not isinstance(tile, dict) or tile["kind"] != "PLANT":
                    continue
                crop = tile["crop"]
                pending[crop] += 1
                age = day - tile["planted_day"]
                rule = self.crop_rules[crop]
                maturity = rule["max_yield_day"]
                ready = age >= maturity or day == 29 and age >= rule["first_yield_day"]
                if ready and tile["yield_units"] > 0:
                    maintenance.append((pos, "HARVEST", 90))
                if day < 29 and not tile["watered_today"]:
                    if tile["consecutive_unwatered"]:
                        maintenance.append((pos, "WATER", 100))
                    elif (maturity + 1) // 2 <= age < maturity:
                        maintenance.append((pos, "WATER", 60))
        return pending, free, maintenance

    def choose_crop(self, private, market, pending, day, cash):
        allowed = (self.fixed_crop,) if self.fixed_crop else self.crops
        viable = [
            crop for crop in allowed
            if day + self.crop_rules[crop]["max_yield_day"] <= 28
            and (private["seeds"][crop] > 0 or cash >= self.crop_rules[crop]["seed"])
        ]
        if not viable:
            return None
        best = max(viable, key=lambda crop: (self.crop_score(crop, market, pending), private["seeds"][crop]))
        return best if self.crop_score(best, market, pending) > 0 else None

    def maintenance_order(self, positions, idle, jobs, nearest_shed, day, hour):
        options = []
        for worker in sorted(idle):
            pos = positions[worker]
            for tile, operation, priority in jobs:
                steps = distance(pos, tile)
                if day == 29:
                    steps += distance(tile, nearest_shed(tile)) + 1
                if steps < 23 - hour:
                    options.append((priority - 3 * distance(pos, tile), worker, tile, operation))
        return sorted(options, key=lambda item: (-item[0], item[1], item[2]))

    def __call__(self, observation):
        day, hour = observation["day"], observation["hour"]
        farm = observation["farms"][observation["player"]]
        private, market = observation["private"], observation["market"]
        positions = [tuple(farm["farmer"]), *map(tuple, farm["hands"])]
        half = len(farm["tiles"]) // 2
        shed = [(half - 1, half - 1), (half, half - 1), (half - 1, half), (half, half)]
        def nearest_shed(pos):
            return min(shed, key=lambda tile: distance(pos, tile))

        cash = max(0, farm["money"] - self.reserve)
        shed_counts = Counter(private["shed"])
        room = self.shed_capacity - sum(shed_counts.values())
        actions = [["PASS"] for _ in positions]
        idle = set(range(len(positions)))
        pending, free, maintenance = self.jobs(farm, day)
        assigned_tiles = set()
        for worker, (pos, inv) in enumerate(zip(positions, private["inventories"], strict=True)):
            held = sum(inv.values())
            deposit = nearest_shed(pos)
            if 0 < held <= room and (day == 29 or held >= 5):
                idle.remove(worker)
                if pos == deposit:
                    actions[worker] = ["DROP"]
                    shed_counts.update(inv)
                    room -= held
                else:
                    actions[worker] = walk(pos, deposit)

        # Greedily assign the highest-value reachable job and prevent tile duplication.
        for _, worker, tile, operation in self.maintenance_order(positions, idle, maintenance, nearest_shed, day, hour):
            if worker in idle and tile not in assigned_tiles:
                actions[worker] = [operation] if positions[worker] == tile else walk(positions[worker], tile)
                idle.remove(worker)
                assigned_tiles.add(tile)

        hires = []
        if hour == 0 and day < 29:
            # The pinned game uses hire prices 1, 1, 2 times the multiplier.
            for fee in (1, 1, 2)[:self.target_hands]:
                cost = fee * self.hire_multiplier
                if cash < cost:
                    break
                cash -= cost
                hires.append(["HIRE"])

        purchases = Counter()
        plant_slots = self.max_plants - sum(pending.values())
        if hour <= 18:
            crop = self.choose_crop(private, market, pending, day, cash)
            if crop is not None:
                seeds = private["seeds"][crop]
                for worker in sorted(idle)[:max(0, plant_slots)]:
                    pos = positions[worker]
                    candidates = [(tile, weed) for tile, weed in free if tile not in assigned_tiles]
                    if not candidates:
                        break
                    tile, weed = min(candidates, key=lambda item: distance(pos, item[0]) + item[1])
                    if pos != tile:
                        action = walk(pos, tile)
                    elif weed:
                        action = ["DIG"]
                    elif seeds:
                        action = ["PLANT", crop]
                        seeds -= 1
                    elif cash >= self.crop_rules[crop]["seed"]:
                        action = ["PASS"]
                        cash -= self.crop_rules[crop]["seed"]
                        purchases[crop] += 1
                    else:
                        continue
                    actions[worker] = action
                    assigned_tiles.add(tile)
        market_orders = [["SELL", crop, shed_counts[crop]] for crop in self.crops if shed_counts[crop] > 0]
        market_orders.extend(hires)
        market_orders.extend([["BUY_SEED", crop, count] for crop, count in purchases.items()])
        if hour == 0:
            for crop in self.crops:
                self.quotes[crop].append(market["prices"][crop])
        if len(market_orders) > self.order_limit:
            raise ValueError("The controller created more market orders than the registered simulator allows")
        return {"farmer": actions[0], "hands": actions[1:], "market": market_orders}


def policy(mode, engine, spec):
    return CrewPolicy(mode, engine, spec) if mode in spec["crew"] else CropPolicy(mode, engine, spec)


def crew_trial(job):
    return trial(job, policy_factory=policy, action_budget=job[1]["max_action_seconds"])


def run_panel(executor, root, spec, phase):
    jobs = ((root, spec, seed, seat, candidate, opponent)
            for seed in spec[f"seed_{phase}"] for seat in (0, 1)
            for candidate in spec["candidates"] for opponent in spec[f"{phase}_opponents"])
    return list(executor.map(crew_trial, jobs, chunksize=4))


def summary(rows):
    counts = Counter()
    hands = Counter()
    for row in rows:
        counts.update(row["market_orders"])
        hands.update(row["hand_operation_counts"])
    return {**summarize(rows), "games": len(rows),
            "over_budget_calls": sum(row["over_budget_calls"] for row in rows),
            "market_orders": dict(counts), "hand_operations": dict(hands)}


def write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def archive(directory, phase, rows):
    path = directory / f"{phase}.jsonl"
    with path.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    fields = ("seed", "seat", "policy", "opponent", "result", "margin", "banks",
              "trace_sha256", "over_budget_calls", "daily_prices")
    return {"file_sha256": sha256(path.read_bytes()).hexdigest(),
            "functional_sha256": digest([[row[key] for key in fields] for row in rows])}


def run(root, spec, output):
    if (set(spec["seed_development"]) & set(spec["seed_confirmation"])
            or set(spec["development_opponents"]) & set(spec["confirmation_opponents"])):
        raise ValueError("Both seeds and opponents must be held out for confirmation")
    reference(root, spec)
    output.mkdir(parents=True, exist_ok=False)
    arms = spec["candidates"]
    control = spec["control"]
    with ProcessPoolExecutor(max_workers=spec["workers"]) as executor:
        development = run_panel(executor, root, spec, "development")
        scores = {arm: summary([row for row in development if row["policy"] == arm]) for arm in arms}
        selected = max(arms, key=lambda arm: (scores[arm]["win_equivalent"], scores[arm]["mean_bank_margin"]))
        source = Path(__file__)
        frozen = {
            "selected": selected, "development": scores, "registration_sha256": digest(spec),
            "source_sha256": {file.name: sha256(file.read_bytes()).hexdigest()
                              for file in (source, source.with_name("farm_search.py"))},
            "development_trace": archive(output, "development", development),
        }
        write(output / "frozen.json", frozen)
        confirmation = run_panel(executor, root, spec, "confirmation")

    by_arm = {arm: [row for row in confirmation if row["policy"] == arm] for arm in arms}
    by_opponent = {
        rival: {arm: summary([row for row in rows if row["opponent"] == rival]) for arm, rows in by_arm.items()}
        for rival in spec["confirmation_opponents"]
    }
    matched = {
        arm: paired_results(by_arm[arm], by_arm[control], spec["bootstrap_trials"])
        for arm in arms if arm != control
    }
    contrasts = [
        ("crew-no-hire", control), ("crew-one", "crew-no-hire"),
        ("crew-two", "crew-one"), ("crew-two-dense", "crew-two"),
    ]
    opponent_deltas = {
        rival: scores[selected]["win_equivalent"] - scores[control]["win_equivalent"]
        for rival, scores in by_opponent.items()
    }
    return {
        **frozen, "engine_commit": spec["commit"], "scope": spec["scope"], "action_budget": spec["max_action_seconds"],
        "confirmation_trace": archive(output, "confirmation", confirmation),
        "confirmation": {arm: summary(rows) for arm, rows in by_arm.items()},
        "confirmation_by_opponent": by_opponent, "matched_control": matched,
        "successive_contrasts": [
            {"candidate": arm, "control": parent, **paired_results(by_arm[arm], by_arm[parent], spec["bootstrap_trials"])}
            for arm, parent in contrasts
        ],
        "selected_opponent_deltas": opponent_deltas,
        "promoted": (selected != control and matched[selected]["win_delta_95_interval"][0] > 0
                     and min(opponent_deltas.values()) >= -.10),
        "recorded_matches": len(development) + len(confirmation),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("registration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.reference.resolve(), json.loads(args.registration.read_bytes()), args.output)
    write(args.output / "report.json", report)
    print(json.dumps({key: report[key] for key in ("selected", "promoted", "successive_contrasts")}, indent=2))


if __name__ == "__main__":
    main()
