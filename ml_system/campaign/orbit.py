"""A small staged policy search in the pinned official Orbit Wars interpreter."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
import importlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import random
import sys
from time import perf_counter
from types import SimpleNamespace
from urllib.request import urlopen


def reference(root, spec):
    if not re.fullmatch(r"[a-f0-9]{40}", spec["commit"]):
        raise ValueError("Pin a full official interpreter commit")
    root.mkdir(parents=True, exist_ok=True)
    for name, checksum in spec["files"].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("kaggle_environments",):
            raise ValueError("Reference paths must belong to the isolated official package")
        local = root / relative
        if not local.is_file():
            local.parent.mkdir(parents=True, exist_ok=True)
            url = f'https://raw.githubusercontent.com/Kaggle/kaggle-environments/{spec["commit"]}/{name}'
            with urlopen(url, timeout=20) as stream:
                data = stream.read(500001)
            if len(data) > 500000:
                raise ValueError("Reference file exceeds its configured size bound")
            from hashlib import sha256
            if sha256(data).hexdigest() != checksum:
                raise ValueError(f"Reference source differs from the frozen digest: {name}")
            with local.open("xb") as file:
                file.write(data)
        with local.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != checksum:
                raise ValueError(f"Reference source differs from the frozen digest: {name}")
    package = root / "kaggle_environments" / "__init__.py"
    if package.exists() and package.stat().st_size:
        raise ValueError("The isolated reference package uses an empty initializer")
    if not package.exists():
        package.touch(exist_ok=False)


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def clear_sun(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    square = dx * dx + dy * dy
    if square == 0:
        return False
    t = max(0.0, min(1.0, ((50 - a[0]) * dx + (50 - a[1]) * dy) / square))
    return distance((a[0] + t * dx, a[1] + t * dy), (50, 50)) >= 10.4


def predict_position(current, omega, flight):
    x, y = current[0] - 50, current[1] - 50
    angle = omega * flight
    return (50 + x * math.cos(angle) - y * math.sin(angle),
            50 + x * math.sin(angle) + y * math.cos(angle))


class ExpansionPolicy:
    def __init__(self, mode):
        self.mode = mode
        self.reserved_until = {}

    def __call__(self, obs):
        player, step = obs["player"], obs["step"]
        comets = set(obs.get("comet_planet_ids", ()))
        planets = obs["planets"]
        owned = sorted((p for p in planets if p[1] == player and p[0] not in comets),
                       key=lambda p: -p[5])
        options = [p for p in planets if p[1] != player and p[0] not in comets]
        moves = []
        for source in owned:
            origin = source[2:4]
            budget = source[5] - max(4, source[5] // 7)
            if budget < 5:
                continue
            best = None
            for dest in options:
                pid, owner, x, y, radius, stock, production = dest
                if self.reserved_until.get(pid, -1) >= step:
                    continue
                moves_in_orbit = distance((x, y), (50, 50)) + radius < 50
                if moves_in_orbit and self.mode != "orbital":
                    continue
                target = (x, y)
                required = stock + 3
                if required > budget:
                    continue
                if owner >= 0:
                    required = min(budget, required + math.ceil(distance(origin, target) / 3) * production)
                speed = min(6, 1 + 5 * (math.log(required) / math.log(1000)) ** 1.5)
                turns = distance(origin, target) / speed
                if moves_in_orbit:
                    for _ in range(3):
                        target = predict_position((x, y), obs["angular_velocity"], turns)
                        turns = distance(origin, target) / speed
                if not clear_sun(origin, target):
                    continue
                value = -turns
                if self.mode != "nearest":
                    value = production / (turns + 5 + .25 * required)
                    if owner < 0:
                        value *= 1.3
                    elif stock + math.ceil(turns) * production >= required:
                        value *= .35
                if best is None or value > best[0]:
                    best = (value, pid, target, required, turns)
            if best is None:
                continue
            _, pid, target, units, turns = best
            heading = math.atan2(target[1] - origin[1], target[0] - origin[0])
            moves.append([source[0], heading, units])
            self.reserved_until[pid] = step + math.ceil(turns) + 2
        return moves


def simulate(spec):
    path, seed, seat, players, policy, opponent = spec
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    engine = importlib.import_module("kaggle_environments.envs.orbit_wars.orbit_wars")
    random.seed(seed)
    env = SimpleNamespace(configuration=SimpleNamespace(seed=seed, episodeSteps=500, cometSpeed=4, shipSpeed=6),
                          done=False, info={})
    state = [SimpleNamespace(observation=SimpleNamespace(step=0), action=[], status="ACTIVE", reward=0)
             for _ in range(players)]
    state = engine.interpreter(state, env)
    if env.configuration.seed is not None:
        raise ValueError("The official interpreter did not scrub the seed before play")
    hooks = [engine.starter_agent if opponent == "starter" else ExpansionPolicy(opponent) for _ in state]
    hooks[seat] = engine.starter_agent if policy == "starter" else ExpansionPolicy(policy)
    max_latency = 0.0
    for step in range(500):
        for i, current in enumerate(state):
            current.observation.step = step
            if current.status == "ACTIVE":
                started = perf_counter()
                current.action = hooks[i](vars(current.observation))
                if i == seat:
                    max_latency = max(max_latency, perf_counter() - started)
            else:
                current.action = []
        state = engine.interpreter(state, env)
        if all(s.status == "DONE" for s in state):
            break
    if not all(s.status == "DONE" for s in state):
        raise ValueError("The official interpreter did not finish")
    reward = state[seat].reward
    wins = sum(s.reward == 1 for s in state)
    return {"seed": seed, "seat": seat, "players": players, "policy": policy, "opponent": opponent,
            "result": int(reward == 1) if wins <= 1 else (.5 if reward == 1 else 0),
            "reward": reward, "turns": step + 1, "max_seconds_per_turn": max_latency}


def panel(executor, root, seeds, strategies, opponents):
    jobs = [(root, seed, seat, players, policy, opponent)
            for seed in seeds for players, seats in ((2, (0, 1)), (4, (seed % 4,)))
            for seat in seats for policy in strategies for opponent in opponents]
    return list(executor.map(simulate, jobs, chunksize=1))


def rate(rows, policy):
    selected = [row for row in rows if row["policy"] == policy]
    return sum(row["result"] for row in selected) / len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("engine_spec", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Provide a positive number of processes")
    spec = json.loads(args.engine_spec.read_text())
    reference(args.reference, spec)
    args.output.mkdir(parents=True, exist_ok=False)
    strategies = ("nearest", "production", "orbital")
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        development = panel(executor, args.reference, range(100, 104), strategies, ("starter", "production"))
        dev_rates = {policy: rate(development, policy) for policy in strategies}
        selected = max(strategies, key=dev_rates.get)
        (args.output / "frozen.json").write_text(json.dumps({"selected": selected, "development": dev_rates}) + "\n")
        holdout = panel(executor, args.reference, range(200, 208), ("starter", "nearest", selected)
                       if selected != "nearest" else ("starter", "nearest"), ("starter", "production"))
    combined = {
        "evidence": "pinned_official_simulator_local_opponents", "engine": spec, "selected": selected,
        "development": development, "development_rates": dev_rates, "holdout": holdout,
        "holdout_rates": {policy: rate(holdout, policy) for policy in sorted({row["policy"] for row in holdout})},
    }
    (args.output / "report.json").write_text(json.dumps(combined, indent=2) + "\n")
    print(json.dumps({key: combined[key] for key in ("selected", "development_rates", "holdout_rates")}, indent=2))


if __name__ == "__main__":
    main()
