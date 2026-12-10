"""Compare screen-only exploration policies using organizer ARC-AGI-3 scorecards."""

import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
from hashlib import blake2b, file_digest, sha256
from importlib.metadata import version
import json
import logging
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np

from .blind import digest


GAME_ID = re.compile(r"[a-z0-9]{4}-[a-f0-9]{8}")
CLICK_GRID = tuple((6, x, y) for y in range(4, 64, 8) for x in range(4, 64, 8))


def frame_key(pixels, allowed):
    value = np.asarray(pixels, dtype=np.int16)
    if value.shape != (64, 64):
        raise ValueError(f"Unexpected ARC-AGI-3 observation shape: {value.shape}")
    return blake2b(value.astype("<i2", copy=False).tobytes() + bytes(allowed), digest_size=16).hexdigest()


def legal_actions(allowed):
    return tuple(action for kind in sorted(set(allowed))
                 for action in (CLICK_GRID if kind == 6 else ((kind, None, None),)) if kind in range(1, 8))


@lru_cache(maxsize=256)
def component_clicks(pixels):
    from scipy.ndimage import find_objects, label

    frame = np.frombuffer(pixels, dtype="<i2").reshape(64, 64)
    colors, counts = np.unique(frame, return_counts=True)
    background = colors[counts.argmax()]
    components = []
    for color in colors[colors != background]:
        regions, _ = label(frame == color)
        for region, bounds in enumerate(find_objects(regions), 1):
            y, x = np.where(regions[bounds] == region)
            center = np.argmin((x - x.mean()) ** 2 + (y - y.mean()) ** 2)
            components.append((len(x), int(x[center]) + bounds[1].start, int(y[center]) + bounds[0].start))
    proposals = [(6, x, y) for size, x, y in sorted(components)[:48]]
    return tuple(dict.fromkeys([*proposals, *CLICK_GRID]))[:len(CLICK_GRID)]


class Explorer:
    def __init__(self, variant, seed):
        self.variant = variant
        self.balanced = variant in {"balanced", "balanced-graph"}
        self.routing = variant in {"graph", "balanced-graph"}
        self.rng = random.Random(seed)
        self.routes_taken = 0
        self.route_queries = 0
        self.reset()

    def reset(self):
        self.counts = defaultdict(Counter)
        self.known_moves = defaultdict(dict)
        self.unstable = set()
        self.actions = {}

    def key(self, screen, previous=None, action=None):
        return (screen, previous, action) if self.variant in {"history", "graph"} else (screen,)

    def action_costs(self, node, actions):
        counts = self.counts[node]
        if not self.balanced:
            return [(counts[action],) for action in actions]
        per_type = Counter()
        for action, count in counts.items():
            per_type[action[0]] += count
        return [(per_type[action[0]], counts[action]) for action in actions]

    def next_route(self, current):
        visited = {current}
        queue = deque([(current, None, 0)])
        while queue and len(visited) <= 64:
            node, first_action, depth = queue.popleft()
            untried = any(not cost[0] for cost in self.action_costs(node, self.actions.get(node, ())))
            if first_action is not None and untried:
                return first_action
            if depth >= 4:
                continue
            for action, target in self.known_moves.get(node, {}).items():
                if target not in visited and (node, action) not in self.unstable:
                    visited.add(target)
                    queue.append((target, first_action if first_action is not None else action, depth + 1))
        return None

    def choose(self, node, actions):
        self.actions[node] = actions
        if self.variant == "uniform":
            return self.rng.choice(actions)
        costs = self.action_costs(node, actions)
        minimum = min(costs)
        if minimum[0] and self.routing:
            self.route_queries += 1
            route = self.next_route(node)
            if route in actions:
                self.routes_taken += 1
                return route
        return self.rng.choice([action for action, cost in zip(actions, costs, strict=True) if cost == minimum])

    def observe(self, node, action, successor):
        self.counts[node][action] += 1
        if self.routing:
            previous = self.known_moves[node].setdefault(action, successor)
            if previous != successor:
                self.unstable.add((node, action))


def screen(frame):
    if frame is None or not frame.frame:
        raise RuntimeError("The official environment did not return observation pixels")
    allowed = tuple(sorted(set(frame.available_actions)))
    return frame_key(frame.frame[-1], allowed), legal_actions(allowed)


def rollout(arcade, game, variant, seed, cap):
    from arcengine import GameAction, GameState

    started = perf_counter()
    policy = Explorer(variant, seed)
    card_id = arcade.open_scorecard()
    env = arcade.make(game, seed=seed, scorecard_id=card_id)
    if env is None:
        raise RuntimeError(f"Cannot load the registered offline environment {game}")
    trajectory = sha256()
    total, resets = 0, 0
    states = set()
    highest_level = 0
    frame = None
    last_screen, last_action = None, None
    while total < cap:
        if frame is None or frame.state == GameState.GAME_OVER:
            frame = env.reset()
            resets += 1
            total += 1
            policy.reset()
            fingerprint, _ = screen(frame)
            trajectory.update(f"reset:{fingerprint}\n".encode())
            last_screen, last_action = None, None
            continue
        if frame.state == GameState.WIN:
            break
        current, actions = screen(frame)
        if not actions:
            raise RuntimeError(f"No non-reset actions exposed by {game}")
        if variant == "object-clicks" and 6 in frame.available_actions:
            pixels = np.asarray(frame.frame[-1], dtype="<i2").tobytes()
            actions = tuple(action for action in actions if action[0] != 6) + component_clicks(pixels)
        states.add(current)
        node = policy.key(current, last_screen, last_action)
        action = policy.choose(node, actions)
        kind, x, y = action
        data = {"x": x, "y": y} if kind == 6 else None
        level = frame.levels_completed
        frame = env.step(GameAction.from_id(kind), data=data)
        total += 1
        successor, _ = screen(frame)
        trajectory.update(f"{current}:{action}:{successor}:{frame.state.name}:{frame.levels_completed}\n".encode())
        highest_level = max(highest_level, frame.levels_completed)
        if frame.levels_completed != level:
            policy.reset()
            last_screen, last_action = None, None
        else:
            policy.observe(node, action, policy.key(successor, current, action))
            last_screen, last_action = current, action
    scorecard = arcade.close_scorecard(card_id)
    if scorecard is None or len(scorecard.environments) != 1 or not scorecard.environments[0].runs:
        raise RuntimeError(f"Missing matched official scorecard for {game}")
    official = scorecard.environments[0]
    best = max(official.runs, key=lambda match: (match.score, match.levels_completed, -match.actions))
    if not any(match.level_baseline_actions and any(a > 0 for a in match.level_baseline_actions)
               for match in official.runs):
        raise RuntimeError(f"Official scoring baselines unavailable for {game}")
    return {"game": game, "seed": seed, "variant": variant, "score": official.score,
            "calls": total, "reset_calls": resets, "official_actions": official.actions,
            "levels": official.levels_completed, "max_levels_reached": highest_level,
            "passed": official.completed, "frame_count": len(states), "route_calls": policy.routes_taken,
            "route_queries": policy.route_queries,
            "level_actions": best.level_actions, "level_baselines": best.level_baseline_actions,
            "trace_sha256": trajectory.hexdigest(), "seconds": round(perf_counter() - started, 5)}


def summarize(trials):
    return {"runs": len(trials), "score": float(np.mean([row["score"] for row in trials])),
            "levels": sum(row["levels"] for row in trials), "completed_runs": sum(row["passed"] for row in trials),
            "calls": sum(row["calls"] for row in trials), "route_calls": sum(row["route_calls"] for row in trials),
            "route_queries": sum(row["route_queries"] for row in trials),
            "seconds": round(sum(row["seconds"] for row in trials), 3)}


def confirm_interval(candidate, control):
    by_game = defaultdict(list)
    for a, b in zip(candidate, control, strict=True):
        if (a["game"], a["seed"]) != (b["game"], b["seed"]):
            raise ValueError("Compare the same games and seeds")
        by_game[a["game"]].append(a["score"] - b["score"])
    game_means = np.array([np.mean(trials) for trials in by_game.values()])
    samples = np.random.default_rng(42).choice(game_means, (2000, len(game_means)), replace=True)
    return np.quantile(samples.mean(axis=1), [.025, .975]).tolist()


def checkpoint_files(directory, registered):
    output = {}
    for game in sorted(registered):
        if not GAME_ID.fullmatch(game):
            raise ValueError(f"Invalid environment identifier: {game}")
        stem, revision = game.split("-")
        root = directory / stem / revision
        hashes = {}
        for name in ("metadata.json", f"{stem}.py"):
            with (root / name).open("rb") as stream:
                hashes[name] = file_digest(stream, "sha256").hexdigest()
        metadata = json.loads((root / "metadata.json").read_text())
        if metadata["game_id"] != game or not metadata.get("baseline_actions"):
            raise ValueError(f"Unexpected game metadata: {game}")
        output[game] = hashes
    return output


def package_digest(root):
    return digest({path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
                   for path in sorted(root.rglob("*.py"))})


def run(registration, directory, output):
    import arc_agi
    import arcengine
    from arc_agi import Arcade, OperationMode

    dev, held = registration["development_games"], registration["confirmation_games"]
    if not dev or not held or len(set(dev + held)) != len(dev + held):
        raise ValueError("Use disjoint game IDs in development and confirmation")
    if version("arcengine") != registration["engine_version"]:
        raise ValueError("Use the registered ARC engine version")
    if (package_digest(Path(arc_agi.__file__).parent) != registration["toolkit_code_sha256"]
            or package_digest(Path(arcengine.__file__).parent) != registration["engine_code_sha256"]):
        raise ValueError("Use the exact registered toolkit and engine source")
    file_hashes = checkpoint_files(directory, dev + held)
    output.mkdir(parents=True, exist_ok=False)
    log = logging.getLogger("superml.arc")
    log.setLevel(logging.WARNING)
    arcade = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(directory), logger=log)
    if arcade.operation_mode != OperationMode.OFFLINE:
        raise ValueError("Use the toolkit in offline mode")
    control = registration["default_control"]

    def panel(games, variants, dest):
        result = {variant: [] for variant in variants}
        with dest.open("x", encoding="utf-8") as stream:
            for game in games:
                for seed in registration["seeds"]:
                    for variant in variants:
                        row = rollout(arcade, game, variant, seed, registration["action_cap"])
                        result[variant].append(row)
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
        return result

    development = panel(dev, registration["variants"], output / "development.jsonl")
    dev_summary = {name: summarize(rows) for name, rows in development.items()}
    priority = [control] + [name for name in development if name != control]
    selected = max(priority, key=lambda variant: dev_summary[variant]["score"])
    packages = ("arc-agi", "arcengine", "numpy")
    if "object-clicks" in development:
        packages += ("scipy",)
    frozen = {"registration_sha256": digest(registration), "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "selected": selected, "default_control": control, "development": dev_summary,
              "environment_files": file_hashes, "packages": {name: version(name) for name in packages}}
    (output / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    confirmation = panel(held, tuple(dict.fromkeys((control, selected))), output / "confirmation.jsonl")
    return {**frozen, "evidence": registration["evidence"], "held_games": len(held),
            "confirmation": {name: summarize(rows) for name, rows in confirmation.items()},
            "paired_game_interval": confirm_interval(confirmation[selected], confirmation[control]),
            "confirmation_trials": confirmation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("environments", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = run(json.loads(args.registration.read_text()), args.environments.resolve(), args.out)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("selected", "development", "confirmation", "paired_game_interval")},
                     indent=2))


if __name__ == "__main__":
    main()
