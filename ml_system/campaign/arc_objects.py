"""Object-relative grid programs evaluated with the organizer's exact two-attempt metric."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np
from scipy.ndimage import binary_fill_holes, find_objects, label

from .arc import PIN, SHAPE, background, files_digest, grid, program_candidates, summarize, target_color
from .blind import digest


@dataclass(frozen=True)
class Object:
    region: tuple
    pixels: np.ndarray
    cutout: np.ndarray

    @property
    def size(self):
        return int(self.pixels.sum())

    @property
    def shape_key(self):
        return self.pixels.shape, self.pixels.tobytes()

    @property
    def color(self):
        return int(np.bincount(self.cutout[self.pixels], minlength=10).argmax())


def objects(image, bg, monochrome):
    result = []
    masks = [image == color for color in np.unique(image) if color != bg] if monochrome else [image != bg]
    for mask in masks:
        parts, _ = label(mask)
        for index, region in enumerate(find_objects(parts), 1):
            pixels = parts[region] == index
            result.append(Object(region, pixels, np.where(pixels, image[region], bg).astype(np.int8)))
    return sorted(result, key=lambda member: tuple((s.start, s.stop) for s in member.region))


def select(members, attribute):
    if not members:
        return None
    if attribute == "first":
        return members[0]
    if attribute == "last":
        return members[-1]
    shapes = Counter(member.shape_key for member in members)
    key = {
        "largest": lambda member: -member.size,
        "smallest": lambda member: member.size,
        "unique-shape": lambda member: shapes[member.shape_key],
        "widest": lambda member: -member.pixels.shape[1],
        "tallest": lambda member: -member.pixels.shape[0],
    }[attribute]
    ordered = sorted(members, key=key)
    if len(ordered) > 1 and key(ordered[0]) == key(ordered[1]):
        return None
    return ordered[0]


def object_edit(image, bg, members, selector, operation):
    member = select(members, selector)
    if member is None:
        return None
    if operation in SHAPE:
        return SHAPE[operation](member.cutout)
    result = image.copy()
    if operation == "isolate":
        result.fill(bg)
        result[member.region][member.pixels] = member.cutout[member.pixels]
    else:
        result[member.region][member.pixels] = bg
    return result


def pack(_, bg, members, key, axis, gap, colors):
    if len(members) < 2:
        return None
    ordered = sorted(members, key={"position": lambda _: 0, "size": lambda item: -item.size,
                                   "color": lambda item: item.color}[key])
    crops = [np.array([[member.color]], dtype=np.int8) if colors else member.cutout for member in ordered]
    shape = np.array([max(item.shape[d] for item in crops) for d in (0, 1)])
    shape[axis] = sum(item.shape[axis] for item in crops) + gap * (len(crops) - 1)
    if max(shape) > 30:
        return None
    result = np.full(shape, bg, dtype=np.int8)
    offset = 0
    for item in crops:
        indices = [slice(extent) for extent in item.shape]
        indices[axis] = slice(offset, offset + item.shape[axis])
        result[tuple(indices)] = item
        offset += item.shape[axis] + gap
    return result


def fill(image, bg, members, kind):
    result = image.copy()
    for member in members:
        patch = result[member.region]
        additions = binary_fill_holes(member.pixels) if kind == "holes" else np.ones(member.pixels.shape, dtype=bool)
        patch[additions & (patch == bg)] = member.color
    return result


def combine(image, bg, _, axis, operation):
    work = image.T if axis else image
    dividers = np.flatnonzero((work[:, 0] != bg) & np.all(work == work[:, :1], axis=1))
    if len(dividers) != 1:
        return None
    cut = int(dividers[0])
    first, second = work[:cut], work[cut + 1:]
    if first.shape != second.shape or not first.size:
        return None
    a, b = first != bg, second != bg
    mask = {"and": a & b, "or": a | b, "xor": a ^ b, "difference": a & ~b,
            "neither": ~a & ~b, "first": a, "second": b}[operation]
    result = np.where(mask, work[cut, 0], bg).astype(np.int8)
    return result.T if axis else result


def vocabulary():
    for selector, operation in product(
        ("largest", "smallest", "unique-shape", "widest", "tallest", "first", "last"),
        ("identity", "isolate", "remove", "rotate_90", "rotate_180", "rotate_270", "flip_lr", "flip_ud"),
    ):
        family = "edit-object" if operation in {"isolate", "remove"} else "extract-object"
        yield family, partial(object_edit, selector=selector, operation=operation)
    for key, axis, gap, colors in product(("position", "size", "color"), (0, 1), (0, 1), (False, True)):
        yield "arrange-objects", partial(pack, key=key, axis=axis, gap=gap, colors=colors)
    for kind in ("holes", "rectangle"):
        yield "fill-interior", partial(fill, kind=kind)
    for axis, operation in product((0, 1), ("and", "or", "xor", "difference", "neither", "first", "second")):
        yield "separator-logic", partial(combine, axis=axis, operation=operation)


def generate(examples, queries, cap, limit, extend):
    started = perf_counter()
    inherited, tried = program_candidates(examples, queries, "shape-and-color")
    results = [("whole-grid", [value.astype(np.int8) for value in predictions])
               for predictions in inherited[:limit]]
    seen = {tuple((array.shape, array.tobytes()) for array in predictions) for _, predictions in results}
    if not extend:
        return results, tried, perf_counter() - started, False
    demos, expected = zip(*examples, strict=True)
    for pick_bg, monochrome in product((background, lambda _: 0), (False, True)):
        training = [(image, bg, objects(image, bg, monochrome)) for image in demos for bg in [pick_bg(image)]]
        testing = [(image, bg, objects(image, bg, monochrome)) for image in queries for bg in [pick_bg(image)]]
        for family, program in vocabulary():
            now = perf_counter() - started
            if now > cap:
                return results, tried, now, True
            if len(results) >= limit:
                return results, tried, now, False
            transformed = [program(*sample) for sample in training]
            if any(value is None or value.shape != answer.shape
                   for value, answer in zip(transformed, expected, strict=True)):
                continue
            tried += 1
            palette = target_color(transformed, expected)
            if palette is None:
                continue
            predictions = [program(*sample) for sample in testing]
            if any(value is None or not value.size or max(value.shape) > 30 for value in predictions):
                continue
            predicted = [palette[value].astype(np.int8) for value in predictions]
            signature = tuple((array.shape, array.tobytes()) for array in predicted)
            if signature not in seen:
                results.append((family, predicted))
                seen.add(signature)
    return results, tried, perf_counter() - started, False


def choose(pool, query, index, diversity):
    alternatives = [(family, candidate[index]) for family, candidate in pool]
    alternatives.extend([("fallback", query), ("fallback", np.fliplr(query))])
    first_family, first = alternatives[0]
    distinct = [(family, candidate) for family, candidate in alternatives[1:] if not np.array_equal(candidate, first)]
    if not distinct:
        return first, first
    second = distinct[0][1]
    if diversity:
        second = next((candidate for family, candidate in distinct if family not in {first_family, "fallback"}), second)
    return first, second


def pure_input(raw):
    return {"train": raw["train"], "test": [{"input": row["input"]} for row in raw["test"]]}


def checked_split(reference, spec):
    version = subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
    modified = subprocess.check_output(["git", "-C", str(reference), "status", "--porcelain", "--", "data"], text=True)
    if version != PIN or version != spec["revision"] or modified:
        raise ValueError("The evaluation checkout must match the pinned commit without data edits")
    train = sorted((reference / "data" / "training").glob("*.json"))
    evaluation = sorted((reference / "data" / "evaluation").glob("*.json"))
    if (len(train), len(evaluation)) != (1000, 120):
        raise ValueError("Unexpected ARC-AGI-2 population")
    previous = set(random.Random(42).sample(train, 120))
    available = sorted(set(train) - previous, key=lambda item: sha256(f"C17/{item.stem}".encode()).digest())
    dev, held = spec["development_tasks"], spec["confirmation_tasks"]
    if dev + held > len(available):
        raise ValueError("The requested partitions exceed the available tasks")
    return {"development": available[:dev], "confirmation": available[dev:dev + held],
            "public_evaluation": evaluation}


def prepare(paths, directory):
    directory.mkdir(exist_ok=False, parents=True)
    for panel, files in paths.items():
        data = {path.stem: pure_input(json.loads(path.read_text())) for path in files}
        (directory / f"{panel}.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")


def predictions(inputs, version, spec):
    rows = {}
    telemetry = {}
    for task, raw in inputs.items():
        examples = [(grid(row["input"]), grid(row["output"])) for row in raw["train"]]
        queries = [grid(row["input"]) for row in raw["test"]]
        pool, tried, elapsed, timeout = generate(examples, queries, spec["arm_cap_seconds_per_task"],
                                                spec["candidate_pool_limit"], version != "shape-and-color")
        cases = []
        for index, query in enumerate(queries):
            first, second = choose(pool, query, index, version == "objects-diverse")
            candidates = [path[index].tolist() for _, path in pool]
            cases.append({"attempt_1": first.tolist(), "attempt_2": second.tolist(), "candidates": candidates})
        telemetry[task] = {"queries": len(queries), "seconds": elapsed, "timeout": timeout or
                           elapsed > spec["arm_cap_seconds_per_task"], "shape_compatible_programs": tried,
                           "distinct_consistent_programs": len(pool)}
        rows[task] = cases
    return rows, telemetry


def score(paths, bundle):
    rows = []
    if set(bundle["predictions"]) != {path.stem for path in paths}:
        raise ValueError("Submission and evaluation task sets differ")
    for path in paths:
        submitted = bundle["predictions"][path.stem]
        targets = [grid(row["output"]) for row in json.loads(path.read_text())["test"]]
        hit, oracle = 0, 0
        for attempts, target in zip(submitted, targets, strict=True):
            hit += int(any(np.array_equal(grid(attempts[key]), target) for key in ("attempt_1", "attempt_2")))
            oracle += int(any(np.array_equal(grid(candidate), target) for candidate in attempts["candidates"]))
        rows.append({"task": path.stem, "correct": hit, "oracle_hits": oracle,
                     **bundle["telemetry"][path.stem]})
    return rows


def compare(control, candidate, samples):
    if [row["task"] for row in control] != [row["task"] for row in candidate]:
        raise ValueError("Paired tasks changed between policies")
    delta = np.array([b["correct"] - a["correct"] for a, b in zip(control, candidate, strict=True)])
    count = np.array([item["queries"] for item in control])
    sampled = np.random.default_rng(763).integers(0, len(delta), size=(samples, len(delta)))
    def summary(rows):
        return {**summarize(rows), "oracle_hits": sum(row["oracle_hits"] for row in rows),
                "timeouts": sum(row["timeout"] for row in rows)}

    return {"control": summary(control), "variant": summary(candidate), "hit_gain": int(delta.sum()),
            "paired_95_interval": np.quantile(delta[sampled].sum(axis=1) / count[sampled].sum(axis=1),
                                              [.025, .975]).tolist()}


def implementation():
    package = Path(__file__).parent
    return files_digest([package / "arc.py", Path(__file__)])


def load_fit(fit_path, input_path, spec):
    data = json.loads(fit_path.read_text())
    if data["input_sha256"] != sha256(input_path.read_bytes()).hexdigest() or data["registration_sha256"] != digest(spec):
        raise ValueError("Prediction receipts reference the wrong public inputs or protocol")
    if data["implementation_sha256"] != implementation():
        raise ValueError("Prediction receipts reference a different implementation")
    for bundle in data["arms"].values():
        if digest(bundle["predictions"]) != bundle["prediction_sha256"]:
            raise ValueError("Prediction hash mismatch")
    return data["arms"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "select", "grade"))
    parser.add_argument("registration", type=Path)
    parser.add_argument("working", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--panel", choices=("development", "confirmation", "public_evaluation"))
    args = parser.parse_args()
    spec = json.loads(args.registration.read_text())
    work = args.working
    inputs = work / "inputs"
    frozen = work / "frozen.json"
    if args.command == "fit":
        if not args.panel:
            parser.error("Select an input panel")
        panel = inputs / f"{args.panel}.json"
        data = json.loads(panel.read_text())
        versions = spec["arms"] if args.panel == "development" else dict.fromkeys(
            (spec["arms"][0], json.loads(frozen.read_text())["selected"]))
        receipt = {"input_sha256": sha256(panel.read_bytes()).hexdigest(), "registration_sha256": digest(spec),
                   "implementation_sha256": implementation(), "arms": {}}
        for version in versions:
            rows, stats = predictions(data, version, spec)
            receipt["arms"][version] = {"predictions": rows, "telemetry": stats, "prediction_sha256": digest(rows)}
            print(f"{args.panel} {version}: {len(rows)} tasks", flush=True)
        with (work / f"predictions-{args.panel}.json").open("x") as stream:
            json.dump(receipt, stream, separators=(",", ":"))
        return
    if not args.reference:
        parser.error("Pass the official corpus checkout")
    paths = checked_split(args.reference, spec)
    if args.command == "prepare":
        prepare(paths, inputs)
        return
    panels = ["development"] if args.command == "select" else ["confirmation", "public_evaluation"]
    control = spec["arms"][0]
    out = {"revision": spec["revision"], "registration_sha256": digest(spec), "panels": {},
           "evidence": "arc_prize_open_release_using_kaggle_exact_score", "implementation_sha256": implementation()}
    for panel in panels:
        preds = work / f"predictions-{panel}.json"
        bundles = load_fit(preds, inputs / f"{panel}.json", spec)
        records = {name: score(paths[panel], result) for name, result in bundles.items()}
        panel_out = {"data_sha256": files_digest(paths[panel]),
                     "predictions": {name: bundle["prediction_sha256"] for name, bundle in bundles.items()},
                     "comparisons": {name: compare(records[control], rows, spec["bootstrap_trials"])
                                     for name, rows in records.items()}}
        out["panels"][panel] = panel_out
    target = frozen
    if args.command == "select":
        scores = out["panels"]["development"]["comparisons"]
        eligible = [name for name in spec["arms"][1:] if scores[name]["hit_gain"] >= spec["minimum_development_hit_gain"]
                    and not scores[name]["variant"]["timeouts"]]
        out["selected"] = max(eligible, key=lambda name: scores[name]["hit_gain"]) if eligible else control
    else:
        out["selected"] = json.loads(frozen.read_text())["selected"]
        target = work / "report.json"
    with target.open("x") as stream:
        json.dump(out, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
