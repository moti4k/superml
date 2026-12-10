"""A bounded demonstration-fitted symbolic baseline for open ARC-AGI-2 tasks."""

import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np
from scipy.ndimage import label

PIN = "f3283f727488ad98fe575ea6a5ac981e4a188e49"


def grid(rows):
    x = np.asarray(rows)
    if (x.ndim != 2 or not (1 <= x.shape[0] <= 30 and 1 <= x.shape[1] <= 30)
            or not np.issubdtype(x.dtype, np.integer) or np.any((x < 0) | (x > 9))):
        raise ValueError(f"Invalid grid shape or palette: {x.shape}")
    return x.astype(np.int8)


def background(x):
    return int(np.bincount(x.ravel(), minlength=10).argmax())


def crop(x):
    r, c = np.where(x != background(x))
    return x if not len(r) else x[r.min():r.max() + 1, c.min():c.max() + 1]


def largest(x):
    bg = background(x)
    components, n = label(x != bg)
    if not n:
        return x
    sizes = np.bincount(components.ravel())[1:]
    r, c = np.where(components == sizes.argmax() + 1)
    return x[r.min():r.max() + 1, c.min():c.max() + 1]


def compact(x):
    bg = background(x)
    rows, columns = np.any(x != bg, axis=1), np.any(x != bg, axis=0)
    return x[np.ix_(rows, columns)] if rows.any() and columns.any() else x


SHAPE = {
    "identity": lambda x: x, "flip_lr": np.fliplr, "flip_ud": np.flipud,
    "transpose": np.transpose, "rotate_90": lambda x: np.rot90(x, 1),
    "rotate_180": lambda x: np.rot90(x, 2), "rotate_270": lambda x: np.rot90(x, 3),
    "transpose_flip": lambda x: np.flipud(np.fliplr(x.T)),
}
EXTRA = {"crop": crop, "largest_component": largest, "compact": compact,
         "mirror_horizontal": lambda x: np.concatenate((x, np.fliplr(x)), axis=1),
         "mirror_vertical": lambda x: np.concatenate((x, np.flipud(x)), axis=0)}
GENERATIONS = ("geometry", "shape-and-color", "compose-two")


def target_color(inps, targets):
    """Fit one consistent lookup table across demonstrations with matching shapes."""
    palette = np.full(10, -1, dtype=np.int8)
    for x, y in zip(inps, targets, strict=True):
        if x.shape != y.shape:
            return None
        found = np.unique(x.astype(np.int16) * 10 + y)
        for pair in found:
            before, after = divmod(int(pair), 10)
            if palette[before] >= 0 and palette[before] != after:
                return None
            palette[before] = after
    return np.where(palette < 0, np.arange(10), palette)


def dynamic_shapes(inps, targets):
    ratios = {(y.shape[0] / x.shape[0], y.shape[1] / x.shape[1])
              for x, y in zip(inps, targets, strict=True)}
    if len(ratios) != 1:
        return {}
    a, b = next(iter(ratios))
    if 1 <= a <= 6 and 1 <= b <= 6 and a.is_integer() and b.is_integer() and a * b > 1:
        h, w = int(a), int(b)
        return {"repeat": lambda x: np.repeat(np.repeat(x, h, axis=0), w, axis=1),
                "tile": lambda x: np.tile(x, (h, w))}
    return {}


def program_candidates(examples, queries, generation):
    x, y = zip(*examples, strict=True)
    vocab = dict(SHAPE)
    if generation != "geometry":
        vocab.update(EXTRA)
        vocab.update(dynamic_shapes(x, y))
    programs = [(name,) for name in vocab]
    if generation == "compose-two":
        programs.extend((a, b) for a, b in itertools.product(vocab, repeat=2)
                        if a != "identity" and b != "identity" and (a in EXTRA or b in EXTRA))
    tried, consistent = 0, []
    seen = set()
    for chain in programs:
        values = list(x)
        for operation in chain:
            values = [vocab[operation](item) for item in values]
        if any(value.shape != expected.shape for value, expected in zip(values, y, strict=True)):
            continue
        tried += 1
        if generation == "geometry":
            palette = np.arange(10) if all(np.array_equal(a, b) for a, b in zip(values, y, strict=True)) else None
        else:
            palette = target_color(values, y)
        if palette is None:
            continue
        predicted = []
        for sample in queries:
            for operation in chain:
                sample = vocab[operation](sample)
            if sample.shape[0] > 30 or sample.shape[1] > 30:
                break
            predicted.append(palette[sample])
        if len(predicted) != len(queries):
            continue
        signature = tuple((array.shape, array.astype(np.int8).tobytes()) for array in predicted)
        if signature not in seen:
            consistent.append(predicted)
            seen.add(signature)
    return consistent, tried


def solve(examples, queries, generation):
    consistent, tried = program_candidates(examples, queries, generation)
    result = []
    for index, query in enumerate(queries):
        plausible = [candidate[index] for candidate in consistent] + [query, np.fliplr(query)]
        values = []
        for candidate in plausible:
            if all(not np.array_equal(candidate, existing) for existing in values):
                values.append(candidate)
            if len(values) == 2:
                break
        if len(values) == 1:
            values.append(values[0])
        result.append(values)
    return result, tried, len(consistent)


def measure(paths, generation):
    result = []
    for path in paths:
        raw = json.loads(path.read_text())
        demos = [(grid(row["input"]), grid(row["output"])) for row in raw["train"]]
        queries = [grid(row["input"]) for row in raw["test"]]
        started = perf_counter()
        predictions, tried, consistent = solve(demos, queries, generation)
        expected = [grid(row["output"]) for row in raw["test"]]
        correct = [int(any(np.array_equal(candidate, true) for candidate in pair))
                   for pair, true in zip(predictions, expected, strict=True)]
        result.append({"task": path.stem, "correct": sum(correct), "queries": len(correct),
                       "shape_compatible_programs": tried, "distinct_consistent_programs": consistent,
                       "seconds": round(perf_counter() - started, 5)})
    return result


def summarize(results):
    count = sum(row["queries"] for row in results)
    correct = sum(row["correct"] for row in results)
    return {"tasks": len(results), "queries": count, "correct": correct, "pass_at_2": correct / count,
            "task_mean_pass_at_2": float(np.mean([row["correct"] / row["queries"] for row in results])),
            "seconds": round(sum(row["seconds"] for row in results), 3)}


def files_digest(files):
    hasher = sha256()
    for file in sorted(files):
        hasher.update(file.name.encode() + b":" + sha256(file.read_bytes()).digest())
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    version = subprocess.check_output(["git", "-C", str(args.reference), "rev-parse", "HEAD"], text=True).strip()
    modified = subprocess.check_output(["git", "-C", str(args.reference), "status", "--porcelain", "--", "data"], text=True)
    if version != PIN or modified:
        parser.error("Use an unchanged checkout at the pinned organizer commit")
    train = sorted((args.reference / "data" / "training").glob("*.json"))
    evaluate = sorted((args.reference / "data" / "evaluation").glob("*.json"))
    if len(train) != 1000 or len(evaluate) != 120:
        parser.error("Unexpected public ARC-AGI-2 release coverage")
    args.output.mkdir(parents=True, exist_ok=False)
    development = random.Random(42).sample(train, 120)
    meta = {"source": "https://github.com/arcprize/ARC-AGI-2", "revision": PIN,
            "evidence": "organizer_public_evaluation", "development_sha256": files_digest(development),
            "evaluation_sha256": files_digest(evaluate)}
    results = {generation: summarize(measure(development, generation)) for generation in GENERATIONS}
    selected = max(GENERATIONS, key=lambda version: results[version]["pass_at_2"])
    (args.output / "frozen.json").write_text(json.dumps({**meta, "selected": selected, "development": results}) + "\n")
    held = {version: measure(evaluate, version) for version in dict.fromkeys(("geometry", selected))}
    report = {**meta, "selected": selected, "development": results,
              "open_evaluation": {version: summarize(rows) for version, rows in held.items()},
              "held_records": held}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("selected", "development", "open_evaluation")}, indent=2))


if __name__ == "__main__":
    main()
