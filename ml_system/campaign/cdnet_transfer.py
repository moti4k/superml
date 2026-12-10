"""Check frozen occupancy recipes under recorded static-camera motion."""

import argparse
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from .clip_occupancy import checksum, classify, confusion, crop_frames, load, metrics, read, score_frames, verified, write


def resized(archive, path, shape, resampling):
    with archive.open(path) as src, Image.open(src) as frame:
        if frame.width * frame.height > 4_000_000:
            raise ValueError(f"Unexpected image dimensions: {path}")
        return np.asarray(frame.convert("L").resize(tuple(reversed(shape)), resampling))


def video_arrays(source, video, protocol, synthetic):
    size = synthetic["shape"]
    top, bottom, left, right = synthetic["roi"]
    prefix = protocol["reference_prefix_frames"]
    length = synthetic["frames_per_clip"]
    with ZipFile(source) as archive:
        def camera_frame(i):
            return resized(archive, f"{video}/input/in{i:06d}.jpg", size, Image.Resampling.BILINEAR)

        begin, end = map(int, archive.read(f"{video}/temporalROI.txt").split())
        start = max(prefix + 1, begin)
        starts = list(range(start, end - length + 2, length))
        if not starts:
            raise ValueError(f"No nonoverlapping evaluation clips: {video}")
        zone = resized(archive, f"{video}/ROI.bmp", size, Image.Resampling.NEAREST)[top:bottom, left:right] > 0
        if not zone.any():
            raise ValueError("The fixed crop and published ROI do not overlap")
        reference = np.stack([camera_frame(i) for i in range(1, prefix + 1)])
        observations = {"frames": [], "ids": [], "valid": [], "view_known": []}
        labels = []
        for offset in starts:
            raw = np.stack([camera_frame(i) for i in range(offset, offset + length)])
            decisions = []
            for i in range(offset, offset + length):
                gt = resized(archive, f"{video}/groundtruth/gt{i:06d}.png",
                             size, Image.Resampling.NEAREST)[top:bottom, left:right]
                good = zone & np.isin(gt, [0, 50, 255])
                annotated = np.count_nonzero(good)
                if annotated / np.count_nonzero(zone) >= protocol["min_annotated_fraction"]:
                    decisions.append(np.count_nonzero((gt == 255) & good) / annotated >= protocol["foreground_fraction"])
            labels.append(-1 if len(decisions) < protocol["min_annotated_frames"]
                          else int(sum(decisions) >= protocol["occupied_frames"]))
            observations["frames"].append(raw)
            observations["ids"].append(f"{video}-{offset}")
            observations["valid"].append([True] * length)
            observations["view_known"].append(True)
        return reference, {key: np.array(value) for key, value in observations.items()}, np.array(labels)


def prepare(protocol, protocol_path, source, synthetic, run):
    run.mkdir(parents=True, exist_ok=False)
    (run / "public").mkdir()
    (run / "truth").mkdir(mode=0o700)
    receipts = {}
    for video, spec in protocol["sources"].items():
        archive = source / f"{video}.zip"
        if archive.stat().st_size != spec["bytes"]:
            raise ValueError(f"Unexpected source archive size: {video}")
        reference, observed, y = video_arrays(verified(archive, spec["sha256"]), video, protocol, synthetic)
        inputs = run / "public" / f"{video}.npz"
        truth = run / "truth" / f"{video}.npz"
        np.savez(inputs, reference_prefix=reference, **observed)
        np.savez(truth, ids=observed["ids"], labels=y)
        receipts[video] = {"input_sha256": checksum(inputs), "truth_sha256": checksum(truth),
                           "source_sha256": spec["sha256"], "clips": len(y)}
    write(run / "registration.json", {"protocol_sha256": checksum(protocol_path), "videos": receipts,
                                     "preparation_source_sha256": checksum(Path(__file__)), "pillow": version("pillow")})


def predict(protocol, synthetic, model, registration, run):
    receipts = {}
    for video, spec in registration["videos"].items():
        data = load(verified(run / "public" / f"{video}.npz", spec["input_sha256"]))
        prefix = data.pop("reference_prefix")
        parameters = {}
        for role, values in model["parameters"].items():
            reference = np.median(crop_frames(prefix, synthetic["roi"], role == "normalized"), axis=0)
            parameters[role] = {"reference": reference, "shape": values["shape"]}
        with threadpool_limits(limits=1):
            cached = score_frames(synthetic, data, parameters)
            observed = {name: classify(synthetic, cached, model["thresholds"], name)
                        for name in protocol["candidate_names"]}
        target = run / f"predictions-{video}.npz"
        with target.open("xb") as file:
            np.savez(file, ids=data["ids"], **observed)
        receipts[video] = checksum(target)
    write(run / "predictions.json", {"model_sha256": protocol["synthetic_model_sha256"], "files": receipts})


def metrics_if_defined(y, values):
    counts = confusion(y, values)
    if np.any(counts.sum(axis=1) == 0):
        return {"macro_f1": None, "clips": len(y), "confusion": counts.tolist()}
    return metrics(y, values)


def grade(protocol, registration, run):
    receipt = read(run / "predictions.json")
    if set(receipt["files"]) != set(registration["videos"]) or receipt["model_sha256"] != protocol["synthetic_model_sha256"]:
        raise ValueError("Incomplete or mismatched prediction receipt")
    videos = {}
    all_labels, all_predictions = [], {arm: [] for arm in protocol["candidate_names"]}
    for video, expected in receipt["files"].items():
        outputs = load(verified(run / f"predictions-{video}.npz", expected))
        labels = load(verified(run / "truth" / f"{video}.npz", registration["videos"][video]["truth_sha256"]))
        if (not np.array_equal(outputs.pop("ids"), labels["ids"])
                or set(outputs) != set(protocol["candidate_names"])):
            raise ValueError(f"Clip ids or recipes changed before grading: {video}")
        y = labels["labels"]
        all_labels.append(y)
        videos[video] = {arm: metrics_if_defined(y, pred) for arm, pred in outputs.items()}
        for arm, pred in outputs.items():
            all_predictions[arm].append(pred)
    pooled = {arm: metrics(np.concatenate(all_labels), np.concatenate(pred))
              for arm, pred in all_predictions.items()}
    return {
        "experiment": protocol["experiment"], "case": protocol["case"],
        "evaluation_scope": protocol["evaluation_scope"], "scope": protocol["scope"],
        "registration": registration, "predictions": receipt,
        "evaluator_sha256": checksum(Path(__file__)), "videos": videos, "pooled": pooled,
        "consistent_transfer": all(
            group["normalized_shape"]["macro_f1"] is not None
            and group["normalized_shape"]["macro_f1"] > group["baseline"]["macro_f1"]
            for group in videos.values()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "predict", "grade"))
    parser.add_argument("protocol", type=Path)
    parser.add_argument("synthetic_protocol", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archives", type=Path)
    args = parser.parse_args()
    protocol = read(args.protocol)
    synthetic = read(verified(args.synthetic_protocol, protocol["synthetic_protocol_sha256"]))
    model = read(verified(args.model, protocol["synthetic_model_sha256"]))
    if args.command == "prepare":
        if not args.archives:
            parser.error("Provide the three public archives with --archives")
        prepare(protocol, args.protocol, args.archives, synthetic, args.run)
        return
    registration = read(args.run / "registration.json")
    if registration["protocol_sha256"] != checksum(args.protocol):
        raise ValueError("External protocol changed")
    if args.command == "predict":
        predict(protocol, synthetic, model, registration, args.run)
    else:
        write(args.run / "report.json", grade(protocol, registration, args.run))


if __name__ == "__main__":
    main()
