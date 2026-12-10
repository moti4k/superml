"""Fit and independently grade matched KneeMRI slice-model variants."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn

from ml_system.fit_budget import FitBudget, sha
from ml_system.sealed import read, write

from .blind import digest


class SliceModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
        )
        self.head = nn.Linear(96, 1)
        self.attention = (nn.Sequential(nn.Linear(96, 24), nn.Tanh(), nn.Linear(24, 1))
                          if arm["pool"] == "attention" else None)

    def forward(self, slices):
        count, positions, channels, height, width = slices.shape
        if self.arm["input"] == "center":
            slices = slices[:, :, 1:2].expand(count, positions, channels, height, width)
        encoded = self.encoder(slices.reshape(count * positions, channels, height, width))
        encoded = encoded.reshape(count, positions, -1)
        if self.attention is None:
            pooled = encoded.mean(dim=1)
        else:
            weights = self.attention(encoded).softmax(dim=1)
            pooled = (weights * encoded).sum(dim=1)
        return self.head(pooled).squeeze(-1)


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Digest changed: {path.name}")
    return path


def pixel_tensor(batch):
    return torch.from_numpy(batch).to(torch.float32).div_(255)


def probabilities(model, data, batch_size):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(pixel_tensor(data[i:i + batch_size])).sigmoid().numpy()
                               for i in range(0, len(data), batch_size)])


def fit_export(path, arm, seed, settings, x, y, held):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = SliceModel(arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    positive = y.sum()
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - positive) / positive, dtype=torch.float32))
    batch_size = settings["batch_size"]
    steps = 0
    for _ in range(settings["epochs"]):
        order = rng.permutation(len(y))
        for offset in range(0, len(y), batch_size):
            batch = order[offset:offset + batch_size]
            optimizer.zero_grad(set_to_none=True)
            value = loss(model(pixel_tensor(x[batch])), torch.from_numpy(y[batch]).float())
            value.backward()
            optimizer.step()
            steps += 1
    predicted = probabilities(model, held, batch_size)
    torch.save({"weights": model.state_dict(), "arm": arm, "steps": steps,
                "predictions_sha256": sha256(predicted.tobytes()).hexdigest()}, path)


def arm_key(arm, seed):
    return f"{arm}_{seed}"


def fit(spec, out, record):
    settings = spec["fit"]
    arms = spec["arms"]
    if len(arms) * len(spec["seeds"]) != settings["max_fits_per_fold"] or settings["device"] != "cpu":
        raise ValueError("The fixed C31 fit budget and CPU configuration are required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(settings["threads"])
    base = out / f'fold-{record["fold"]}'
    with (
        np.load(verify(base / "train.npz", record["train_sha256"]), allow_pickle=False) as train,
        np.load(verify(base / "held.npz", record["held_sha256"]), allow_pickle=False) as held,
    ):
        x, y, held_x, ids = train["x"], train["y"], held["x"], held["ids"]
    if len(x) != record["fit_exams"] or len(ids) != record["held_exams"] or len(np.unique(y)) != 2:
        raise ValueError("Invalid training or held panel")
    budget = FitBudget(base / "attempts", settings["max_fits_per_fold"])
    outputs, models = {}, {}
    for seed in spec["seeds"]:
        for name, arm in arms.items():
            key = arm_key(name, seed)

            def export(path):
                fit_export(path, arm, seed + record["fold"], settings, x, y, held_x)

            saved = budget.attempt(phase="refit", recipe=key, fold=record["fold"], suffix=".pt", produce=export)
            if saved is None:
                raise RuntimeError(f"Failed registered fit: {key}")
            bundle = torch.load(saved, map_location="cpu", weights_only=True)
            if bundle["arm"] != arm:
                raise ValueError("The loaded model implements a different recipe")
            model = SliceModel(arm)
            model.load_state_dict(bundle["weights"])
            values = probabilities(model, held_x, settings["batch_size"])
            if not np.isfinite(values).all() or sha256(values.tobytes()).hexdigest() != bundle["predictions_sha256"]:
                raise ValueError("The exported model changed held predictions")
            outputs[key] = values
            models[key] = {"artifact": saved.name, "sha256": sha(saved), "steps": bundle["steps"],
                           "parameters": sum(p.numel() for p in model.parameters()), "export_check": "exact"}
    with (base / "predictions.npz").open("xb") as file:
        np.savez(file, ids=ids, **outputs)
    write(base / "prediction-receipt.json", {
        "fold_sha256": digest(record), "predictions_sha256": sha(base / "predictions.npz"),
        "models": models, "budget": budget.summary(), "attempts_sha256": digest(budget.records()),
        "versions": {package: version(package) for package in ("numpy", "torch", "scikit-learn")},
    })


def aucs(y, outputs):
    return {name: float(roc_auc_score(y, values)) for name, values in outputs.items()}


def summarize(spec, y, grades, groups, outputs):
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    blocks = np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1)
    config = spec["bootstrap"]
    rng = np.random.default_rng(config["seed"])
    names = list(spec["arms"])
    observations = []
    for draw in rng.integers(len(blocks), size=(config["draws"], len(blocks))):
        rows = np.concatenate([blocks[b] for b in draw])
        if len(np.unique(y[rows])) == 2:
            observations.append(list(aucs(y[rows], {key: values[rows] for key, values in outputs.items()}).values()))
    bootstrap = np.array(observations)
    scores = aucs(y, outputs)
    contrasts = {}
    for label, (treatment, control) in spec["contrasts"].items():
        effects = {}
        for seed in spec["seeds"]:
            a, b = (arm_key(arm, seed) for arm in (treatment, control))
            c, d = (list(outputs).index(key) for key in (a, b))
            bounds = np.quantile(bootstrap[:, c] - bootstrap[:, d], [.025, .975]).tolist()
            effects[str(seed)] = {"gain": scores[a] - scores[b], "paired_interval": bounds}
        contrasts[label] = effects
    by_grade = {}
    for grade, group in ((1, "partial_vs_healthy"), (2, "complete_vs_healthy")):
        keep = (grades == 0) | (grades == grade)
        by_grade[group] = {"positives": int(y[keep].sum()), "exams": int(keep.sum()),
                           "scores": aucs(y[keep], {key: values[keep] for key, values in outputs.items()})}
    supported = [name for name, effects in contrasts.items()
                 if all(row["paired_interval"][0] > 0 for row in effects.values())]
    return {"auc": scores, "contrasts": contrasts, "supported_contrasts": supported,
            "by_tear_grade": by_grade, "bootstrap_draws": len(bootstrap),
            "arms": names, "positives": int(y.sum()), "groups": len(blocks)}


def grade(spec, out, registration):
    keys = [arm_key(arm, seed) for seed in spec["seeds"] for arm in spec["arms"]]
    forecasts = {key: [] for key in keys}
    groups, all_ids, grades, y, folds = [], [], [], [], []
    seen_groups = set()
    for record in registration["folds"]:
        base = out / f'fold-{record["fold"]}'
        receipt = read(base / "prediction-receipt.json")
        budget = FitBudget(base / "attempts", spec["fit"]["max_fits_per_fold"])
        if (receipt["fold_sha256"] != digest(record) or set(receipt["models"]) != set(keys)
                or receipt["attempts_sha256"] != digest(budget.records()) or receipt["budget"] != budget.summary()
                or receipt["budget"]["refit"]["ok"] != len(keys)):
            raise ValueError("The prediction or model-fit receipt differs from the frozen fold")
        if len({model["steps"] for model in receipt["models"].values()}) != 1:
            raise ValueError("Training steps differed across arms")
        for model in receipt["models"].values():
            verify(budget.directory / model["artifact"], model["sha256"])
        with (
            np.load(verify(base / "predictions.npz", receipt["predictions_sha256"]), allow_pickle=False) as pred,
            np.load(verify(base / "private/targets.npz", record["truth_sha256"]), allow_pickle=False) as truth,
        ):
            if set(pred.files) != {"ids", *keys} or not np.array_equal(pred["ids"], truth["ids"]):
                raise ValueError("The held IDs or recipe columns differ from the frozen targets")
            group_ids = set(truth["groups"])
            if seen_groups & group_ids:
                raise ValueError("A duplicate-pixel group spans multiple held folds")
            seen_groups.update(group_ids)
            values, labels = {key: pred[key] for key in keys}, truth["y"]
            folds.append({"fold": record["fold"], "exams": len(labels), "positives": int(labels.sum()),
                          "auc": aucs(labels, values), "prediction_receipt": receipt})
            all_ids.extend(truth["ids"])
            y.extend(labels)
            grades.extend(truth["grades"])
            groups.extend(truth["groups"])
            for key, probabilities_ in values.items():
                forecasts[key].extend(probabilities_)
    if set(all_ids) != set(range(registration["exams"])) or len(all_ids) != registration["exams"]:
        raise ValueError("The held folds fail to cover every exam exactly once")
    summary = summarize(spec, np.array(y), np.array(grades), np.array(groups),
                        {key: np.array(values) for key, values in forecasts.items()})
    return {"experiment": spec["experiment"], "case": spec["case"], "evaluation_scope": spec["evaluation_scope"],
            "registration": registration, "grader_sha256": sha(Path(__file__)), "folds": folds, **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "grade"))
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int)
    args = parser.parse_args()
    spec, registration = read(args.protocol), read(args.output / "registration.json")
    if registration["protocol_sha256"] != sha(args.protocol):
        raise ValueError("The registered KneeMRI protocol changed")
    if args.phase == "fit":
        if args.fold is None or not 0 <= args.fold < len(registration["folds"]):
            parser.error("--fold must be within the registered range")
        fit(spec, args.output, registration["folds"][args.fold])
    else:
        write(args.output / "report.json", grade(spec, args.output, registration))


if __name__ == "__main__":
    main()
