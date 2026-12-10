"""Split validation and probability aggregation for the binary logit stack."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .task import digest_indices


STACK_POLICY = "oof_stack"
MEAN_CONTROL = "equal_probability_mean"
HEAD_VARIANTS = ("legacy", "signed", "nonnegative")
HEAD_C = .2


def checked_splits(task, train, splits):
    """Check positional row IDs and each split's exclusion constraints before fitting."""
    if not train.index.is_unique:
        raise ValueError("OOF stacking requires unique development row IDs")
    checked = []
    for split in splits:
        fit, evaluate = (np.asarray(split[key]) for key in ("fit", "evaluate"))
        for key, rows in (("fit", fit), ("evaluate", evaluate)):
            if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
                    or rows.min() < 0 or rows.max() >= len(train) or len(np.unique(rows)) != len(rows)
                    or digest_indices(rows) != split[f"{key}_sha256"]):
                raise ValueError("Invalid positional rows in the OOF split")
        if np.intersect1d(fit, evaluate).size:
            raise ValueError("An OOF row appears in its base learner's fit")
        if task.group and np.intersect1d(train.iloc[fit][task.group], train.iloc[evaluate][task.group]).size:
            raise ValueError("An OOF group appears in its base learner's fit")
        if task.time and train.iloc[fit][task.time].max() >= train.iloc[evaluate][task.time].min():
            raise ValueError("An OOF fit reaches its evaluation period")
        checked.append((fit, evaluate))
    rows = np.concatenate([evaluate for _, evaluate in checked])
    if len(np.unique(rows)) != len(rows) or (task.split != "time" and len(rows) != len(train)):
        raise ValueError("Repeated or incomplete OOF evaluation rows")
    return checked, rows


def member_logits(probabilities: Sequence[np.ndarray]):
    values = np.asarray(probabilities)
    if (values.ndim != 3 or values.shape[-1] != 2 or not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1)) or not np.allclose(values.sum(axis=-1), 1.0)):
        raise ValueError("Expected finite aligned binary class probabilities")
    return logit(np.clip(values[:, :, 1].T, 1e-6, 1 - 1e-6))


@dataclass(frozen=True)
class LogitHead:
    classes_: np.ndarray
    weights: np.ndarray
    intercept: float

    def predict_proba(self, logits):
        positive = expit(logits @ self.weights + self.intercept)
        return np.column_stack((1 - positive, positive))


def fit_head(probabilities, target, classes, seed, *, variant="legacy"):
    if variant not in HEAD_VARIANTS:
        raise ValueError(f"Unknown OOF stacking head: {variant}")
    target, classes = np.asarray(target), np.asarray(classes)
    if target.ndim != 1 or classes.shape != (2,) or not np.array_equal(np.unique(target), classes):
        raise ValueError("The OOF stack must observe both target classes")
    logits = member_logits(probabilities)
    if len(logits) != len(target):
        raise ValueError("The OOF probabilities and target must contain the same rows")
    if variant == "legacy":
        return make_pipeline(StandardScaler(), LogisticRegression(C=HEAD_C, random_state=seed)).fit(logits, target)

    scaler = StandardScaler()
    x = scaler.fit_transform(logits)
    y = (target == classes[1]).astype(float)
    regularization = 1 / (HEAD_C * len(y))

    def loss(params):
        logits = x @ params[:-1] + params[-1]
        weights = params[:-1]
        residual = expit(logits) - y
        value = (np.logaddexp(0, logits) - y * logits).mean() + regularization * (weights @ weights) / 2
        gradient = np.r_[x.T @ residual / len(y) + regularization * weights, residual.mean()]
        return value, gradient

    lower = 0.0 if variant == "nonnegative" else None
    optimum = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
                       bounds=[(lower, None)] * x.shape[1] + [(None, None)],
                       options={"gtol": 1e-10, "ftol": 1e-13})
    if not optimum.success or not np.isfinite(optimum.x).all():
        raise ValueError(f"OOF logistic head failed to converge: {optimum.message}")
    weights = optimum.x[:-1] / scaler.scale_
    return LogitHead(np.asarray(classes), weights, float(optimum.x[-1] - scaler.mean_ @ weights))


def ensemble_values(probabilities, head=None, *, aggregation=None):
    if aggregation is None and head is None:
        return np.mean(probabilities, axis=0)
    logits = member_logits(probabilities)
    if aggregation == "logit_mean" and head is None:
        pos = expit(logits.mean(axis=1))
        return np.column_stack((1 - pos, pos))
    if aggregation is not None or head is None:
        raise ValueError("Unexpected aggregation for the exported ensemble")
    return head.predict_proba(logits)
