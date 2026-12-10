"""Dataset contracts, fit/serve boundaries, splits and trusted metrics."""

from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import (
    GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit,
    train_test_split,
)

CLASSIFICATION = {"accuracy", "auc", "average_precision", "f1", "log_loss"}
REGRESSION = {"rmse", "rmsle", "log_rmse"}


@dataclass(frozen=True)
class Task:
    name: str
    target: str | list[str] | tuple[str, ...]
    metric: str
    split: str
    drop: tuple = ()
    group: str | None = None
    time: str | None = None
    features: tuple = ()
    categorical: tuple = ()
    text: str | None = None
    calendar: tuple = ()
    titanic: bool = False
    spaceship: bool = False
    gap: int = 0

    @property
    def classification(self):
        return self.metric in CLASSIFICATION

    @property
    def higher(self):
        return self.metric in CLASSIFICATION - {"log_loss"}

    @property
    def targets(self):
        return (self.target,) if isinstance(self.target, str) else tuple(self.target)

    @property
    def multi_target(self):
        return not isinstance(self.target, str)

    def target_values(self, frame):
        columns = list(self.targets) if self.multi_target else self.target
        return frame[columns].to_numpy()

    def validate(self, frame):
        if self.metric not in CLASSIFICATION | REGRESSION:
            raise ValueError(f"Unknown metric: {self.metric}")
        if self.split not in {"iid", "group", "time"}:
            raise ValueError(f"Unknown split: {self.split}")
        if self.split == "time" and not self.time:
            raise ValueError("A time split needs an ordered time column")
        if self.split == "group" and not self.group:
            raise ValueError("A grouped split needs a group column")
        if self.gap < 0 or self.gap and self.split != "time":
            raise ValueError("A nonnegative gap is supported only for time splits")
        if not isinstance(self.target, (str, list, tuple)):
            raise ValueError("Provide a target column or an ordered list of regression targets")
        if any(not isinstance(col, str) or not col.strip() for col in self.targets):
            raise ValueError("Target column names must be nonempty strings")
        if self.multi_target and (len(self.targets) < 2 or len(set(self.targets)) != len(self.targets)
                                  or self.classification or self.text):
            raise ValueError("An ordered target list requires at least two unique tabular regression targets")
        if self.multi_target and set(self.targets).intersection({self.group, self.time, *self.categorical}):
            raise ValueError("Regression targets cannot be split keys or categorical inputs")
        required = {*self.targets, *self.drop, *self.features, *self.categorical}
        required.update(col for col in (self.group, self.time, self.text) if col)
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Columns absent from {self.name}: {sorted(missing)}")
        for col in (*self.targets, self.group, self.time):
            if col and frame[col].isna().any():
                raise ValueError(f"Labels and split keys must be present: {col}")
        if not self.classification:
            values = np.asarray(self.target_values(frame), dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("Regression labels must be finite")
            if self.metric == "rmsle" and (values < 0).any():
                raise ValueError("RMSLE labels must be nonnegative")
            if self.metric == "log_rmse" and (values <= 0).any():
                raise ValueError("log RMSE labels must be positive")
        if self.text and (not self.classification or self.features and tuple(self.features) != (self.text,)):
            raise ValueError("The text adapter supports single-column classification")
        if not set(self.calendar) <= {"hour", "weekday", "month", "workingday"}:
            raise ValueError("Unknown calendar field")


def feature_frame(frame, task):
    excluded = {*task.targets, task.group, task.time, *task.drop, None}
    if task.features and excluded.intersection(task.features):
        raise ValueError("The feature allowlist includes a target, split key or dropped column")
    if task.text and task.text in excluded:
        raise ValueError("The text column is excluded by the contract")
    columns = list(task.features) or [c for c in frame.columns if c not in excluded]
    if task.text:
        columns = [task.text]
    if not columns:
        raise ValueError("Empty feature frame")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Required features absent: {sorted(missing)}")
    x = frame.loc[:, columns].copy()
    for col in x.columns:
        if col in task.categorical or not pd.api.types.is_numeric_dtype(x[col]):
            x[col] = x[col].astype(object).map(lambda value: str(value) if pd.notna(value) else np.nan)
        else:
            x[col] = x[col].replace([np.inf, -np.inf], np.nan)
    if task.text:
        x[task.text] = x[task.text].fillna("")
    return x


def make_splits(frame, task, seed, folds=3):
    """Create one outer holdout and development folds. Indices address original rows."""
    y = task.target_values(frame)
    idx = np.arange(len(frame))
    group = frame[task.group].to_numpy() if task.group else None
    if task.split == "time":
        times = frame[task.time].to_numpy()
        units = np.unique(times)
        cut = len(units) - max(1, len(units) // 4)
        development = idx[np.isin(times, units[:max(0, cut - task.gap)])]
        holdout = idx[np.isin(times, units[cut:])]
        dev_units = np.unique(times[development])
        inner = [(idx[np.isin(times, dev_units[a])], idx[np.isin(times, dev_units[b])])
                 for a, b in TimeSeriesSplit(n_splits=folds, gap=task.gap).split(dev_units)]
    else:
        if task.split == "group":
            outer = (StratifiedGroupKFold(4, shuffle=True, random_state=seed)
                     if task.classification else GroupKFold(4, shuffle=True, random_state=seed))
            development, holdout = next(outer.split(idx, y, group))
            cv = (StratifiedGroupKFold(folds, shuffle=True, random_state=seed + 1)
                  if task.classification else GroupKFold(folds, shuffle=True, random_state=seed + 1))
            cv_group = group[development]
        else:
            development, holdout = train_test_split(
                idx, test_size=0.25, random_state=seed,
                stratify=y if task.classification else None,
            )
            cv = (StratifiedKFold(folds, shuffle=True, random_state=seed + 1)
                  if task.classification else KFold(folds, shuffle=True, random_state=seed + 1))
            cv_group = None
        inner = [(development[a], development[b])
                 for a, b in cv.split(development, y[development], cv_group)]
    for train, test in [(development, holdout), *inner]:
        if not len(train) or not len(test) or np.intersect1d(train, test).size:
            raise ValueError("Invalid training/evaluation partition")
        if task.split == "group" and np.intersect1d(group[train], group[test]).size:
            raise ValueError("Group overlap")
        if task.split == "time" and max(times[train]) >= min(times[test]):
            raise ValueError("Time overlap")
        if task.classification and not np.array_equal(np.unique(y[train]), np.unique(y[test])):
            raise ValueError("A class is absent from one side of a split")
    return development, holdout, inner


def score(task, y, prediction, labels=None):
    if not np.isfinite(prediction).all():
        raise ValueError("Model produced a non-finite prediction")
    if task.metric == "accuracy":
        return float(accuracy_score(y, labels[np.argmax(prediction, axis=1)]))
    if task.metric == "f1":
        if len(labels) != 2:
            raise ValueError("Binary F1 requires two classes")
        return float(f1_score(y, labels[np.argmax(prediction, axis=1)], pos_label=labels[1]))
    if task.metric == "log_loss":
        return float(log_loss(y, prediction, labels=labels))
    if task.metric in {"auc", "average_precision"}:
        if len(labels) != 2:
            raise ValueError(f"{task.metric} requires two target classes")
        metric = roc_auc_score if task.metric == "auc" else average_precision_score
        return float(metric(y == labels[1], prediction[:, 1]))
    return float(regression_errors(task, y, prediction).mean())


def regression_errors(task, y, prediction):
    y, prediction = np.asarray(y), np.asarray(prediction)
    if (y.shape != prediction.shape or y.ndim != (2 if task.multi_target else 1)
            or task.multi_target and y.shape[1] != len(task.targets)):
        raise ValueError("Regression predictions must match the declared target shape")
    if task.metric == "log_rmse":
        error = np.log(y) - np.log(np.maximum(prediction, np.finfo(float).tiny))
    elif task.metric == "rmsle":
        error = np.log1p(y) - np.log1p(np.maximum(prediction, 0))
    else:
        error = y - prediction
    return np.sqrt(np.mean(error**2, axis=0))


def digest_indices(idx):
    return hashlib.sha256(np.asarray(idx, dtype="<i8").tobytes()).hexdigest()


def audit(x, y, task, development, holdout):
    """Label-free holdout checks. The target profile is computed only on development."""
    dev = x.iloc[development]
    hold = x.iloc[holdout]
    hashed_dev = pd.util.hash_pandas_object(dev, index=False)
    hashed_hold = pd.util.hash_pandas_object(hold, index=False)
    result = {
        "development_rows": len(dev), "holdout_rows": len(hold),
        "numeric_columns": len(dev.select_dtypes(include=np.number).columns),
        "categorical_columns": len(dev.select_dtypes(exclude=np.number).columns),
        "max_cardinality": int(dev.nunique().max()),
        "categorical_max_cardinality": int(dev.select_dtypes(exclude=np.number).nunique().max())
        if len(dev.select_dtypes(exclude=np.number).columns) else 0,
        "missing_fractions": {key: float(value) for key, value in dev.isna().mean().items() if value},
        "identical_feature_rows_across_boundary": int(hashed_hold.isin(hashed_dev).sum()),
        "constant_columns": list(dev.columns[dev.nunique() <= 1]),
    }
    if task.classification:
        result["development_class_counts"] = {
            str(k): int(v) for k, v in pd.Series(y[development]).value_counts().items()
        }
    else:
        quantiles = np.quantile(y[development], [0, .1, .5, .9, 1], axis=0)
        result["development_target_percentiles"] = (
            dict(zip(task.targets, quantiles.T.tolist(), strict=True)) if task.multi_target else quantiles.tolist()
        )
    return result
