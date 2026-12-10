"""Add fold-fitted, smoothed category statistics with an explicit training boundary."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def keys(columns, fields):
    if len(fields) == 1:
        return columns[fields[0]]
    return pd.Series(list(zip(*(columns[field] for field in fields), strict=True)))


def smooth(key, target, alpha):
    prior = float(np.mean(target))
    stats = pd.DataFrame({"key": key, "target": target}).groupby("key", sort=False)["target"].agg(["sum", "count"])
    return (stats["sum"] + alpha * prior) / (stats["count"] + alpha), prior


def add_target_stats(fit, target, inference, fields, groups=None, seed=42, alpha=35):
    """Each training encoding excludes its inner validation fold and, if supplied, its group."""
    if alpha <= 0 or len(fit) != len(target) or (groups is not None and len(fit) != len(groups)):
        raise ValueError("Invalid smoothing or input lengths")
    if len(set(fields)) != len(fields) or any(not columns or len(columns) > 2 for columns in fields):
        raise ValueError("Register unique category keys of width one or two")
    target = np.asarray(target)
    split = (StratifiedKFold(n_splits=4, shuffle=True, random_state=seed) if groups is None else
             StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed))
    inner = list(split.split(fit, target, groups))
    left, right = fit.copy(), inference.copy()
    columns = {name for pair in fields for name in pair}
    # Prefix real values before assigning missing keys to avoid a sentinel colliding with real input.
    def key_columns(part):
        return {name: ("v:" + part[name].astype("string")).fillna("missing").reset_index(drop=True)
                for name in columns}
    train_keys, infer_keys = key_columns(left), key_columns(right)
    for position, pair in enumerate(fields):
        fit_key, test_key = keys(train_keys, pair), keys(infer_keys, pair)
        column = f"_target_mean_{position}"
        if column in left or column in right:
            raise ValueError(f"Generated column collides with existing data: {column}")
        values = np.full(len(target), np.nan)
        for train, valid in inner:
            means, prior = smooth(fit_key.iloc[train].reset_index(drop=True), target[train], alpha)
            values[valid] = fit_key.iloc[valid].map(means).fillna(prior).to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("Some training rows did not receive out-of-fold statistics")
        means, prior = smooth(fit_key, target, alpha)
        left[column] = values
        right[column] = test_key.map(means).fillna(prior).to_numpy()
    return left, right
