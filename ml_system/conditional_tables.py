"""Class-conditional tabular likelihoods with optional tree dependencies."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def joint_counts(labels, parent, child, classes, parent_size, child_size):
    flattened = (labels * parent_size + parent) * child_size + child
    return np.bincount(flattened, minlength=classes * parent_size * child_size).reshape(
        classes, parent_size, child_size,
    )


def conditional_information(counts):
    count = counts.astype(float)
    expected_numerator = count.sum(axis=1, keepdims=True) * count.sum(axis=2, keepdims=True)
    mask = count > 0
    ratio = (count * count.sum(axis=(1, 2), keepdims=True))[mask] / expected_numerator[mask]
    return np.dot(count[mask], np.log(ratio)) / count.sum()


def tree_parents(weights):
    """Orient the maximum spanning tree from column zero with a stable tie break."""
    parents = np.full(len(weights), -1)
    reached = {0}
    remaining = set(range(1, len(weights)))
    while remaining:
        parent, child = max(
            ((i, j) for i in reached for j in remaining),
            key=lambda edge: (weights[edge], -edge[0], -edge[1]),
        )
        parents[child] = parent
        reached.add(child)
        remaining.remove(child)
    return parents


class ConditionalTables(ClassifierMixin, BaseEstimator):
    def __init__(self, *, use_tree=True, numeric_bins=16, category_cap=32, parent_prior_strength=4):
        self.use_tree = use_tree
        self.numeric_bins = numeric_bins
        self.category_cap = category_cap
        self.parent_prior_strength = parent_prior_strength

    def _codec(self, column):
        if pd.api.types.is_numeric_dtype(column):
            values = column.to_numpy(dtype=float, na_value=np.nan)
            observed = values[np.isfinite(values)]
            unique = np.unique(observed)
            if len(unique) <= self.numeric_bins:
                cuts = (unique[:-1] / 2) + (unique[1:] / 2)
            else:
                q = np.arange(1, self.numeric_bins) / self.numeric_bins
                cuts = np.unique(np.quantile(observed, q))
                cuts = cuts[(unique[0] < cuts) & (cuts < unique[-1])]
            return "numeric", cuts, len(cuts) + 2
        counts = column.dropna().astype(str).value_counts()
        levels = sorted(counts.index, key=lambda value: (-counts[value], value))[:self.category_cap]
        return "category", levels, len(levels) + 2

    def _encode(self, frame):
        if list(frame.columns) != self.columns_:
            raise ValueError("The inference columns differ from the fitted schema")
        encoded = []
        for name, (kind, levels, _) in zip(self.columns_, self.codecs_, strict=True):
            column = frame[name]
            if kind == "numeric":
                values = column.to_numpy(dtype=float, na_value=np.nan)
                codes = np.where(np.isfinite(values), np.searchsorted(levels, values, side="right") + 1, 0)
            else:
                codes = pd.Categorical(column.astype("string"), categories=levels).codes.astype(np.int64)
                codes = np.where(column.isna(), 0, codes + 2)
            encoded.append(codes)
        return np.column_stack(encoded)

    def fit(self, x, y):
        y = np.asarray(y)
        if (x.empty or not x.columns.is_unique or y.ndim != 1 or len(y) != len(x) or pd.isna(y).any()
                or type(self.numeric_bins) is not int or self.numeric_bins < 2
                or type(self.category_cap) is not int or self.category_cap < 1
                or not np.isfinite(self.parent_prior_strength) or self.parent_prior_strength <= 0):
            raise ValueError("Invalid conditional table inputs or configuration")
        self.classes_, labels = np.unique(y, return_inverse=True)
        classes = len(self.classes_)
        if classes < 2:
            raise ValueError("At least two target classes are required")
        self.columns_ = list(x.columns)
        self.codecs_ = [self._codec(x[name]) for name in self.columns_]
        sizes = [size for _, _, size in self.codecs_]
        values = self._encode(x)
        n_features = len(sizes)
        self.parents_ = np.full(n_features, -1)
        if self.use_tree:
            weights = np.zeros((n_features, n_features))
            for i, j in combinations(range(n_features), 2):
                counts = joint_counts(labels, values[:, i], values[:, j], classes, sizes[i], sizes[j])
                weights[i, j] = weights[j, i] = conditional_information(counts)
            self.parents_ = tree_parents(weights)
        class_counts = np.bincount(labels) + 1
        self.class_log_prior_ = np.log(class_counts / class_counts.sum())
        self.tables_ = []
        for i, parent in enumerate(self.parents_):
            size = sizes[i]
            totals = np.bincount(labels * size + values[:, i], minlength=classes * size).reshape(classes, size) + 1
            marginal = totals / totals.sum(axis=1, keepdims=True)
            if parent == -1:
                table = marginal[:, None, :]
            else:
                counts = joint_counts(labels, values[:, parent], values[:, i], classes, sizes[parent], size)
                smoothed = counts + self.parent_prior_strength * marginal[:, None, :]
                table = smoothed / smoothed.sum(axis=2, keepdims=True)
            self.tables_.append(np.log(table))
        return self

    def predict_log_proba(self, x):
        check_is_fitted(self, "tables_")
        values = self._encode(x)
        scores = np.broadcast_to(self.class_log_prior_, (len(values), len(self.classes_))).copy()
        for i, (parent, table) in enumerate(zip(self.parents_, self.tables_, strict=True)):
            parent_codes = np.zeros(len(values), dtype=int) if parent == -1 else values[:, parent]
            scores += table[:, parent_codes, values[:, i]].T
        return scores - logsumexp(scores, axis=1, keepdims=True)

    def predict_proba(self, x):
        return np.exp(self.predict_log_proba(x))

    def predict(self, x):
        return self.classes_[self.predict_log_proba(x).argmax(axis=1)]
