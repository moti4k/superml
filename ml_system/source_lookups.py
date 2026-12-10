"""Exact-value support and smoothed label rates from a separate supervised source."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SourceLookups:
    counts: dict[str, pd.Series]
    rates: dict[str, pd.Series]
    prior: float | None

    @classmethod
    def fit(cls, source, target=None, *, smoothing=30, min_support=2):
        """Training takes only the separately authorized source table and labels."""
        if source.empty or not source.columns.is_unique or min_support < 1 or smoothing <= 0:
            raise ValueError("Invalid source lookup table or smoothing")
        counts = {name: source[name].value_counts(dropna=True) for name in source}
        if target is None:
            return cls(counts, {}, None)
        target = np.asarray(target)
        if target.shape != (len(source),) or set(target) != {0, 1}:
            raise ValueError("A source lookup needs aligned binary labels")
        prior = float(target.mean())
        values = pd.Series(target, index=source.index)
        rates = {}
        for name, count in counts.items():
            support = count[count >= min_support]
            totals = values.groupby(source[name], observed=True).sum().reindex(support.index)
            rates[name] = (totals + smoothing * prior) / (support + smoothing)
        return cls(counts, rates, prior)

    def transform(self, frame):
        """Unseen or missing feature values have zero support and use the prior."""
        if list(frame) != list(self.counts):
            raise ValueError("Source lookup feature schema or order changed")
        added = {}
        for index, name in enumerate(frame):
            added[f"source_count_{index}"] = np.log1p(frame[name].map(self.counts[name]).fillna(0).to_numpy())
            if self.prior is not None:
                added[f"source_rate_{index}"] = frame[name].map(self.rates[name]).fillna(self.prior)
        if set(frame).intersection(added):
            raise ValueError("Source lookup output name collides with an input feature")
        return pd.concat([frame, pd.DataFrame(added, index=frame.index)], axis=1)
