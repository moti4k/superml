"""Compare small equal-weight ensembles from ordered, aligned out-of-fold predictions."""

from itertools import combinations
import numpy as np

from .task import score


def choose(task, y, labels, sizes, forecasts, margin=.001):
    if (len(sizes) < 2 or min(sizes) < 1 or sum(sizes) != len(y) or
            not 1 <= len(forecasts) <= 3 or not np.isfinite(margin) or margin < 0):
        raise ValueError('Invalid fold sizes, finalist count or gain margin')
    shape = np.shape(next(iter(forecasts.values())))
    if any(v.shape != shape or len(v) != len(y) or not np.isfinite(v).all() for v in forecasts.values()):
        raise ValueError('Inconsistent out-of-fold predictions')
    direction = 1 if task.higher else -1
    singles = {name: score(task, y, pred, labels) for name, pred in forecasts.items()}
    ranked = sorted(singles, key=lambda name: -direction * singles[name])
    anchor = ranked[0]
    best = singles[anchor]
    selected, trials = [anchor], []
    bounds = np.cumsum([0, *sizes])
    parts = [slice(a, b) for a, b in zip(bounds, bounds[1:])]

    def per_fold(pred):
        return np.array([score(task, y[s], pred[s], labels) for s in parts])

    reference = per_fold(forecasts[anchor])
    for k in range(2, len(ranked) + 1):
        for group in combinations(ranked, k):
            candidate = np.mean([forecasts[x] for x in group], axis=0)
            pooled = score(task, y, candidate, labels)
            gains = direction * (per_fold(candidate) - reference)
            delta = direction * (pooled - singles[anchor])
            eligible = delta > margin and np.count_nonzero(gains > 0) > len(sizes) // 2
            trials.append(dict(names=list(group), pooled=pooled, gains=gains.tolist(),
                               gain=delta, eligible=bool(eligible)))
            if eligible and direction * (pooled - best) > 0:
                selected, best = list(group), pooled
    return dict(singles=singles, anchor=anchor, trials=trials, selected=selected, pooled=best)
