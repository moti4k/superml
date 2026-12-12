"""Spend later folds on distinct first-fold forecasts, with an explicit distance record."""

import numpy as np

from .runner import select_policy
from .task import score


POLICY = 'distinct_forecasts'


def metric_space(task, values):
    if task.metric == 'rmsle':
        return np.log1p(np.maximum(values, 0.))
    if task.metric == 'log_rmse':
        return np.log(np.maximum(values, np.finfo(float).tiny))
    return values


def distance(first, second, scale):
    """RMS difference per output. A single distinct target keeps the model eligible."""
    delta = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    if first.shape != second.shape or not len(delta) or not np.isfinite(delta).all():
        raise ValueError('Non-comparable screening predictions')
    return float(np.max(np.sqrt(np.mean(np.square(delta / scale), axis=0))))


def distinct(names, run_fold, inner, task, y, labels, finalists, minimum_gain):
    fit, evaluate = inner[0]
    spread = None
    if task.classification:
        scale, threshold = 1., .001
    else:
        spread = np.std(metric_space(task, y[fit].astype(float)), axis=0)
        # A constant training target has no natural distance unit. Only merge exact ties there.
        scale, threshold = np.where(spread > 0, spread, 1.), .01
    cache, scores = {}, {}
    for name in names:
        values = run_fold(name, 0)
        if values is not None:
            cache[name] = values
            scores[name] = score(task, y[evaluate], values, labels)
    if not scores:
        raise RuntimeError('No valid first-fold forecasts')
    ranked = sorted(scores, key=lambda k: -scores[k] if task.higher else scores[k])
    mapped = {k: metric_space(task, values) for k, values in cache.items()}
    chosen, discarded, comparisons = [], [], []
    for name in ranked:
        if len(chosen) == finalists:
            break
        for survivor in chosen:
            a, b = mapped[name], mapped[survivor]
            gap = distance(a, b, scale)
            constant_change = not task.classification and np.any((spread == 0) & np.any(a != b, axis=0))
            duplicate = gap <= threshold and not constant_change
            comparisons.append({'candidate': name, 'against': survivor, 'distance': gap, 'duplicate': bool(duplicate)})
            if duplicate:
                discarded.append(name)
                break
        else:
            chosen.append(name)

    def cached(name, fold):
        return cache[name] if fold == 0 else run_fold(name, fold)

    result = select_policy(chosen, cached, inner, task, y, labels, finalists, minimum_gain)
    result['screen'] = scores
    result['distinct_forecasts'] = {
        'threshold': threshold, 'scale': np.asarray(scale).tolist(), 'comparisons': comparisons,
        'ranked': ranked, 'ordinary_finalists': ranked[:finalists], 'retained': chosen, 'discarded': discarded,
        'promoted': [name for name in chosen if name not in ranked[:finalists]],
    }
    return result
