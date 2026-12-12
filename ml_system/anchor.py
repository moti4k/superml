"""Fit a one-dimensional convex correction on historical forecasts."""

import numpy as np


def moments(target, baseline, model):
    arrays = [np.asarray(v,dtype=float) for v in (target,baseline,model)]
    if (len({x.shape for x in arrays}) != 1 or arrays[0].ndim != 1 or not arrays[0].size
            or not all(np.isfinite(x).all() for x in arrays)):
        raise ValueError('Require equal nonempty finite vectors')
    y, a, p = arrays
    r, x = y-a, p-a
    return dict(rows=len(y), aa=float(r@r), ax=float(r@x), xx=float(x@x))


def weight(blocks):
    blocks = list(blocks)
    if not blocks or any(b['rows'] < 1 or b['xx'] < 0 or b['aa'] < 0 or
                         not np.isfinite(list(b.values())).all() for b in blocks):
        raise ValueError('Invalid validation blocks')
    norm = sum(b['xx'] for b in blocks)
    return float(np.clip(sum(b['ax'] for b in blocks)/norm, 0, 1)) if norm else 1.


def blend(annual, model, alpha):
    if not 0 <= alpha <= 1 or np.shape(annual) != np.shape(model):
        raise ValueError('Invalid blend')
    return (1-alpha)*np.asarray(annual) + alpha*np.asarray(model)
