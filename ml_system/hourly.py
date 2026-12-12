"""An hourly, horizon-conditioned seasonal residual model with a separate weekly ablation."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import panel, quotes
from .fit_budget import FitBudget
from .sealed import read, stage_directory
from .temporal_run import pin

MODULE = 'ml_system.hourly'
CODE = [__file__, panel.__file__, quotes.__file__]
H = 48
L = 336
GROUPS = ('Hourly', 'ETTh1', 'ETTh2')


def validate(s):
    if (set(s) != {'seed', 'max_fits', 'windows', 'folds', 'origins'}
            or any(type(v) is not int or v < 1 for v in s.values())):
        raise ValueError('Invalid hourly contract')


def filenames(s):
    return ['Hourly-train.csv','Hourly-test.csv','ETTh1.csv','ETTh2.csv']


def prepare(s, raw, path):
    path.mkdir()
    (path/'private').mkdir(mode=0o700)
    for name in GROUPS:
        if name == 'Hourly':
            known = panel.load(raw/'Hourly-train.csv')
            test = panel.load(raw/'Hourly-test.csv')
            if known.keys() != test.keys() or any(len(v) != H for v in test.values()):
                raise ValueError('Misaligned targets')
            train = list(known.values())
            rows = [np.r_[v[-L:],test[k]] for k,v in known.items()]
            ids = list(known)
            origins = 1
        else:
            frame = pd.read_csv(raw/(name+'.csv'))
            idx = pd.DatetimeIndex(frame.pop('date'))
            if not idx.equals(pd.date_range(idx[0], periods=len(idx), freq='h')):
                raise ValueError('History must be regularly spaced and ordered')
            ids = list(frame)
            matrix = frame.to_numpy(dtype=float).T
            if not np.isfinite(matrix).all():
                raise ValueError('Incomplete series')
            origins = s['origins']
            n = matrix.shape[1]-origins*H
            train = list(matrix[:, :n])
            rows = [v[t-L:t+H] for t in range(n, matrix.shape[1], H) for v in matrix]
        if min(map(len,train)) < L+H*(s['folds']+1):
            raise ValueError('Short hourly history')
        pd.DataFrame(dict(id=ids, series=train)).to_parquet(path/(name+'.parquet'))
        np.save(path/(name+'-contexts.npy'), np.array(rows)[:, :L], allow_pickle=False)
        np.save(path/'private'/(name+'.npy'), np.array(rows)[:, L:], allow_pickle=False)


def design(x, weekly):
    """Align historical profiles to each future hour without reading the forecast window."""
    if x.ndim != 2 or x.shape[1] != L or not np.isfinite(x).all():
        raise ValueError('Need 336 finite observations per row')
    n = len(x)
    hour = np.arange(H)
    day = x[:, -24:][:, hour % 24]
    # The scale is shared across variants. Inputs from a second week are optional.
    deviations = x[:, -144:]-x[:, -168:-24]
    scale = np.maximum(np.mean(np.abs(deviations),axis=1,keepdims=True),
                       .02*x[:, -168:].std(axis=1, keepdims=True))
    scale = np.where(scale > 0, scale, 1.)
    z = (x-day.mean(axis=1,keepdims=True))/scale
    profile = z[:, -24:][:, hour % 24]
    cols = [hour/H, profile, z[:, -1:], profile-z[:, -1:],
            z[:, -24:][:, (hour-1)%24]-profile, z[:, -24:][:, (hour+1)%24]-profile]
    for w in (1, 4, 12, 24):
        cols.append(deviations[:, -w:].mean(axis=1,keepdims=True)/scale)
    bank = z[:, -168:].reshape(n, 7, 24)
    past = bank[:, :-1, :][:, :, hour % 24]
    cols += [past[:, -1]-profile, past.mean(axis=1)-profile, past.std(axis=1),
             np.abs(deviations[:, -24:]).mean(axis=1, keepdims=True)/scale]
    if weekly:
        week, prior = z[:, -168+hour], z[:, -336+hour]
        cols += [week-profile, prior-profile, week-prior, z[:, -169:-168]-z[:, -1:],
                 (z[:, -24:]-z[:, -192:-168]).mean(axis=1,keepdims=True),
                 z[:, -169+hour]-week, z[:, -167+hour]-week]
    view = np.column_stack([np.broadcast_to(c, day.shape).ravel() for c in cols]).astype('float32')
    return view, day, scale


def fit(x, y, weekly, seed):
    view, anchor, scale = design(x, weekly)
    label = np.clip((y-anchor)/scale, -10., 10.).ravel()
    model = HistGradientBoostingRegressor(loss='absolute_error', max_iter=65, max_leaf_nodes=23,
                learning_rate=.09, min_samples_leaf=90, early_stopping=False, random_state=seed)
    return model.fit(view, label)


def paths(models, x):
    result = {}
    for key in ('local', 'week'):
        view, day, scale = design(x, key == 'week')
        result[key] = day+scale*models[key].predict(view).reshape(-1,H)
    previous = x[:, -168:-168+H]
    return dict(day=day, prior_week=previous, average=(day+previous)/2,
                blend=(result['local']+result['week'])/2, **result)


def forecast(bundle, x):
    return paths(bundle['models'], x)[bundle['selected']]


def worker(root, training):
    s = read(root/'registration.json')['contract']
    budget = FitBudget(root/'fits', s['max_fits'])
    decisions, bundles = {}, {}
    for group in GROUPS:
        train = pd.read_parquet(root/'data'/(group+'.parquet')).series.tolist()
        scores = []
        for back in range(s['folds'], -1, -1):
            prefix, actual = panel.cut(train, H, back)
            # At most 32 origins per M4 series. Denser origins on the two small ETT panels.
            count = s['windows'] if group == 'Hourly' else s['windows']*16
            x, y = panel.examples(prefix, dict(lookback=L,horizon=H), count)
            models = {}
            for key in ('local', 'week'):
                def produce(path):
                    if not training:
                        raise ValueError('Missing fit')
                    joblib.dump(fit(x, y, key == 'week', s['seed']+back), path, compress=3)
                p = budget.attempt(phase='development' if back else 'refit', recipe=group+'-'+key,
                                   fold=back, suffix='.joblib', produce=produce)
                if p is None:
                    raise ValueError('Failed seasonal fit')
                models[key] = joblib.load(p)
            if back:
                denom = panel.scale(prefix,24)
                out = paths(models, np.stack([v[-L:] for v in prefix]))
                scores.append({k:float(panel.scaled_errors(actual, v, denom).mean()) for k,v in out.items()})
        means = {k:float(np.mean([m[k] for m in scores])) for k in scores[0]}
        best = min(means,key=means.get)
        decisions[group] = dict(cv=means, selected=best, history=scores)
        bundles[group] = dict(selected=best,models=models)
    pin(root/'selection.json',decisions)
    def contexts(g):
        return np.load(root/'data'/(g+'-contexts.npy'),allow_pickle=False)
    def export(folder):
        folder.mkdir()
        for g,b in bundles.items():
            joblib.dump(b,folder/(g+'.joblib'),compress=3)
            np.savez_compressed(folder/(g+'.npz'),**paths(b['models'],contexts(g)))
    if training and not (root/'export').exists():
        stage_directory(root,'export',export)
    for g,b in bundles.items():
        restored = joblib.load(root/'export'/(g+'.joblib'))
        x = contexts(g)
        with np.load(root/'export'/(g+'.npz'),allow_pickle=False) as outputs:
            for k,v in paths(b['models'],x).items():
                np.testing.assert_array_equal(outputs[k],v)
            np.testing.assert_array_equal(outputs[b['selected']],forecast(restored,x))


def grade(root, spec):
    panels = {}
    for g in GROUPS:
        frame = pd.read_parquet(root/'data'/(g+'.parquet'))
        actual = np.load(root/'data/private'/(g+'.npy'),allow_pickle=False)
        periods = 1 if g == 'Hourly' else spec['origins']
        denom = np.tile(panel.scale(frame.series,24),periods)
        if (denom <= 0).any():
            raise ValueError('Zero scale')
        with np.load(root/'export'/(g+'.npz'),allow_pickle=False) as out:
            errors = {k:panel.scaled_errors(actual,out[k],denom) for k in out.files}
        panels[g] = dict(decision=read(root/'selection.json')[g], mase={k:float(v.mean()) for k,v in errors.items()},
                         blocks={k:v.reshape(periods,-1).mean(axis=1).tolist() for k,v in errors.items()})
    return dict(panels=panels)


if __name__ == '__main__':
    quotes.cli(sys.modules[__name__])
