"""Direct and recursive forecasts on panels of regular series with a common information cutoff."""
import csv
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from . import quotes
from .fit_budget import FitBudget
from .sealed import read, stage_directory
from .temporal_run import pin

MODULE = 'ml_system.panel'
CODE = [__file__, quotes.__file__]
MODELS = ('direct', 'recursive', 'pooled', 'forest')


def validate(s):
    if set(s) != {'seed', 'max_fits', 'folds', 'windows', 'groups'} or not s['groups']:
        raise ValueError('Missing panel settings')
    if not all(type(v) is int and v > 0 for k, v in s.items() if k != 'groups'):
        raise ValueError('Use positive integral settings')
    for group, cfg in s['groups'].items():
        if (not group.isascii() or not group.isalnum()
                or set(cfg) != {'period', 'cycle', 'horizon', 'lookback'}
                or not all(type(v) is int and v > 0 for v in cfg.values())
                or cfg['lookback'] < max(4, cfg['cycle'], cfg['period'])):
            raise ValueError('Invalid group or time scales')


def filenames(s):
    return [f'{g}-{part}.csv' for g in s['groups'] for part in ('train', 'test')]


def load(path):
    series = {}
    with path.open(newline='') as stream:
        rows = csv.reader(stream)
        width = len(next(rows))
        for row in rows:
            if not row or not row[0] or row[0] in series or len(row) > width:
                raise ValueError('Duplicate ID or malformed series')
            while len(row) > 1 and row[-1] in ('', 'NA'):
                row.pop()
            v = np.asarray(row[1:], dtype=float)
            if not len(v) or not np.isfinite(v).all():
                raise ValueError('Missing series or nonfinite observation')
            series[row[0]] = v
    if not series:
        raise ValueError('Empty panel')
    return series


def prepare(s, raw, path):
    path.mkdir()
    (path/'private').mkdir(mode=0o700)
    for name, cfg in s['groups'].items():
        series = load(raw/(name+'-train.csv'))
        truth = load(raw/(name+'-test.csv'))
        if series.keys() != truth.keys() or any(len(v) != cfg['horizon'] for v in truth.values()):
            raise ValueError('Wrong IDs or horizon')
        if any(len(v) < cfg['lookback'] + (s['folds']+1)*cfg['horizon'] for v in series.values()):
            raise ValueError('History too short for the earliest fit')
        pd.DataFrame({'id':list(series), 'history':list(series.values())}).to_parquet(path/(name+'.parquet'))
        pd.DataFrame.from_dict(truth, orient='index').rename(columns=str).to_parquet(
            path/'private'/(name+'.parquet'))


def cut(series, h, back):
    if not back:
        return series, None
    return ([v[:-h*back] for v in series],
            np.stack([v[len(v)-h*back:len(v)-h*(back-1)] for v in series]))


def scale(series, period):
    return np.array([np.mean(np.abs(v[period:]-v[:-period])) for v in series])


def scaled_errors(actual, pred, denom):
    if (actual.shape != pred.shape or actual.shape[0] != len(denom) or not np.isfinite(pred).all()
            or not np.isfinite(actual).all() or not np.isfinite(denom).all() or (denom < 0).any()):
        raise ValueError('Invalid MASE inputs')
    valid = denom > 0
    if not valid.any():
        raise ValueError('No valid denominators')
    return np.abs(actual[valid]-pred[valid]).mean(axis=1)/denom[valid]


def examples(series, cfg, windows):
    length, h = cfg['lookback'], cfg['horizon']
    blocks = []
    for v in series:
        spans = np.lib.stride_tricks.sliding_window_view(v, length+h)
        if not len(spans):
            raise ValueError('Short series')
        # Equal cap per series. Avoid one long history dominating the fit.
        idx = np.linspace(len(spans)-1, 0, min(windows, len(spans)), dtype=int)
        blocks.append(spans[idx])
    joined = np.vstack(blocks)
    return joined[:, :length], joined[:, length:]


def normalize(x):
    level = x[:, -1:]
    width = x.std(axis=1, keepdims=True)
    # A perfectly flat input has no estimated scale. Forecast persistence.
    return (x-level)/np.where(width == 0, 1., width), level, width


def multiscale(z):
    views = [z[:, -4:]]
    for w in (2, 4, 8, 24):
        count = z.shape[1]//w
        if not count:
            continue
        chunks = z[:, -count*w:].reshape(len(z), count, w)
        views.extend([chunks.mean(axis=2), chunks.std(axis=2)])
    return np.hstack(views)


def train(model, x, y, seed):
    z, level, width = normalize(x)
    scaled = np.clip((y-level)/np.where(width == 0, 1., width), -8., 8.)
    scaled[width[:, 0] == 0] = 0.
    if model == 'recursive':
        scaled = scaled[:, :1]
    if model == 'pooled':
        z = multiscale(z)
    if model == 'forest':
        estimator = ExtraTreesRegressor(n_estimators=32, max_leaf_nodes=128, min_samples_leaf=16,
                                        max_features=.25, random_state=seed, n_jobs=1)
    else:
        estimator = Ridge(alpha=100., solver='cholesky')
    return estimator.fit(z, scaled)


def predict(models, x, cfg):
    if tuple(models) != MODELS or x.shape[1] != cfg['lookback'] or not np.isfinite(x).all():
        raise ValueError('Incompatible model or input')
    h = cfg['horizon']
    out = {'last':np.repeat(x[:, -1:], h, axis=1)}
    for k in ('period', 'cycle'):
        if k == 'cycle' and cfg['cycle'] == cfg['period']:
            continue
        out[k] = x[:, -cfg[k]:][:, np.arange(h) % cfg[k]]
    z, level, width = normalize(x)
    for name in ('direct', 'pooled', 'forest'):
        view = multiscale(z) if name == 'pooled' else z
        out[name] = level+width*models[name].predict(view).reshape(len(x), h)
    rolling, future = x, []
    for _ in range(h):
        local, base, std = normalize(rolling)
        step = base+std*models['recursive'].predict(local).reshape(-1, 1)
        future.append(step)
        rolling = np.hstack([rolling[:, 1:], step])
    out['recursive'] = np.hstack(future)
    out['pair'] = (out['direct']+out['recursive'])/2
    out['triple'] = (out['direct']+out['pooled']+out['forest'])/3
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError('Nonfinite forecast')
    return out


def forecast(bundle, x):
    """Apply a trusted exported bundle to rows of oldest-to-newest history."""
    return predict(bundle['models'], x, bundle['cfg'])[bundle['selected']]


def worker(root, training):
    s = read(root/'registration.json')['contract']
    budget = FitBudget(root/'fits', s['max_fits'])
    decisions, exports = {}, {}
    for group, cfg in s['groups'].items():
        frame = pd.read_parquet(root/'data'/(group+'.parquet'))
        history = frame.history.tolist()
        scores = []
        for back in range(s['folds'], -1, -1):
            prefix, actual = cut(history, cfg['horizon'], back)
            x, y = examples(prefix, cfg, s['windows'])
            test = np.stack([v[-cfg['lookback']:] for v in prefix])
            models = {}
            for name in MODELS:
                def fit(path):
                    if not training:
                        raise ValueError('Missing cached fit')
                    joblib.dump(train(name, x, y, s['seed']+back), path, compress=3)
                path = budget.attempt(phase='development' if back else 'refit', recipe=group+'-'+name,
                                      fold=back, suffix='.joblib', produce=fit)
                if path is None:
                    raise ValueError('Failed fit '+group+'-'+name)
                models[name] = joblib.load(path)
            outputs = predict(models, test, cfg)
            if back:
                denom = scale(prefix, cfg['period'])
                errors = {k:float(scaled_errors(actual, v, denom).mean()) for k, v in outputs.items()}
                scores.append(dict(back=back, mase=errors, defined=int((denom > 0).sum())))
            else:
                average = {k:float(np.mean([r['mase'][k] for r in scores])) for k in outputs}
                best = min(average, key=average.get)
                decisions[group] = dict(selected=best, cv=average, origins=scores, series=len(test))
                bundle = dict(models=models, selected=best, cfg=cfg)
                exports[group] = bundle, outputs, test, frame.id.to_numpy(dtype=str)
    pin(root/'selection.json', decisions)
    def export(path):
        path.mkdir()
        for g, (bundle, out, _, ids) in exports.items():
            joblib.dump(bundle, path/(g+'.joblib'), compress=3)
            np.savez_compressed(path/(g+'.npz'), ids=ids, **out)
            pd.DataFrame(out[bundle['selected']], index=ids).to_csv(path/(g+'.csv'), index_label='id')
    if training and not (root/'export').exists():
        stage_directory(root, 'export', export)
    for g, (bundle, out, test, ids) in exports.items():
        restored = joblib.load(root/'export'/(g+'.joblib'))
        saved = pd.read_csv(root/'export'/(g+'.csv'), index_col=0, float_precision='round_trip',
                            dtype={'id':str}, keep_default_na=False)
        np.testing.assert_array_equal(saved.index.to_numpy(dtype=str), ids)
        np.testing.assert_array_equal(forecast(restored, test), saved.to_numpy())
        np.testing.assert_array_equal(out[bundle['selected']], saved.to_numpy())
        with np.load(root/'export'/(g+'.npz'), allow_pickle=False) as matrix:
            np.testing.assert_array_equal(matrix['ids'], ids)
            for name, expected in out.items():
                np.testing.assert_array_equal(matrix[name], expected)


def grade(root, spec):
    result = {}
    for g, cfg in spec['groups'].items():
        frame = pd.read_parquet(root/'data'/(g+'.parquet'))
        actual = pd.read_parquet(root/'data/private'/(g+'.parquet')).loc[frame.id].to_numpy()
        denom = scale(frame.history, cfg['period'])
        if (denom <= 0).any():
            raise ValueError('Undefined held MASE')
        with np.load(root/'export'/(g+'.npz'), allow_pickle=False) as mat:
            np.testing.assert_array_equal(mat['ids'], frame.id.to_numpy(dtype=str))
            errors = {k:scaled_errors(actual, mat[k], denom) for k in mat.files if k != 'ids'}
        decision = read(root/'selection.json')[g]
        best = decision['selected']
        csv_forecast = pd.read_csv(root/'export'/(g+'.csv'), index_col=0, float_precision='round_trip',
                                   dtype={'id':str}, keep_default_na=False)
        np.testing.assert_array_equal(csv_forecast.index.to_numpy(dtype=str), frame.id.to_numpy(dtype=str))
        np.testing.assert_array_equal(errors[best], scaled_errors(actual, csv_forecast.to_numpy(), denom))
        result[g] = dict(decision=decision, mase={k:float(v.mean()) for k,v in errors.items()})
    return dict(panels=result)


if __name__ == '__main__':
    quotes.cli(sys.modules[__name__])
