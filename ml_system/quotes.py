"""Train delayed and contemporaneous forecasts on L1 snapshots. No trading connections."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import quote_features as features, quote_replay as replay, temporal_run
from .fit_budget import FitBudget
from .runner import write_json
from .sealed import read, stage_directory
from .temporal_run import pin

MODULE = 'ml_system.quotes'
CODE = [__file__, features.__file__, replay.__file__]
validate = features.validate
COLUMNS = dict(price=features.PRICE, queue=features.QUEUE, flow=features.FLOW,
               tree=features.FLOW, delayed=features.FLOW)
NAMES = ['zero', *COLUMNS]


def filenames(s):
    return [f'{d}-{k}.csv.gz' for k in s['quantities'] for d in s['days']]


def cutoff(s):
    return s['train_days'] + s['development_days']


def prepare(s, raw, path):
    path.mkdir()
    (path/'private').mkdir(mode=0o700)
    quality = {}
    for symbol in s['quantities']:
        for i, d in enumerate(s['days']):
            key = f'{d}-{symbol}'
            x, y, quality[key] = features.day(raw/(key+'.csv.gz'), symbol, d, s)
            x.to_parquet(path/(key+'.parquet'))
            where = path if i < cutoff(s) else path/'private'
            y.to_parquet(where/(key+'-marks.parquet'))
    write_json(path/'quality.json', quality)


def data(root, symbol, days, kind):
    path = root/'data'
    if kind == 'held':
        path = path/'private'
    suffix = '.parquet' if kind == 'x' else '-marks.parquet'
    frame = pd.concat([pd.read_parquet(path/(d+'-'+symbol+suffix)) for d in days])
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('Day or decision overlap')
    return frame


def train(x, y, h, name, s):
    if not x.index.equals(y.index):
        raise ValueError('Misaligned targets')
    standard = replay.target(y, 0, h)
    delayed = replay.target(y, s['delay_ms'], h)
    keep = x.notna().all(axis=1).to_numpy() & np.isfinite(standard) & np.isfinite(delayed)
    target = delayed if name == 'delayed' else standard
    if name in ('tree', 'delayed'):
        model = HistGradientBoostingRegressor(max_iter=65, max_leaf_nodes=15, min_samples_leaf=100,
                                              l2_regularization=10., learning_rate=.075,
                                              early_stopping=False, random_state=s['seed'])
    else:
        model = make_pipeline(StandardScaler(), Ridge(alpha=100., solver='cholesky'))
    return model.fit(x.loc[keep, COLUMNS[name]], target[keep])


def predict(models, x):
    if list(x.columns) != features.FLOW or list(models) != list(COLUMNS):
        raise ValueError('Unexpected input order or models')
    out = pd.DataFrame(0., index=x.index, columns=NAMES)
    valid = x.notna().all(axis=1)
    if valid.any():
        for name, model in models.items():
            out.loc[valid, name] = model.predict(x.loc[valid, COLUMNS[name]])
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError('Nonfinite predictions')
    return out


def evaluate(x, y, pred, s, h, size, full):
    if not x.index.equals(y.index) or not x.index.equals(pred.index) or list(pred) != NAMES:
        raise ValueError('Misaligned replay')
    valid = x.notna().all(axis=1)
    scores = replay.forecast_scores(y[valid], pred[valid], h, s['delay_ms'])
    delay, stress, fee = s['delay_ms'], s['stress_ms'], s['fee_bps']
    cases = dict(main=(delay, size, fee, fee), stress=(stress, size, fee, fee))
    if full:
        cases.update(receipt=(0, size, fee, fee), large=(delay, size*10, fee, fee),
                     free=(delay, size, 0., fee), expensive=(delay, size, 5., fee),
                     spread_only=(delay, size, 0., 0.), spread_stress=(stress, size, 0., 0.),
                     spread_receipt=(0, size, 0., 0.))
    out = dict(forecast=scores)
    for k, (lag, qty, charge, gate) in cases.items():
        out[k] = {m:replay.account(y, pred[m].to_numpy(), x.spread.to_numpy(), h, lag, qty,
                                  charge, s['buffer_bps'], gate_fee=gate) for m in NAMES}
    return out


def fit_panel(root, s, budget, symbol, h, training):
    key = f'{symbol}-{h}'
    n = cutoff(s)
    days = s['days']
    x = data(root, symbol, days[:n], 'x')
    y = data(root, symbol, days[:n], 'marks')
    day_id = pd.to_datetime(x.index, unit='us').strftime('%Y-%m-%d')
    dev = []
    for i in range(s['train_days'], n+1):
        final = i == n
        mask = day_id < days[i]
        if x.index[mask].max()+(h*1000+s['stress_ms'])*1000 >= pd.Timestamp(days[i]).value//1000:
            raise ValueError('Training outcome crosses cutoff')
        models = {}
        for name in COLUMNS:
            def fit(p):
                if not training:
                    raise ValueError('Missing cached model')
                joblib.dump(train(x[mask], y[mask], h, name, s), p, compress=3)
            path = budget.attempt(phase='refit' if final else 'development', recipe=key+'-'+name,
                                  fold=i, suffix='.joblib', produce=fit)
            if path is None:
                raise ValueError('Failed fit '+key+'-'+name)
            models[name] = joblib.load(path)
        if not final:
            test = day_id == days[i]
            p = predict(models, x[test])
            dev.append(evaluate(x[test], y[test], p, s, h, s['quantities'][symbol], False))
    decision = replay.choose(dev, NAMES)
    return dict(models=models, symbol=symbol, horizon=h, decision=decision, contract=s), dev


def worker(root, training):
    s = read(root/'registration.json')['contract']
    budget = FitBudget(root/'fits', s['max_fits'])
    selections, bundles = {}, {}
    for symbol in s['quantities']:
        for h in s['horizons_s']:
            key = f'{symbol}-{h}'
            bundle, dev = fit_panel(root, s, budget, symbol, h, training)
            bundles[key] = bundle
            selections[key] = dict(decision=bundle['decision'], development=dev)
    pin(root/'selection.json', selections)
    # No held predictors used for model selection.
    def export(folder):
        folder.mkdir()
        for key, bundle in bundles.items():
            joblib.dump(bundle, folder/(key+'.joblib'), compress=3)
            x = data(root, bundle['symbol'], s['days'][cutoff(s):], 'x')
            predict(bundle['models'], x).to_parquet(folder/(key+'.parquet'))
    if training and not (root/'export').exists():
        stage_directory(root, 'export', export)
    for key, bundle in bundles.items():
        saved = joblib.load(root/'export'/(key+'.joblib'))
        x = data(root, bundle['symbol'], s['days'][cutoff(s):], 'x')
        exported = pd.read_parquet(root/'export'/(key+'.parquet'))
        for source in (saved, bundle):
            if any(source[t] != bundle[t] for t in bundle if t != 'models'):
                raise ValueError('Model metadata changed')
            pd.testing.assert_frame_equal(predict(source['models'], x), exported, check_exact=True)


def grade(root, s):
    results = {}
    for symbol, size in s['quantities'].items():
        days = s['days'][cutoff(s):]
        x = data(root, symbol, days, 'x')
        y = data(root, symbol, days, 'held')
        for h in s['horizons_s']:
            key = f'{symbol}-{h}'
            pred = pd.read_parquet(root/'export'/(key+'.parquet'))
            time = pd.to_datetime(x.index, unit='us').strftime('%Y-%m-%d')
            panel = dict(aggregate=evaluate(x, y, pred, s, h, size, True), daily={})
            for d in days:
                mask = time == d
                panel['daily'][d] = evaluate(x[mask], y[mask], pred[mask], s, h, size, False)
            panel['decision'] = read(root/'selection.json')[key]['decision']
            results[key] = panel
    return dict(panels=results, audit=read(root/'data/quality.json'))


def cli(adapter):
    parser = argparse.ArgumentParser(description=adapter.__doc__)
    parser.add_argument('action', choices=['run','fit','verify'])
    parser.add_argument('root', type=Path)
    parser.add_argument('--contract', type=Path)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--hide', type=Path, action='append', default=[])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.action == 'run':
            if not args.raw or not args.contract:
                parser.error('run requires --raw and --contract')
            temporal_run.run(read(args.contract), args.raw, args.root, adapter, args.hide)
            print(args.root/'report.json')
        else:
            adapter.worker(args.root, args.action == 'fit')


if __name__ == '__main__':
    cli(sys.modules[__name__])
