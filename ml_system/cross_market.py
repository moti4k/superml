"""Cross-book and lagged-risk ablations on strictly aligned receipt clocks."""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import quotes, quote_features as f, quote_replay as r
from .fit_budget import FitBudget
from .sealed import read, stage_directory
from .temporal_run import pin

MODULE = 'ml_system.cross_market'
CODE = [__file__, f.__file__, r.__file__, quotes.__file__]
filenames = quotes.filenames
RISKS = ['rv1', 'rv5', 'rv15']


def validate(s):
    f.validate(s)
    if len(s['quantities']) != 2 or s['step_s'] != 12 or s['horizons_s'] != [2]:
        raise ValueError('This protocol needs two assets, a 12 s grid and a 2 s horizon')


def realized(mid):
    """Past and forward root sum of squared log returns. Never cross a missing interval."""
    if len(mid) < 80 or not (np.diff(mid.index) == 12*f.SECOND).all():
        raise ValueError('Expected a complete 12-second grid for one session')
    sq = np.square(np.log(mid).diff()*10000)
    past = pd.DataFrame({'rv'+str(w):np.sqrt(sq.rolling(5*w).sum()/w) for w in (1,5,15)})
    return past, past.rv1.shift(-5)


def prepare(s, raw, path):
    path.mkdir()
    (path/'private').mkdir(mode=0o700)
    quality = {}
    for symbol in s['quantities']:
        for i, d in enumerate(s['days']):
            key = f'{d}-{symbol}'
            x, y, quality[key] = f.day(raw/(key+'.csv.gz'), symbol, d, s)
            risk, y['future'] = realized(pd.Series(r.midpoint(y, 0, 0), index=y.index))
            x.join(risk, validate='one_to_one').to_parquet(path/(key+'.parquet'))
            where = path if i < quotes.cutoff(s) else path/'private'
            y.to_parquet(where/(key+'-marks.parquet'))
    pin(path/'quality.json', quality)


def aligned(own, other):
    if not own.index.equals(other.index) or not own.index.is_unique:
        raise ValueError('Never shift across mismatched decision clocks')
    return pd.concat([own, other.add_prefix('peer_')], axis=1)


def views(target):
    own = f.FLOW + (RISKS if target == 'risk' else [])
    result = {} if target == 'risk' else dict(price=f.PRICE, queue=f.QUEUE)
    return dict(**result, own=own, cross=own+['peer_'+k for k in own])


def eligible(x, task):
    ok = x[views(task)['cross']].notna().all(axis=1)
    if task == 'risk':
        ok &= x.index % (60*f.SECOND) == 0
    return ok


def labels(y, task):
    return y.future.to_numpy() if task == 'risk' else r.target(y, 0, 2)


def predict(bundle, x):
    task = bundle['task']
    valid = eligible(x, task)
    p = pd.DataFrame(0., index=x.index, columns=['base', *views(task)])
    if not valid.any():
        return p
    if task == 'risk':
        p.loc[valid,'base'] = x.loc[valid,'rv1']
    for name, cols in views(task).items():
        values = bundle['models'][name].predict(x.loc[valid,cols])
        p.loc[valid,name] = np.maximum(0.,values) if task == 'risk' else values
    if not np.isfinite(p.values).all():
        raise ValueError('Nonfinite forecasts')
    return p


def losses(task, x, y, p):
    if not p.index.equals(y.index) or not x.index.equals(y.index):
        raise ValueError('Inconsistent forecast timestamps')
    v = labels(y, task)
    ok = eligible(x, task).to_numpy() & np.isfinite(v)
    if not ok.any():
        raise ValueError('No paired observations')
    return {k:dict(n=int(ok.sum()), sse=float(np.sum((p[k].values[ok]-v[ok])**2))) for k in p}


def worker(root, training):
    s = read(root/'registration.json')['contract']
    budget = FitBudget(root/'fits', s['max_fits'])
    n = quotes.cutoff(s)
    days = s['days']
    dev = days[:n]
    names = list(s['quantities'])
    choices, bundles = {}, {}
    for symbol, peer in zip(names, reversed(names)):
        x = aligned(quotes.data(root,symbol,dev,'x'),quotes.data(root,peer,dev,'x'))
        y = quotes.data(root,symbol,dev,'marks')
        if not x.index.equals(y.index):
            raise ValueError('Misaligned targets')
        for task in ('move', 'risk'):
            key = symbol+'-'+task
            truth = labels(y,task)
            for phase,stop in [('development',s['train_days']),('refit',n)]:
                split = pd.Timestamp(days[stop]).value//1000
                keep = (x.index < split) & eligible(x,task) & np.isfinite(truth)
                if x.index[keep].max()+60*f.SECOND >= split:
                    raise ValueError('Unmatured outcomes at the cutoff')
                models = {}
                for name, columns in views(task).items():
                    def fit(path):
                        if not training:
                            raise ValueError('Missing model')
                        model = HistGradientBoostingRegressor(max_iter=65,max_leaf_nodes=15,min_samples_leaf=100,
                                l2_regularization=10.,learning_rate=.075,early_stopping=False,random_state=s['seed'])
                        model.fit(x.loc[keep,columns],truth[keep])
                        joblib.dump(model,path,compress=3)
                    path = budget.attempt(phase=phase,recipe=key+'-'+name,fold=stop,suffix='.joblib',produce=fit)
                    if path is None:
                        raise ValueError('Fit failed: '+key+'-'+name)
                    models[name] = joblib.load(path)
                bundle = dict(models=models, task=task, symbol=symbol, peer=peer)
                if phase == 'development':
                    mask = x.index >= split
                    p = predict(bundle,x[mask])
                    stats = losses(task,x[mask],y[mask],p)
                    choices[key] = dict(selected=min(stats,key=lambda k:stats[k]['sse']), development=stats)
                else:
                    bundles[key] = dict(**bundle,selected=choices[key]['selected'])
    pin(root/'selection.json',choices)
    def contexts(b):
        return aligned(*(quotes.data(root,b[k],days[n:],'x') for k in ('symbol','peer')))
    def export(folder):
        folder.mkdir()
        for key,b in bundles.items():
            joblib.dump(b,folder/(key+'.joblib'),compress=3)
            predict(b,contexts(b)).to_parquet(folder/(key+'.parquet'))
    if training and not (root/'export').exists():
        stage_directory(root,'export',export)
    for key,b in bundles.items():
        exported = pd.read_parquet(root/'export'/(key+'.parquet'))
        x = contexts(b)
        for obj in [b,joblib.load(root/'export'/(key+'.joblib'))]:
            if obj['selected'] != choices[key]['selected']:
                raise ValueError('Changed decision')
            pd.testing.assert_frame_equal(predict(obj,x),exported,check_exact=True)


def grade(root, s):
    days = s['days'][quotes.cutoff(s):]
    choices = read(root/'selection.json')
    names = list(s['quantities'])
    panels = {}
    for symbol,peer in zip(names,reversed(names)):
        x = aligned(quotes.data(root,symbol,days,'x'),quotes.data(root,peer,days,'x'))
        y = quotes.data(root,symbol,days,'held')
        time = pd.to_datetime(y.index,unit='us').strftime('%Y-%m-%d')
        for task in ('move','risk'):
            key = symbol+'-'+task
            p = pd.read_parquet(root/'export'/(key+'.parquet'))
            bars = {}
            for d in days:
                mask = time==d
                bars[d] = losses(task,x[mask],y[mask],p[mask])
            result = dict(decision=choices[key],daily=bars,aggregate=losses(task,x,y,p))
            if task == 'move':
                cases = {}
                fee = s['fee_bps']
                for scenario,charge,gate in [('main',fee,fee),('probe',fee,0.),('gross',0.,0.)]:
                    for delay in (s['delay_ms'],s['stress_ms']):
                        cases[f'{scenario}_{delay}'] = {
                            k:r.account(y,p[k].to_numpy(),x.spread.to_numpy(),2,delay,s['quantities'][symbol],
                                        charge,s['buffer_bps'],gate_fee=gate) for k in p}
                result['economics'] = cases
            panels[key] = result
    return dict(panels=panels,audit=read(root/'data/quality.json'))


if __name__ == '__main__':
    quotes.cli(sys.modules[__name__])
