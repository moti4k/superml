"""Forecast from an earlier trusted local run and new history, without labels or orders."""
import argparse
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import hourly, panel, quote_features as f, quotes, cross_market
from .fit_budget import sha
from .sealed import read


def history(bundle, path):
    groups = panel.load(path)
    steps = bundle.get('cfg', {}).get('lookback', hourly.L)
    if any(len(x) < steps for x in groups.values()):
        raise ValueError(f'Provide at least {steps} consecutive steps')
    x = np.stack([v[-steps:] for v in groups.values()])
    pred = (panel if 'cfg' in bundle else hourly).forecast(bundle, x)
    return pd.DataFrame(pred,index=pd.Index(groups,name='id'),
                        columns=[f't+{i+1}' for i in range(pred.shape[1])])


def received(path, symbol, s, cutoff, risk):
    frame = pd.read_csv(path, usecols=f.BOOK+f.CLOCKS+['exchange','symbol'])
    if not pd.api.types.is_integer_dtype(frame.local_timestamp):
        raise ValueError('Quote receipt timestamps must use integer microseconds')
    q = frame[frame.local_timestamp <= cutoff]
    if (q.empty or not q.exchange.eq(s['venue']).all() or not q.symbol.eq(symbol).all()
            or q.local_timestamp.min()//(86400*f.SECOND) != cutoff//(86400*f.SECOND)):
        raise ValueError('Supply one session on the requested date, symbol and venue')
    if not risk:
        return f.features(q,np.array([cutoff]),s['max_age_ms'])
    if cutoff % (60*f.SECOND):
        raise ValueError('Risk forecasts require an exact UTC minute')
    grid = cutoff - np.arange(75,-1,-1)*12*f.SECOND
    x = f.features(q, grid[-1:],s['max_age_ms'])
    quotes_now = f.snapshot(q,'local_timestamp',grid,s['max_age_ms'])
    mid = pd.Series(quotes_now[:, :2].mean(axis=1),index=grid)
    # This function uses a trailing window only, without future outcomes.
    sq = np.square(np.log(mid).diff()*10000)
    for w in (1,5,15):
        x['rv'+str(w)] = np.sqrt(sq.iloc[-5*w:].sum(min_count=5*w)/w)
    return x


def market(bundle, path, peer, s, cutoff):
    start_us = cutoff % (86400*f.SECOND)
    risk = bundle.get('task') == 'risk'
    if (start_us < (960 if risk else 60)*f.SECOND
            or (start_us-60*f.SECOND) % (s['step_s']*f.SECOND)
            or start_us+max(s['horizons_s'])*f.SECOND+s['stress_ms']*1000 >= 86400*f.SECOND):
        raise ValueError('Timestamp outside trained decision grid')
    x = received(path,bundle['symbol'],s,cutoff,risk)
    if 'peer' in bundle:
        if not peer:
            raise ValueError('Supply the corresponding peer history')
        x = cross_market.aligned(x,received(peer,bundle['peer'],s,cutoff,risk))
        ok = bool(cross_market.eligible(x,bundle['task']).iloc[0])
        value = cross_market.predict(bundle,x)[bundle['selected']].iat[0]
    else:
        if peer or s != bundle['contract']:
            raise ValueError('Mismatched single-book input')
        ok = not x.isna().any().any()
        value = quotes.predict(bundle['models'],x)[bundle['decision']['forecast']].iat[0]
    return pd.DataFrame([dict(decision_us=cutoff,symbol=bundle['symbol'],eligible=ok,
                              target='realized_risk' if risk else 'midpoint_change',
                              horizon_s=bundle.get('horizon',60 if risk else 2),
                              forecast_bps=value if ok else None)])


def apply(root, name, source, *, peer=None, cutoff=None):
    if not re.fullmatch('[a-zA-Z0-9-]+',name):
        raise ValueError('Invalid export name')
    freeze = read(root/'freeze.json')
    file = name+'.joblib'
    path = root/'export'/file
    if (sha(root/'registration.json') != freeze['registration']
            or file not in freeze['exports'] or sha(path) != freeze['exports'][file]):
        raise ValueError('Changed run or model')
    reg = read(root/'registration.json')
    for key,v in reg['implementation'].items():
        if sha(Path(__file__).parent/key) != v:
            raise ValueError('Restore the original code snapshot')
    # Joblib is executable. Checksums check accidental drift, not untrusted input.
    bundle = joblib.load(path)
    with threadpool_limits(limits=1):
        if 'symbol' in bundle:
            if type(cutoff) is not int:
                raise ValueError('Supply --cutoff-us in UTC microseconds')
            return market(bundle,source,peer,reg['contract'],cutoff)
        if peer or cutoff is not None:
            raise ValueError('Use the default series interface')
        return history(bundle,source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trusted_run',type=Path)
    parser.add_argument('name')
    parser.add_argument('history',type=Path)
    parser.add_argument('--peer',type=Path)
    parser.add_argument('--cutoff-us',type=int)
    args = parser.parse_args()
    print(apply(args.trusted_run,args.name,args.history,peer=args.peer,cutoff=args.cutoff_us).to_csv(index=False),end='')
