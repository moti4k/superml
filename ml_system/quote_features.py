"""One-symbol L1 features on the receipt clock. Times are integer UTC microseconds."""
from datetime import date
import math

import numpy as np
import pandas as pd

SECOND = 1_000_000
BOOK = ['bid_price', 'ask_price', 'bid_amount', 'ask_amount']
CLOCKS = ['timestamp', 'local_timestamp']
PRICE = ['spread', 'age', 'ret1', 'ret5', 'ret15', 'ret60']
QUEUE = PRICE + ['imbalance', 'log_depth', 'imbalance1', 'imbalance5', 'imbalance15']
FLOW = QUEUE + ['ofi1', 'ofi5', 'ofi15', 'ofi60']


def validate(s):
    keys = {'venue', 'quantities', 'days', 'train_days', 'development_days', 'horizons_s',
            'step_s', 'max_age_ms', 'delay_ms', 'stress_ms', 'fee_bps', 'buffer_bps', 'seed', 'max_fits'}
    if set(s) != keys:
        raise ValueError('Wrong quote contract fields')
    for k in keys - {'days', 'quantities', 'venue', 'horizons_s', 'fee_bps', 'buffer_bps'}:
        if type(s[k]) is not int or s[k] <= 0:
            raise ValueError(k)
    dates = [date.fromisoformat(d).isoformat() for d in s['days']]
    if dates != s['days'] or dates != sorted(set(dates)) or len(dates) <= s['train_days'] + s['development_days']:
        raise ValueError('Need ordered, disjoint train, development and held days')
    if not s['quantities'] or not all(k.isascii() and k.isalnum() for k in s['quantities']):
        raise ValueError('Expected simple instrument IDs')
    if not s['venue'] or not all(type(v) in (float, int) and math.isfinite(v) and v > 0
                                 for v in [*s['quantities'].values(), s['fee_bps'], s['buffer_bps']]):
        raise ValueError('Invalid venue, size or costs')
    h = s['horizons_s']
    if (not h or len(set(h)) != len(h) or any(type(v) is not int or v < 1 for v in h)
            or s['stress_ms'] <= s['delay_ms'] or max(h)*1000+s['stress_ms'] >= s['step_s']*1000
            or s['step_s'] > 3600 or s['development_days'] < 2):
        raise ValueError('Require positive horizons, separate folds and nonoverlapping positions')


def check(q):
    if (q.empty or not all(pd.api.types.is_integer_dtype(q[k]) and q[k].is_monotonic_increasing for k in CLOCKS)
            or not np.isfinite(q[BOOK+CLOCKS].to_numpy()).all() or (q[BOOK] <= 0).any().any()
            or (q.bid_price >= q.ask_price).any() or (q.timestamp > q.local_timestamp).any()):
        raise ValueError('Invalid, crossed or out-of-order book or clocks')


def event_flow(bid, ask, b, a):
    """Signed additions at best quotes, including price changes (Cont et al.)."""
    return ((bid[1:] >= bid[:-1])*b[1:] - (bid[1:] <= bid[:-1])*b[:-1]
            - (ask[1:] <= ask[:-1])*a[1:] + (ask[1:] >= ask[:-1])*a[:-1])


def features(q, at, max_age_ms):
    check(q)
    r = q.local_timestamp.to_numpy()
    bid, ask, b, a = (q[k].to_numpy(dtype=float) for k in BOOK)
    mid = (bid+ask)/2
    depth = a+b
    imb = (b-a)/depth
    # Ties retain file order. All updates at the cutoff are available.
    i = r.searchsorted(at, 'right')-1
    age = (at-r[i])/1000.
    valid = (i >= 0) & (age <= max_age_ms) & ((at-q.timestamp.to_numpy()[i]) <= 1000*max_age_ms)
    data = dict(spread=10000*(ask[i]-bid[i])/mid[i], age=age,
                imbalance=imb[i], log_depth=np.log(depth[i]))
    flow = np.r_[0., np.cumsum(event_flow(bid, ask, b, a))]
    for seconds in (1, 5, 15, 60):
        start = at-seconds*SECOND
        j = r.searchsorted(start, 'right')-1
        # The opening capture can miss the first lag. Never backfill from a future quote.
        valid &= (j >= 0) & (start-r[j] <= max_age_ms*1000)
        data['ret'+str(seconds)] = 10000*(mid[i]/mid[j]-1)
        if seconds < 60:
            data['imbalance'+str(seconds)] = imb[j]
        data['ofi'+str(seconds)] = np.arcsinh((flow[i]-flow[j])/depth[i])
    return pd.DataFrame(data, index=pd.Index(at, name='decision_us'))[FLOW].where(valid[:, None].repeat(len(FLOW), 1))


def snapshot(q, clock, at, max_age_ms):
    t = q[clock].to_numpy()
    i = t.searchsorted(at, 'right')-1
    ok = (i >= 0) & (at-t[i] <= 1000*max_age_ms)
    book = q[BOOK].to_numpy(dtype=float)[i]
    book[~ok] = np.nan
    return book


def outcomes(q, at, spec):
    # The zero-delay diagnostic sees only received quotes. Both simulated
    # delays use the exchange book prevailing at arrival, never the next tick.
    data = {}
    for d in (0, spec['delay_ms'], spec['stress_ms']):
        for h in [0, *spec['horizons_s']]:
            values = snapshot(q, 'timestamp' if d else 'local_timestamp',
                              at + 1000*d + SECOND*h, spec['max_age_ms'])
            for k, col in enumerate(BOOK):
                data[f'{d}_{h}_{col}'] = values[:, k]
    return pd.DataFrame(data, index=pd.Index(at, name='decision_us'))


def day(path, symbol, date_key, spec):
    q = pd.read_csv(path, usecols=BOOK+CLOCKS+['exchange','symbol'])
    start = pd.Timestamp(date_key, tz='UTC').value//1000
    end = start+86400*SECOND
    if (not q.symbol.eq(symbol).all() or not q.exchange.eq(spec['venue']).all()
            or not q.local_timestamp.between(start, end-1).all()):
        raise ValueError('Wrong day, venue or symbol')
    at = np.arange(start+60*SECOND, end-spec['stress_ms']*1000-max(spec['horizons_s'])*SECOND,
                   spec['step_s']*SECOND, dtype='int64')
    x = features(q, at, spec['max_age_ms'])
    y = outcomes(q, at, spec)
    audit = dict(updates=len(q), duplicate_receipts=int(q.local_timestamp.duplicated().sum()),
                 scheduled=len(x), eligible=int(x.notna().all(axis=1).sum()),
                 lag_ms_p99=float((q.local_timestamp-q.timestamp).quantile(.99)/1000),
                 longest_gap_ms=float(q.local_timestamp.diff().max()/1000))
    return x, y, audit
