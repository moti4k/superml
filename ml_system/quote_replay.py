"""Directional taker diagnostics. One position at a time, fixed base quantity."""
import numpy as np


def side(frame, d, h, field):
    return frame[f'{d}_{h}_{field}'].to_numpy()


def midpoint(frame, d, h):
    return (side(frame, d, h, 'bid_price')+side(frame, d, h, 'ask_price'))/2


def target(frame, d, h):
    return (midpoint(frame, d, h)-midpoint(frame, d, 0))*10000/midpoint(frame, 0, 0)


def intentions(forecast, spread, fee, buffer):
    return np.where(np.abs(forecast) > spread + 2*fee + buffer, np.sign(forecast), 0)


def account(frame, forecast, spread, h, delay, size, fee, buffer, *, gate_fee=None):
    """Both legs cross. A missing exit makes the full result unknowable."""
    action = intentions(forecast, spread, fee if gate_fee is None else gate_fee, buffer)
    def leg(side_name, horizon):
        return (side(frame, delay, horizon, side_name+'_price'),
                side(frame, delay, horizon, side_name+'_amount'))
    def choose(buy, horizon):
        return tuple(np.where(buy, ask, bid) for ask, bid in zip(leg('ask', horizon), leg('bid', horizon)))
    entry, entry_qty = choose(action > 0, 0)
    exit_price, exit_qty = choose(action < 0, h)
    signals = action != 0
    opened = signals & (entry_qty >= size)
    closed = opened & (exit_qty >= size)
    unresolved = int((opened & ~closed).sum())
    n = int(closed.sum())
    # All terms are additive in bps of the same decision-time midpoint.
    ref = midpoint(frame, 0, 0)[closed]
    f, direction = forecast[closed], action[closed]
    e, x = entry[closed], exit_price[closed]
    decision_edge = f*direction-spread[closed]
    mid_move = target(frame, 0, h)[closed]*direction
    gross = direction*(x-e)*10000/ref
    fees = fee*(x+e)/ref
    net = gross-fees
    predicted = float(decision_edge.sum())
    # Some clocks have no fresh receipt at t+h. Do not invent an attribution.
    attr = None
    if n and np.isfinite(mid_move).all():
        attr = dict(expected_after_spread=predicted, forecast_error=float((mid_move-direction*f).sum()),
                    repricing=float((gross-mid_move+spread[closed]).sum()), fees=-float(fees.sum()))
        if not np.isclose(sum(attr.values()), net.sum(), atol=1e-8):
            raise ValueError('PnL attribution failed')
    equity = np.r_[0., net.cumsum()]
    missing_entry = int((signals & ~np.isfinite(entry)).sum())
    # Insufficient *known* top depth cancels the entry. Missing data is distinct.
    complete = not (unresolved or missing_entry)
    return dict(rows=len(frame), signals=int(signals.sum()), longs=int((action > 0).sum()),
                missing_entry=missing_entry, insufficient_entry=int((signals & (entry_qty < size)).sum()),
                unpriced_exit=unresolved, closed=n, complete=complete,
                gross_bps=float(gross.sum()), fee_bps=float(fees.sum()),
                net_bps=float(net.sum()) if complete else None,
                resolved_net_per_trip_bps=float(net.mean()) if n else None,
                net_per_opportunity_bps=float(net.sum()/len(frame)) if complete else None,
                quote_pnl=float((net*ref*size/10000).sum()) if complete else None,
                drawdown_bps=float(np.max(np.maximum.accumulate(equity)-equity)) if complete else None,
                without_best_three_bps=float(np.sort(net)[:-3].sum()) if complete and n >= 3 else None,
                breakeven_one_way_bps=float(gross.sum()/np.sum((x+e)/ref)) if n and complete else None,
                resolved_attribution_bps=attr)


def forecast_scores(y, pred, h, delay):
    if not pred.index.equals(y.index) or not y.index.is_unique:
        raise ValueError("Prediction rows out of order")
    outputs = {}
    actual = target(y, 0, h)
    arrived = target(y, delay, h)
    mask = np.isfinite(actual) & np.isfinite(arrived)
    for name in pred:
        estimate = pred[name].to_numpy()
        if not np.isfinite(estimate).all():
            raise ValueError('Nonfinite predictions')
        use = mask
        if not use.any():
            raise ValueError('No common targets')
        outputs[name] = dict(rows=int(use.sum()), sse=float(((estimate[use]-actual[use])**2).sum()),
                             arrival_sse=float(((estimate[use]-arrived[use])**2).sum()))
    return outputs


def choose(dev, names):
    # Rows with missing marks cannot silently disappear from the economic test.
    mse = {k:sum(day['forecast'][k]['sse'] for day in dev) /
           sum(day['forecast'][k]['rows'] for day in dev) for k in names}
    values = {'cash': 0.}
    for k in names:
        for clock in ('main', 'stress'):
            runs = [day[clock][k] for day in dev]
            if (not all(r['complete'] for r in runs) or sum(r['net_bps'] > 0 for r in runs)*4 < 3*len(runs)
                    or sum(r['net_bps'] for r in runs) <= 0):
                break
        else:
            values[k] = sum(d['main'][k]['net_bps'] for d in dev)/sum(d['main'][k]['rows'] for d in dev)
    return dict(forecast=min(mse, key=mse.get), policy=max(values, key=values.get),
                mse=mse, eligible=values)
