"""Calendar-aligned validation for a single daily series. No held outcomes are inputs."""

import numpy as np
import pandas as pd

from .campaign.blind import digest


LAGS = (35, 42, 49, 56, 364, 371)
SCHEDULES = ('recent', 'season', 'spread')
ARMS = (*SCHEDULES, 'matched')


def validate(contract):
    horizon, gap, count = (contract[k] for k in ('horizon','gap','train_rows'))
    if (any(type(n) is not int for n in (horizon, gap, count)) or gap < 0 or horizon < 1
            or horizon + gap > min(LAGS) or count < 56):
        raise ValueError('Insufficient feature delay or invalid daily window')
    if contract['mode'] not in ('evaluate','forecast') or contract['metric'] != 'rmse':
        raise ValueError('Use evaluate or forecast mode and RMSE')
    if contract['output_policy'] not in ARMS:
        raise ValueError('Unknown output policy')
    when = pd.Timestamp(contract['origin'])
    if when.strftime('%Y-%m-%d') != contract['origin']:
        raise ValueError('Require a calendar date YYYY-MM-DD')
    if set(contract['offset_days']) != set(SCHEDULES):
        raise ValueError('Expected three validation schedules')
    for offsets in contract['offset_days'].values():
        if (len(offsets) != 3 or any(type(v) is not int for v in offsets)
                or offsets[-1] < horizon+gap or any(a-b < horizon for a,b in zip(offsets, offsets[1:]))):
            raise ValueError('Invalid or overlapping validation windows')
    if (type(contract['max_fits']) is not int or contract['max_fits'] < 30 or
            len(contract['candidates']) != 3 or len(set(contract['candidates'])) != 3 or
            not np.isfinite(contract['minimum_gain']) or contract['minimum_gain'] < 0):
        raise ValueError('Require three recipes, a finite margin and at least 30 fits')


def series(frame):
    dates = pd.DatetimeIndex(pd.to_datetime(frame['date'], format='%Y-%m-%d'))
    values = frame['value'].to_numpy(dtype=float)
    if (dates.hasnans or dates.tz is not None or not dates.equals(dates.normalize()) or not len(dates)
            or dates.has_duplicates or not dates.is_monotonic_increasing or not np.isfinite(values).all()):
        raise ValueError('Expected sorted unique daily observations and finite values')
    return pd.Series(values, index=dates, name='value')


def features(history, dates):
    """Offsets are calendar days, including across absent observations and leap days."""
    data = pd.DataFrame(dict(weekday=dates.weekday, workingday=(dates.weekday < 5).astype(int),
                             month=dates.month, day=dates.day), index=dates)
    for lag in LAGS:
        data['lag'+str(lag)] = history.reindex(dates - pd.Timedelta(days=lag)).to_numpy()
    rolling = history.rolling('28D', min_periods=21)
    end = dates - pd.Timedelta(days=35)
    data['mean28'] = rolling.mean().reindex(end).to_numpy()
    data['std28'] = rolling.std().reindex(end).to_numpy()
    return data


def window(history, when, spec):
    past = history.loc[history.index < when - pd.Timedelta(days=spec['gap'])]
    train = past.index[-spec['train_rows']:]
    future = pd.date_range(when, periods=spec['horizon'], freq='D')
    if len(train) != spec['train_rows'] or train[0] - past.index[0] < pd.Timedelta(days=max(LAGS)):
        raise ValueError('Insufficient history for requested window and seasonal features')
    if future[-1] - pd.Timedelta(days=min(LAGS)) >= when - pd.Timedelta(days=spec['gap']):
        raise ValueError('Forecast depends on unavailable values')
    x = features(past, train.append(future))
    return x.loc[train], past.loc[train].to_numpy(), x.loc[future]


def distance(development, target, cuts):
    result = {}
    for key in ('month', 'weekday', 'lag35'):
        def distribution(frame):
            x = frame[key]
            if key == 'lag35':
                x = pd.Series(np.where(x.isna(), -1, np.searchsorted(cuts, x)))
            return x.value_counts(normalize=True)
        p, q = distribution(development), distribution(target)
        result[key] = float(p.sub(q, fill_value=0.).abs().sum()/2)
    result['mean'] = float(np.mean(list(result.values())))
    return result


def make(history, spec):
    validate(spec)
    origin = pd.Timestamp(spec['origin'])
    if history.index.max() >= origin - pd.Timedelta(days=spec['gap']):
        raise ValueError('Unexpected label in forecast gap or horizon')
    final = window(history, origin, spec)
    cuts = final[0].lag35.dropna().quantile([.25,.5,.75]).to_numpy()
    if not np.isfinite(cuts).all():
        raise ValueError('Cannot estimate historical levels')
    blocks, coverage, splits = {}, {}, {}
    def stamp(x, test):
        fit_dates, evaluate = x.index, test.index
        return dict(start=str(fit_dates[0].date()), end=str(fit_dates[-1].date()),
                    validation=str(evaluate[0].date()), last=str(evaluate[-1].date()),
                    fit_rows=len(x), rows=len(test), missing_lag35=int(test.lag35.isna().sum()),
                    fit_dates_sha256=digest(fit_dates.strftime('%Y-%m-%d').tolist()),
                    evaluation_dates_sha256=digest(evaluate.strftime('%Y-%m-%d').tolist()))
    for arm in SCHEDULES:
        blocks[arm], splits[arm] = [], []
        for days in spec['offset_days'][arm]:
            x, y, test = window(history, origin-pd.Timedelta(days=days), spec)
            truth = history.reindex(test.index).to_numpy()
            if not np.isfinite(truth).all():
                raise ValueError('Incomplete historical validation block at ' + str(test.index[0]))
            blocks[arm].append((x, y, test, truth))
            splits[arm].append(stamp(x, test))
        coverage[arm] = distance(pd.concat([b[2] for b in blocks[arm]]), final[2], cuts)
    matched = min(SCHEDULES, key=lambda a: coverage[a]['mean'])
    return blocks, final, dict(splits=splits, refit=stamp(final[0], final[2]), coverage=coverage,
                               lag35_cuts=cuts.tolist(), matched=matched)
