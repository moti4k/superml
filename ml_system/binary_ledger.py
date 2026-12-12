"""Reconcile a historical binary buy-and-hold ledger. No order placement or fill inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fit_budget import sha

FIELDS = {'market','id','side','decision_us','close_us','outcome_us','fill_us','p_yes','mid_yes',
          'yes_won','ask','requested','filled','price','fee','net_cash'}


def audit(frame):
    """One row per opportunity, partial executions combined at VWAP, settlement pays 0 or 1."""
    d = frame.copy()
    if set(d) != FIELDS or d.empty:
        raise ValueError('Provide the full opportunity ledger')
    if (d.id.duplicated().any() or d[['id','market']].isna().any().any()
            or not d.side.isin(['yes','no']).all()):
        raise ValueError('Unknown side or duplicate or missing identity')
    numeric = sorted(FIELDS-{'market','id','side','price','fill_us'})
    if not np.isfinite(d[numeric].to_numpy(dtype=float)).all():
        raise ValueError('Incomplete settlement or cash ledger')
    groups = d.groupby('market')
    if (groups[['outcome_us','close_us','yes_won']].nunique().gt(1).any().any()
            or not d.yes_won.isin([0,1]).all() or (d.decision_us >= d.close_us).any()
            or (d.outcome_us < d.close_us).any()):
        raise ValueError('Inconsistent settlement or late decision')
    for col in ('decision_us','close_us','outcome_us','fill_us'):
        v = d[col].dropna()
        if (v <= 0).any() or (v % 1 != 0).any():
            raise ValueError('Require integer UTC microseconds')
    active = d.filled > 0
    q = d.filled
    if ((q < 0).any() or (q > d.requested).any() or (d.fee < 0).any()
            or not d.price.notna().equals(active) or not d.fill_us.notna().equals(active)
            or (d.fill_us < d.decision_us).any() or (d.fill_us >= d.close_us).any()
            or not all(d[k].dropna().between(0,1).all() for k in ('price','p_yes','mid_yes','ask'))):
        raise ValueError('Invalid quantity, probability, timing or price')
    probability = d.p_yes.where(d.side=='yes', 1-d.p_yes)
    outcome = d.yes_won.where(d.side=='yes', 1-d.yes_won)
    expected = q*(probability-d.ask)
    slippage = q*(d.ask-d.price.fillna(0))
    forecast = q*(outcome-probability)
    pnl = expected+slippage+forecast-d.fee
    if not np.allclose(pnl,d.net_cash,atol=1e-7,rtol=0.):
        raise ValueError('Cash ledger does not reconcile to fill and settlement')
    by_market = pnl.groupby(d.market).sum().sort_values(ascending=False)
    signed = q.where(d.side=='yes',-q).groupby(d.market).sum()
    days = pd.to_datetime(d.decision_us,unit='us',utc=True).dt.date
    return dict(opportunities=len(d), markets=len(by_market), days=int(days.nunique()),
                requested=int((d.requested>0).sum()), executed=int(active.sum()),
                partial=int((active & (q<d.requested)).sum()), unfilled=int(((d.requested>0)&~active).sum()),
                unmatched_units=float(signed.abs().sum()), total_units=float(q.sum()),
                brier=float(np.square(d.p_yes-d.yes_won).mean()),
                market_brier=float(np.square(d.mid_yes-d.yes_won).mean()),
                filled_brier=float(np.average(np.square(d.p_yes-d.yes_won),weights=q)) if active.any() else None,
                expected_at_ask=float(expected.sum()), execution_difference=float(slippage.sum()),
                forecast_error=float(forecast.sum()), fees=float(d.fee.sum()), net_cash=float(pnl.sum()),
                net_per_observed_decision_day=float(pnl.sum()/days.nunique()),
                without_best_three_markets=float(by_market.iloc[3:].sum()) if len(by_market)>3 else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    path = parser.parse_args().csv
    print(json.dumps(dict(input=sha(path), code=sha(Path(__file__)),
                          result=audit(pd.read_csv(path,dtype={'id':str,'market':str}))),allow_nan=False,indent=2))
