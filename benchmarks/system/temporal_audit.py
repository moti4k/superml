"""Independent score checks and paired uncertainty for the timestamped SuperML trials."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system.fit_budget import sha, FitBudget
from ml_system.campaign.blind import digest
from ml_system.sealed import read
from ml_system.temporal_run import files_at, pin

HERE = Path(__file__).parent
OUTPUT = HERE/'temporal-results.json'
REFERENCE = '676d530a3f28171433930c2e5b6e031041507f447ee91764cd2a222cc6ae58df'


def paired(base, candidate, n=None):
    """Resample entire paired units. RMSE pools sums of squares before taking roots."""
    b, c = np.array(base), np.array(candidate)
    if b.shape != c.shape or b.ndim != 1 or not np.isfinite(b+c).all():
        raise ValueError('Missing paired outcomes')
    rng = np.random.default_rng(763)
    def loss(a, idx):
        if n is None:
            return a[idx].mean(axis=-1)
        return np.sqrt(a[idx].sum(axis=-1)/np.asarray(n)[idx].sum(axis=-1))
    idx = np.arange(len(b))
    draws = []
    for _ in range(40):
        ids = rng.integers(len(b),size=(100,len(b)))
        draws.extend(loss(b,ids)-loss(c,ids))
    return dict(control=float(loss(b,idx)), candidate=float(loss(c,idx)), gain=float(loss(b,idx)-loss(c,idx)),
                interval=np.quantile(draws,[.025,.975]).tolist(), units=len(b), wins=int(((c<b) & ~np.isclose(c,b,rtol=1e-12,atol=1e-14)).sum()))


def check(root):
    plan = read(root/'registration.json')
    result = read(root/'report.json')
    frozen = result['freeze']
    if (frozen != read(root/'freeze.json') or frozen['registration'] != sha(root/'registration.json')
            or sha(root/'selection.json') != frozen['selection'] or frozen['exports'] != files_at(root/'export')
            or digest(FitBudget(root/'fits',plan['contract']['max_fits']).records()) != frozen['ledger']
            or plan['prepared'] != files_at(root/'data')
            or any(sha(HERE.parents[1]/'ml_system'/k) != v for k,v in plan['implementation'].items())):
        raise ValueError('Temporal trial mismatch')
    return result, dict(inputs=plan['sources'], contract=plan['contract'], code=plan['implementation'],
                        versions=plan['versions'], isolation=plan['isolation'], fits=frozen['budget'],
                        exports=frozen['exports'], report=sha(root/'report.json'), fit_seconds=frozen['fit_seconds'])


def series(root, competition, pilot):
    result, info = check(root)
    scores, errors = {}, {}
    for g, report in result['panels'].items():
        if pilot:
            frame = pd.read_parquet(root/'data'/(g+'.parquet'))
            y = pd.read_parquet(root/'data/private'/(g+'.parquet')).loc[frame.id].values
            records = frame.history
            period = info['contract']['groups'][g]['period']
        else:
            frame = pd.read_parquet(root/'data'/(g+'.parquet'))
            y = np.load(root/'data/private'/(g+'.npy'),allow_pickle=False)
            records, period = frame.series, 24
        scales = np.array([np.mean(np.abs(np.diff(v))) if period==1 else
                           sum(abs(b-a) for a,b in zip(v,v[period:]))/(len(v)-period) for v in records])
        denom = np.tile(scales,len(y)//len(frame))
        with np.load(root/'export'/(g+'.npz'),allow_pickle=False) as mat:
            if pilot:
                np.testing.assert_array_equal(mat['ids'],frame.id)
            estimates = {k:mat[k] for k in report['mase']}
        if pilot or g == 'Hourly':
            estimates['submission118'] = competition.loc[frame.id].values[:, :y.shape[1]]
        values = {k:np.average(np.abs(v-y),axis=1)/denom for k,v in estimates.items()}
        for k,mase in report['mase'].items():
            np.testing.assert_allclose(values[k].mean(), mase, rtol=1e-10)
        values['selected'] = values[report['decision']['selected']]
        errors[g] = {k:v.tolist() for k,v in values.items()}
        pairs = [('period','selected'),('period','direct'),('direct','pair')] if pilot else [
            ('day','selected'),('local','week'),('average','selected')]
        if 'submission118' in values:
            pairs.append(('submission118','selected'))
        def blocks(v):
            return v if 'submission118' in values else v.reshape(-1,len(frame)).mean(axis=1)
        scores[g] = dict(series=len(frame), windows=len(y)//len(frame), decision=report['decision'],
                         mase={k:float(v.mean()) for k,v in values.items()},
                         gains={a+'-to-'+b:paired(blocks(values[a]),blocks(values[b])) for a,b in pairs})
    if not pilot:
        def ett(k):
            return np.mean([np.mean(np.array(errors[g][k]).reshape(-1,7),axis=1) for g in ('ETTh1','ETTh2')],axis=0)
        info['ett_paired'] = paired(ett('day'),ett('selected'))
    return dict(receipt=info, panels=scores), errors


def quote_contrasts(report, cross, risk):
    daily = [(v if cross else v['forecast']) for v in report['daily'].values()]
    pairs = [('base','own'),('own','cross')] if cross else [('queue','flow'),('tree','delayed')]
    if not risk:
        pairs += [('price','queue')]
    pairs.append(('base' if cross else 'zero',report['decision']['selected' if cross else 'forecast']))
    out = {}
    for a,b in pairs:
        field = 'n' if cross else 'rows'
        if any(t[a][field] != t[b][field] for t in daily):
            raise ValueError('Unpaired forecast coverage')
        out[a+'-to-'+b] = paired([t[a]['sse'] for t in daily],[t[b]['sse'] for t in daily],
                                 [t[a][field] for t in daily])
    return out


def audit_costs(root, key, report, spec, cross):
    """Direct cashflow check for matched low-hurdle actions including fees on both legs."""
    sym, task = key.split('-')
    horizon = 2 if cross else int(task)
    days = spec['days'][spec['train_days']+spec['development_days']:]
    marks = pd.concat([pd.read_parquet(root/'data/private'/f'{d}-{sym}-marks.parquet') for d in days])
    preds = pd.read_parquet(root/'export'/(key+'.parquet'))
    if not marks.index.equals(preds.index):
        raise ValueError('Misaligned fills')
    mid = (marks['0_0_ask_price']+marks['0_0_bid_price'])/2
    spread = (marks['0_0_ask_price']-marks['0_0_bid_price'])*10000/mid
    qty = spec['quantities'][sym]
    results = {}
    for d,tag in [(spec['delay_ms'],'spread_only'),(spec['stress_ms'],'spread_stress')]:
        arms = report['economics']['gross_'+str(d)] if cross else report['aggregate'][tag]
        at = str(d)+'_0_'
        then = str(d)+'_'+str(horizon)+'_'
        for name,v in arms.items():
            action = preds[name]
            buy = action > 0
            signal = action.abs() > (spread+spec['buffer_bps'])
            def choose(t, long, field):
                short = 'ask' if long == 'bid' else 'bid'
                return marks[t+long+'_'+field].where(buy, marks[t+short+'_'+field])
            start = choose(at,'ask','price')
            end = choose(then,'bid','price')
            entered = signal & (choose(at,'ask','amount') >= qty)
            done = entered & (choose(then,'bid','amount') >= qty)
            if (v['closed'] != done.sum() or v['signals'] != signal.sum()
                    or v['unpriced_exit'] != (entered & ~done).sum()):
                raise ValueError('Unmatched action count')
            gross = ((end-start).where(buy,start-end)*10000/mid)[done]
            net = gross-((start+end)*spec['fee_bps']/mid)[done]
            np.testing.assert_allclose(v['gross_bps'],gross.sum(),atol=1e-8)
            if cross:
                probe = report['economics']['probe_'+str(d)][name]
                if probe['complete']:
                    np.testing.assert_allclose(probe['net_bps'],net.sum(),atol=1e-8)
            results.setdefault(name,{})[str(d)] = dict(signals=v['signals'],closed=v['closed'],
                missing_exits=v['unpriced_exit'],missing_entry=v['missing_entry'],rejected=v['insufficient_entry'],
                resolved_mean_bps=float(gross.mean()) if len(net) else None,
                resolved_net_mean_bps=float(net.mean()) if len(net) else None,
                break_even=v['breakeven_one_way_bps'],complete=v['complete'],
                quote_net=float((net*mid[done]*qty/10000).sum()) if v['complete'] else None)
    return results


def markets(root, cross):
    result, info = check(root)
    scores = {}
    for key,p in result['panels'].items():
        risk = key.endswith('risk')
        stats = p['aggregate'] if cross else p['aggregate']['forecast']
        field = 'n' if cross else 'rows'
        summary = dict(decision=p['decision'], gains=quote_contrasts(p,cross,risk),
                       rmse={k:float(np.sqrt(v['sse']/v[field])) for k,v in stats.items()},
                       rows=next(iter(stats.values()))[field],daily=p['daily'] if cross else
                       {d:v['forecast'] for d,v in p['daily'].items()})
        if not risk:
            summary['cost_audit'] = audit_costs(root,key,p,info['contract'],cross)
            summary['main'] = p['economics']['main_50'] if cross else p['aggregate']['main']
        scores[key] = summary
    return dict(receipt=info,panels=scores,quality=result['audit'])


def build(runs, reference):
    if sha(reference) != REFERENCE:
        raise ValueError('Check original submission 118')
    submission = pd.read_csv(reference,index_col=0)
    if submission.shape != (100000,48) or not submission.index.is_unique:
        raise ValueError('Reference coverage mismatch')
    c77,e77 = series(runs[1],submission,True)
    c78,e78 = series(runs[2],submission,False)
    np.testing.assert_allclose(e77['Hourly']['submission118'],e78['Hourly']['submission118'])
    losses = json.dumps(dict(C77=e77,C78=e78),allow_nan=False,sort_keys=True,separators=(',',':')).encode()
    report = dict(C76=markets(runs[0],False), C77=c77, C78=c78, C79=markets(runs[3],True),
                  reference=REFERENCE, evaluator=sha(Path(__file__)))
    return report, losses


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path,nargs=4)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args = parser.parse_args()
    report,losses = build(args.runs,args.reference)
    archive = args.output.with_suffix('.errors.json.gz')
    if not archive.exists():
        archive.write_bytes(gzip.compress(losses,mtime=0))
    if gzip.decompress(archive.read_bytes()) != losses:
        raise ValueError('Per-unit errors changed')
    report['errors'] = sha(archive)
    pin(args.output,report)
    print(sha(args.output))
