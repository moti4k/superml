"""Recompute C70 comparisons from sums of squared errors per forecast origin."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np

from .origins_trial import SPEC, contract
from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import read

REPORT = SPEC.with_name('origins-c70-results.json')


def stored(value):
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    return sha256(encoded.encode()).hexdigest()


def validate(report, spec):
    design = report['design']
    keys = {c['name']+'-'+d:(c,d) for c in spec['cases'] for d in c['origins']}
    if (design['protocol'] != sha(SPEC) or set(design['panels']) != set(keys)
            or set(report['seals']) != set(keys) or len(report['panels']) != len(keys)):
        raise ValueError('Incomplete study design')
    methods = set(spec['arms']+spec['candidates']+spec['controls'])
    for row in report['panels']:
        key = row['name']+'-'+row['origin']
        if key not in keys:
            raise ValueError('Unexpected or repeated panel')
        case, origin = keys.pop(key)
        config = contract(spec, case, origin)
        freeze, receipt, choice = row['freeze'], row['receipt'], row['selection']
        reg = freeze['inputs']['registration']
        fits = receipt['fits']
        if (design['panels'][key] != dict(csv=case['csv_sha256'], contract=stored(config))
                or reg['source'] != case['csv_sha256'] or reg['contract'] != digest(config)
                or freeze['inputs']['sources'] != design['implementation']
                or stored(freeze) != report['seals'][key] or stored(receipt) != freeze['receipt_sha256']
                or stored(choice) != receipt['selection'] or receipt['replay'] != 'exact'
                or fits['attempts'] != spec['max_fits'] or fits['development']['ok'] != 27
                or fits['refit']['ok'] != 3 or row['rows'] != spec['horizon']
                or set(row['scores']) != methods or set(row['sse']) != methods):
            raise ValueError('Inconsistent forecast receipt for '+key)
        schedule = row['schedule']
        best = min(spec['arms'][:3], key=lambda arm:schedule['coverage'][arm]['mean'])
        if best != schedule['matched'] or choice['decisions']['matched'] != choice['decisions'][best]:
            raise ValueError('Invalid schedule match')
        for arm in spec['arms'][:3]:
            cv = choice['cv'][arm]
            if (cv['selected'] != choice['decisions'][arm] or cv['oof_rows'] != 3*spec['horizon']
                    or set(cv['pooled_oof']) != set(spec['candidates'])):
                raise ValueError('Incomplete CV')
        for method, total in row['sse'].items():
            if (not np.isfinite(total) or total < 0
                    or not np.isclose(np.sqrt(total/row['rows']), row['scores'][method], rtol=1e-12, atol=0)):
                raise ValueError('Inconsistent loss for '+key)
        for arm, members in choice['decisions'].items():
            if len(members) == 1 and row['sse'][arm] != row['sse'][members[0]]:
                raise ValueError('Single decision loss mismatch')
        if row['sse']['matched'] != row['sse'][best]:
            raise ValueError('Matching decision loss mismatch')


def compare(rows, spec):
    n = len(rows)
    sample = np.random.default_rng(spec['seed']).integers(n, size=(spec['resamples'],n))
    mse = {m:np.array([r['sse'][m]/r['rows'] for r in rows]) for m in rows[0]['sse']}
    rmse = {m:float(np.sqrt(v.mean())) for m,v in mse.items()}
    reference = min(rmse[k] for k in spec['controls'])
    skill = {m:1-rmse[m]/reference for m in spec['arms']}
    gaps, contrasts = {}, {}
    for a in spec['arms']:
        estimates = []
        for r in rows:
            schedule = r['schedule']['matched'] if a == 'matched' else a
            cv = r['selection']['cv'][schedule]
            estimates.append(cv['pooled_oof'][cv['single']] if len(cv['selected']) == 1
                             else cv['equal_blend_oof'])
        gaps[a] = float(np.mean(np.abs(np.sqrt(mse[a])-estimates)))
    for a,b in spec['primary']+spec['secondary']:
        vals = np.sqrt(mse[b][sample].mean(axis=1))-np.sqrt(mse[a][sample].mean(axis=1))
        tolerance = np.isclose(mse[a],mse[b],rtol=1e-12,atol=0.)
        wins = int(((mse[a]<mse[b]) & ~tolerance).sum())
        ties = int(tolerance.sum())
        contrasts[a+'-'+b] = dict(gain=rmse[b]-rmse[a], interval=np.quantile(vals,[.025,.975]).tolist(),
                                   wins=wins, ties=ties, losses=n-wins-ties)
    return dict(rmse=rmse, skill=skill, contrasts=contrasts, mean_absolute_cv_error=gaps)


def summarize(report):
    spec = read(SPEC)
    validate(report, spec)
    panels = report['panels']
    by_source = {case['name']:compare([p for p in panels if p['name']==case['name']], spec)
                 for case in spec['cases']}
    gates = {}
    for a,b in spec['primary']:
        k = a+'-'+b
        bounds = [v['contrasts'][k]['interval'] for v in by_source.values()]
        gates[k] = sum(lo>0 for lo,_ in bounds)>=2 and all(hi>=0 for _,hi in bounds)
    return dict(gates=gates, datasets=by_source, matched=Counter(r['schedule']['matched'] for r in panels),
                fits=sum(r['receipt']['fits']['attempts'] for r in panels),
                fit_process_seconds=sum(r['freeze']['fit_process_seconds'] for r in panels))


if __name__ == '__main__':
    print(json.dumps(summarize(read(REPORT)), indent=2))
