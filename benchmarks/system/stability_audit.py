"""Reproduce the scores and paired intervals from anonymous unit-level loss sums."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system import stability
from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import read
from . import stability_trial as trial

REPORT = trial.SPEC.with_name('stability-c68-results.json')
LOSSES = trial.SPEC.with_name('stability-c68-losses.json.gz')
EXPECTED = '935cd76aa8226f2c0e22ef756a89ba3e66edfe39d97bafcd16bdfd3f912095a1'


def collect(folder, result, seed, trials):
    truth = folder / 'private/targets.parquet'
    if sha(truth) != result['control']['targets_sha256']:
        raise ValueError('Different target population')
    table = pd.read_parquet(truth)
    _, units = np.unique(table.unit.to_numpy(), return_inverse=True)
    cols = [np.bincount(units)]
    labels = result['control']['sealed']['class_order']
    if labels is not None:
        if len(labels) != 2 or not table.target.isin(labels).all():
            raise ValueError('Expected binary classification')
        # Check the grader's single-class exclusion without storing label counts.
        positive = np.bincount(units, weights=(table.target == labels[1]).to_numpy())
        idx = np.random.default_rng(seed).integers(len(positive), size=(trials, len(positive)))
        pos = positive[idx].sum(axis=1)
        if np.any((pos == 0) | (pos == cols[0][idx].sum(axis=1))):
            raise ValueError('This archive requires all bootstrap samples to be eligible')
    for arm in stability.ARMS:
        path = folder / 'comparison' / (arm+'.parquet')
        if sha(path) != result['receipt']['exports'][arm]['prediction_sha256']:
            raise ValueError('Different predictions')
        pred = pd.read_parquet(path)
        if not pred.index.equals(table.index):
            raise ValueError('Prediction order changed')
        if labels is not None:
            p = pred[['probability_'+str(v) for v in labels]].to_numpy()
            eps = np.finfo(p.dtype).eps
            actual = p[np.arange(len(table)), (table.target == labels[1]).to_numpy().astype(int)]
            loss = -np.log(np.clip(actual, eps, 1-eps))
        else:
            loss = (pred.iloc[:, 0].to_numpy() - table.target.to_numpy())**2
        cols.append(np.bincount(units, weights=loss))
    return np.column_stack(cols).tolist()


def regrade(data, metric, seed, trials):
    rows = np.asarray(data, dtype=float)
    if (metric not in ('rmse','log_loss') or rows.ndim != 2 or len(rows) < 2
            or rows.shape[1] != 4 or not np.isfinite(rows).all()
            or np.any(rows < 0) or np.any(rows[:, 0] < 1) or np.any(rows[:, 0] % 1)):
        raise ValueError('Invalid sufficient statistics')
    def values(totals):
        mean = totals[..., -3:] / totals[..., :1]
        return np.sqrt(mean) if metric == 'rmse' else mean
    pooled = values(rows.sum(axis=0))
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, trials, 50):
        idx = rng.integers(len(rows), size=(min(trials-start, 50), len(rows)))
        draws.append(rows[idx].sum(axis=1))
    totals = np.concatenate(draws)
    scores = values(totals)
    pairs = {}
    for a,b in [(2,0), (2,1), (1,0)]:
        name = stability.ARMS[a]+'-'+stability.ARMS[b]
        pairs[name] = dict(gain=float(pooled[b]-pooled[a]),
                           interval=np.quantile(scores[:, b]-scores[:, a], [.025,.975]).tolist())
    return dict(zip(stability.ARMS, pooled)), pairs


def summarize(spec, report, losses):
    rows = report['results']
    expected = list(trial.panels(spec))
    keys = {k for *_,k in expected}
    design = report['design']
    if (keys != set(rows) or keys != set(losses) or keys != set(design['jobs'])
            or design['protocol'] != sha(trial.SPEC) or design['script'] != sha(Path(trial.__file__))
            or design['implementation'] != stability.sources()):
        raise ValueError('Panel coverage or design changed')
    time, fits = 0., 0
    for case, year, seed, key in expected:
        r = rows[key]
        control, choice = r['control'], r['choices']
        inputs = r['freeze']['inputs']
        budget = r['receipt']['budget']
        contract = trial.contract(spec, case, year, seed)
        options = contract['search']
        if (inputs['contract_sha256'] != digest(contract) or inputs['source_sha256'] != design['jobs'][key][1]
                or r['freeze']['isolation'] != 'macos' or r['freeze']['probed'] != 21
                or control['metric'] != case['task']['metric'] or control['higher_is_better']
                or control['metric_value'] != r['scores']['incumbent']
                or choice['arms']['incumbent'] != control['sealed']['recipes']
                or (choice['arms'],choice['reasons']) != stability.decide(choice['audit'])
                or choice['audit']['selection_sha256'] != control['sealed']['selection_sha256']
                or budget['original'] != control['sealed']['fit_budget']
                or budget['attempts'] != budget['original']['attempts']+budget['additional']['attempts']
                or budget['attempts'] != options['max_fits'] or budget['original']['development']['ok'] != 9
                or set(budget['models']) != set(options['candidates'])
                or len(losses[key]) != r['units'] or sum(p[0] for p in losses[key]) != control['held_rows']):
            raise ValueError('Inconsistent comparison: ' + key)
        scores, pairs = regrade(losses[key], control['metric'], seed, spec['resamples'])
        for arm in stability.ARMS:
            if not np.isclose(scores[arm], r['scores'][arm], atol=1e-11, rtol=0):
                raise ValueError('Inconsistent held metric: ' + key)
        if set(pairs) != set(r['contrasts']):
            raise ValueError('Missing contrast')
        for name, pair in pairs.items():
            saved = r['contrasts'][name]
            if not np.allclose([saved['gain'], *saved['interval']], [pair['gain'], *pair['interval']],
                               atol=1e-11, rtol=0):
                raise ValueError('Incorrect paired interval or gain: ' + key)
        fits += budget['attempts']
        time += r['freeze']['fit_process_seconds']
    comparisons = {}
    for contrast in rows[expected[0][-1]]['contrasts']:
        values = [r['contrasts'][contrast] for r in rows.values()]
        comparisons[contrast] = dict(wins=sum(x['gain']>0 for x in values), losses=sum(x['gain']<0 for x in values),
                                     ties=sum(x['gain']==0 for x in values))
    required = ['-'.join(spec[k]) for k in ('primary','secondary')]
    qualified = [case for case in spec['cases'] if all(
        rows[key]['contrasts'][pair]['interval'][0]>0
        for item,_,_,key in expected if item == case for pair in required)]
    safe = all(row['contrasts'][p]['interval'][1] >= 0 for row in rows.values() for p in required)
    return dict(attempts=fits, panels=len(rows), fit_process_seconds=time, comparisons=comparisons,
                qualified=[c['name'] for c in qualified], passed=safe and len({c['family'] for c in qualified}) >= 2)


def audit(root=None):
    if sha(REPORT) != EXPECTED:
        raise ValueError('Changed C68 report')
    if LOSSES.exists() and sha(LOSSES) != 'fd1d20b6e534ac24350850ffa2a3623521e3af50bdd33eb3368f5a7b4f4f3740':
        raise ValueError('Changed C68 loss archive')
    report = read(REPORT)
    if root is not None:
        if sha(root/'report.json') != EXPECTED or sha(root/'frozen.json') != report['frozen_sha256']:
            raise ValueError('Original C68 freeze required')
        spec = read(trial.SPEC)
        data = {key:collect(root/'runs'/key/'run', report['results'][key], seed, spec['resamples'])
                for _, _, seed, key in trial.panels(spec)}
        summary = summarize(read(trial.SPEC), report, data)
        if not LOSSES.exists():
            LOSSES.write_bytes(gzip.compress(json.dumps(data, separators=(',',':')).encode(), mtime=0))
        if data != json.loads(gzip.decompress(LOSSES.read_bytes())):
            raise ValueError('Archived statistics differ from raw losses')
        return summary
    return summarize(read(trial.SPEC), report, json.loads(gzip.decompress(LOSSES.read_bytes())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path)
    print(json.dumps(audit(parser.parse_args().replay), indent=2))
