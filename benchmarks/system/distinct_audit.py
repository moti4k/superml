"""Reconcile C66 first-fold comparisons, selection paths, held grades and budgets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system import sealed, selection_audit, task, workflow
from ml_system.campaign.blind import digest
from ml_system.fit_budget import FitBudget, sha
from ml_system.runner import paired_interval
from ml_system.sealed import check_sealed, prepared, read, task_from
from ml_system.sealed_search import implementation_sha256
from . import distinct_trial as trial

REPORT = trial.ROOT / 'distinct-c66-results.json'


def verify_arm(folder, contract, mask_count):
    location = folder / 'run'
    public, registration = prepared(location)
    if registration['contract'] != contract or read(folder / 'contract.json') != contract:
        raise ValueError('Trial contract changed')
    receipt = check_sealed(location, registration)
    result = read(location / 'result.json')
    grade = result['evaluation']
    plan = read(location / 'search/plan.json')
    replay = selection_audit.audit(location)
    options = contract['search']
    budget = receipt['fit_budget']
    records = FitBudget(location / 'search/attempts', options['max_fits']).records()
    screen = {r['recipe']: r['artifact_sha256'] for r in records
              if r['phase'] == 'development' and r['fold'] == 0 and r['status'] == 'ok'}
    if (set(screen) != set(options['candidates']) or plan['candidates'] != options['candidates']
            or budget['development']['ok'] != len(screen) + 2 * len(replay['pooled_oof'])
            or budget['attempts'] != budget['development']['ok'] + budget['refit']['ok']
            or budget['max_fits'] != options['max_fits'] or budget['attempts'] > options['max_fits']
            or receipt != grade['sealed'] or receipt['recipes'] != replay['selected']
            or result['export']['checks'] != {'selected': 'exact', 'baseline': 'exact'}
            or result['export']['receipt_sha256'] != sha(location / 'sealed/receipt.json')
            or grade['grader_sha256'] != sha(Path(sealed.__file__))
            or grade['evaluator_sha256'] != sha(Path(task.__file__))
            or result['workflow_sha256'] != sha(Path(workflow.__file__))
            or result['inputs']['contract_sha256'] != digest(contract)
            or result['inputs']['source_sha256'] != registration['source_sha256']
            or result['inputs']['research_index_sha256'] != sha(location / workflow.RESEARCH_INDEX)
            or not result['isolation']['filesystem_and_network_denials_probed']
            or result['isolation']['additional_held_denials_probed'] != mask_count):
        raise ValueError(f'Invalid trial receipt at {folder.name}')
    truth = location / 'private/targets.parquet'
    if not sha(truth) == grade['targets_sha256'] == registration['targets_sha256']:
        raise ValueError('Held labels changed')
    table = pd.read_parquet(truth)
    task_info = task_from(contract)
    labels = np.asarray(receipt['class_order']) if task_info.classification else None
    predicted = {}
    for role, suffix in [('metric_value', ''), ('baseline_metric_value', '-baseline')]:
        frame = pd.read_parquet(location / 'sealed' / f'predictions{suffix}.parquet')
        pred = frame.to_numpy() if task_info.classification else frame.iloc[:, 0].to_numpy()
        if (not frame.index.equals(table.index)
                or task.score(task_info, table.target.to_numpy(), pred, labels) != grade[role]):
            raise ValueError('Inconsistent held grade')
        predicted[role] = pred
    return {'grade': grade, 'audit': replay, 'screen_sha256': screen, 'contract_sha256': digest(contract),
            'source_sha256': registration['source_sha256'], 'splits_sha256': registration['development_splits_sha256'],
            'index_sha256': result['inputs']['research_index_sha256'], 'versions': plan['versions'],
            'export': result['export'], 'isolation': result['isolation'], 'seconds': result['phase_wall_seconds']}, table, predicted['metric_value']


def matched(reference, candidate):
    for field in ('source_sha256', 'splits_sha256', 'screen_sha256', 'index_sha256', 'versions'):
        if reference[field] != candidate[field]:
            raise ValueError(f'Inconsistent {field}')
    for field in ('targets_sha256', 'population_sha256', 'metric', 'higher_is_better', 'baseline_metric_value'):
        if reference['grade'][field] != candidate['grade'][field]:
            raise ValueError(f'Inconsistent {field}')
    decision = candidate['audit']['distinct_forecasts']
    if set(reference['audit']['pooled_oof']) != set(decision['ordinary_finalists']):
        raise ValueError('Comparator did not run ordinary finalists')
    if set(candidate['audit']['pooled_oof']) != set(decision['retained']):
        raise ValueError('Adaptive finalist list changed')


def compare(root, spec, case, year, seed, key, mask_count):
    arms, forecasts = {}, {}
    truth = None
    info = task_from(case)
    for arm in spec['arms']:
        folder = root / 'runs' / f'{key}-{arm}'
        obj, table, pred = verify_arm(folder, trial.contract(spec, case, year, seed, arm), mask_count)
        if truth is not None and not truth.equals(table):
            raise ValueError('Different evaluation rows')
        truth = table
        arms[arm], forecasts[arm] = obj, pred
    b, a = spec['arms']
    matched(arms[b], arms[a])
    classes = arms[b]['grade']['sealed']['class_order']
    if classes != arms[a]['grade']['sealed']['class_order']:
        raise ValueError('Class order differs')
    direction = 1 if info.higher else -1
    identical = np.array_equal(forecasts[a], forecasts[b])
    interval = [0., 0.] if identical else paired_interval(
        info, truth.target.to_numpy(), forecasts[a], forecasts[b], np.asarray(classes) if info.classification else None,
        truth.unit.to_numpy(), seed, trials=1000)
    return {'panel': key, 'name': info.name, 'seed': seed, 'year': year, 'units': int(truth.unit.nunique()),
            'arms': arms, 'identical': identical, 'paired_95_interval': interval,
            'gain': direction * (arms[a]['grade']['metric_value'] - arms[b]['grade']['metric_value'])}


def summarize(spec, rows):
    registry = {key: (case, year, seed) for case, year, seed, key in trial.panels(spec)}
    if {r['panel'] for r in rows} != set(registry) or len(rows) != len(registry):
        raise ValueError('Missing or duplicated panels')
    b, a = spec['arms']
    for row in rows:
        case, year, seed = registry[row['panel']]
        info = task_from(case)
        if (row['name'], row['year'], row['seed']) != (info.name, year, seed) or set(row['arms']) != set(spec['arms']):
            raise ValueError('Panel changed')
        arms = row['arms']
        matched(arms[b], arms[a])
        for arm, result in arms.items():
            if digest(trial.contract(spec, case, year, seed, arm)) != result['contract_sha256']:
                raise ValueError('Policy contract changed')
        gap = (arms[a]['grade']['metric_value'] - arms[b]['grade']['metric_value']) * (1 if info.higher else -1)
        if gap != row['gain'] or (row['identical'] and (gap != 0 or row['paired_95_interval'] != [0., 0.])):
            raise ValueError('Inconsistent gain')
    confirmed = [case['name'] for case in spec['cases']
                 if all((r['paired_95_interval'] or [0])[0] > 0 for r in rows if r['name'] == case['name'])]
    safe = all(r['paired_95_interval'] and r['paired_95_interval'][1] >= 0 for r in rows)
    costs = {}
    for arm in spec['arms']:
        results = [r['arms'][arm] for r in rows]
        costs[arm] = {'fits': sum(r['grade']['sealed']['fit_budget']['attempts'] for r in results),
                      'fit_seconds': sum(r['seconds']['fit'] for r in results)}
    return {'confirmed': confirmed, 'passed': safe and len(confirmed) >= 2, 'costs': costs,
            'changed_finalists': sum(bool(r['arms'][a]['audit']['distinct_forecasts']['discarded']) for r in rows),
            'changed_predictions': sum(not r['identical'] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args()
    spec = read(trial.SPEC)
    hashes = {'protocol': sha(trial.SPEC), 'trial': sha(Path(trial.__file__)), 'audit': sha(Path(__file__)),
              'selection_audit': sha(Path(selection_audit.__file__)), 'workflow': sha(Path(workflow.__file__)),
              'implementation': implementation_sha256()}
    if args.replay:
        root = args.replay.resolve()
        panels = list(trial.panels(spec))
        denied = len(panels) * len(spec['arms']) + len({(c['name'], y) for c, y, _, _ in panels}) - 1
        design = read(root / 'design.json')
        if any(design[k] != hashes[k] for k in ('trial', 'workflow', 'implementation')):
            raise ValueError('Original trial code required')
        for key, value in design['contracts'].items():
            if sha(root / 'runs' / key / 'contract.json') != value:
                raise ValueError('Contract changed after freezing')
        rows = [compare(root, spec, *panel, denied) for panel in panels]
        summary = summarize(spec, rows)
        trial.freeze(root / 'report.json', {'hashes': hashes, 'design_sha256': sha(root / 'design.json'),
                                           'summary': summary, 'results': rows})
    else:
        report = read(REPORT)
        summary = summarize(spec, report['results'])
        if summary != report['summary'] or hashes != report['hashes']:
            raise ValueError('Archived report or implementation changed')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
