"""Reproduce a sealed CSV selection using only saved development forecasts."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .campaign.blind import digest
from .fit_budget import FitBudget, sha
from .runner import select_policy
from .screening import POLICY as DISTINCT, distinct
from .sealed import prepared, read, task_from
from .sealed_search import implementation_sha256
from .task import score


def audit(location):
    public, registration = prepared(location)
    search = location / 'search'
    plan = read(search / 'plan.json')
    selection = read(search / 'selection.json')
    frozen = read(search / 'seal.json')
    splits = read(public / 'development-splits.json')
    if ('development' not in selection or plan['registration_sha256'] != digest(registration)
            or plan['implementation_sha256'] != implementation_sha256()
            or plan['splits_sha256'] != digest(splits)
            or sha(search / 'plan.json') != frozen['plan_sha256']
            or sha(search / 'selection.json') != frozen['selection_sha256']):
        raise ValueError('Expected an intact registered CSV selection with pooled development scores')
    task = task_from(registration['contract'])
    train = pd.read_parquet(public / 'train.parquet')
    y = task.target_values(train)
    labels = np.unique(y) if task.classification else None
    folds = [(np.array(item['fit']), np.array(item['evaluate'])) for item in splits]
    directory = search / 'attempts'
    records = FitBudget(directory, plan['max_fits']).records()
    if len(records) > plan['max_fits']:
        raise ValueError('Fit cap exceeded')
    cache = {}
    for row in records:
        if row['phase'] != 'development' or row['status'] == 'started':
            continue
        key = row['recipe'], row['fold']
        if key in cache or key[0] not in plan['candidates'] or key[1] not in range(len(folds)):
            raise ValueError('Unexpected development record')
        cache[key] = None
        if row['status'] != 'ok':
            if row['status'] != 'failed':
                raise ValueError('Unknown attempt status')
            continue
        path = directory / row['artifact']
        if path.resolve().parent != directory.resolve() or sha(path) != row['artifact_sha256']:
            raise ValueError('Development predictions changed')
        values = np.load(path, allow_pickle=False)
        if len(values) != len(folds[key[1]][1]):
            raise ValueError('Incomplete prediction coverage')
        cache[key] = values
    options = plan['options']
    selector = distinct if options['policy'] == DISTINCT else select_policy
    replay = selector(plan['candidates'], lambda name, fold: cache[name, fold], folds,
                      task, y, labels, options['finalists'], options['minimum_gain'])
    stored = selection['development']
    if (replay != {k: v for k, v in stored.items() if k != 'paired_screen'}
            or replay['selected'] != selection['frozen_holdout_recipes']):
        raise ValueError('Cannot reproduce the frozen model selection')
    rows = []
    for i, (fit, evaluate) in enumerate(folds):
        forecasts = {name: cache[name, i] for name in replay['pooled_oof']}
        scores = {name: score(task, y[evaluate], pred, labels) for name, pred in forecasts.items()}
        selected = np.mean([forecasts[name] for name in replay['selected']], axis=0)
        row = {'fold': i, 'fit_rows': len(fit), 'rows': len(evaluate), 'scores': scores,
               'selected_score': score(task, y[evaluate], selected, labels),
               'best_singles': [name for name, value in scores.items()
                                if value == (max if task.higher else min)(scores.values())]}
        if task.time:
            dates = train[task.time]
            row['window'] = [str(dates.iloc[evaluate].min()), str(dates.iloc[evaluate].max())]
        rows.append(row)
    pairs = []
    for a, b in combinations(sorted(replay['pooled_oof']), 2):
        gains = [(row['scores'][a] - row['scores'][b]) * (1 if task.higher else -1) for row in rows]
        left, right = (np.concatenate([cache[key, i] for i in range(len(rows))]) for key in (a, b))
        difference = np.abs(left - right)
        pairs.append({'a': a, 'b': b, 'gains': gains, 'sign_change': min(gains) < 0 < max(gains),
                      'mean_absolute_difference': float(difference.mean()),
                      'max_absolute_difference': float(difference.max()),
                      'identical_predictions': np.array_equal(left, right)})
    return {'selection_sha256': frozen['selection_sha256'], 'development_sha256': digest(
                [row for row in records if row['phase'] == 'development']),
            **({'distinct_forecasts': replay['distinct_forecasts']} if 'distinct_forecasts' in replay else {}),
            'metric': task.metric, 'selected': replay['selected'], 'pooled_oof': replay['pooled_oof'],
            'folds': rows, 'pairs': pairs}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('location', type=Path)
    print(json.dumps(audit(parser.parse_args().location), indent=2, allow_nan=False))
