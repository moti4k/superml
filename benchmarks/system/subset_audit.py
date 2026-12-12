"""Verify C67 against C66 and measure how much each fold drives the selected change."""

import json
import math

from ml_system.fit_budget import sha
from ml_system.sealed import read
from . import subset_trial as trial


def pooled(metric, values, counts):
    if metric not in ('rmse', 'rmsle', 'accuracy'):
        raise ValueError('This metric requires raw predictions')
    power = 1 if metric == 'accuracy' else 2
    return (sum(v**power * n for v, n in zip(values, counts, strict=True)) / sum(counts))**(1 / power)


def diagnose(row, reference):
    choice = row['choice']
    candidate = choice['decision']
    audit = reference['audit']
    higher = reference['grade']['higher_is_better']
    direction = 1 if higher else -1
    metric = row['metric']
    if (metric != reference['grade']['metric'] or row['before'] != reference['grade']['metric_value']
            or direction*(row['after'] - row['before']) != row['gain']
            or choice['original'] != audit['selected'] or candidate['singles'] != audit['pooled_oof']
            or any(choice[k] != audit[k] for k in ('selection_sha256', 'development_sha256'))
            or row['receipt']['sources'] != trial.sources()):
        raise ValueError('Broken reference link')
    folds = audit['folds']
    counts = [f['rows'] for f in folds]
    original = [f['selected_score'] for f in folds]
    anchor = candidate['anchor']
    best = candidate['singles'][anchor]
    selected = [anchor]
    values = [f['scores'][anchor] for f in folds]
    for pair in candidate['trials']:
        forecasts = [f['scores'][anchor] + direction * gain
                     for f, gain in zip(folds, pair['gains'], strict=True)]
        if not math.isclose(pooled(metric, forecasts, counts), pair['pooled'], abs_tol=1e-12):
            raise ValueError('Incorrect fold aggregation')
        delta = direction * (pair['pooled'] - candidate['singles'][anchor])
        eligible = delta > read(trial.SPEC)['margin'] and sum(g > 0 for g in pair['gains']) > len(folds)//2
        if eligible != pair['eligible'] or delta != pair['gain']:
            raise ValueError('Incorrect blend gate')
        if eligible and direction * (pair['pooled'] - best) > 0:
            best, values, selected = pair['pooled'], forecasts, pair['names']
    if candidate['selected'] != selected or best != candidate['pooled']:
        raise ValueError('Inconsistent winner')
    if selected == choice['original']:
        if row['gain'] != 0 or row['receipt']['forecasts'] != reference['grade']['sealed']['predictions_sha256']:
            raise ValueError('Unchanged recipe altered the forecast')
        return None
    def gain(skip=None):
        indices = [i for i in range(len(folds)) if i != skip]
        def metric_value(scores):
            return pooled(metric, [scores[i] for i in indices], [counts[i] for i in indices])
        return direction * (metric_value(values) - metric_value(original))
    return dict(pooled_gain=gain(), fold_gains=[direction*(a-b) for a, b in zip(values, original)],
                gain_omitting_each_fold=[gain(i) for i in range(len(folds))],
                held_gain=row['gain'], held_interval=row['interval'])


def audit():
    if (sha(trial.ORIGINAL) != read(trial.SPEC)['reference']
            or sha(trial.REPORT) != '0868098162dd03ce3b0aac2cbe4580b0ea1f1e3dbd069841dbc44f2b3c4d1e13'):
        raise ValueError('Archived measurements changed')
    report = read(trial.REPORT)
    if trial.summarize(report['results']) != report['summary']:
        raise ValueError('Invalid summary')
    refs = {r['panel']: r['arms']['registered'] for r in read(trial.ORIGINAL)['results']}
    changed = {}
    for row in report['results']:
        evidence = diagnose(row, refs[row['panel']])
        if evidence:
            changed[row['panel']] = evidence
    return dict(summary=report['summary'], sensitivity=changed)


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, allow_nan=False))
