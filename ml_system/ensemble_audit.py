"""Explore small blends and check dependence on individual development folds. Read-only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import selection_audit, subsets
from .campaign.blind import digest
from .fit_budget import FitBudget, sha
from .sealed import prepared, read, task_from
from .task import score


def sensitivity(task, y, labels, sizes, forecasts, reference, alternative):
    """Keep both compositions fixed while dropping one fold at a time."""
    a, b = [np.mean([forecasts[n] for n in group], axis=0) for group in (reference, alternative)]
    fold = np.repeat(np.arange(len(sizes)), sizes)
    if len(fold) != len(y) or len(sizes) < 2 or min(sizes) < 1:
        raise ValueError('Missing development predictions')

    def gain(mask):
        diff = score(task, y[mask], b[mask], labels) - score(task, y[mask], a[mask], labels)
        return diff if task.higher else -diff

    by_fold = [gain(fold == i) for i in range(len(sizes))]
    without = [gain(fold != i) for i in range(len(sizes))]
    return {'pooled_gain': gain(slice(None)), 'fold_gains': by_fold,
            'gain_omitting_each_fold': without, 'nonpositive_when_omitted': [
                i for i, delta in enumerate(without) if delta <= 0]}


def audit(location):
    replay = selection_audit.audit(location)
    public, registration = prepared(location)
    task = task_from(registration['contract'])
    search = location / 'search'
    plan = read(search / 'plan.json')
    selection = read(search / 'selection.json')['development']
    ordered = selection['tested_equal_blend']
    folds = read(public / 'development-splits.json')
    sizes = [len(f['evaluate']) for f in folds]
    rows = np.concatenate([f['evaluate'] for f in folds])
    if len(np.unique(rows)) != len(rows):
        raise ValueError('Repeated development rows')
    target = task.target_values(pd.read_parquet(public / 'train.parquet'))
    labels = np.unique(target) if task.classification else None
    directory = search / 'attempts'
    records = [r for r in FitBudget(directory, plan['max_fits']).records() if r['phase'] == 'development']
    if digest(records) != replay['development_sha256']:
        raise ValueError('Changed development ledger')
    cache = {}
    for r in records:
        if r['recipe'] in ordered and r['status'] == 'ok':
            path = directory / r['artifact']
            if sha(path) != r['artifact_sha256']:
                raise ValueError('Changed development forecasts')
            cache[r['recipe'], r['fold']] = np.load(path, allow_pickle=False)
    forecasts = {n: np.concatenate([cache[n, i] for i in range(len(folds))]) for n in ordered}
    proposal = subsets.choose(task, target[rows], labels, sizes, forecasts, plan['options']['minimum_gain'])
    if any(v != replay['pooled_oof'][k] for k, v in proposal['singles'].items()):
        raise ValueError('Unmatched development forecasts')
    original = replay['selected']
    result = {'scope': 'development_only', 'metric': task.metric, 'split': task.split,
              'selection_sha256': replay['selection_sha256'], 'development_sha256': replay['development_sha256'],
              'original': original, 'proposal': proposal, 'folds': replay['folds'], 'comparison': None}
    if original != proposal['selected']:
        comparison = sensitivity(task, target[rows], labels, sizes, forecasts, original, proposal['selected'])
        if task.split == 'time':
            comparison['latest_window_gain'] = comparison['fold_gains'][-1]
        result['comparison'] = comparison
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('location', type=Path)
    print(json.dumps(audit(parser.parse_args().location), indent=2, allow_nan=False))
