"""Replay frozen offline planning decisions through the independently graded CSV workflow."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.runner import paired_interval
from ml_system.sealed import prepare, prepared, read, write
from ml_system.workflow import command, sandbox_command

from .run import normalize_text_group
from .sealed_replay import assert_isolation
from .skill_choice import COLUMNS, PROTOCOL, TASKS, prompts, register


def decode_votes(packet, votes):
    logits = defaultdict(lambda: defaultdict(list))
    for row, vote in zip(prompts(packet), votes, strict=True):
        if (any(row[key] != vote[key] for key in ('case', 'arm', 'order'))
                or sha256(row['prompt'].encode()).hexdigest() != vote['prompt_sha256']):
            raise ValueError('Prompt, rotation or arm changed')
        for recipe, value in zip(row['order'], vote['logits'], strict=True):
            if not isfinite(value):
                raise ValueError('Non-finite score')
            logits[row['case'], row['arm']][recipe].append(value)
    decisions = {}
    for (name, arm), scores in logits.items():
        means = {recipe: mean(values) for recipe, values in scores.items()}
        selected = min(means, key=lambda recipe: (-means[recipe], recipe))
        decisions.setdefault(name, {})[arm] = {'selected': selected, 'mean_logits': means}
    return decisions


def freeze(directory):
    packet = register()
    if digest(packet) != digest(read(directory / 'registration.json')):
        raise ValueError('Planning inputs changed')
    votes = directory / 'votes.jsonl'
    header, *rows = [json.loads(line) for line in votes.read_text().splitlines()]
    if (header['prompts_sha256'] != sha(directory / 'prompts.json')
            or header['model_files']['model.safetensors'] != packet['weights_sha256']
            or header['script_sha256'] != sha(Path(__file__).with_name('skill_logits.py'))):
        raise ValueError('Planning receipts changed')
    decisions = decode_votes(packet, rows)
    return {'registration_sha256': digest(packet), 'votes_sha256': sha(votes), 'decisions': decisions,
            'sources': {name: case['suggestions'] for name, case in packet['cases'].items()},
            'skills_sha256': {name: sha256(text.encode()).hexdigest() for name, text in packet['skills'].items()}}


def dataset(case, path):
    if sha(path) != case['sha256']:
        raise ValueError('Unexpected source archive')
    name = case['name']
    with ZipFile(path) as archive:
        if name == 'vehicles':
            frame = pd.read_csv(archive.open('car.data'), names=[*COLUMNS, 'target'])
        elif name == 'comments':
            files = sorted(key for key in archive.namelist() if key.startswith('Youtube') and key.endswith('.csv'))
            frame = pd.concat([pd.read_csv(archive.open(key), usecols=['CONTENT', 'CLASS']) for key in files],
                              ignore_index=True).rename(columns={'CONTENT': 'text', 'CLASS': 'target'})
            frame['group'] = 'msg:' + normalize_text_group(frame['text'])
        else:
            frame = pd.read_csv(archive.open('energydata_complete.csv'), usecols=['date', 'Appliances'],
                                parse_dates=['date'])
    if len(frame) != case['rows'] or frame.isna().any().any():
        raise ValueError('Unexpected data coverage')
    if name == 'energy':
        if not frame.date.diff().dropna().eq(pd.Timedelta(minutes=10)).all():
            raise ValueError('Unexpected observation spacing')
        hourly = frame.set_index('date').Appliances.resample('h')
        values = hourly.sum()[hourly.count() == 6]
        dates = values.index
        frame = pd.DataFrame({'target': values.to_numpy(), 'day': dates.date, 'hour': dates.hour,
                              'weekday': dates.weekday, 'month': dates.month,
                              'workingday': (dates.weekday < 5).astype(int)})
    return frame


def pin(path, value):
    if path.exists():
        if digest(read(path)) != digest(value):
            raise ValueError(f'Cannot resume with different inputs at {path}')
    else:
        write(path, value)


def setup(spec, frozen, data, root):
    jobs = {}
    sources = []
    for case in spec['cases']:
        name = case['name']
        source = data / (case['id'] + '.zip')
        csv = root / (name + '.csv')
        sources.extend((source, csv))
        contents = dataset(case, source).to_csv(index=False, lineterminator='\n').encode()
        if not csv.exists():
            csv.write_bytes(contents)
        if csv.read_bytes() != contents:
            raise ValueError('Prepared CSV changed')
        for seed in spec['seeds']:
            for arm in spec['arms']:
                location = root / f'{name}-{seed}-{arm}'
                options = {**spec['search'], 'seed': seed, 'policy': 'neutral'}
                if arm != 'neutral':
                    choice = frozen['decisions'][name][arm]['selected']
                    options.update(policy='registered', candidates=['text_word' if TASKS[name].text else 'linear_onehot', choice])
                contract = {'task': asdict(TASKS[name]), 'search': options, 'choice_sha256': digest(frozen)}
                if not location.exists():
                    prepare(contract, csv, location)
                _, receipt = prepared(location)
                if receipt['contract_sha256'] != digest(contract) or receipt['source_sha256'] != sha(csv):
                    raise ValueError('Foreign contract or data')
                jobs[name, seed, arm] = location
    return jobs, sources


def train(location, jobs, sources):
    denied = [*sources, location / 'private', *(other for other in jobs.values() if other != location)]
    prefix = sandbox_command(denied)
    assert_isolation(prefix, [*sources, location / 'private/targets.parquet',
                              *(other / 'public/train.parquet' for other in jobs.values() if other != location)])
    elapsed = command(('-m', 'ml_system.sealed', 'fit', location), prefix=prefix)
    verification = location / 'export.json'
    if not verification.exists():
        command(('-m', 'ml_system.sealed', 'verify-export', location, '--out', verification), prefix=prefix)
    export = read(verification)
    if (export['receipt_sha256'] != sha(location / 'sealed/receipt.json')
            or export['checks'] != {'selected': 'exact', 'baseline': 'exact'}):
        raise ValueError('Export verification failed')
    if not (location / 'timing.json').exists():
        write(location / 'timing.json', {'fit_seconds': elapsed})
    print('sealed', location.name, flush=True)


def evaluate(location):
    output = location / 'grade.json'
    if not output.exists():
        command(('-m', 'ml_system.sealed', 'grade', location, '--out', output), capture=True)
    report = read(output)
    _, registration = prepared(location)
    plan = read(location / 'search/plan.json')
    receipt = report['sealed']
    if (receipt != read(location / 'sealed/receipt.json')
            or receipt['predictions_sha256'] != sha(location / 'sealed/predictions.parquet')
            or report['targets_sha256'] != sha(location / 'private/targets.parquet')
            or receipt['plan_sha256'] != sha(location / 'search/plan.json')
            or receipt['registration_sha256'] != digest(registration)):
        raise ValueError('Mismatched grade and experiment')
    budget = receipt['fit_budget']
    if (budget['development']['ok'] != 6 or budget['attempts'] > 8
            or budget['attempts'] != 6 + budget['refit']['ok']):
        raise ValueError('Incomplete fit panel')
    return {**report, **read(location / 'timing.json'), 'export': read(location / 'export.json'),
            'candidates': plan['candidates'], 'implementation_sha256': plan['implementation_sha256'],
            'versions': plan['versions'], 'source_sha256': registration['source_sha256'],
            'splits_sha256': registration['development_splits_sha256']}


def compare(name, seed, spec, jobs, reports):
    task = TASKS[name]
    arms = spec['arms']
    panel = {arm: reports[name, seed, arm] for arm in arms}
    for key in ('population_sha256', 'targets_sha256', 'splits_sha256', 'evaluator_sha256',
                'grader_sha256', 'source_sha256', 'implementation_sha256', 'baseline_metric_value'):
        if len({row[key] for row in panel.values()}) != 1:
            raise ValueError(f'Unmatched arms: {key}')
    truth = pd.read_parquet(jobs[name, seed, arms[0]] / 'private/targets.parquet')
    labels = panel[arms[0]]['sealed']['class_order']
    predictions = {}
    for arm in arms:
        table = pd.read_parquet(jobs[name, seed, arm] / 'sealed/predictions.parquet')
        if not table.index.equals(truth.index) or panel[arm]['sealed']['class_order'] != labels:
            raise ValueError('Unmatched prediction order')
        predictions[arm] = table.to_numpy() if task.classification else table.iloc[:, 0].to_numpy()
    contrasts = {}
    for challenger, control in (spec['primary'], *spec['secondary']):
        identical = np.array_equal(predictions[challenger], predictions[control])
        delta = panel[challenger]['metric_value'] - panel[control]['metric_value']
        interval = [0., 0.] if identical else paired_interval(
            task, truth.target.to_numpy(), predictions[challenger], predictions[control],
            np.asarray(labels) if task.classification else None, truth.unit.to_numpy(), seed, trials=1000)
        contrasts[f'{challenger}-{control}'] = {'gain': delta if task.higher else -delta,
                                                'paired_95_interval': interval, 'identical': identical}
    return {'name': name, 'seed': seed, 'units': int(truth.unit.nunique()), 'arms': panel, 'contrasts': contrasts}


def gate(spec, rows):
    primary = '-'.join(spec['primary'])
    results = {(row['name'], row['seed']): row['contrasts'][primary] for row in rows}
    expected = {(case['name'], seed) for case in spec['cases'] for seed in spec['seeds']}
    if set(results) != expected or len(rows) != len(expected):
        raise ValueError('Incomplete or duplicate comparisons')
    passing = []
    for case in spec['cases']:
        if not case['prior_use'] and all((results[case['name'], seed]['paired_95_interval'] or [0])[0] > 0
                                         for seed in spec['seeds']):
            passing.append(case['name'])
    safe = all(item['paired_95_interval'] and item['paired_95_interval'][1] >= 0 for item in results.values())
    return {'confirmed_new_families': passing, 'passed': len(passing) >= 2 and safe}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    spec = read(PROTOCOL)
    frozen = freeze(args.directory)
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    pin(root / 'decisions.json', frozen)
    jobs, sources = setup(spec, frozen, args.data.resolve(), root)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda location: train(location, jobs, sources), jobs.values()))
        reports = dict(zip(jobs, pool.map(evaluate, jobs.values()), strict=True))
    rows = [compare(case['name'], seed, spec, jobs, reports) for case in spec['cases'] for seed in spec['seeds']]
    decision = gate(spec, rows)
    pin(root / 'report.json', {'protocol_sha256': sha(PROTOCOL), 'trial_sha256': sha(Path(__file__)),
                               'freeze': frozen, 'gate': decision, 'results': rows})
    print(decision)


if __name__ == '__main__':
    main()
