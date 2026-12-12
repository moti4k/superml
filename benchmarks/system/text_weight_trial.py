"""Transfer C48's frozen word and character weighting recipes to grouped text holdouts."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.campaign import insults
from ml_system.fit_budget import sha
from ml_system.runner import paired_interval
from ml_system.sealed import prepare, prepared, read, task_from, write
from ml_system.task import score
from ml_system.workflow import command, sandbox_command

from .paired_evidence import load_confirmation
from .run import load_source, normalize_text_group
from .sealed_replay import assert_isolation
from .skill_choice import PROTOCOL, TASKS
from .skill_trial import dataset


ROOT = Path(__file__).parent
SPEC = ROOT / 'text-weight-c62.json'


def load(name, data):
    if name == 'comments':
        source = data / '380.zip'
        case = next(case for case in read(PROTOCOL)['cases'] if case['name'] == name)
        return dataset(case, source), TASKS[name], source
    if name == 'spam':
        frame, task = load_source(name, data)
        source = data / 'spam.zip'
    else:
        info = read(ROOT / 'paired-evidence-c29.json')['external'][name]
        frame, task, source = load_confirmation(name, info, data)
    frame[task.group] = 'msg:' + normalize_text_group(frame[task.text])
    return frame, task, source


def predict(location):
    public, registration = prepared(location)
    contract = registration['contract']
    task = task_from(contract)
    train = pd.read_parquet(public / 'train.parquet')
    held = pd.read_parquet(public / 'holdout.parquet')
    labels, binary = np.unique(train[task.target].to_numpy(), return_inverse=True)
    spec = read(SPEC)
    options = read(ROOT / spec['recipe_source'])
    if len(labels) != 2 or len(spec['recipes']) > spec['max_fits_per_panel']:
        raise ValueError('Invalid binary task or fit budget')
    rows = {}
    with threadpool_limits(limits=1):
        for name in spec['recipes']:
            start = perf_counter()
            model = insults.learn(train[task.text], binary, options['recipes'][name], options, contract['search']['seed'])
            model_path = location / (name + '.joblib')
            joblib.dump(model, model_path, compress=3)
            pred = model.predict(held[task.text])
            if not np.array_equal(pred, joblib.load(model_path).predict(held[task.text])):
                raise ValueError('Export replay failed')
            path = location / (name + '.parquet')
            pd.DataFrame({'prediction': pred}, index=held.index).to_parquet(path)
            rows[name] = {'seconds': perf_counter()-start, 'model_sha256': sha(model_path),
                          'predictions_sha256': sha(path), 'export': 'exact'}
    write(location / 'sealed.json', {'registration_sha256': sha(public / 'registration.json'),
                                     'labels': labels.tolist(), 'recipes': rows})


def grade(location, source, spec):
    public, registration = prepared(location)
    contract = registration['contract']
    task = task_from(contract)
    seed = contract['search']['seed']
    sealed = read(location / 'sealed.json')
    path = location / 'private/targets.parquet'
    if (sha(path) != registration['targets_sha256']
            or sha(public / 'registration.json') != sealed['registration_sha256']):
        raise ValueError('Population changed')
    truth = pd.read_parquet(path)
    labels = np.asarray(sealed['labels'])
    target = truth.target.to_numpy()
    predictions, scores = {}, {}
    for name in spec['recipes']:
        path = location / (name + '.parquet')
        table = pd.read_parquet(path)
        if not truth.index.equals(table.index) or sha(path) != sealed['recipes'][name]['predictions_sha256']:
            raise ValueError('Forecasts changed')
        positive = table.prediction.to_numpy()
        predictions[name] = np.column_stack([1-positive, positive])
        scores[name] = score(task, target, predictions[name], labels)
    comparisons = {}
    for control in ('raw-binary', 'raw-tfidf'):
        interval = paired_interval(task, target, predictions['raw-nb'], predictions[control], labels,
                                   truth.unit.to_numpy(), seed, trials=1000)
        comparisons[control] = {'gain': scores['raw-nb'] - scores[control], 'paired_95_interval': interval}
    return {'case': task.name, 'seed': seed, 'metric': task.metric, 'held_rows': len(target),
            'groups': int(truth.unit.nunique()), 'archive_sha256': sha(source), 'targets_sha256': registration['targets_sha256'],
            'panels': registration['panels'], 'sealed': sealed, 'scores': scores, 'contrasts': comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('location', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--prior-run', type=Path, help='Deny access to C61 files during fit and replay')
    args = parser.parse_args()
    root = args.location.resolve()
    if args.data is None:
        predict(root)
        return
    spec = read(SPEC)
    root.mkdir(exist_ok=False)
    jobs, files = {}, []
    for name in spec['cases']:
        frame, task, source = load(name, args.data.resolve())
        csv = root / (name + '.csv')
        frame.to_csv(csv, index=False)
        files.extend([csv, source])
        for seed in spec['seeds']:
            location = root / f'{name}-{seed}'
            prepare({'task': asdict(task), 'search': {'seed': seed}}, csv, location)
            jobs[location] = source
    prior = [args.prior_run.resolve()] if args.prior_run else []
    probes = [path / 'comments.csv' for path in prior]
    for location in jobs:
        siblings = [other for other in jobs if other != location]
        isolate = sandbox_command([*files, *siblings, *prior, location / 'private'])
        assert_isolation(isolate, [*files, *probes, location / 'private/targets.parquet',
                                   *(other / 'public/train.parquet' for other in siblings)])
        command(('-m', 'benchmarks.system.text_weight_trial', location), prefix=isolate)
    results = [grade(location, source, spec) for location, source in jobs.items()]
    passed = all((pair['paired_95_interval'] or [0])[0] > 0 for row in results for pair in row['contrasts'].values())
    write(root / 'report.json', {'protocol_sha256': sha(SPEC), 'recipe_sha256': sha(ROOT / spec['recipe_source']),
                                'implementation_sha256': sha(Path(insults.__file__)), 'trial_sha256': sha(Path(__file__)),
                                'evaluator_sha256': sha(ROOT.parents[1] / 'ml_system/task.py'),
                                'results': results, 'passed': passed})


if __name__ == '__main__':
    main()
