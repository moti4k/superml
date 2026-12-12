"""C67. Replay equal subsets of the C66 registered finalists before opening held labels."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system import sealed, selection_audit, subsets, workflow
from ml_system.campaign.blind import digest
from ml_system.fit_budget import FitBudget, sha
from ml_system.runner import paired_interval, predict_file
from ml_system.sealed import prepared, read, task_from
from ml_system.task import feature_frame, score
from . import distinct_trial as base
from .distinct_audit import REPORT as ORIGINAL


SPEC = base.ROOT / 'subsets-c67.json'
REPORT = base.ROOT / 'subsets-c67-results.json'


def sources():
    return {p.name: sha(p) for p in (SPEC, base.SPEC, Path(__file__), Path(subsets.__file__),
                                    Path(selection_audit.__file__), Path(workflow.__file__))}


def decide(location, spec):
    replay = selection_audit.audit(location)
    public, registration = prepared(location)
    task = task_from(registration['contract'])
    search = location / 'search'
    plan = read(search / 'plan.json')
    if (plan['options']['policy'] != 'registered' or plan['options']['minimum_gain'] != spec['margin']
            or plan['max_fits'] != spec['max_fits'] or len(replay['pooled_oof']) != 3
            or any(version(k) != v for k, v in plan['versions'].items())):
        raise ValueError('C66 plan or environment mismatch')
    old = read(search / 'selection.json')
    order = old['development']['tested_equal_blend']
    sizes = [item['rows'] for item in replay['folds']]
    rows = np.concatenate([s['evaluate'] for s in read(public / 'development-splits.json')])
    if len(np.unique(rows)) != len(rows):
        raise ValueError('Repeated evaluation rows')
    y = task.target_values(pd.read_parquet(public / 'train.parquet'))
    labels = np.unique(y) if task.classification else None
    directory = search / 'attempts'
    records = [r for r in FitBudget(directory, plan['max_fits']).records() if r['phase'] == 'development']
    if digest(records) != replay['development_sha256']:
        raise ValueError('Development log changed')
    cache = {(r['recipe'], r['fold']): directory / r['artifact'] for r in records}
    forecasts = {k: np.concatenate([np.load(cache[k, i], allow_pickle=False) for i in range(len(sizes))])
                 for k in order}
    decision = subsets.choose(task, y[rows], labels, sizes, forecasts, spec['margin'])
    triple = decision['trials'][-1]
    original = triple['names'] if triple['eligible'] else [decision['anchor']]
    if (decision['singles'] != replay['pooled_oof'] or original != replay['selected']
            or triple['pooled'] != old['development']['equal_blend_oof']):
        raise ValueError('Original selection did not reproduce')
    fits = len(records) + len(set([*decision['selected'], old['baseline']]))
    if fits > spec['max_fits']:
        raise ValueError('Refit would exceed cap')
    return dict(decision=decision, original=original, baseline=old['baseline'], fits=fits,
                development_sha256=replay['development_sha256'], selection_sha256=replay['selection_sha256'])


def predict(location, out, spec):
    record = decide(location, spec)
    base.freeze(out / 'choice.json', record)
    names = record['decision']['selected']
    budget = FitBudget(out / 'attempts', len(names))
    changed = names != record['original']
    if changed:
        public, registration = prepared(location)
        task = task_from(registration['contract'])
        seed = registration['contract']['search']['seed']
        train = pd.read_parquet(public / 'train.parquet')
        x, y = feature_frame(train, task), task.target_values(train)
        held = pd.read_parquet(public / 'holdout.parquet')
        models = []
        with threadpool_limits(limits=1):
            for name in names:
                def train_model(path, key=name):
                    model = sealed.build(task, sealed.RECIPES[key], seed).fit(x, y)
                    joblib.dump(model, path, compress=3)
                path = budget.attempt(phase='refit', recipe=name, fold=None,
                                      suffix='.joblib', produce=train_model)
                if path is None:
                    raise ValueError('Failed frozen refit: ' + name)
                models.append(joblib.load(path))
        model = out / 'model.joblib'
        if not model.exists():
            joblib.dump(dict(task=task, models=models, features=list(x.columns),
                             labels=np.unique(y) if task.classification else None), model, compress=3)
        frame = pd.DataFrame(predict_file(held, model), index=held.index)
        if not (out / 'predictions.parquet').exists():
            frame.to_parquet(out / 'predictions.parquet')
        if not frame.equals(pd.read_parquet(out / 'predictions.parquet')):
            raise ValueError('Export did not reproduce')
    folder = out if changed else location / 'sealed'
    receipt = dict(choice=sha(out / 'choice.json'), sources=sources(), refits=budget.summary(),
                   model=sha(folder / 'model.joblib'), forecasts=sha(folder / 'predictions.parquet'))
    base.freeze(out / 'receipt.json', receipt)


def grade(location, out, reference, spec, seed):
    public, registration = prepared(location)
    receipt = read(out / 'receipt.json')
    choice = read(out / 'choice.json')
    changed = choice['original'] != choice['decision']['selected']
    original = sealed.check_sealed(location, registration)
    path = location / 'private/targets.parquet'
    folder = out if changed else location / 'sealed'
    if (choice['selection_sha256'] != reference['audit']['selection_sha256']
            or choice['development_sha256'] != reference['audit']['development_sha256']
            or original != reference['grade']['sealed'] or receipt['sources'] != sources()
            or receipt['choice'] != sha(out / 'choice.json') or receipt['model'] != sha(folder / 'model.joblib')
            or receipt['forecasts'] != sha(folder / 'predictions.parquet')
            or sha(path) != reference['grade']['targets_sha256']):
        raise ValueError('Mismatched reference or changed artifacts')
    task = task_from(registration['contract'])
    held = pd.read_parquet(public / 'holdout.parquet')
    table = pd.read_parquet(path)
    labels = np.asarray(original['class_order']) if task.classification else None
    y = table.target.to_numpy()
    def values(directory):
        frame = pd.read_parquet(directory / 'predictions.parquet')
        if not frame.index.equals(table.index) or not frame.equals(
                pd.DataFrame(predict_file(held, directory / 'model.joblib'), index=held.index)):
            raise ValueError('Prediction coverage or export changed')
        return frame.to_numpy() if task.classification else frame.iloc[:, 0].to_numpy()
    control = values(location / 'sealed')
    candidate = values(folder) if changed else control
    before, after = [score(task, y, pred, labels) for pred in (control, candidate)]
    if before != reference['grade']['metric_value']:
        raise ValueError('Mismatched original grade')
    interval = [0., 0.] if np.array_equal(candidate, control) else paired_interval(
        task, y, candidate, control, labels, table.unit.to_numpy(), seed, trials=spec['resamples'])
    return dict(panel=out.name, choice=choice, receipt=receipt, before=before, after=after,
                metric=task.metric, gain=(after-before)*(1 if task.higher else -1), interval=interval)


def summarize(rows):
    expected = [key for *_, key in base.panels(read(base.SPEC))]
    if [r['panel'] for r in rows] != expected:
        raise ValueError('Incomplete panel set')
    return dict(changed=[r['panel'] for r in rows if r['choice']['decision']['selected'] != r['choice']['original']],
                extra_fits=sum(r['receipt']['refits']['attempts'] for r in rows),
                wins=sum(r['gain'] > 0 for r in rows), losses=sum(r['gain'] < 0 for r in rows),
                ties=sum(r['gain'] == 0 for r in rows))


def run(root, out):
    spec = read(SPEC)
    if sha(ORIGINAL) != spec['reference'] or sha(root / 'report.json') != spec['reference']:
        raise ValueError('Requires original C66 receipts')
    panels = list(base.panels(read(base.SPEC)))
    out.mkdir(exist_ok=True, parents=True)
    base.freeze(out / 'design.json', sources())
    workflow.isolation_mode('macos')
    jobs = []
    for _, _, seed, key in panels:
        location = root / 'runs' / (key + '-registered') / 'run'
        folder = out / key
        folder.mkdir(exist_ok=True)
        denied = [root / 'sources', *root.glob('*.csv'), root / 'report.json', ORIGINAL.resolve(),
                  location / 'private', location / 'result.json', out / 'report.json', REPORT.resolve(),
                  *(p for p in (root / 'runs').iterdir() if p != location.parent),
                  *(out / other for *_, other in panels if other != key)]
        prefix = workflow.sandbox_command(denied)
        workflow.command(('-c', workflow.ISOLATION_PROBE, location / 'private/targets.parquet',
                          location / 'result.json', root / 'report.json', ORIGINAL.resolve(),
                          *root.glob('*.csv')), prefix=prefix)
        workflow.command(('-m', 'benchmarks.system.subset_trial', location, folder, '--worker'), prefix=prefix)
        jobs.append((location, folder, seed))
    base.freeze(out / 'frozen.json', {p.name: sha(p / 'receipt.json') for _, p, _ in jobs})
    refs = {r['panel']: r['arms']['registered'] for r in read(ORIGINAL)['results']}
    rows = [grade(loc, p, refs[p.name], spec, seed) for loc, p, seed in jobs]
    summary = summarize(rows)
    base.freeze(out / 'report.json', dict(summary=summary, results=rows, frozen=sha(out / 'frozen.json')))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        predict(args.source, args.output, read(SPEC))
    else:
        run(args.source.resolve(), args.output.resolve())
