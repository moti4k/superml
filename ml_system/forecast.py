"""Fit, export, replay and independently grade direct daily forecasts."""

import argparse
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import origins, sealed, workflow
from .campaign.blind import digest
from .campaign.ideas import load_catalog
from .campaign.research_index import materialize, profile_index
from .fit_budget import FitBudget, sha
from .recipes import build, compatible
from .runner import RECIPES, select_policy, write_json
from .sealed import read
from .sealed_search import implementation_sha256
from .task import Task


def sources():
    return dict(search=implementation_sha256(), forecast=sha(Path(__file__)),
                origins=sha(Path(origins.__file__)), isolation=sha(Path(workflow.__file__)))


def pin(path, obj):
    if not path.exists():
        write_json(path, obj)
    if read(path) != obj:
        raise ValueError('Frozen record changed: '+path.name)


def split(frame, spec):
    origins.validate(spec)
    origin = pd.Timestamp(spec['origin'])
    data = origins.series(frame)
    history = data[data.index < origin-pd.Timedelta(days=spec['gap'])]
    if spec['mode'] == 'forecast':
        if len(history) != len(data):
            raise ValueError('Forecast mode accepts historical observations only')
        return history, None
    labels = data.reindex(pd.date_range(origin, periods=spec['horizon']))
    if labels.isna().any():
        raise ValueError('Incomplete evaluation horizon')
    return history, labels


def as_frame(series):
    return series.rename_axis('date').rename('value').reset_index()


def prepare(folder, source, spec):
    history, truth = split(pd.read_csv(source, usecols=['date','value']), spec)
    folder.mkdir()
    (folder/'private').mkdir(mode=0o700)
    as_frame(history).to_parquet(folder/'history.parquet', index=False)
    if truth is not None:
        as_frame(truth).to_parquet(folder/'private/targets.parquet', index=False)
    sealed.write(folder/'contract.json', spec)
    sealed.write(folder/'private/input.json', dict(source=sha(source), contract=digest(spec),
                 history=sha(folder/'history.parquet'),
                 labels=sha(folder/'private/targets.parquet') if truth is not None else None))


def fit_parts(folder, spec, task, blocks, budget, training):
    options = spec['candidates']
    chosen = {}
    for arm, folds in blocks.items():
        y = np.concatenate([row[3] for row in folds])
        indices = np.arange(len(y)).reshape(len(folds), -1)
        # select_policy consumes only the evaluation indices. Fits use explicit dated blocks.
        inner = [(None, ids) for ids in indices]
        def run_fold(name, i):
            x, target, test, _ = folds[i]
            def fit(path):
                if not training:
                    raise ValueError('Missing development predictions')
                model = build(task, RECIPES[name], spec['seed']+i).fit(x, target)
                np.save(path, model.predict(test), allow_pickle=False)
            path = budget.attempt(phase='development', recipe=name, fold=f'{arm}-{i}', suffix='.npy', produce=fit)
            if path is None:
                raise ValueError('Development attempt failed: '+name)
            return np.load(path, allow_pickle=False)
        choice = select_policy(options, run_fold, inner, task, y, None, 3, spec['minimum_gain'])
        if set(choice['pooled_oof']) != set(options):
            raise ValueError('Missing development recipe')
        chosen[arm] = choice
    return chosen


def predict_history(bundle, history):
    """Rebuild features using only a prefix and the frozen forecast date."""
    spec = bundle['contract']
    origins.validate(spec)
    origin = pd.Timestamp(spec['origin'])
    if history.index.max() >= origin-pd.Timedelta(days=spec['gap']):
        raise ValueError('Forecast received observations after cutoff')
    _, _, test = origins.window(history, origin, spec)
    if list(test.columns) != bundle['features']:
        raise ValueError('Serving features changed')
    matrix = {name:model.predict(test) for name,model in bundle['models'].items()}
    return pd.DataFrame({arm:np.mean([matrix[x] for x in names], axis=0)
                         for arm,names in bundle['decisions'].items()}, index=test.index)


def worker(folder, training):
    spec = read(folder/'contract.json')
    history = origins.series(pd.read_parquet(folder/'history.parquet'))
    blocks, final, schedule = origins.make(history, spec)
    train, target, test = final
    task = Task(spec['name'], 'value', 'rmse', 'time', time='date',
                calendar=('weekday','workingday','month'), gap=spec['gap'])
    if not set(spec['candidates']) <= {r.name for r in compatible(task, train)}:
        raise ValueError('Incompatible recipe')
    research = sealed.link_profile(spec['research'], spec['name'], {
        'multi-step-forecast','target-history','time-order','known-future-covariates',
        'tabular-input','supervised-regression'}, None, None, [])
    plan = dict(sources=sources(), schedule=schedule, contract=digest(spec), history=sha(folder/'history.parquet'),
                versions={k:version(k) for k in ('numpy','pandas','pyarrow','scipy','scikit-learn','joblib','threadpoolctl')},
                recipes=[asdict(RECIPES[k]) for k in spec['candidates']], research=digest(research))
    plan = json.loads(json.dumps(plan))
    research = json.loads(json.dumps(research))
    if training:
        pin(folder/'plan.json', plan)
        pin(folder/'research.json', research)
    if read(folder/'plan.json') != plan or read(folder/'research.json') != research:
        raise ValueError('Plan, evidence or environment changed')
    budget = FitBudget(folder/'attempts', spec['max_fits'])
    previous = budget.records()
    if not training and (len(previous) < 30 or digest(previous) != read(folder/'receipt.json')['ledger']):
        raise ValueError('Missing or changed attempt ledger')
    with threadpool_limits(limits=1):
        cv = fit_parts(folder, spec, task, blocks, budget, training)
        decisions = {arm:c['selected'] for arm,c in cv.items()}
        decisions['matched'] = decisions[schedule['matched']]
        choice = dict(cv=cv, decisions=decisions, plan=sha(folder/'plan.json'))
        if training:
            pin(folder/'selection.json', choice)
        if read(folder/'selection.json') != choice:
            raise ValueError('Cannot reproduce development decision')
        models = {}
        for name in spec['candidates']:
            def refit(path, k=name):
                if not training:
                    raise ValueError('Missing final refit')
                joblib.dump(build(task, RECIPES[k], spec['seed']).fit(train, target), path, compress=3)
            path = budget.attempt(phase='refit', recipe=name, fold=None, suffix='.joblib', produce=refit)
            if path is None:
                raise ValueError('Refit failed: '+name)
            models[name] = joblib.load(path)
        raw = {name:model.predict(test) for name,model in models.items()}
        expected = pd.DataFrame({k:np.mean([raw[m] for m in names], axis=0)
                                 for k,names in decisions.items()}, index=test.index)
        bundle = dict(models=models, decisions=decisions, features=list(test.columns), contract=spec)
        path = folder/'export'
        if training and not path.exists():
            def save(tmp):
                tmp.mkdir()
                joblib.dump(bundle, tmp/'model.joblib', compress=3)
                expected[spec['output_policy']].rename('value').rename_axis('date').to_csv(tmp/'forecast.csv')
                frame = expected.assign(**raw)
                for lag in (35,364):
                    key = 'lag'+str(lag)
                    frame[key] = test[key].fillna(float(np.median(target)))
                frame.to_parquet(tmp/'forecasts.parquet')
            sealed.stage_directory(folder, 'export', save)
        checksums = {k:sha(path/k) for k in ('model.joblib','forecast.csv','forecasts.parquet')}
        if not training and read(folder/'receipt.json')['files'] != checksums:
            raise ValueError('Changed forecast artifacts')
        forecast = predict_history(joblib.load(path/'model.joblib'), history)
        saved = pd.read_parquet(path/'forecasts.parquet')
        csv = origins.series(pd.read_csv(path/'forecast.csv', float_precision='round_trip'))
        if (not forecast.equals(expected) or not saved[list(origins.ARMS)].equals(expected)
                or not saved[list(raw)].equals(pd.DataFrame(raw, index=test.index))
                or not csv.equals(expected[spec['output_policy']])
                or not np.isfinite(saved.to_numpy()).all()):
            raise ValueError('Forecast serving mismatch')
    receipt = dict(selection=sha(folder/'selection.json'), ledger=digest(budget.records()),
                   files=checksums, fits=budget.summary(), replay='exact')
    if training:
        pin(folder/'receipt.json', receipt)
    if read(folder/'receipt.json') != receipt:
        raise ValueError('Forecast evidence changed')


def check_inputs(folder, spec):
    registration = read(folder/'private/input.json')
    if (spec != read(folder/'contract.json') or registration['contract'] != digest(spec)
            or registration['history'] != sha(folder/'history.parquet')
            or registration['labels'] != (sha(folder/'private/targets.parquet')
                                           if spec['mode'] == 'evaluate' else None)):
        raise ValueError('Changed forecast inputs')
    return registration


def run(contract, csv, folder, *, hide=(), defer=False):
    folder, csv = Path(folder).resolve(), Path(csv).resolve(strict=True)
    spec = read(Path(contract))
    origins.validate(spec)
    hide = sorted(set(Path(p).resolve(strict=True) for p in hide))
    if any(folder.is_relative_to(p) or p.is_relative_to(folder) for p in [csv, *hide]):
        raise ValueError('Put source and hidden copies outside the run')
    folder.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder.parent/('.'+folder.name+'.lock'), timeout=0)) as lock:
        lock.execute('begin immediate')
        if not folder.exists():
            with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
                work = Path(temp)/'prepared'
                prepare(work, csv, spec)
                work.rename(folder)
        registration = check_inputs(folder, spec)
        if registration['source'] != sha(csv):
            raise ValueError('Resume requires the original source')
        with materialize(profile_index(spec['research'])) as db:
            checksum = sha(db) if db else None
        inputs = dict(sources=sources(), registration=registration, index_sha256=checksum,
                      catalog_sha256=load_catalog()[1], masked_copies=digest(list(map(str, hide))))
        private, output, frozen = folder/'private', folder/'result.json', folder/'frozen.json'
        pin(private/'inputs.json', inputs)
        mode = workflow.isolation_mode('macos' if workflow.MACOS_SANDBOX.is_file() else 'linux')
        paths = [csv, private/'input.json', *hide]
        if registration['labels']:
            paths.append(private/'targets.parquet')
        with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
            if mode == 'macos':
                prefix = workflow.sandbox_command([csv, private, output, *hide])
                probe = ['-c', workflow.ISOLATION_PROBE, *paths]
            else:
                if any(p.is_dir() for p in hide):
                    raise ValueError('Use file masks for Linux')
                mask = Path(temp)/'mask'
                mask.touch(mode=0o000)
                extra = [*hide, *([output] if output.exists() else [])]
                prefix = workflow.linux_command(csv, private, folder, mask, extra)
                probe = ['-c', workflow.LINUX_PROBE, os.readlink('/proc/self/ns/net'), *paths]
            workflow.command(probe, prefix=prefix)
            if frozen.exists():
                elapsed = read(frozen)['fit_process_seconds']
            else:
                if output.exists():
                    raise ValueError('Missing pre-grade freeze')
                elapsed = workflow.command(['-m','ml_system.forecast','fit',folder], prefix=prefix)
            workflow.command(['-m','ml_system.forecast','verify',folder], prefix=prefix)
        evidence = read(folder/'research.json')
        if (evidence.get('research_index', {}).get('sha256') != checksum
                or evidence['paper_lookup']['catalog_sha256'] != inputs['catalog_sha256']):
            raise ValueError('Research evidence changed')
        pin(frozen, dict(inputs=inputs, receipt_sha256=sha(folder/'receipt.json'),
                         isolation=mode, probed=len(paths), fit_process_seconds=elapsed))
        if not defer:
            return finish(folder)


def finish(folder):
    """Grade numerical exports without deserializing any estimator."""
    spec = read(folder/'contract.json')
    freeze = read(folder/'frozen.json')
    inputs = freeze['inputs']
    receipt = read(folder/'receipt.json')
    choice = read(folder/'selection.json')
    plan = read(folder/'plan.json')
    ledger = FitBudget(folder/'attempts', spec['max_fits'])
    if (inputs != read(folder/'private/inputs.json') or inputs['sources'] != sources()
            or inputs['registration'] != check_inputs(folder, spec)
            or freeze['receipt_sha256'] != sha(folder/'receipt.json')
            or receipt['selection'] != sha(folder/'selection.json')
            or choice['plan'] != sha(folder/'plan.json')
            or plan['contract'] != digest(spec) or plan['history'] != inputs['registration']['history']
            or plan['research'] != digest(read(folder/'research.json'))
            or receipt['ledger'] != digest(ledger.records()) or receipt['fits'] != ledger.summary()
            or any(sha(folder/'export'/k) != v for k,v in receipt['files'].items())):
        raise ValueError('Forecast seal mismatch')
    frame = pd.read_parquet(folder/'export/forecasts.parquet')
    dates = pd.date_range(spec['origin'], periods=spec['horizon'])
    if (not frame.index.equals(dates) or not np.isfinite(frame.to_numpy()).all()
            or list(frame) != [*origins.ARMS, *spec['candidates'], 'lag35', 'lag364']):
        raise ValueError('Invalid prediction frame')
    for arm in origins.ARMS:
        names = choice['decisions'][arm]
        if not np.array_equal(frame[arm], np.mean([frame[n].to_numpy() for n in names], axis=0)):
            raise ValueError('Forecast disagrees with selection')
    result = dict(name=spec['name'], origin=spec['origin'], freeze=freeze,
                  receipt=receipt, selection=choice, schedule=plan['schedule'],
                  versions=plan['versions'], research=plan['research'], rows=len(frame))
    if spec['mode'] == 'evaluate':
        truth = origins.series(pd.read_parquet(folder/'private/targets.parquet'))
        if not truth.index.equals(dates):
            raise ValueError('Wrong evaluation horizon')
        loss = frame.sub(truth, axis=0).pow(2)
        result.update(sse=loss.sum().to_dict(), scores=loss.mean().pow(.5).to_dict())
    pin(folder/'result.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run','fit','verify'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--contract', type=Path)
    parser.add_argument('--hide', type=Path, action='append', default=[])
    args = parser.parse_args()
    if args.action == 'run':
        if not args.csv or not args.contract:
            parser.error('run requires --csv and --contract')
        report = run(args.contract, args.csv, args.directory, hide=args.hide)
        print(json.dumps(dict(output=str(args.directory/'export/forecast.csv'), scores=report.get('scores'))))
    else:
        worker(args.directory, args.action == 'fit')
