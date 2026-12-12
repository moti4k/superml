"""Fit three registered recipes once and freeze three ensemble decisions before grading."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import ensemble_audit, sealed, selection_audit, subsets, workflow
from .campaign.blind import digest
from .campaign.ideas import load_catalog
from .campaign.research_index import materialize, profile_index
from .fit_budget import FitBudget, sha
from .runner import paired_interval, predict_file, predictions, write_json
from .sealed import prepared, read, task_from
from .sealed_search import implementation_sha256
from .task import feature_frame, score


ARMS = ('incumbent', 'unrestricted', 'stable')


def sources():
    return {'pipeline': implementation_sha256(), **{
        path.name: sha(path) for path in map(Path, [__file__, workflow.__file__, selection_audit.__file__,
                                                    ensemble_audit.__file__, subsets.__file__])}}


def decide(audit):
    incumbent = audit['original']
    candidate = audit['proposal']['selected']
    delta = audit['comparison']
    if candidate == incumbent:
        return dict.fromkeys(ARMS, incumbent), ['same_selection']
    folds = len(audit['folds'])
    if (folds < 3 or len(delta['gain_omitting_each_fold']) != folds or len(delta['fold_gains']) != folds
            or not np.isfinite([delta['pooled_gain'], *delta['gain_omitting_each_fold'], *delta['fold_gains']]).all()):
        raise ValueError('Missing or invalid sensitivity data')
    reasons = []
    if delta['pooled_gain'] <= 0:
        reasons.append('no_pooled_gain')
    if min(delta['gain_omitting_each_fold']) <= 0:
        reasons.append('depends_on_one_fold')
    if audit['split'] == 'time' and delta['fold_gains'][-1] <= 0:
        reasons.append('latest_window')
    return {'incumbent': incumbent, 'unrestricted': candidate,
            'stable': incumbent if reasons else candidate}, reasons


def freeze(path, payload):
    if not path.exists():
        write_json(path, payload)
    if read(path) != payload:
        raise ValueError('Frozen record changed: ' + path.name)


def validate(contract):
    options = contract['search']
    if (options.get('policy') != 'registered' or options.get('slots') != 3 or options.get('finalists') != 3
            or type(options.get('folds')) is not int or options['folds'] < 3
            or type(options.get('max_fits')) is not int or options['max_fits'] < 3*(options['folds']+1)
            or len(set(options['candidates'])) != 3 or len(options['candidates']) != 3
            or 'ballot' in contract or 'planning_receipt' in contract or contract.get('adapter', 'tabular') != 'tabular'):
        raise ValueError('Require a registered CSV contract with three finalists, >=3 folds and full refit budget')


def models(location, task, options, train, fit):
    """Keep the original sealed ledger intact. Charge new refits to its unused allowance."""
    limit = options['max_fits']
    first = FitBudget(location / 'search/attempts', limit)
    previous = first.records()
    extra = FitBudget(location / 'additional', limit-len(previous))
    x, y = feature_frame(train, task), task.target_values(train)
    folded = [r for r in previous if r['phase'] == 'development' and r['status'] == 'ok']
    expected = {(name, i) for name in options['candidates'] for i in range(options['folds'])}
    if {(r['recipe'], r['fold']) for r in folded} != expected:
        raise ValueError('Incomplete development panel')
    done = {r['recipe'] for r in previous if r['phase'] == 'refit' and r['status'] == 'ok'}
    if fit:
        for name in options['candidates']:
            if name in done:
                continue
            def produce(path, recipe=name):
                model = sealed.build(task, sealed.RECIPES[recipe], options.get('seed', 42)).fit(x, y)
                joblib.dump(model, path, compress=3)
            if extra.attempt(phase='refit', recipe=name, fold=None, suffix='.joblib', produce=produce) is None:
                raise ValueError('Failed additional refit')
    if len(previous) + len(extra.records()) > limit:
        raise ValueError('Shared fit budget exceeded')
    fitted, refs = {}, {}
    for ledger in (first, extra):
        for r in ledger.records():
            if r['phase'] == 'refit' and r['status'] == 'ok':
                path = ledger.directory / r['artifact']
                if (path.resolve().parent != ledger.directory.resolve() or r['recipe'] in fitted
                        or sha(path) != r['artifact_sha256']):
                    raise ValueError('Changed or duplicated model artifact')
                fitted[r['recipe']] = joblib.load(path)
                refs[r['recipe']] = sha(path)
    if set(fitted) != set(options['candidates']):
        raise ValueError('Missing fitted models')
    return fitted, dict(models=refs, maximum=limit, attempts=len(previous)+len(extra.records()),
                        original=first.summary(), additional=extra.summary(), additional_sha256=digest(extra.records()))


def export(location, fit):
    public, registration = prepared(location)
    contract = registration['contract']
    validate(contract)
    if fit:
        sealed.fit(location)
    original = sealed.check_sealed(location, registration)
    task = task_from(contract)
    audit = ensemble_audit.audit(location)
    choices, reasons = decide(audit)
    choice = dict(arms=choices, reasons=reasons, audit=audit, sources=sources(),
                  registration_sha256=digest(registration), original_sha256=sha(location / 'sealed/receipt.json'))
    if fit:
        freeze(location / 'choices.json', choice)
    if read(location / 'choices.json') != choice or choices['incumbent'] != original['recipes']:
        raise ValueError('Changed selection')
    train = pd.read_parquet(public / 'train.parquet')
    held = pd.read_parquet(public / 'holdout.parquet')
    labels = np.unique(task.target_values(train)) if task.classification else None
    with threadpool_limits(limits=1):
        fitted, budget = models(location, task, contract['search'], train, fit)
        x = feature_frame(held, task)
        native = {name: predictions(model, x, task, labels) for name, model in fitted.items()}

    def materialize_exports(folder, write):
        exports = {}
        for arm, names in choices.items():
            model, output = folder / (arm+'.joblib'), folder / (arm+'.parquet')
            if write:
                joblib.dump(dict(task=task, models=[fitted[n] for n in names], features=list(x.columns),
                                 labels=labels), model, compress=3)
            frame = pd.DataFrame(predict_file(held, model), index=held.index)
            expected = np.mean([native[n] for n in names], axis=0)
            if not np.array_equal(frame.to_numpy(), expected.reshape(len(held), -1)):
                raise ValueError('Native and exported predictions differ')
            if arm == 'incumbent' and not frame.equals(pd.read_parquet(location / 'sealed/predictions.parquet')):
                raise ValueError('Original export changed')
            if write:
                frame.to_parquet(output)
            if not frame.equals(pd.read_parquet(output)):
                raise ValueError('Prediction replay failed')
            exports[arm] = {'model_sha256': sha(model), 'prediction_sha256': sha(output)}
        return dict(choices_sha256=sha(location / 'choices.json'), exports=exports, budget=budget)

    folder = location / 'comparison'
    if fit and not folder.exists():
        def produce(staging):
            staging.mkdir()
            sealed.write(staging / 'receipt.json', materialize_exports(staging, True))
        sealed.stage_directory(location, 'comparison', produce)
    if read(folder / 'receipt.json') != materialize_exports(folder, False):
        raise ValueError('Additional fit ledger or export changed')


def grade(location):
    """Read only parquet and JSON in the grader. Never load a model alongside labels."""
    public, registration = prepared(location)
    contract = registration['contract']
    task = task_from(contract)
    selection = read(location / 'choices.json')
    folder = location / 'comparison'
    receipt = read(folder / 'receipt.json')
    if (receipt['choices_sha256'] != sha(location / 'choices.json') or selection['sources'] != sources()
            or selection['registration_sha256'] != digest(registration)
            or selection['original_sha256'] != sha(location / 'sealed/receipt.json')
            or decide(selection['audit']) != (selection['arms'], selection['reasons'])):
        raise ValueError('Invalid comparison receipt')
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'control.json'
        sealed.grade(location, path)
        reference = read(path)
    truth = pd.read_parquet(location / 'private/targets.parquet')
    y = truth[sealed.truth_columns(task)].to_numpy() if task.multi_target else truth.target.to_numpy()
    labels = np.array(reference['sealed']['class_order']) if task.classification else None
    expected = list(task.targets) if labels is None else [f'probability_{x}' for x in labels]
    forecasts, scores = {}, {}
    for arm in ARMS:
        path = folder / (arm+'.parquet')
        info = receipt['exports'][arm]
        if sha(path) != info['prediction_sha256'] or sha(folder / (arm+'.joblib')) != info['model_sha256']:
            raise ValueError('Export hash mismatch')
        frame = pd.read_parquet(path)
        if not frame.index.equals(truth.index) or list(frame.columns) != expected:
            raise ValueError('Wrong held population or output order')
        forecasts[arm] = frame.to_numpy() if task.classification or task.multi_target else frame.iloc[:, 0].to_numpy()
        scores[arm] = score(task, y, forecasts[arm], labels)
    if scores['incumbent'] != reference['metric_value']:
        raise ValueError('Inconsistent control score')
    contrasts = {}
    for a, b in [('stable','incumbent'), ('stable','unrestricted'), ('unrestricted','incumbent')]:
        interval = [0., 0.] if np.array_equal(forecasts[a], forecasts[b]) else paired_interval(
            task, y, forecasts[a], forecasts[b], labels, truth.unit.to_numpy(),
            contract['search'].get('seed', 42), trials=1000)
        contrasts[a+'-'+b] = dict(gain=(scores[a]-scores[b])*(1 if task.higher else -1), interval=interval)
    return dict(control=reference, scores=scores, contrasts=contrasts, choices=selection, receipt=receipt,
                units=int(truth.unit.nunique()), splits_sha256=registration['development_splits_sha256'],
                versions=read(location / 'search/plan.json')['versions'])


def run(contract, csv, location, *, hide=(), defer=False):
    """Isolate both model processes. A batch can defer every grade until all are frozen."""
    location, contract, csv = [Path(p).resolve() for p in (location, contract, csv)]
    hide = sorted(set(Path(p).resolve(strict=True) for p in hide))
    payload = read(contract)
    validate(payload)
    if location.is_relative_to(csv) or any(location.is_relative_to(p) or p.is_relative_to(location) for p in hide):
        raise ValueError('Masked copies must be outside the run')
    location.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(location.parent / ('.'+location.name+'.lock'), timeout=0)) as lock:
        lock.execute('begin immediate')
        if not location.exists():
            with tempfile.TemporaryDirectory(dir=location.parent) as temp:
                work = Path(temp) / 'prepared'
                sealed.prepare(payload, csv, work)
                work.rename(location)
        public, registration = prepared(location)
        if registration['source_sha256'] != sha(csv) or registration['contract'] != payload:
            raise ValueError('Resume requires the original source and contract')
        with materialize(profile_index(payload.get('research', {}))) as db:
            checksum = sha(db) if db else None
        inputs = dict(sources=sources(), contract_sha256=registration['contract_sha256'],
                      source_sha256=registration['source_sha256'], index_sha256=checksum,
                      catalog_sha256=load_catalog()[1], masked_copies=digest(list(map(str, hide))))
        freeze(location / 'inputs.json', inputs)
        private = location / 'private'
        output = location / 'result.json'
        mode = workflow.isolation_mode('macos' if workflow.MACOS_SANDBOX.is_file() else 'linux')
        paths = [csv, private / 'targets.parquet', *hide]
        with tempfile.TemporaryDirectory(dir=location.parent) as temp:
            if mode == 'macos':
                prefix = workflow.sandbox_command([csv, private, output, *hide])
                probe = ['-c', workflow.ISOLATION_PROBE, *paths]
            else:
                import os
                if any(p.is_dir() for p in hide):
                    raise ValueError('Use file masks for Linux')
                mask = Path(temp) / 'mask'
                mask.touch(mode=0o000)
                extra = [*hide, *([output] if output.exists() else [])]
                prefix = workflow.linux_command(csv, private, location, mask, extra)
                probe = ['-c', workflow.LINUX_PROBE, os.readlink('/proc/self/ns/net'), *paths]
            workflow.command(probe, prefix=prefix)
            frozen = location / 'frozen.json'
            if not frozen.exists():
                if output.exists():
                    raise ValueError('Missing pre-grade freeze')
                elapsed = workflow.command(['-m', 'ml_system.stability', 'fit', location], prefix=prefix)
            else:
                elapsed = read(frozen)['fit_process_seconds']
            workflow.command(['-m', 'ml_system.stability', 'verify', location], prefix=prefix)
        evidence = read(location / 'search/research.json')
        if (evidence.get('research_index', {}).get('sha256') != checksum
                or evidence['paper_lookup']['catalog_sha256'] != inputs['catalog_sha256']):
            raise ValueError('Research evidence changed')
        freeze(frozen, dict(inputs=inputs, receipt_sha256=sha(location / 'comparison/receipt.json'),
                            isolation=mode, probed=len(paths), fit_process_seconds=elapsed))
        if not defer:
            return finish(location)


def finish(location):
    record = read(location / 'frozen.json')
    if (record['inputs'] != read(location / 'inputs.json') or record['inputs']['sources'] != sources()
            or record['receipt_sha256'] != sha(location / 'comparison/receipt.json')):
        raise ValueError('Invalid pre-grade freeze')
    result = dict(freeze=record, **grade(location))
    freeze(location / 'result.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'fit', 'verify'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--contract', type=Path)
    parser.add_argument('--hide', type=Path, action='append', default=[])
    args = parser.parse_args()
    if args.action == 'run':
        if not args.csv or not args.contract:
            parser.error('run requires --csv and --contract')
        print(json.dumps(run(args.contract, args.csv, args.directory, hide=args.hide)['scores']))
    else:
        export(args.directory, args.action == 'fit')
