"""C65. Cross-task transfer of balanced proposals, graded by the sealed workflow."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import os
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_system import ballot
from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import read, write, prepared, task_from, check_sealed
from ml_system.runner import paired_interval
from ml_system.task import score
from ml_system.sealed_search import implementation_sha256
from ml_system import workflow
from .run import normalize_text_group

ROOT = Path(__file__).parent
SPEC = ROOT / 'ballot-c65.json'


def base(case, spec, arm):
    contract = {'task': case['task'], 'research': case['research'], 'search': spec['search'],
                'protocol_sha256': sha(SPEC), 'archive_sha256': case['sha256']}
    if arm == 'guided':
        return {**contract, 'search': {**spec['search'], 'policy': arm}}
    return {**contract, 'ballot': {**{k: spec[k] for k in ('index_sha256', 'weights_sha256', 'model', 'revision')},
                                   'mode': arm}}


def pin(path, obj):
    if not path.exists():
        write(path, obj)
    if digest(read(path)) != digest(obj):
        raise ValueError(f'Cannot resume with altered {path.name}')


def propose(root, interpreter, weights):
    spec = read(SPEC)
    root.mkdir(exist_ok=True, parents=True)
    for case in spec['cases']:
        for arm in spec['arms']:
            tag = case['task']['name'] + '-' + arm
            contract = base(case, spec, arm)
            pin(root / (tag + '.json'), contract)
            if arm == 'guided':
                continue
            target = root / tag
            if not target.exists():
                ballot.prepare(contract, target)
            if not (target / 'votes.jsonl').exists():
                subprocess.run([interpreter, '-m', 'benchmarks.system.skill_logits', target, weights],
                               check=True, env={**os.environ, 'HF_HUB_OFFLINE': '1'})
            candidate = ballot.compile_contract(contract, target / 'votes.jsonl')
            pin(target / 'registered.json', candidate)
            print(tag, candidate['search']['candidates'], flush=True)


def dataset(source, case):
    task = task_from(case)
    if sha(source) != case['sha256']:
        raise ValueError('Unexpected source archive')
    if task.name == 'question':
        pairs = [line.split(' ', 1) for line in source.read_text(encoding='latin-1').splitlines()]
        frame = pd.DataFrame([(label.split(':', 1)[0], text.strip()) for label, text in pairs],
                             columns=['label', 'text'])
        frame['group'] = 'q:' + normalize_text_group(frame.text)
        if len(frame) != 5452 or frame.label.nunique() != 6 or not frame.text.str.len().all():
            raise ValueError('Question extract changed')
    else:
        with ZipFile(source) as archive:
            if task.name == 'shell':
                frame = pd.read_csv(archive.open('abalone.data'), names=[*task.features, task.target])
                if len(frame) != 4177 or frame.duplicated(list(task.features)).any():
                    raise ValueError('IID contract needs distinct feature vectors')
            else:
                raw = pd.read_csv(archive.open('AirQualityUCI.csv'), sep=';', decimal=',',
                                  usecols=['Date', 'Time', 'CO(GT)']).dropna(how='all')
                values = raw.loc[raw['CO(GT)'].notna() & raw['CO(GT)'].ne(-200)]
                dt = pd.to_datetime(values.Date + ' ' + values.Time, format='%d/%m/%Y %H.%M.%S')
                frame = pd.DataFrame({'day': dt.dt.date, 'hour': dt.dt.hour, 'weekday': dt.dt.weekday,
                                      'month': dt.dt.month, 'workingday': (dt.dt.weekday < 5).astype(int),
                                      'co': values['CO(GT)']})
                if not dt.is_monotonic_increasing or dt.duplicated().any() or not frame.co.ge(0).all():
                    raise ValueError('Unexpected timeline or concentration')
    task.validate(frame)
    return frame


def contracts(root, spec):
    jobs = {}
    for case in spec['cases']:
        name = case['task']['name']
        for arm in spec['arms']:
            contract = base(case, spec, arm)
            if arm != 'guided':
                folder = root / 'proposals' / (name + '-' + arm)
                contract = ballot.compile_contract(contract, folder / 'votes.jsonl')
                if contract != read(folder / 'registered.json'):
                    raise ValueError('Proposals changed')
            for seed in spec['seeds']:
                folder = root / 'runs' / f'{name}-{seed}-{arm}'
                folder.mkdir(parents=True, exist_ok=True)
                pin(folder / 'task.json', {**contract, 'search': {**contract['search'], 'seed': seed}})
                jobs[name, seed, arm] = folder
    pin(root / 'design.json', {path.name: sha(path / 'task.json') for path in jobs.values()})
    return jobs


def run(root, spec, jobs):
    for case in spec['cases']:
        name = case['task']['name']
        frame = dataset(root / 'sources' / case['source'], case)
        path = root / f'{name}.csv'
        contents = frame.to_csv(index=False, lineterminator='\n').encode()
        if not path.exists():
            path.write_bytes(contents)
        if path.read_bytes() != contents:
            raise ValueError('Prepared CSV changed')
        print(name, len(frame), flush=True)

    def execute(key):
        name, seed, arm = key
        folder = jobs[key]
        peers = [other for other in jobs.values() if other != folder]
        denied = [root / 'sources', *peers]
        result = workflow.run(folder / 'task.json', root / f'{name}.csv', folder / 'run',
                              isolation='macos', held_copies=denied)
        if result['isolation']['additional_held_denials_probed'] != len(denied):
            raise ValueError('Incomplete isolation')
        print('done', name, seed, arm, flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(execute, jobs))


def evidence(folder, peer_count):
    location = folder / 'run'
    public, registration = prepared(location)
    contract = read(folder / 'task.json')
    task = task_from(contract)
    saved = read(location / 'result.json')
    evaluation = saved['evaluation']
    plan = read(location / 'search/plan.json')
    selection = read(location / 'search/selection.json')['development']
    receipt = check_sealed(location, registration)
    budget = receipt['fit_budget']
    if (registration['contract'] != contract or saved['inputs']['contract_sha256'] != digest(contract)
            or saved['inputs']['source_sha256'] != registration['source_sha256']
            or sha(location / workflow.RESEARCH_INDEX) != saved['inputs']['research_index_sha256']
            or saved['workflow_sha256'] != sha(Path(workflow.__file__))
            or plan['implementation_sha256'] != implementation_sha256()
            or not saved['isolation']['filesystem_and_network_denials_probed']
            or saved['isolation']['additional_held_denials_probed'] != peer_count
            or evaluation['sealed'] != receipt or saved['export']['checks'] != {'selected': 'exact', 'baseline': 'exact'}
            or saved['export']['receipt_sha256'] != sha(location / 'sealed/receipt.json')
            or len(plan['candidates']) != 3 or set(selection['pooled_oof']) != set(plan['candidates'])
            or budget['development']['ok'] != 9 or budget['max_fits'] != 12
            or budget['attempts'] != 9 + budget['refit']['ok'] or budget['attempts'] > 12):
        raise ValueError(f'Incomplete or mismatched receipt for {folder.name}')
    truth = location / 'private/targets.parquet'
    if sha(truth) != registration['targets_sha256'] or sha(truth) != evaluation['targets_sha256']:
        raise ValueError('Target digest changed')
    target = pd.read_parquet(truth)
    labels = np.asarray(receipt['class_order']) if task.classification else None
    predictions = {}
    for key, suffix in [('metric_value', ''), ('baseline_metric_value', '-baseline')]:
        table = pd.read_parquet(location / 'sealed' / f'predictions{suffix}.parquet')
        pred = table.to_numpy() if task.classification else table.iloc[:, 0].to_numpy()
        if not table.index.equals(target.index) or score(task, target.target.to_numpy(), pred, labels) != evaluation[key]:
            raise ValueError('Score did not reproduce from the sealed predictions')
        predictions[key] = pred
    return ({**evaluation, 'contract_sha256': digest(contract), 'export': saved['export'],
             'source_sha256': registration['source_sha256'], 'splits_sha256': registration['development_splits_sha256'],
             'versions': plan['versions'], 'index_sha256': saved['inputs']['research_index_sha256'],
             'isolation': saved['isolation'], 'candidates': plan['candidates'], 'development': selection,
             'phase_wall_seconds': saved['phase_wall_seconds']}, target, predictions['metric_value'])


def compare(case, seed, spec, jobs):
    task = task_from(case)
    arms, predictions = {}, {}
    truth = None
    for arm in spec['arms']:
        report, target, prediction = evidence(jobs[task.name, seed, arm], len(jobs))
        if truth is not None and not truth.equals(target):
            raise ValueError('Different evaluation panels')
        truth = target
        arms[arm], predictions[arm] = report, prediction
    for field in ('population_sha256', 'targets_sha256', 'source_sha256', 'splits_sha256', 'evaluator_sha256',
                  'grader_sha256', 'baseline_metric_value', 'index_sha256'):
        if len({arm[field] for arm in arms.values()}) != 1:
            raise ValueError('Different ' + field)
    order = arms['guided']['sealed']['class_order']
    if any(arm['sealed']['class_order'] != order or arm['index_sha256'] != spec['index_sha256']
           for arm in arms.values()):
        raise ValueError('Class order or index changed')
    contrasts = {}
    for a, b in spec['comparisons']:
        same = np.array_equal(predictions[a], predictions[b])
        interval = [0., 0.] if same else paired_interval(
            task, truth.target.to_numpy(), predictions[a], predictions[b],
            np.asarray(order) if task.classification else None, truth.unit.to_numpy(), seed, trials=1000)
        gain = (arms[a]['metric_value'] - arms[b]['metric_value']) * (1 if task.higher else -1)
        contrasts[a + '-' + b] = {'gain': gain, 'paired_95_interval': interval, 'identical': same}
    return {'name': task.name, 'seed': seed, 'units': int(truth.unit.nunique()), 'arms': arms, 'contrasts': contrasts}


def gate(spec, results):
    expected = {(case['task']['name'], seed) for case in spec['cases'] for seed in spec['seeds']}
    panels = {(row['name'], row['seed']): row['contrasts'] for row in results}
    if set(panels) != expected or len(panels) != len(results):
        raise ValueError('Missing or duplicate panel')
    required = {'-'.join(pair) for pair in spec['comparisons']}
    if any(set(panel) != required for panel in panels.values()):
        raise ValueError('Missing policy comparison')
    confirmed = sorted(name for name in {name for name, _ in panels}
                       if all((panels[name, seed]['balanced-single']['paired_95_interval'] or [0])[0] > 0
                              for seed in spec['seeds']))
    safe = all(item[k]['paired_95_interval'] and item[k]['paired_95_interval'][1] >= 0
               for item in panels.values() for k in ('balanced-single', 'balanced-guided'))
    return {'confirmed': confirmed, 'safe': safe, 'passed': len(confirmed) >= 2 and safe}


def report(root, spec, jobs):
    proposals = {}
    for (name, seed, arm), folder in jobs.items():
        if arm == 'guided':
            continue
        receipt = read(folder / 'task.json')['planning_receipt']
        if proposals.setdefault(name + '-' + arm, receipt) != receipt:
            raise ValueError('Seed-specific proposal')
    results = [compare(case, seed, spec, jobs) for case in spec['cases'] for seed in spec['seeds']]
    data = {'protocol_sha256': sha(SPEC), 'script_sha256': sha(Path(__file__)),
            'workflow_sha256': sha(Path(workflow.__file__)), 'implementation_sha256': implementation_sha256(),
            'design_sha256': sha(root / 'design.json'), 'proposals': proposals, 'results': results,
            'gate': gate(spec, results)}
    pin(root / 'report.json', data)
    print(json.dumps(data['gate']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['propose', 'run', 'report', 'restore'])
    parser.add_argument('root', type=Path)
    parser.add_argument('--interpreter', type=Path)
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == 'propose':
        propose(root / 'proposals', args.interpreter, args.weights)
    elif args.stage == 'restore':
        archive = read(ROOT / 'ballot-c65-results.json')
        spec = read(SPEC)
        if archive['protocol_sha256'] != sha(SPEC):
            raise ValueError('Protocol mismatch')
        for case in spec['cases']:
            for arm in spec['arms']:
                if arm == 'guided':
                    continue
                tag = case['task']['name'] + '-' + arm
                directory = root / 'proposals' / tag
                directory.mkdir(exist_ok=False, parents=True)
                saved = archive['proposals'][tag]
                path = directory / 'votes.jsonl'
                path.write_text(''.join(json.dumps(row) + '\n' for row in [saved['inference'], *saved['rows']]))
                contract = ballot.compile_contract(base(case, spec, arm), path)
                if contract['planning_receipt'] != saved:
                    raise ValueError('Planning evidence mismatch')
                pin(directory / 'registered.json', contract)
    else:
        spec = read(SPEC)
        jobs = contracts(root, spec)
        if args.stage == 'run':
            run(root, spec, jobs)
        report(root, spec, jobs)


if __name__ == '__main__':
    main()
