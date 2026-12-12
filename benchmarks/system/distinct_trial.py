"""C66. Compare ordinary and distance-aware screening on matched protected panels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_system import workflow
from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import read, task_from, write
from ml_system.sealed_search import implementation_sha256
from .run import normalize_text_group


ROOT = Path(__file__).parent
SPEC = ROOT / 'distinct-c66.json'


def canonical_board(row):
    a = np.asarray(row).reshape(3, 3)
    return min(''.join(np.rot90(grid, k).ravel()) for grid in (a, a[:, ::-1]) for k in range(4))


def load(case, path, year):
    if not path.is_file():
        with urlopen(case['url'], timeout=45) as source:
            data = source.read()
        from hashlib import sha256
        if sha256(data).hexdigest() != case['sha256']:
            raise ValueError(f'Unexpected download for {path.name}')
        path.write_bytes(data)
    if sha(path) != case['sha256']:
        raise ValueError('Archive changed')
    task = task_from(case)
    if task.name == 'sst':
        frame = pd.read_json(path, lines=True)[['text', 'label']]
        frame['normalized'] = 's:' + normalize_text_group(frame.text)
    else:
        with ZipFile(path) as archive:
            if task.name == 'board':
                frame = pd.read_csv(archive.open('tic-tac-toe.data'), names=[*task.categorical, 'label'])
                frame['orbit'] = frame[list(task.categorical)].apply(canonical_board, axis=1)
                if frame.groupby('orbit').label.nunique().max() != 1:
                    raise ValueError('Board symmetry changed the label')
            elif task.name == 'forest':
                frame = pd.read_csv(archive.open('forestfires.csv'))
                frame['location'] = frame.X.astype(str) + '/' + frame.Y.astype(str)
            else:
                data = pd.read_csv(archive.open('PRSA_data_2010.1.1-2014.12.31.csv'))
                data = data.loc[data.year.eq(year)].dropna(subset=['pm2.5'])
                dates = pd.to_datetime(data[['year', 'month', 'day', 'hour']])
                if dates.duplicated().any() or not dates.is_monotonic_increasing:
                    raise ValueError('Unexpected timeline')
                frame = pd.DataFrame({'date': dates.dt.date, 'hour': data.hour, 'month': data.month,
                                      'weekday': dates.dt.weekday, 'workingday': (dates.dt.weekday < 5).astype(int),
                                      'value': data['pm2.5']})
    task.validate(frame)
    return frame


def panels(spec):
    for case in spec['cases']:
        for year in case.get('years', [None]):
            for seed in case['seeds']:
                yield case, year, seed, f"{case['name']}-{year or 'all'}-{seed}"


def contract(spec, case, year, seed, arm):
    options = dict(spec['search'], policy=arm, candidates=case['menu'], seed=seed)
    return {'task': case['task'], 'research': case['research'], 'search': options,
            'year': year, 'protocol_sha256': sha(SPEC), 'archive_sha256': case['sha256']}


def freeze(path, payload):
    if not path.exists():
        write(path, payload)
    if digest(read(path)) != digest(payload):
        raise ValueError('Frozen input changed: ' + path.name)


def run(root, spec):
    sources = root / 'sources'
    sources.mkdir(exist_ok=True, parents=True)
    jobs = {}
    for case, year, seed, key in panels(spec):
        for arm in spec['arms']:
            folder = root / 'runs' / f'{key}-{arm}'
            folder.mkdir(exist_ok=True, parents=True)
            freeze(folder / 'contract.json', contract(spec, case, year, seed, arm))
            jobs[folder] = root / f"{case['name']}-{year or 'all'}.csv"
    freeze(root / 'design.json', {'contracts': {p.name: sha(p / 'contract.json') for p in jobs},
                                'trial': sha(Path(__file__)), 'workflow': sha(Path(workflow.__file__)),
                                'implementation': implementation_sha256()})
    paths = set()
    for case, year, seed, key in panels(spec):
        path = root / f"{case['name']}-{year or 'all'}.csv"
        if path in paths:
            continue
        paths.add(path)
        frame = load(case, sources / case['source'], year)
        data = frame.to_csv(index=False, lineterminator='\n').encode()
        if not path.exists():
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise ValueError('Prepared CSV changed')
        print(path.name, len(frame), flush=True)

    def execute(folder):
        denied = [sources, *(path for path in jobs if path != folder), *(path for path in paths if path != jobs[folder])]
        workflow.run(folder / 'contract.json', jobs[folder], folder / 'run', isolation='macos', held_copies=denied)
        print('sealed', folder.name, flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(execute, jobs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(parser.parse_args().root.resolve(), read(SPEC))
