"""C68. Frozen matched comparison with shared development fits and delayed grading."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_system import stability
from ml_system.fit_budget import sha
from ml_system.sealed import read, task_from
from ml_system.stability import freeze

SPEC = Path(__file__).with_name('stability-c68.json')


def panels(spec):
    for case in spec['cases']:
        for year in case.get('years', [None]):
            for seed in case['seeds']:
                key = f"{case['name']}-{year or 'all'}-{seed}"
                yield case, year, seed, key


def review_groups(products, texts):
    """Connected components keep duplicate reviews and product clusters intact."""
    parent, seen = {}, {}
    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for name, text in zip(products, texts, strict=True):
        parent.setdefault(name, name)
        if text:
            parent[find(name)] = find(seen.setdefault(text, name))
    return [find(name) for name in products]


def load(case, directory):
    name = case['name']
    path = directory / (name+'.zip')
    if not path.exists():
        with urlopen(case['url'], timeout=90) as response:
            data = response.read()
        if sha256(data).hexdigest() != case['sha256']:
            raise ValueError('Unexpected source download')
        path.write_bytes(data)
    if sha(path) != case['sha256']:
        raise ValueError('Changed archive ' + name)
    with ZipFile(path) as archive:
        if name == 'airfoil':
            frame = pd.read_csv(archive.open('airfoil_self_noise.dat'), sep='\t',
                                names=['frequency','angle','chord','speed','thickness','pressure'])
            frame['setting'] = frame.groupby(['angle','chord','speed','thickness']).ngroup()
        elif name in ('wine','notes'):
            if name == 'wine':
                frame = pd.read_csv(archive.open('winequality-white.csv'), sep=';')
            else:
                frame = pd.read_csv(archive.open('data_banknote_authentication.txt'),
                                    names=['variance','skew','curtosis','entropy','label'])
            frame['profile'] = frame.groupby(list(frame.columns[:-1])).ngroup()
        elif name == 'reviews':
            raw = pd.read_csv(archive.open('drugLibTrain_raw.tsv'), sep='\t')
            text = raw[['benefitsReview','sideEffectsReview','commentsReview']].fillna('').agg(' '.join, axis=1)
            normalized = text.str.casefold().str.replace(r'\W+', ' ', regex=True).str.strip()
            groups = review_groups(raw.urlDrugName.str.casefold(), normalized)
            frame = pd.DataFrame(dict(text=text, label=raw.rating.ge(8).astype(int), product=groups))
        else:
            if name == 'climate':
                raw = pd.read_csv(archive.open('jena_climate_2009_2016.csv'), usecols=['Date Time','T (degC)'])
                date = pd.to_datetime(raw['Date Time'], format='%d.%m.%Y %H:%M:%S')
                values, count = raw['T (degC)'], 6
            elif name == 'household':
                raw = pd.read_csv(archive.open('household_power_consumption.txt'), sep=';', na_values='?',
                                  usecols=['Date','Time','Global_active_power'])
                date = pd.to_datetime(raw.Date+' '+raw.Time, format='%d/%m/%Y %H:%M:%S')
                values, count = raw.Global_active_power, 60
            else:
                raise ValueError(name)
            # Only exact, non-duplicated grids are eligible.
            if not (date.dt.second.eq(0) & date.dt.minute.mod(60//count).eq(0)).all():
                raise ValueError('Unexpected timestamp resolution')
            data = pd.DataFrame(dict(time=date, value=values))
            hourly = data.groupby(date.dt.floor('h')).agg(rows=('time','size'), n=('time','nunique'),
                                                           valid=('value','count'), value=('value','mean'))
            hourly = hourly.loc[hourly[['rows','n','valid']].eq(count).all(axis=1)]
            dates = hourly.index
            frame = pd.DataFrame(dict(date=dates.date, month=dates.month, hour=dates.hour,
                                      weekday=dates.weekday, workingday=(dates.weekday < 5).astype(int),
                                      value=hourly.value.to_numpy()), index=dates)
    return frame


def contract(spec, case, year, seed):
    return dict(task=case['task'], archive_sha256=case['sha256'], protocol_sha256=sha(SPEC), year=year,
                research=dict(contest=case['name'], description=case['brief']),
                search=dict(spec['search'], seed=seed, candidates=spec['menus'][case['menu']]))


def prepare(root, spec):
    directory = root / 'sources'
    directory.mkdir(exist_ok=True, parents=True)
    for case in spec['cases']:
        frame = load(case, directory)
        for year in case.get('years', [None]):
            data = frame if year is None else frame.loc[frame.index.year == year]
            task_from(case).validate(data)
            path = root / f"{case['name']}-{year or 'all'}.csv"
            content = data.to_csv(index=False, lineterminator='\n').encode()
            if not path.exists():
                path.write_bytes(content)
            if path.read_bytes() != content:
                raise ValueError('Changed CSV')
            print(path.name, len(data), flush=True)


def run(root, spec):
    prepare(root, spec)
    jobs = {}
    for case, year, seed, key in panels(spec):
        folder = root / 'runs' / key
        folder.mkdir(exist_ok=True, parents=True)
        freeze(folder / 'contract.json', contract(spec, case, year, seed))
        jobs[folder] = root / f"{case['name']}-{year or 'all'}.csv"
    lock = dict(protocol=sha(SPEC), script=sha(Path(__file__)), implementation=stability.sources(),
                jobs={p.name:[sha(p / 'contract.json'), sha(src)] for p,src in jobs.items()})
    freeze(root / 'design.json', lock)
    def fit(folder):
        hide = {root / 'sources', *(p for p in jobs if p != folder), *(p for p in jobs.values() if p != jobs[folder])}
        stability.run(folder/'contract.json', jobs[folder], folder/'run', hide=hide, defer=True)
        print('frozen', folder.name, flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fit, jobs))
    freeze(root/'frozen.json', {p.name:sha(p/'run/frozen.json') for p in jobs})
    results = {p.name:stability.finish(p/'run') for p in jobs}
    freeze(root/'report.json', dict(design=lock, frozen_sha256=sha(root/'frozen.json'), results=results))
    print(json.dumps({key:r['scores'] for key,r in results.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    run(args.directory.resolve(), read(SPEC))
