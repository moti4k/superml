"""Acquire public data by pinned checksum, run the four trials, verify paired scores and serving."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

from . import temporal_audit as audit
from ml_system import cross_market, hourly, panel, quotes, temporal_run, time_predict
from ml_system.fit_budget import sha
from ml_system.sealed import read

M4 = 'https://raw.githubusercontent.com/Mcompetitions/M4-methods/6c1067e5a57161249b17289a565178dc7a3fb3ca'
ETT = 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07'
ARCHIVE = '6c0f887e1f319f1b089eab9935ba5fa780ef90a214b8eda09584ac50e8ffcee7'
TASKS = {'C76':(quotes,'quotes'), 'C77':(panel,'panel'), 'C78':(hourly,'hourly'), 'C79':(cross_market,'cross')}


def url(name):
    if name.endswith('.csv.gz'):
        date, symbol = name[:-7].rsplit('-',1)
        return 'https://datasets.tardis.dev/v1/binance-futures/quotes/'+date.replace('-','/')+'/'+symbol+'.csv.gz'
    if name.startswith('ETTh'):
        return ETT+'/ETT-small/'+name
    return M4+'/Dataset/'+name[:-4].split('-')[1].title()+'/'+name


def verify_or_fetch(path, endpoint, expected, download):
    if not path.exists() and download:
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp)/'download'
            subprocess.run(['curl','-fsSL','--retry','2','--max-time','180',endpoint,'-o',part],check=True)
            if sha(part) != expected:
                raise ValueError('Historical snapshot drift: '+endpoint)
            os.link(part,path)
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f'Provide {path.name} with its pinned SHA256 or use --download')


def acquire(raw, report, download):
    raw.mkdir(parents=True,exist_ok=True)
    for task in TASKS:
        for name,checksum in report[task]['receipt']['inputs'].items():
            verify_or_fetch(raw/name,url(name),checksum,download)
    rar = raw/'submission-118.rar'
    ref = raw/'submission-118.csv'
    verify_or_fetch(rar,M4+'/Point%20Forecasts/submission-118.rar',ARCHIVE,download)
    if not ref.exists() and download:
        with tempfile.TemporaryDirectory(dir=raw) as tmp:
            part = Path(tmp)/ref.name
            with part.open('wb') as output:
                subprocess.run(['bsdtar','-xOf',rar,ref.name],stdout=output,check=True)
            if sha(part) != audit.REFERENCE:
                raise ValueError('Reference CSV changed')
            os.link(part,ref)
    if sha(ref) != audit.REFERENCE:
        raise ValueError('Unexpected submission file')
    return ref


def serve(task,root,raw):
    choices = read(root/'selection.json')
    if task in ('C77','C78'):
        for g in choices:
            source = raw/(g+'-train.csv')
            if task == 'C78' and g != 'Hourly':
                continue
            result = time_predict.apply(root,g,source)
            with np.load(root/'export'/(g+'.npz'),allow_pickle=False) as outputs:
                np.testing.assert_array_equal(result.to_numpy(),outputs[choices[g]['selected']])
    else:
        day = '2024-09-01' if task == 'C76' else '2025-05-01'
        cutoff = pd.Timestamp(day+' 00:30:00').value//1000
        for key, choice in choices.items():
            sym = key.split('-')[0]
            other = 'ETHUSDT' if sym == 'BTCUSDT' else 'BTCUSDT'
            peer = raw/f'{day}-{other}.csv.gz' if task == 'C79' else None
            row = time_predict.apply(root,key,raw/f'{day}-{sym}.csv.gz',peer=peer,cutoff=cutoff)
            k = choice['selected'] if task == 'C79' else choice['decision']['forecast']
            forecast = pd.read_parquet(root/'export'/(key+'.parquet')).loc[cutoff,k]
            np.testing.assert_allclose(row.forecast_bps.iloc[0],forecast,rtol=0.,atol=1e-10)


def compare(actual, expected):
    if actual['reference'] != expected['reference'] or actual['evaluator'] != expected['evaluator']:
        raise ValueError('Reference or evaluator drift')
    for k in TASKS:
        a, b = actual[k],expected[k]
        for field in ('contract','code','versions','inputs'):
            if a['receipt'][field] != b['receipt'][field]:
                raise ValueError(f'{k} {field} changed')
        if a['panels'] != b['panels'] or a.get('quality') != b.get('quality'):
            raise ValueError(f'{k} results changed')


def run(path, download):
    raw = path/'raw'
    expected = read(audit.OUTPUT)
    ref = acquire(raw,expected,download)
    runs = []
    for task,(adapter,name) in TASKS.items():
        spec = read(audit.HERE/(name+'-'+task.lower()+'.json'))
        root = path/task
        hide = []
        if task == 'C78':
            hide = [path/'C77/data/private/Hourly.parquet',path/'C77/report.json']
        temporal_run.run(spec,raw,root,adapter,hide)
        serve(task,root,raw)
        runs.append(root)
    report,errors = audit.build(runs,ref)
    compare(report,expected)
    import gzip
    archive = audit.OUTPUT.with_suffix('.errors.json.gz')
    if sha(archive) != expected['errors'] or gzip.decompress(archive.read_bytes()) != errors:
        raise ValueError('Changed series errors')
    temporal_run.pin(path/'reproduction.json',report)
    print('All four trials matched')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--download',action='store_true',help='Fetch missing public archives and the reference CSV')
    args = parser.parse_args()
    run(args.directory.resolve(),args.download)
