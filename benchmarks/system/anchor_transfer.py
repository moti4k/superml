"""C72 transfer the frozen annual correction to four further daily series."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from ml_system import anchor, forecast, origins, workflow
from ml_system.fit_budget import sha
from ml_system.sealed import read
from . import anchor_trial as trial, origins_trial as base
from .origins_audit import stored

SPEC = base.SPEC.with_name('anchor-c72.json')
REPORT = SPEC.with_name('transfer-c72')/'results.json'


def normalize(path):
    name = path.stem
    if name == 'wiki':
        d = pd.read_csv(path)
        v = pd.Series(d.y.to_numpy(), index=pd.to_datetime(d.ds))
    elif name == 'sun':
        d = pd.read_csv(path, sep=';', header=None)
        v = pd.Series(d[4].to_numpy(), index=pd.to_datetime(dict(year=d[0],month=d[1],day=d[2])))
        v = v[v >= 0]
    elif name == 'river':
        d = pd.read_csv(path, sep='\t', comment='#', dtype=str).iloc[1:]
        v = pd.Series(pd.to_numeric(d.iloc[:,3], errors='coerce').to_numpy(),index=pd.to_datetime(d.datetime))
    elif name == 'bitcoin':
        d = pd.read_csv(path, usecols=['time','TxCnt'])
        v = pd.Series(d.TxCnt.to_numpy(), index=pd.to_datetime(d.time))
    else:
        raise ValueError(name)
    if name != 'wiki':
        v = v.loc['2010-01-01':'2024-12-31']
    return v.dropna().astype(float).rename('value').rename_axis('date').to_csv(lineterminator='\n').encode()


def panels(root):
    return {c['name']+'-'+d:(root/'runs'/(c['name']+'-'+d),root/(c['name']+'.csv'))
            for c in read(SPEC)['cases'] for d in c['origins']}


def config():
    return dict(c70=sha(base.SPEC), c71=sha(trial.SPEC), c72=sha(SPEC),
                implementation=forecast.sources(), runner=sha(Path(__file__)),
                anchor=sha(Path(anchor.__file__)), trial=sha(Path(trial.__file__)),
                adapter=sha(Path(base.__file__)))


def prepare(root):
    sources = root/'sources'
    sources.mkdir(exist_ok=True,parents=True)
    forecast.pin(root/'design.json',config())
    for case in read(SPEC)['cases']:
        raw = sources/(case['name']+'.csv')
        if not raw.exists():
            with urlopen(case['url'],timeout=120) as response:
                data = response.read()
            raw.write_bytes(data)
        csv = root/raw.name
        data = normalize(raw)
        if not csv.exists():
            csv.write_bytes(data)
        if csv.read_bytes()!=data or sha(csv)!=case['csv_sha256']:
            raise ValueError('Changed snapshot '+case['name'])
        for date in case['origins']:
            p = root/'runs'/(case['name']+'-'+date)
            p.mkdir(exist_ok=True,parents=True)
            task = base.contract(read(base.SPEC),case,date)
            task.update(output_policy='recent',transfer_sha256=sha(SPEC))
            history,_ = forecast.split(pd.read_csv(csv),task)
            origins.make(history,task)
            forecast.pin(p/'contract.json',task)


def freeze(root):
    seals = {}
    for key,(p,_) in panels(root).items():
        decision, preds = trial.build(p/'run',read(trial.SPEC))
        csv = p/'blends.csv'
        data = preds.rename_axis('date').to_csv().encode()
        if not csv.exists():
            csv.write_bytes(data)
        if csv.read_bytes() != data:
            raise ValueError('Changed predictions')
        forecast.pin(p/'blend.json',dict(**decision,predictions=sha(csv),parent=sha(p/'run/frozen.json')))
        seals[key] = sha(p/'blend.json')
    forecast.pin(root/'sealed.json',seals)


def run(root):
    if not workflow.MACOS_SANDBOX.is_file():
        raise ValueError('The batch uses macOS directory restrictions')
    prepare(root)
    jobs = panels(root)
    hidden = [root/'sources', *root.glob('*.csv')]
    outputs = [root/'graded',REPORT.parent]
    for path in outputs:
        path.mkdir(exist_ok=True)
    def execute(key):
        p,csv = jobs[key]
        hide = [h for h in hidden if h!=csv]+[q for q,_ in jobs.values() if q!=p]+outputs
        forecast.run(p/'contract.json',csv,p/'run',hide=hide,defer=True)
        return key
    with ThreadPoolExecutor(2) as pool:
        for key in pool.map(execute,jobs):
            print('Frozen',key,flush=True)
    denied = [*hidden, *outputs, *(p/'run/private' for p,_ in jobs.values())]
    denied += [p/'run/result.json' for p,_ in jobs.values() if (p/'run/result.json').exists()]
    prefix = workflow.sandbox_command(denied)
    workflow.command(['-c',workflow.ISOLATION_PROBE,*denied],prefix=prefix)
    workflow.command(['-m','benchmarks.system.anchor_transfer',root,'--freeze'],prefix=prefix)
    seals = read(root/'sealed.json')
    out = []
    for key,(p,_) in jobs.items():
        c = read(p/'blend.json')
        csv = p/'blends.csv'
        if (sha(p/'blend.json')!=seals[key] or c['predictions']!=sha(csv)
                or c['parent']!=sha(p/'run/frozen.json')):
            raise ValueError('Changed sealed output')
        r = forecast.finish(p/'run')
        pred = pd.read_csv(csv,index_col='date',parse_dates=['date'],float_precision='round_trip')
        y = origins.series(pd.read_parquet(p/'run/private/targets.parquet'))
        if not y.index.equals(pred.index) or not np.isfinite(pred.to_numpy()).all():
            raise ValueError('Invalid prediction frame')
        out.append(dict(name=r['name'],origin=r['origin'],rows=len(y),choice=c,
                        sse=pred.sub(y,axis=0).pow(2).sum().to_dict(),
                        held=anchor.moments(y,pred.annual,pred.model),
                        parent={k:r[k] for k in ('freeze','receipt','selection','sse','research','versions')}))
    report = dict(design=config(),seals=seals,panels=out)
    summarize(report)
    forecast.pin(root/'graded/report.json',report)
    return report


def summarize(report):
    spec, rule = read(SPEC), read(trial.SPEC)
    expected = {c['name']+'-'+d:c for c in spec['cases'] for d in c['origins']}
    if (report['design']!=config() or set(report['seals'])!=set(expected)
            or len(report['panels'])!=len(expected)):
        raise ValueError('Inconsistent configuration or coverage')
    for r in report['panels']:
        key = r['name']+'-'+r['origin']
        case = expected.pop(key)
        c,h,p = r['choice'],r['held'],r['parent']
        f,receipt = p['freeze'],p['receipt']
        if (stored(c)!=report['seals'][key] or stored(f)!=c['parent']
                or f['inputs']['registration']['source']!=case['csv_sha256']
                or stored(receipt)!=f['receipt_sha256'] or receipt['fits']['attempts']!=30
                or stored(p['selection'])!=receipt['selection'] or receipt['replay']!='exact'
                or c['weights']!=trial.coefficients(rule,c['blocks']) or r['rows']!=28 or h['rows']!=28
                or c['members']!=p['selection']['decisions']['recent']
                or r['sse']['model']!=p['sse']['recent'] or r['sse']['annual']!=p['sse']['lag364']):
            raise ValueError('Mismatched transfer evidence')
        for k,w in c['weights'].items():
            if not np.isclose(r['sse'][k],h['aa']-2*w*h['ax']+w*w*h['xx'],rtol=1e-12,atol=0.):
                raise ValueError('Inconsistent transfer loss')
    results = {c['name']:trial.compare([p for p in report['panels'] if p['name']==c['name']],rule)
               for c in spec['cases']}
    bounds = [v['intervals'][spec['primary']] for v in results.values()]
    return dict(passed=sum(lo>0 for lo,_ in bounds)>=2 and all(hi>=0 for _,hi in bounds),
                results=results,seconds=sum(r['parent']['freeze']['fit_process_seconds'] for r in report['panels']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path,nargs='?')
    parser.add_argument('--freeze',action='store_true')
    args = parser.parse_args()
    if args.freeze:
        freeze(args.directory.resolve())
    else:
        study = run(args.directory.resolve()) if args.directory else read(REPORT)
        print(json.dumps(summarize(study),indent=2))
