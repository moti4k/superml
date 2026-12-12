"""C71 reuse the C70 learner fits. Run after the complete parent benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system import anchor, forecast, origins, workflow
from ml_system.fit_budget import FitBudget, sha
from ml_system.sealed import read
from . import origins_audit as audit

SPEC = audit.SPEC.with_name('anchor-c71.json')
REPORT = SPEC.with_name('anchor-c71-results.json')


def build(folder, spec):
    task = read(folder/'contract.json')
    history = origins.series(pd.read_parquet(folder/'history.parquet'))
    blocks, _, _ = origins.make(history,task)
    members = read(folder/'selection.json')['decisions'][spec['base']]
    records = FitBudget(folder/'attempts',task['max_fits']).records()
    files = {(r['recipe'],r['fold']):r for r in records if r['phase']=='development'}
    evidence = {}
    for arm in sorted(set(sum(spec['history'].values(), []))):
        evidence[arm] = []
        for i,(_, fit, test, y) in enumerate(blocks[arm]):
            predictions = []
            for name in members:
                row = files[name,f'{arm}-{i}']
                path = folder/'attempts'/row['artifact']
                if sha(path) != row['artifact_sha256']:
                    raise ValueError('Changed historical prediction')
                predictions.append(np.load(path,allow_pickle=False))
            annual = test[spec['anchor']].fillna(float(np.median(fit))).to_numpy()
            evidence[arm].append(anchor.moments(y,annual,np.mean(predictions,axis=0)))
    weights = coefficients(spec,evidence)
    final = pd.read_parquet(folder/'export/forecasts.parquet')
    a, p = final[spec['anchor']], final[spec['base']]
    output = pd.DataFrame({k:anchor.blend(a,p,w) for k,w in weights.items()},index=final.index)
    return dict(blocks=evidence, weights=weights, members=members), output


def coefficients(spec,evidence):
    return {**spec['controls'], **{k:anchor.weight(b for arm in arms for b in evidence[arm])
                                  for k,arms in spec['history'].items()}}


def freeze(root, out, spec):
    keys = [c['name']+'-'+d for c in read(audit.SPEC)['cases'] for d in c['origins']]
    for key in keys:
        rec, predictions = build(root/'runs'/key/'run',spec)
        path = out/(key+'.csv')
        data = predictions.rename_axis('date').to_csv().encode()
        if not path.exists():
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise ValueError('Prediction replay changed')
        forecast.pin(out/(key+'.json'),dict(**rec,predictions=sha(path)))
    forecast.pin(out/'freeze.json',{k:sha(out/(k+'.json')) for k in keys})


def check_parent(parent, spec):
    """New runs have different timings and absolute path digests."""
    if sha(audit.REPORT) != spec['parent_sha256']:
        raise ValueError('Archived C70 evidence changed')
    audit.validate(parent,read(audit.SPEC))
    for r,p in zip(parent['panels'],read(audit.REPORT)['panels'],strict=True):
        if (any(r[k] != p[k] for k in ('name','origin','rows','sse','schedule'))
                or r['selection']['decisions'] != p['selection']['decisions']
                or r['receipt']['files']['forecast.csv'] != p['receipt']['files']['forecast.csv']):
            raise ValueError('Parent predictions changed')


def run(root, out, spec):
    if not workflow.MACOS_SANDBOX.is_file():
        raise ValueError('The C71 batch replay requires macOS sandbox-exec')
    parent = read(root/'report.json')
    check_parent(parent,spec)
    out.mkdir(exist_ok=True,parents=True)
    config = dict(spec=sha(SPEC), runner=sha(Path(__file__)), implementation=sha(Path(anchor.__file__)),
                  local_parent=sha(root/'report.json'))
    forecast.pin(out/'design.json',config)
    folders = [root/'runs'/k/'run' for k in parent['seals']]
    paths = [root/'sources', *root.glob('*.csv'), root/'report.json', audit.REPORT,
             *(p/'private' for p in folders), *(p/'result.json' for p in folders)]
    prefix = workflow.sandbox_command([*paths,out/'report.json',REPORT])
    workflow.command(['-c',workflow.ISOLATION_PROBE,*paths],prefix=prefix)
    workflow.command(['-m','benchmarks.system.anchor_trial',root,out,'--freeze'],prefix=prefix)
    frozen = read(out/'freeze.json')
    results = []
    for r in parent['panels']:
        key = r['name']+'-'+r['origin']
        folder = root/'runs'/key/'run'
        if r != forecast.finish(folder) or sha(out/(key+'.json')) != frozen[key]:
            raise ValueError('Broken freeze')
        chosen = read(out/(key+'.json'))
        path = out/(key+'.csv')
        y = origins.series(pd.read_parquet(folder/'private/targets.parquet'))
        predictions = pd.read_csv(path,parse_dates=['date'],index_col='date',float_precision='round_trip')
        if sha(path) != chosen['predictions'] or not predictions.index.equals(y.index):
            raise ValueError('Inconsistent forecast')
        loss = predictions.sub(y,axis=0).pow(2).sum()
        held = anchor.moments(y,predictions.annual,predictions.model)
        results.append(dict(name=r['name'],origin=r['origin'],rows=len(y),choice=chosen,
                            held=held,sse=loss.to_dict()))
    report = dict(config=config,freeze=frozen,panels=results)
    summarize(report)
    forecast.pin(out/'report.json',report)
    return report


def summarize(report):
    spec, parent = read(SPEC), read(audit.REPORT)
    if (sha(audit.REPORT) != spec['parent_sha256'] or report['config']['spec'] != sha(SPEC)
            or report['config']['implementation'] != sha(Path(anchor.__file__))
            or report['config']['runner'] != sha(Path(__file__))):
        raise ValueError('Unexpected trial version')
    if set(report['freeze']) != set(parent['seals']):
        raise ValueError('Incomplete cohort')
    for r,p in zip(report['panels'],parent['panels'],strict=True):
        key = r['name']+'-'+r['origin']
        c, h = r['choice'], r['held']
        if (key != p['name']+'-'+p['origin'] or r['rows'] != h['rows'] or r['rows'] != p['rows']
                or report['freeze'][key] != audit.stored(c)
                or c['weights'] != coefficients(spec,c['blocks'])
                or c['members'] != p['selection']['decisions'][spec['base']]
                or r['sse']['model'] != p['sse'][spec['base']] or r['sse']['annual'] != p['sse'][spec['anchor']]):
            raise ValueError('Parent or decision mismatch')
        for k,w in c['weights'].items():
            if not np.isclose(r['sse'][k],h['aa']-2*w*h['ax']+w*w*h['xx'],rtol=1e-12,atol=0.):
                raise ValueError('Held loss mismatch')
    return {case['name']:compare([p for p in report['panels'] if p['name']==case['name']],spec)
            for case in read(audit.SPEC)['cases']}


def compare(rows,spec):
    parent = read(audit.SPEC)
    rng = np.random.default_rng(parent['seed'])
    draws = rng.integers(len(rows),size=(parent['resamples'],len(rows)))
    mse = {m:np.array([r['sse'][m]/r['rows'] for r in rows]) for m in rows[0]['sse']}
    intervals = {}
    for a,b in spec['primary']+spec['secondary']:
        gain = np.sqrt(mse[b][draws].mean(axis=1))-np.sqrt(mse[a][draws].mean(axis=1))
        intervals[a+'-'+b] = np.quantile(gain,[.025,.975]).tolist()
    return dict(rmse={k:float(np.sqrt(v.mean())) for k,v in mse.items()},intervals=intervals,
                weights={k:[r['choice']['weights'][k] for r in rows] for k in spec['history']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path,nargs='?')
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    if args.freeze:
        freeze(args.parent,args.output,read(SPEC))
    else:
        data = run(args.parent.resolve(),args.output.resolve(),read(SPEC)) if args.parent else read(REPORT)
        print(json.dumps(summarize(data),indent=2))
