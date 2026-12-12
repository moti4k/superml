"""C70 direct forecasting experiment. Freeze every panel before opening grades."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from ml_system import forecast, origins
from ml_system.fit_budget import sha
from ml_system.sealed import read

SPEC = Path(__file__).with_name('origins-c70.json')


def source(root, case):
    name = case['name']
    raw = root/'sources'/(name+'.csv')
    raw.parent.mkdir(exist_ok=True, parents=True)
    if not raw.exists():
        with urlopen(case['url'], timeout=120) as response:
            data = response.read()
        raw.write_bytes(data)
    if name != 'bridge' and sha(raw) != case['raw_sha256']:
        raise ValueError('Raw snapshot changed for '+name)
    d = pd.read_csv(raw)
    if name == 'bridge':
        h = pd.to_datetime(d.Date, format='%m/%d/%Y %I:%M:%S %p')
        if h[h < '2025-01-01'].duplicated().any():
            raise ValueError('Duplicate traffic observation')
        s = d.iloc[:,1].groupby(h.dt.normalize()).sum(min_count=24).dropna().loc[:'2024-12-31']
    elif name == 'births':
        dates = pd.to_datetime(d[['year','month','date_of_month']].rename(columns={'date_of_month':'day'}))
        s = pd.Series(d.births.to_numpy(), index=dates)
    else:
        s = d.set_index(pd.to_datetime(d.Date)).iloc[:,1]
    canonical = s.astype(float).rename('value').rename_axis('date').to_csv(lineterminator='\n').encode()
    csv = root/raw.name
    if (sha256(canonical).hexdigest() != case['csv_sha256']
            or csv.exists() and csv.read_bytes() != canonical):
        raise ValueError('Daily snapshot changed for '+name)
    if not csv.exists():
        csv.write_bytes(canonical)
    return csv


def contract(spec, case, origin):
    keys = ('horizon','gap','train_rows','offset_days','candidates','seed','minimum_gain','max_fits')
    return dict({k:spec[k] for k in keys}, name=case['name'], mode='evaluate', metric='rmse',
                origin=origin, output_policy='matched', protocol_sha256=sha(SPEC),
                research=dict(contest=case['name'], description=case['description']+
                              '. Direct multi-step forecasts with shifted lag and rolling features.'))


def prepare(root):
    spec = read(SPEC)
    panels = {}
    for case in spec['cases']:
        csv = source(root, case)
        frame = pd.read_csv(csv)
        for origin in case['origins']:
            config = contract(spec, case, origin)
            history, _ = forecast.split(frame, config)
            origins.make(history, config)
            key = case['name']+'-'+origin
            panel = root/'runs'/key
            panel.mkdir(exist_ok=True, parents=True)
            forecast.pin(panel/'contract.json', config)
            panels[key] = (panel, csv)
    return panels


def run(root):
    panels = prepare(root)
    design = dict(protocol=sha(SPEC), runner=sha(Path(__file__)), implementation=forecast.sources(),
                  raw={f.name:sha(f) for f in (root/'sources').glob('*.csv')},
                  panels={k:dict(contract=sha(p/'contract.json'), csv=sha(c)) for k,(p,c) in panels.items()})
    forecast.pin(root/'design.json', design)
    def execute(key):
        p, csv = panels[key]
        hide = {root/'sources', *(c for _,c in panels.values() if c != csv),
                *(d for d,_ in panels.values() if d != p)}
        forecast.run(p/'contract.json', csv, p/'run', hide=hide, defer=True)
        return key
    with ThreadPoolExecutor(2) as pool:
        for key in pool.map(execute, panels):
            print('Frozen', key, flush=True)
    seals = {k:sha(p/'run/frozen.json') for k,(p,_) in panels.items()}
    forecast.pin(root/'frozen.json', seals)
    results = [forecast.finish(p/'run') for p,_ in panels.values()]
    forecast.pin(root/'report.json', dict(design=design, seals=seals, panels=results))
    print(sha(root/'report.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    run(parser.parse_args().directory.resolve())
