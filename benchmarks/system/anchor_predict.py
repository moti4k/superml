"""Export an optional C71 alternative from a verified history-only run."""
import argparse
from pathlib import Path

from ml_system import anchor, forecast
from ml_system.fit_budget import sha
from ml_system.sealed import read
from . import anchor_trial


def export(folder):
    task = read(folder/'contract.json')
    if task['mode'] != 'forecast':
        raise ValueError('This export accepts history-only runs')
    report = forecast.finish(folder)
    spec = read(anchor_trial.SPEC)
    selection, output = anchor_trial.build(folder,spec)
    csv = folder/'annual-blend.csv'
    data = output.recent_weight.rename('value').rename_axis('date').to_csv().encode()
    if not csv.exists():
        csv.write_bytes(data)
    if csv.read_bytes() != data:
        raise ValueError('Changed blend export')
    forecast.pin(folder/'annual-blend.json',dict(
        base=spec['base'], anchor=spec['anchor'], coefficient=selection['weights']['recent_weight'],
        equation='model * coefficient + annual * (1 - coefficient)',
        validation=selection['blocks']['recent'], members=selection['members'],
        parent=report['freeze']['receipt_sha256'], output=sha(csv), recipe=sha(anchor_trial.SPEC),
        sources=[sha(Path(m.__file__)) for m in (anchor,anchor_trial)]+[sha(Path(__file__))]))
    return csv


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    print(export(parser.parse_args().folder.resolve()))
