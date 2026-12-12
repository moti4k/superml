"""Plan, fit and audit a CSV contract in one command using local votes or a local MLX model."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from . import ballot, selection_audit, workflow
from .campaign.blind import digest
from .fit_budget import sha
from .sealed import read, write


def run(contract, csv, output, *, votes=None, weights=None, interpreter=None, held_copies=(), isolation='auto'):
    contract, csv, output = (Path(path).resolve() for path in (contract, csv, output))
    payload = read(contract)
    mode = workflow.isolation_mode(isolation)
    if mode == 'phases':
        raise ValueError('Use filesystem isolation for a planned comparison')
    if votes and weights:
        raise ValueError('Choose saved votes or live proposals')
    if mode != 'macos' and weights:
        raise ValueError('Live MLX proposals require Apple Silicon. Supply frozen votes for Linux.')
    if any(output.is_relative_to(Path(p).resolve()) for p in (csv, *held_copies)):
        raise ValueError('The run must be separate from masked inputs')
    output.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(output / '.plan-lock.sqlite3', timeout=0)) as lock:
        lock.execute('begin immediate')
        folder = output / 'plan'
        registered = folder / 'registered.json'
        trace = folder / 'votes.jsonl'
        if not folder.exists():
            if not votes and not (weights and interpreter):
                raise ValueError('Provide votes or an MLX interpreter with local weights on the first run')
            with tempfile.TemporaryDirectory(dir=output) as temp:
                stage = Path(temp) / 'plan'
                ballot.prepare(payload, stage)
                path = stage / 'votes.jsonl'
                if votes:
                    shutil.copyfile(votes, path)
                else:
                    prefix = workflow.sandbox_command([csv, *(Path(p).resolve() for p in held_copies)])
                    workflow.command(('-c', workflow.ISOLATION_PROBE, csv, *held_copies), prefix=prefix)
                    import subprocess
                    subprocess.run([*prefix, interpreter, '-m', 'benchmarks.system.skill_logits', stage, weights],
                                   check=True, env={**os.environ, 'HF_HUB_OFFLINE': '1'})
                compiled = ballot.compile_contract(payload, path)
                write(stage / 'registered.json', compiled)
                write(stage / 'inputs.json', {'contract_sha256': digest(payload), 'data_sha256': sha(csv),
                                             'registered_sha256': sha(stage / 'registered.json'),
                                             'votes_sha256': sha(path)})
                stage.rename(folder)
        recorded = read(folder / 'inputs.json')
        if (recorded != {'contract_sha256': digest(payload), 'data_sha256': sha(csv),
                         'registered_sha256': sha(registered), 'votes_sha256': sha(trace)}
                or votes and sha(Path(votes)) != recorded['votes_sha256']
                or weights and sha(Path(weights) / 'model.safetensors') != payload['ballot']['weights_sha256']):
            raise ValueError('Cannot resume with different data, contract, model or votes')
        result = workflow.run(registered, csv, output / 'run', isolation=mode, held_copies=held_copies)
        audit = selection_audit.audit(output / 'run')
        receipt = read(registered)['planning_receipt']
        summary = {'plan': recorded, 'candidates': receipt['candidates'], 'wins': receipt['wins'],
                   'disagreement': receipt['disagreement'], 'sources': [x['id'] for x in receipt['references']],
                   'selection': audit, 'evaluation': result['evaluation'], 'export': result['export'],
                   'isolation': result['isolation'], 'workflow_result_sha256': sha(output / 'run/result.json'),
                   'selection_audit_sha256': sha(Path(selection_audit.__file__)), 'entrypoint_sha256': sha(Path(__file__))}
        path = output / 'summary.json'
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=output) as temp:
                stage = Path(temp) / 'summary.json'
                write(stage, summary)
                stage.rename(path)
        if summary != read(path):
            raise ValueError('The completed plan did not reproduce its original summary')
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('contract', type=Path)
    parser.add_argument('csv', type=Path)
    parser.add_argument('output', type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--votes', type=Path)
    source.add_argument('--weights', type=Path)
    parser.add_argument('--interpreter', type=Path)
    parser.add_argument('--hide-held-copy', type=Path, action='append', default=[])
    parser.add_argument('--isolation', choices=['auto', 'macos', 'linux'], default='auto')
    args = parser.parse_args()
    summary = run(args.contract, args.csv, args.output, votes=args.votes, weights=args.weights,
                  interpreter=args.interpreter, held_copies=args.hide_held_copy, isolation=args.isolation)
    print(json.dumps({key: summary['evaluation'][key] for key in
                      ('task', 'metric', 'metric_value', 'baseline_metric_value', 'paired_95_interval')}, indent=2))


if __name__ == '__main__':
    main()
