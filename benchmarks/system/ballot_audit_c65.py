"""Verify the C65 cross-task results and replay every development selection without fitting."""

import argparse
import json
from pathlib import Path

from ml_system import ballot, selection_audit, workflow
from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.sealed_search import implementation_sha256
from . import ballot_trial as trial

REPORT = trial.ROOT / 'ballot-c65-results.json'


def audit(spec, report, root=None):
    if report['gate'] != trial.gate(spec, report['results']):
        raise ValueError('Promotion result changed')
    attempts = 0
    expected = {case['task']['name']: case for case in spec['cases']}
    if set(report['proposals']) != {f'{name}-{a}' for name in expected for a in spec['arms'] if a != 'guided'}:
        raise ValueError('Proposal coverage mismatch')
    panels = {}
    for row in report['results']:
        arms = row['arms']
        if set(arms) != set(spec['arms']):
            raise ValueError('Arm coverage changed')
        for field in ('population_sha256', 'targets_sha256', 'splits_sha256', 'source_sha256',
                      'evaluator_sha256', 'grader_sha256', 'metric', 'higher_is_better', 'baseline_metric_value'):
            if len({r[field] for r in arms.values()}) != 1:
                raise ValueError('Unmatched ' + field)
        name, seed = row['name'], row['seed']
        for arm, result in arms.items():
            contract = trial.base(expected[name], spec, arm)
            if arm != 'guided':
                receipt = report['proposals'][name + '-' + arm]
                if receipt['votes_sha256'] != digest([receipt['inference'], *receipt['rows']]):
                    raise ValueError('Changed votes')
                if (receipt['planner_sha256'] != sha(Path(ballot.__file__))
                        or receipt['inference']['script_sha256'] != sha(trial.ROOT / 'skill_logits.py')
                        or receipt['candidates'] != result['candidates']):
                    raise ValueError('Planner binding changed')
                contract['planning_receipt'] = receipt
                contract['search'] = {**contract['search'], 'policy': 'registered', 'candidates': receipt['candidates']}
            contract['search'] = {**contract['search'], 'seed': seed}
            sealed = result['sealed']
            budget = sealed['fit_budget']
            if (digest(contract) != result['contract_sha256'] or result['index_sha256'] != spec['index_sha256']
                    or budget['max_fits'] != spec['search']['max_fits'] or budget['development']['ok'] != 9
                    or budget['attempts'] != 9 + budget['refit']['ok'] or not 1 <= budget['refit']['ok'] <= 3
                    or sealed['recipes'] != result['development']['selected']
                    or not result['isolation']['filesystem_and_network_denials_probed']
                    or result['export']['checks'] != {'selected': 'exact', 'baseline': 'exact'}):
                raise ValueError('Unverified budget, selection, isolation or contract')
            attempts += budget['attempts']
            if root is not None:
                tag = f'{name}-{seed}-{arm}'
                folder = root / 'runs' / tag / 'run'
                panel = selection_audit.audit(folder)
                if (panel['selection_sha256'] != sealed['selection_sha256']
                        or panel['pooled_oof'] != result['development']['pooled_oof']
                        or panel['selected'] != sealed['recipes']):
                    raise ValueError('Development replay changed')
                panels[tag] = panel
        for a, b in spec['comparisons']:
            delta = arms[a]['metric_value'] - arms[b]['metric_value']
            contrast = row['contrasts'][a + '-' + b]
            if contrast['gain'] != (delta if arms[a]['higher_is_better'] else -delta):
                raise ValueError('Inconsistent comparison')
    return {'attempts': attempts, 'decisions': len(report['proposals']), 'gate': report['gate'],
            'replayed': len(panels), 'panels': panels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args()
    report = read(REPORT)
    if (sha(REPORT) != 'a104587f2e22c53cef0a5bcd2db7fd1057a70f828d0e6cc3db4c31892998a1b2'
            or report['protocol_sha256'] != sha(trial.SPEC)
            or report['workflow_sha256'] != sha(Path(workflow.__file__))
            or report['script_sha256'] != sha(Path(trial.__file__))
            or report['implementation_sha256'] != implementation_sha256()):
        raise ValueError('C65 implementation or results changed')
    result = audit(read(trial.SPEC), report, args.replay)
    print(json.dumps({'report_sha256': sha(REPORT), 'replay_sha256': sha(Path(selection_audit.__file__)),
                      **result}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
