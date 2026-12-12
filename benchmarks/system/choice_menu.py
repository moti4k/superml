"""Replay a complete fixed menu and quantify sensitivity to balanced option order."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import read

from .skill_choice import PROTOCOL, TASKS, register
from .skill_trial import setup, train, evaluate, pin

ROOT = Path(__file__).parent
SPEC = ROOT / 'choice-menu-c64.json'


def inventory(spec, packet):
    return {(case['name'], seed, choice) for case in spec['cases'] for seed in spec['seeds']
            for choice in packet['cases'][case['name']]['choices']}


def run(work, output, spec, packet, protocol):
    jobs = {}
    sources = [work / 'c61', work / 'c62']
    if not all(path.is_dir() for path in sources):
        raise ValueError('Provide the prior run directory for sandbox isolation')
    output.mkdir(exist_ok=True)
    frozen = {'protocol_sha256': sha(SPEC), 'parent_sha256': digest(packet), 'decisions': {
        name: {key: {'selected': key} for key in case['choices']} for name, case in packet['cases'].items()}}
    pin(output / 'menu.json', frozen)
    for case in spec['cases']:
        options = dict(spec, cases=[case], arms=list(frozen['decisions'][case['name']]))
        group, files = setup(options, frozen, work / 'data', output)
        jobs.update(group)
        sources.extend(files)
    if (set(jobs) != inventory(spec, packet) or len(jobs) != protocol['expected_arms']
            or len(jobs) * spec['search']['max_fits'] > protocol['max_fits']):
        raise ValueError('Menu completeness or cost violation')
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda location: train(location, jobs, sources), jobs.values()))
        grades = list(pool.map(evaluate, jobs.values()))
    return [{'case': case, 'seed': seed, 'challenger': key, 'grade': row}
            for (case, seed, key), row in zip(jobs, grades, strict=True)]


def compare(spec, packet, rows, orders, reference):
    bank = {(entry['case'], entry['seed'], entry['challenger']): entry['grade'] for entry in rows}
    if len(rows) != len(bank) or set(bank) != inventory(spec, packet):
        raise ValueError('Incomplete or duplicate menu')
    expected = {(row['name'], row['seed']): row['arms'] for row in reference['results']}
    fits = 0
    for (name, seed, option), result in bank.items():
        control = expected[name, seed]['original']
        receipt = result['sealed']
        if (result['candidates'] != [packet['cases'][name]['control'], option]
                or result['export']['checks'] != {'selected': 'exact', 'baseline': 'exact'}
                or receipt['fit_budget']['attempts'] > spec['search']['max_fits']
                or any(result[k] != control[k] for k in ('targets_sha256', 'population_sha256', 'splits_sha256',
                        'source_sha256', 'implementation_sha256', 'grader_sha256', 'evaluator_sha256',
                        'baseline_metric_value', 'metric', 'higher_is_better'))):
            raise ValueError('Unmatched menu comparison')
        fits += receipt['fit_budget']['attempts']
        for arm in expected[name, seed].values():
            if arm['candidates'] == result['candidates'] and (
                    arm['sealed']['predictions_sha256'] != receipt['predictions_sha256']
                    or arm['metric_value'] != result['metric_value']):
                raise ValueError('C61 forecasts did not reproduce')
    panel = {}
    for row in orders['choices']:
        name, arm = row['case'], row['arm']
        if row['winners']['original'] != reference['freeze']['decisions'][name][arm]['selected']:
            raise ValueError('Original C61 winner changed')
        panel.setdefault(name, {})[arm] = {
            design: mean(bank[name, seed, key]['metric_value'] for seed in spec['seeds'])
            for design, key in row['winners'].items()}
    summary = {}
    for name in packet['cases']:
        scores = panel[name]
        contrasts = {}
        for a, b in [('indexed', 'original'), ('current', 'original'), ('indexed', 'current')]:
            gains = {key: (value - scores[b][key]) * (1 if TASKS[name].higher else -1)
                     for key, value in scores[a].items()}
            contrasts[a + '-' + b] = {'range': [min(gains.values()), max(gains.values())],
                                      'wins': sum(value > 0 for value in gains.values()), 'gains': gains}
        summary[name] = {'metric': TASKS[name].metric, 'scores': scores, 'contrasts': contrasts}
    return {'fits': fits, 'seconds': sum(row['fit_seconds'] for row in bank.values()), 'tasks': summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    spec, packet, protocol = read(PROTOCOL), register(), read(SPEC)
    if digest(packet) != protocol['registration']:
        raise ValueError('Planning inputs changed')
    orders = ROOT / 'choice-order-c63-results.json'
    reference = ROOT / 'skill-choice-c61-results.json'
    work = args.work.resolve()
    output = work / 'c64'
    rows = run(work, output, spec, packet, protocol)
    pin(output / 'grades.json', rows)
    summary = compare(spec, packet, rows, read(orders), read(reference))
    pin(output / 'report.json', {'script_sha256': sha(Path(__file__)), 'protocol_sha256': sha(SPEC),
                                 'orders_sha256': sha(orders), 'reference_sha256': sha(reference),
                                 'summary': summary, 'results': rows})
    print(summary)


if __name__ == '__main__':
    main()
