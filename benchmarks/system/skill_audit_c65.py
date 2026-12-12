"""Reconcile the archived planning votes, experimental arms and paired results."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from ml_system import sealed, task
from ml_system.campaign.blind import digest
from ml_system.campaign import insults, research_index
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.sealed_search import implementation_sha256

from .skill_choice import PROTOCOL, TASKS, prompts, register
from .skill_trial import compare, decode_votes, gate
from .text_weight_trial import grade as grade_text


ROOT = Path(__file__).parent
RECEIPTS = {
    'skill-choice-c61-results.json': '84695b21a265f5731bfdbebce74200d58d0b69fea43c97b45ad166106b937b84',
    'text-weight-c62-results.json': 'ff6fef95c0463c18b91e7d9db967b70fe59273cba1cd9bdc4d85c29890301f25',
}


def audit_choices(spec, packet, rows, report):
    choices = decode_votes(packet, rows)
    implementation = implementation_sha256()
    if (digest(packet) != report['freeze']['registration_sha256']
            or {k: v['suggestions'] for k, v in packet['cases'].items()} != report['freeze']['sources']
            or {k: sha256(v.encode()).hexdigest() for k, v in packet['skills'].items()} != report['freeze']['skills_sha256']
            or choices != report['freeze']['decisions'] or gate(spec, report['results']) != report['gate']):
        raise ValueError('Planning inputs, decisions or promotion changed')
    attempts = 0
    for row in report['results']:
        case = packet['cases'][row['name']]
        arms = row['arms']
        if set(arms) != set(spec['arms']):
            raise ValueError('Missing planning arm')
        for field in ('source_sha256', 'population_sha256', 'targets_sha256', 'splits_sha256',
                      'evaluator_sha256', 'implementation_sha256', 'grader_sha256', 'baseline_metric_value'):
            if len({result[field] for result in arms.values()}) != 1:
                raise ValueError('Non-comparable arms')
        for arm, result in arms.items():
            challenger = (next(iter(case['choices'])) if arm == 'neutral'
                          else choices[row['name']][arm]['selected'])
            receipt = result['sealed']
            budget = receipt['fit_budget']
            expected = TASKS[row['name']]
            if (result['candidates'] != [case['control'], challenger]
                    or result['task'] != expected.name or result['metric'] != expected.metric
                    or result['higher_is_better'] != expected.higher
                    or result['implementation_sha256'] != implementation
                    or result['grader_sha256'] != sha(Path(sealed.__file__))
                    or result['evaluator_sha256'] != sha(Path(task.__file__))
                    or receipt['policy'] != ('neutral' if arm == 'neutral' else 'registered')
                    or receipt['baseline']['recipe'] != case['control']
                    or not receipt['recipes'] or not set(receipt['recipes']) <= set(result['candidates'])
                    or result['export']['checks'] != {'selected': 'exact', 'baseline': 'exact'}
                    or result['export']['receipt_sha256'] != digest_file(receipt)
                    or result['export']['registration_sha256'] != receipt['registration_sha256']
                    or result['export']['rows'] != receipt['prediction_rows'] or result['held_rows'] != receipt['prediction_rows']
                    or budget['max_fits'] != spec['search']['max_fits']
                    or budget['attempts'] != 6 + budget['refit']['ok'] or budget['refit']['ok'] not in (1, 2)
                    or budget['attempts'] > spec['search']['max_fits'] or budget['development']['ok'] != 6):
                raise ValueError('Training does not match planning or export receipt')
            attempts += budget['attempts']
        for variant, control in [spec['primary'], *spec['secondary']]:
            delta = arms[variant]['metric_value'] - arms[control]['metric_value']
            if not arms[control]['higher_is_better']:
                delta = -delta
            if row['contrasts'][f'{variant}-{control}']['gain'] != delta:
                raise ValueError('Contrast disagrees with scores')
    return {'promoted': report['gate']['passed'], 'attempts': attempts, 'choices': {
        name: {arm: choice['selected'] for arm, choice in by_arm.items()} for name, by_arm in choices.items()}}


def digest_file(receipt):
    return sha256((json.dumps(receipt, indent=2, allow_nan=False) + '\n').encode()).hexdigest()


def audit_text(spec, report, choices):
    if 'idea:' + spec['idea'] not in {card['id'] for card in choices['freeze']['sources']['comments']}:
        raise ValueError('Follow-up idea absent from the actual planning evidence')
    expected = {(case, seed) for case in spec['cases'] for seed in spec['seeds']}
    outcomes = report['results']
    if len(outcomes) != len(expected) or {(row['case'], row['seed']) for row in outcomes} != expected:
        raise ValueError('Text evaluation panel changed')
    passed = True
    for row in outcomes:
        if row['case'] == 'comments':
            primary, = [panel for panel in choices['results']
                        if panel['name'] == row['case'] and panel['seed'] == row['seed']]
            if row['targets_sha256'] != primary['arms']['indexed']['targets_sha256']:
                raise ValueError('Text follow-up used a different comment holdout')
        if (set(row['scores']) != set(spec['recipes']) or set(row['sealed']['recipes']) != set(spec['recipes'])
                or any(recipe['export'] != 'exact' for recipe in row['sealed']['recipes'].values())
                or set(row['contrasts']) != {'raw-tfidf', 'raw-binary'}):
            raise ValueError('Missing text comparator or replay')
        for control, pair in row['contrasts'].items():
            if row['scores']['raw-nb'] - row['scores'][control] != pair['gain']:
                raise ValueError('Inconsistent text gain')
            passed &= (pair['paired_95_interval'] or [0])[0] > 0
    if passed != report['passed']:
        raise ValueError('Text promotion disagrees with the frozen rule')
    return {'promoted': passed, 'fits': len(outcomes) * len(spec['recipes']), 'idea': spec['idea']}


def regrade(root, spec, report, text_spec, followup):
    """Recompute every score and interval from the original held files without loading pickles."""
    jobs, results = {}, {}
    with TemporaryDirectory() as work:
        for panel in report['results']:
            name, seed = panel['name'], panel['seed']
            for arm, recorded in panel['arms'].items():
                key = name, seed, arm
                location = root / 'c61' / f'{name}-{seed}-{arm}'
                jobs[key] = location
                out = Path(work) / (location.name + '.json')
                sealed.grade(location, out)
                computed = read(out)
                if any(recorded[k] != value for k, value in computed.items()):
                    raise ValueError(f'Held grade changed: {location.name}')
                results[key] = {**recorded, **computed}
            fresh = compare(name, seed, spec, jobs, results)
            if fresh['contrasts'] != panel['contrasts'] or fresh['units'] != panel['units']:
                raise ValueError(f'Paired results changed: {name}-{seed}')
    for row in followup['results']:
        location = root / 'c62' / f"{row['case']}-{row['seed']}"
        archive = root / 'data' / ('380.zip' if row['case'] == 'comments' else row['case'] + '.zip')
        for name, recipe in row['sealed']['recipes'].items():
            if sha(location / (name + '.joblib')) != recipe['model_sha256']:
                raise ValueError('Text model changed')
        if grade_text(location, archive, text_spec) != row:
            raise ValueError(f'Text grade changed: {location.name}')
    return {'planning_arms': len(jobs), 'text_panels': len(followup['results']),
            'paired_contrasts': sum(len(row['contrasts']) for row in report['results'] + followup['results'])}


def observations(spec, planning, text_spec, text):
    """Keep distinct metrics, controls and observed losses, even when a gate fails."""
    names = {case['name']: {case['name'], *case['exclude']} for case in spec['cases']}
    names.update(spam={'spam', 'sms-spam', 'sms-spam-collection'},
                 sentiment={'sentiment', 'sentiment-labelled-sentences', 'sentiment-labeled-sentences'})
    energy = [row for row in planning['results'] if row['name'] == 'energy']
    if any(row['arms']['indexed']['sealed']['recipes'] != ['linear_hour_profile']
           or row['arms']['current']['sealed']['recipes'] != ['linear_calendar'] for row in energy):
        raise ValueError('Calendar comparison changed')
    return [
        ('idea:hour-by-workingday-profile', 'skill-choice-c61-results.json',
         set.union(*(names[case['name']] for case in spec['cases'])), {
             'scope': 'C61 calendar-only forecast. Both seeds reuse one later window with five time blocks.',
             'outcome': 'The hour interaction lost to cyclic calendar Ridge. The paired interval includes zero.',
             'implementation': 'ml_system/recipes.py:131', 'implementation_sha256': sha(ROOT.parents[1] / 'ml_system/recipes.py'),
             'comparisons': [{'case': 'energy', 'metric': 'rmse', 'seed': row['seed'],
                              'candidate': 'linear_hour_profile', 'control': 'linear_calendar',
                              **row['contrasts']['indexed-current']} for row in energy]}),
        ('idea:' + text_spec['idea'], 'text-weight-c62-results.json',
         set.union(*(names[name] for name in text_spec['cases'])), {
             'scope': 'C62 grouped short messages. Overlapping seeds and shared comment split with C61.',
             'outcome': 'Test on sentiment alongside binary features and TF-IDF. Spam gains reversed across seeds.',
             'implementation': 'ml_system/campaign/insults.py:60', 'implementation_sha256': text['implementation_sha256'],
             'comparisons': [{'case': row['case'], 'metric': row['metric'], 'seed': row['seed'],
                              'candidate': 'raw-nb', 'control': control, **pair}
                             for row in text['results'] for control, pair in row['contrasts'].items()]}),
    ]


def attach(db, entries):
    for key, report, aliases, body in entries:
        original, = db.execute('select body from method where id=?', (key,)).fetchone()
        guide = json.loads(original)
        # A report covers multiple panels. Exclude the whole card on any linked destination.
        guide['competitions'] = sorted(set(guide.get('competitions', ())) | aliases)
        guide['validation'] += ' ' + body['scope'] + ' ' + body['outcome']
        db.execute('update method set body=? where id=?', (research_index.canonical(guide), key))
        evidence = key + ':held:' + report
        research_index.add_evidence(db, evidence, 'independent_experiment', 'benchmarks/system/' + report,
                                    {**body, 'report_sha256': RECEIPTS[report], 'default_promoted': False,
                                     'gain_direction': 'positive favors candidate'})
        db.execute('insert into method_evidence values (?,?)', (key, evidence))


def publish(output, parent, entries):
    if output.exists() or output.suffix != '.sqlite3':
        raise ValueError('Choose an unused .sqlite3 destination')
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / 'derived.sqlite3'
        research_index.unpack(research_index.DEFAULT, path, expected=parent)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('pragma foreign_keys=on')
            attach(db, entries)
            manifest = json.loads(db.execute("select body from metadata where name='manifest'").fetchone()[0])
            manifest['followup'] = {'parent_sha256': parent, 'reports': RECEIPTS, 'audit_sha256': sha(Path(__file__))}
            db.execute("update metadata set body=? where name='manifest'", (research_index.canonical(manifest),))
        research_index.validate_snapshot(path)
        output.hardlink_to(path)
    return {'sqlite_sha256': sha(output), 'cards': [key for key, *_ in entries]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regrade', type=Path, help='Original run directory with data/, c61/ and c62/')
    parser.add_argument('--index-out', type=Path, help='Add audited comparisons to a new SQLite snapshot')
    args = parser.parse_args()
    if any(sha(ROOT / name) != checksum for name, checksum in RECEIPTS.items()):
        raise ValueError('Archived measurements changed')
    votes = ROOT / 'skill-choice-c61-votes.jsonl'
    header, *rows = [json.loads(line) for line in votes.read_text().splitlines()]
    report = read(ROOT / 'skill-choice-c61-results.json')
    text_spec = ROOT / 'text-weight-c62.json'
    followup = read(ROOT / 'text-weight-c62-results.json')
    packet = register()
    if (sha(PROTOCOL) != report['protocol_sha256'] or sha(votes) != report['freeze']['votes_sha256']
            or header['model_files']['model.safetensors'] != packet['weights_sha256']
            or header['prompts_sha256'] != digest_file({'registration_sha256': digest(packet), 'prompts': list(prompts(packet))})
            or sha(ROOT / 'skill_logits.py') != header['script_sha256']
            or sha(ROOT / 'skill_trial.py') != report['trial_sha256']
            or sha(text_spec) != followup['protocol_sha256']
            or sha(Path(insults.__file__)) != followup['implementation_sha256']
            or sha(Path(task.__file__)) != followup['evaluator_sha256']
            or sha(ROOT / read(text_spec)['recipe_source']) != followup['recipe_sha256']
            or sha(ROOT / 'text_weight_trial.py') != followup['trial_sha256']):
        raise ValueError('Protocol, votes or trial implementation changed')
    audit = {'planning': audit_choices(read(PROTOCOL), packet, rows, report),
             'weighting': audit_text(read(text_spec), followup, report)}
    if args.regrade:
        audit['regrade'] = regrade(args.regrade, read(PROTOCOL), report, read(text_spec), followup)
    if args.index_out:
        entries = observations(read(PROTOCOL), report, read(text_spec), followup)
        audit['derived_index'] = publish(args.index_out, read(PROTOCOL)['index_sha256'], entries)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
