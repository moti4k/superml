"""Freeze an offline planning comparison before opening any supervised data."""

import argparse
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import gzip
import json

import pandas as pd

from ml_system.campaign.blind import digest
from ml_system.campaign.research_index import DEFAULT, connect, lookup, materialize, sha
from ml_system.recipes import compatible
from ml_system.sealed import read, write
from ml_system.task import Task


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = Path(__file__).with_name('skill-choice-c61.json')
COLUMNS = ('buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety')
CALENDAR = ('hour', 'weekday', 'month', 'workingday')
TASKS = {
    'vehicles': Task('vehicles', 'target', 'accuracy', 'iid', categorical=COLUMNS),
    'comments': Task('comments', 'target', 'average_precision', 'group', group='group', text='text'),
    'energy': Task('energy', 'target', 'rmse', 'time', time='day', gap=1, calendar=CALENDAR),
}


def menu(task):
    inputs = task.categorical or task.calendar or (task.text,)
    frame = pd.DataFrame({key: [0 if key in task.calendar else 'example'] for key in inputs})
    control, *bank = compatible(task, frame, include_paired=True)
    return control.name, {item.name: item.hypothesis for item in bank}


def skill_text(spec, original):
    """Treat both arms as historical benchmark data, including the arm called current."""
    archive = Path(__file__).with_name('c65') / 'skill-inputs.json.gz'
    data = json.loads(gzip.decompress(archive.read_bytes()))
    name = 'original' if original else 'current'
    arm = data['arms'][name]
    if data['skills'] != spec['skills'] or data['arms']['original']['revision'] != spec['snapshot']:
        raise ValueError('Wrong C61 skill snapshot')
    # Only use digests for verification. Outcome fields stay out of the input packet.
    expected = {
        'original': 'b46d7bcb0a4faee88ec45a1f2b421037697a20168e2314de197c4c1e9ee822b5',
        'current': '33269e9e7f3288b49f79be7afbf1db1e2fbc30633ad1ff846f91f1bd0425b847',
    }
    if sha256(arm['text'].encode()).hexdigest() != expected[name]:
        raise ValueError('Changed C61 skill text')
    return arm['text']


def suggestions(database, case):
    hits = lookup(database, case['description'], available=case['traits'], exclude=case['exclude'], limit=40)
    result = []
    for hit in hits:
        if hit['status'] != 'experimental_candidate':
            continue
        guide = hit['guide']
        text = ' '.join((hit['title'], guide['benefit'], guide['usage']))
        if any(alias.replace('-', ' ') in text.lower().replace('-', ' ') for alias in case['exclude']):
            continue
        result.append({'id': hit['id'], 'text': text, 'sources': [source['id'] for source in hit['sources']]})
        if len(result) == 3:
            break
    return result


def register():
    spec = read(PROTOCOL)
    skills = {name: skill_text(spec, name == 'original') for name in ('original', 'current')}
    cases = {}
    with materialize(DEFAULT) as path, closing(connect(path)) as database:
        if sha(path) != spec['index_sha256']:
            raise ValueError('Restore the registered C61 research snapshot')
        for case in spec['cases']:
            name = case['name']
            control, choices = menu(TASKS[name])
            cases[name] = {'description': case['description'], 'control': control, 'choices': choices,
                           'task': asdict(TASKS[name]), 'suggestions': suggestions(database, case)}
    return {'protocol_sha256': sha(PROTOCOL), 'weights_sha256': spec['weights_sha256'],
            'skills': skills, 'cases': cases}


def prompts(packet):
    for arm in ('original', 'current', 'indexed'):
        skill = packet['skills']['original' if arm == 'original' else 'current']
        for name, case in packet['cases'].items():
            notes = '\n'.join(item['text'] for item in case['suggestions']) if arm == 'indexed' else ''
            choices = case['choices']
            order = sorted(choices)
            for offset in range(len(order)):
                rotated = order[offset:] + order[:offset]
                options = '\n'.join(f'{chr(65+pos)}. {key}: {choices[key]}' for pos, key in enumerate(rotated))
                prompt = (f'Offline ML planning reference:\n{skill}\nAdditional hypotheses:\n{notes}\n'
                          f'Task: {case["description"]}\nThe fixed baseline is {case["control"]}. '
                          'Choose the single most promising challenger for held performance alongside it. '
                          'Each method has the same three development folds. All implementations are available. '
                          'No tools or web access. Answer with only one uppercase letter.\n' + options + '\nAnswer:')
                yield {'arm': arm, 'case': name, 'order': rotated, 'prompt': prompt}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    packet = register()
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'registration.json', packet)
    write(args.output / 'prompts.json', {'registration_sha256': digest(packet), 'prompts': list(prompts(packet))})
    for name, case in packet['cases'].items():
        print(name, len(case['choices']), [row['id'] for row in case['suggestions']])
    print('skills', {name: sha256(text.encode()).hexdigest() for name, text in packet['skills'].items()})


if __name__ == '__main__':
    main()
