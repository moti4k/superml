"""Turn label-free, position-balanced recipe proposals into a sealed workflow contract."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import pandas as pd

from .campaign.blind import digest
from .campaign.research_index import connect, lookup, materialize, profile_index
from .fit_budget import sha
from .planner import plan
from .sealed import read, task_from, write

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ('alphabetical', 'reverse', 'sha256-1', 'sha256-2')


def register(contract, snapshot=None):
    task = task_from(contract)
    options = contract['search']
    if (contract.get('adapter', 'tabular') != 'tabular' or not task.features
            or options.get('slots') != 3 or options.get('finalists') != 3
            or 'policy' in options or 'candidates' in options or 'planning_receipt' in contract
            or type(options.get('folds')) is not int or options['folds'] < 2
            or type(options.get('max_fits')) is not int or options['max_fits'] < 3 * options['folds'] + 3):
        raise ValueError('Specify CSV features, three open slots, three finalists and a sufficient fit cap')
    if set(task.features).intersection({*task.targets, task.group, task.time, *task.drop}):
        raise ValueError('Input list contains excluded fields')
    # Construct only the declared schema. A data-dependent routing policy is a separate control.
    example = pd.DataFrame({key: ['category' if key in task.categorical or key == task.text else 0]
                            for key in task.features})
    proposal = plan(task, example, {'base_categorical_max_cardinality': 0}, 100, include_paired=True)
    control = proposal['baseline']
    choices = {k: v for k, v in proposal['recipes'].items() if k != control}
    if len(choices) < 2:
        raise ValueError('At least two compatible challengers are required')
    profile = contract['research']
    settings = contract['ballot']
    if settings['mode'] not in ('single', 'balanced', 'no_index'):
        raise ValueError('Unknown planning mode')
    traits = set(profile.get('traits', []))
    traits.add('supervised-classification' if task.classification else 'supervised-regression')
    traits.add('text-input' if task.text else 'tabular-input')
    if task.group:
        traits.add('repeated-entities')
    if task.time:
        traits.add('time-order')
    if task.categorical:
        traits.add('categorical-input')
    exclusions = sorted({profile['contest'], *profile.get('aliases', [])})
    references = []
    with materialize(snapshot if snapshot is not None else profile_index(profile)) as path:
        if not path or sha(path) != settings['index_sha256']:
            raise ValueError('Expected the registered research index')
        if settings['mode'] != 'no_index':
            with closing(connect(path)) as db:
                hits = lookup(db, profile['description'], available=traits, exclude=exclusions,
                              unavailable=profile.get('unavailable', []), limit=40)
            for hit in hits:
                if hit['status'] != 'experimental_candidate':
                    continue
                guide = hit['guide']
                references.append({'id': hit['id'], 'sources': [x['id'] for x in hit['sources']],
                                   'text': ' '.join((hit['title'], guide['benefit'], guide['usage'], guide['validation']))})
                if len(references) == 3:
                    break
    instructions = '\n'.join((ROOT / 'skills' / name / 'SKILL.md').read_text()
                             for name in ('ml-plan', 'ml-research'))
    # The proposal is shared across training seeds. Each sealed fit binds its own seed.
    planning_contract = {**contract, 'search': {k: v for k, v in options.items() if k != 'seed'}}
    return {'contract_sha256': digest(planning_contract), 'name': task.name, 'description': profile['description'],
            'mode': settings['mode'], 'weights_sha256': settings['weights_sha256'],
            'index_sha256': settings['index_sha256'], 'code_sha256': sha(Path(__file__)),
            'folds': options['folds'], 'control': control, 'choices': choices,
            'guided': proposal['screen']['guided'][1:], 'instructions': instructions, 'references': references}


def rotations(names):
    names = sorted(names)
    seen = set()
    for design in DESIGNS:
        if design == 'alphabetical':
            base = names
        elif design == 'reverse':
            base = names[::-1]
        else:
            base = sorted(names, key=lambda x: sha256((design + ':' + x).encode()).digest())
        if tuple(base) in seen:
            continue
        for offset in range(len(names)):
            order = base[offset:] + base[:offset]
            seen.add(tuple(order))
            yield design, order


def prompts(packet):
    notes = '\n'.join(row['text'] for row in packet['references'])
    for design, order in rotations(packet['choices']):
        if packet['mode'] == 'single' and design != DESIGNS[0]:
            break
        options = '\n'.join(f"{chr(65+i)}. {name}: {packet['choices'][name]['hypothesis']}"
                            for i, name in enumerate(order))
        prompt = (f"Offline ML planning reference:\n{packet['instructions']}\nAdditional hypotheses:\n{notes}\n"
                  f"Task: {packet['description']} The fixed baseline is {packet['control']}. "
                  f"Choose the single most promising challenger for held performance alongside it. "
                  f"Each method has the same {packet['folds']} development folds. All implementations are available. "
                  "No tools or web access. Answer with only one uppercase letter.\n" + options + "\nAnswer:")
        yield {'arm': design, 'case': packet['name'], 'order': order, 'prompt': prompt}


def select(packet, votes):
    scores = {}
    for expected, vote in zip(prompts(packet), votes, strict=True):
        if (any(expected[k] != vote[k] for k in ('case', 'arm', 'order'))
                or sha256(expected['prompt'].encode()).hexdigest() != vote['prompt_sha256']):
            raise ValueError('Recipe description, order or planning input changed')
        cycle = scores.setdefault(expected['arm'], {})
        for name, value in zip(vote['order'], vote['logits'], strict=True):
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError('Invalid proposal score')
            cycle.setdefault(name, []).append(value)
    averages = {design: {name: mean(values) for name, values in cycle.items()} for design, cycle in scores.items()}
    ranks = [sorted(cycle, key=lambda key: (-cycle[key], key)) for cycle in averages.values()]
    wins = Counter(order[0] for order in ranks)
    first = min(packet['choices'], key=lambda k: (-wins[k], sum(order.index(k) for order in ranks), k))
    if packet['mode'] == 'single':
        second = ranks[0][1]
    else:
        family = packet['choices'][first]['model']
        alternatives = [name for name in packet['guided'] if name != first]
        second = next((name for name in alternatives if packet['choices'][name]['model'] != family), alternatives[0])
    return {'candidates': [packet['control'], first, second], 'mean_logits': averages,
            'wins': dict(wins), 'disagreement': len(wins) > 1, 'references': packet['references'],
            'packet_sha256': digest(packet), 'planner_sha256': packet['code_sha256']}


def inputs(packet):
    return {'registration_sha256': digest(packet), 'prompts': list(prompts(packet))}


def prepare(contract, directory):
    packet = register(contract)
    directory.mkdir(parents=True, exist_ok=False)
    write(directory / 'registration.json', packet)
    write(directory / 'prompts.json', inputs(packet))


def check_header(packet, header):
    expected = (json.dumps(inputs(packet), indent=2, allow_nan=False) + '\n').encode()
    if (header['prompts_sha256'] != sha256(expected).hexdigest()
            or header['model_files']['model.safetensors'] != packet['weights_sha256']):
        raise ValueError('Model or planning packet does not match the contract')


def compile_contract(contract, votes):
    packet = register(contract)
    header, *rows = [json.loads(line) for line in votes.read_text().splitlines()]
    check_header(packet, header)
    decision = select(packet, rows)
    decision.update(votes_sha256=digest([header, *rows]), inference=header, rows=rows)
    return {**contract, 'planning_receipt': decision, 'search': {
        **contract['search'], 'policy': 'registered', 'candidates': decision['candidates']}}


def verify(contract, snapshot):
    """Reconstruct the proposed slate from the frozen index before any supervised work."""
    receipt = contract.get('planning_receipt')
    if not receipt or not snapshot:
        raise ValueError('Compile the ballot before running the workflow')
    raw = {k: v for k, v in contract.items() if k != 'planning_receipt'}
    raw['search'] = {k: v for k, v in contract['search'].items() if k not in ('policy', 'candidates')}
    packet = register(raw, snapshot)
    check_header(packet, receipt['inference'])
    if (receipt['votes_sha256'] != digest([receipt['inference'], *receipt['rows']])
            or contract['search'].get('policy') != 'registered'
            or contract['search'].get('candidates') != receipt['candidates']
            or any(receipt[k] != value for k, value in select(packet, receipt['rows']).items())):
        raise ValueError('Planning decision no longer matches the executable contract')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('contract', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--compile', action='store_true')
    args = parser.parse_args()
    contract = read(args.contract)
    if args.compile:
        write(args.directory / 'registered.json', compile_contract(contract, args.directory / 'votes.jsonl'))
    else:
        prepare(contract, args.directory)


if __name__ == '__main__':
    main()
