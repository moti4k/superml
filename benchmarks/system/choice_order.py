"""Reorder whole balanced choice cycles without reading any task labels."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import read, write

from .skill_audit import digest_file
from .skill_choice import prompts, register
from .skill_trial import decode_votes


ROOT = Path(__file__).parent
SPEC = ROOT / 'choice-order-c63.json'
ORIGINAL = ROOT / 'skill-choice-c61-votes.jsonl'


def cycles(packet, designs):
    seen = set()
    for row in prompts(packet):
        names = row['order']
        if names != sorted(names):
            continue
        prefix, suffix = row['prompt'].rsplit('Answer with only one uppercase letter.\n', 1)
        options = dict(zip(names, [line[3:] for line in suffix.splitlines()[:-1]], strict=True))
        for design in ['original', *designs]:
            if design == 'original':
                base = names
            elif design == 'reverse':
                base = names[::-1]
            else:
                base = sorted(names, key=lambda x: sha256((design + ':' + x).encode()).digest())
            for i in range(len(base)):
                order = base[i:] + base[:i]
                key = row['case'], row['arm'], tuple(order)
                if key in seen:
                    raise ValueError('Duplicate balanced cycle')
                seen.add(key)
                if design == 'original':
                    continue
                menu = ''.join(f'{chr(65+j)}. {options[x]}\n' for j, x in enumerate(order))
                yield design, {**row, 'order': order, 'prompt': prefix + 'Answer with only one uppercase letter.\n' + menu + 'Answer:'}


def summarize(packet, designs, rows, reference):
    votes = {}
    for (design, prompt), row in zip(cycles(packet, designs), rows, strict=True):
        if (any(row[k] != prompt[k] for k in ('case', 'arm', 'order'))
                or sha256(prompt['prompt'].encode()).hexdigest() != row['prompt_sha256']):
            raise ValueError('Changed prompt or position')
        group = votes.setdefault((row['case'], row['arm']), {}).setdefault(design, {})
        for name, value in zip(row['order'], row['logits'], strict=True):
            if not isfinite(value):
                raise ValueError('Nonfinite choice score')
            group.setdefault(name, []).append(value)
    results = []
    for (case, arm), groups in votes.items():
        winners = {'original': reference[case][arm]['selected']}
        for design, values in groups.items():
            winners[design] = min(values, key=lambda key: (-mean(values[key]), key))
        results.append({'case': case, 'arm': arm, 'winners': winners, 'stable': len(set(winners.values())) == 1})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--votes', type=Path, default=ROOT / 'choice-order-c63-votes.jsonl')
    args = parser.parse_args()
    spec, packet = read(SPEC), register()
    if digest(packet) != spec['parent_registration_sha256']:
        raise ValueError('C61 inputs changed')
    inputs = {'registration_sha256': digest(packet), 'protocol_sha256': sha(SPEC),
              'prompts': [row for _, row in cycles(packet, spec['orders'])]}
    if args.prepare:
        args.prepare.mkdir(exist_ok=False)
        write(args.prepare / 'registration.json', packet)
        write(args.prepare / 'prompts.json', inputs)
        return
    header, *rows = [json.loads(line) for line in args.votes.read_text().splitlines()]
    prior, *baseline = [json.loads(line) for line in ORIGINAL.read_text().splitlines()]
    if (header != {**prior, 'prompts_sha256': digest_file(inputs)}
            or sha(ORIGINAL) != '4aea8c68caded6fddd9fdfe07bb87d7d261b40cd1422e00262cbd83e290a0707'
            or sha(ROOT / 'skill_logits.py') != header['script_sha256']):
        raise ValueError('Changed inference inputs or model')
    results = summarize(packet, spec['orders'], rows, decode_votes(packet, baseline))
    print(json.dumps({'protocol_sha256': sha(SPEC), 'votes_sha256': sha(args.votes), 'script_sha256': sha(Path(__file__)),
                      'new_votes': len(rows), 'tokens': sum(row['tokens'] for row in rows),
                      'seconds': round(sum(row['seconds'] for row in rows), 4),
                      'stable': sum(row['stable'] for row in results), 'choices': results}, indent=2))


if __name__ == '__main__':
    main()
