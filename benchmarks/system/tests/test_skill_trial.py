"""Protect the choice experiment from position bias, invalid recipes and missing controls."""

from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from benchmarks.system.skill_choice import prompts
from benchmarks.system.skill_trial import decode_votes, gate
from benchmarks.system import skill_audit as audit
from benchmarks.system.choice_order import cycles, summarize
from benchmarks.system import choice_menu
from ml_system.campaign import research_index as index
from ml_system.sealed_search import create_plan
from ml_system.task import Task


class SkillTrialTests(unittest.TestCase):
    def test_whole_menu_replays_original_predictions_and_preserves_every_design(self):
        spec, packet = audit.read(audit.PROTOCOL), audit.register()
        orders = audit.read(audit.ROOT / 'choice-order-c63-results.json')
        original = audit.read(audit.ROOT / 'skill-choice-c61-results.json')
        report = audit.read(audit.ROOT / 'choice-menu-c64-results.json')
        rows = report['results']
        self.assertEqual(report['script_sha256'], audit.sha(Path(choice_menu.__file__)))
        self.assertEqual(report['reference_sha256'], audit.sha(audit.ROOT / 'skill-choice-c61-results.json'))
        self.assertEqual(report['orders_sha256'], audit.sha(audit.ROOT / 'choice-order-c63-results.json'))
        self.assertEqual(report['protocol_sha256'], audit.sha(choice_menu.SPEC))
        self.assertEqual(len(rows), audit.read(choice_menu.SPEC)['expected_arms'])
        summary = choice_menu.compare(spec, packet, rows, orders, original)
        self.assertEqual(summary, report['summary'])
        self.assertLessEqual(summary['fits'], audit.read(choice_menu.SPEC)['max_fits'])
        for task in summary['tasks'].values():
            for result in task['contrasts'].values():
                self.assertEqual(set(result['gains']), {'original', 'reverse', 'sha256-1', 'sha256-2'})
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            choice_menu.compare(spec, packet, rows[:-1], orders, original)
        rows[0]['grade']['targets_sha256'] = 'another'
        with self.assertRaisesRegex(ValueError, 'Unmatched'):
            choice_menu.compare(spec, packet, rows, orders, original)

    def test_order_challenge_preserves_position_balance_and_recipe_descriptions(self):
        names = ['alpha', 'beta', 'gamma', 'delta', 'epsilon']
        choices = {name: 'description of ' + name for name in names}
        packet = {'skills': {'original': 'first', 'current': 'second'},
                  'cases': {'demo': {'control': 'base', 'choices': choices,
                                     'description': 'demo', 'suggestions': []}}}
        votes, counts = [], Counter()
        for design, row in cycles(packet, ['reverse']):
            self.assertEqual(design, 'reverse')
            for position, name in enumerate(row['order']):
                counts[row['arm'], position, name] += 1
                self.assertIn(f"{chr(65+position)}. {name}: {choices[name]}\n", row['prompt'])
            scores = [20 * (position == 0) + (name == 'beta') for position, name in enumerate(row['order'])]
            votes.append({**row, 'prompt_sha256': sha256(row['prompt'].encode()).hexdigest(), 'logits': scores})
        self.assertEqual(len(counts), 3 * len(names)**2)
        self.assertEqual(set(counts.values()), {1})
        reference = {'demo': {arm: {'selected': 'beta'} for arm in ('original', 'current', 'indexed')}}
        self.assertTrue(all(result['stable'] for result in summarize(packet, ['reverse'], votes, reference)))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            list(cycles(packet, ['reverse', 'reverse']))
        with self.assertRaises(ValueError):
            summarize(packet, ['reverse'], votes[:-1], reference)
        votes[0]['prompt_sha256'] = 'substituted'
        with self.assertRaisesRegex(ValueError, 'Changed prompt'):
            summarize(packet, ['reverse'], votes, reference)

    def test_followup_rejects_substituted_holdout_and_unrelated_idea(self):
        planning = audit.read(audit.ROOT / 'skill-choice-c61-results.json')
        followup = audit.read(audit.ROOT / 'text-weight-c62-results.json')
        spec = audit.read(audit.ROOT / 'text-weight-c62.json')
        self.assertFalse(audit.audit_text(spec, followup, planning)['promoted'])
        with self.assertRaisesRegex(ValueError, 'absent'):
            audit.audit_text({**spec, 'idea': 'another-idea'}, followup, planning)
        next(row for row in followup['results'] if row['case'] == 'comments')['targets_sha256'] = 'another'
        with self.assertRaisesRegex(ValueError, 'different comment'):
            audit.audit_text(spec, followup, planning)

    def test_followup_is_queryable_and_excluded_from_all_linked_tasks(self):
        spec = audit.read(audit.PROTOCOL)
        entries = audit.observations(spec, audit.read(audit.ROOT / 'skill-choice-c61-results.json'),
                                     audit.read(audit.ROOT / 'text-weight-c62.json'),
                                     audit.read(audit.ROOT / 'text-weight-c62-results.json'))
        original = audit.sha(index.DEFAULT)
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'derived.sqlite3'
            audit.publish(path, spec['index_sha256'], entries)
            with self.assertRaises(ValueError):
                audit.publish(path, spec['index_sha256'], entries)
            with closing(index.connect(path)) as db:
                for (key, _, aliases, _), n in zip(entries, [2, 12], strict=True):
                    method = index.details(db, key)
                    receipt, = [source['body'] for source in method['sources'] if ':held:' in source['id']]
                    self.assertFalse(receipt['default_promoted'])
                    self.assertEqual(len(receipt['comparisons']), n)
                    self.assertTrue(any(c['gain'] < 0 for c in receipt['comparisons']))
                    available = method['guide']['requires']
                    def ids(excluded):
                        return {hit['id'] for hit in index.lookup(db, method['title'], available=available,
                                                                 exclude=excluded, limit=20)}
                    self.assertIn(key, ids([]))
                    for alias in aliases:
                        self.assertNotIn(key, ids([alias]))
        self.assertEqual(original, audit.sha(index.DEFAULT))

    def test_choice_is_balanced_even_when_every_first_position_wins(self):
        packet = {'skills': {'original': 'first', 'current': 'second'},
                  'cases': {'demo': {'control': 'base', 'choices': {'left': 'X', 'right': 'Y'},
                                     'description': 'demo', 'suggestions': []}}}
        votes = []
        for row in prompts(packet):
            scores = [10 * (position == 0) + (name == 'right') for position, name in enumerate(row['order'])]
            votes.append({**row, 'prompt_sha256': sha256(row['prompt'].encode()).hexdigest(), 'logits': scores})
        results = decode_votes(packet, votes)
        self.assertEqual(results['demo']['indexed']['selected'], 'right')
        with self.assertRaises(ValueError):
            decode_votes(packet, votes[:-1])
        votes[0]['order'].reverse()
        with self.assertRaisesRegex(ValueError, 'rotation'):
            decode_votes(packet, votes)

    def test_control_and_budget_are_enforced_before_fit(self):
        train = pd.DataFrame({'value': range(15), 'target': range(15)})
        task = Task('example', 'target', 'rmse', 'iid')

        def plan(names, limit=8):
            options = {'policy': 'registered', 'slots': 2, 'finalists': 2, 'max_fits': limit, 'candidates': names}
            return create_plan(train, pd.DataFrame({'value': [20]}), task, options, [{}, {}, {}], {},
                               {'contest': 'demo'}, None)

        base = 'linear_onehot'
        other = 'hist_ordinal'
        for names in ([other, base], [base, base], [base, 'text_word'], [base], [base, other, 'extra_trees_ordinal']):
            with self.assertRaisesRegex(ValueError, 'Registered candidates'):
                plan(names)
        with self.assertRaisesRegex(ValueError, 'max_fits'):
            plan([base, other], 7)
        self.assertEqual(plan([base, other])['candidates'], [base, other])

    def test_overlapping_seeds_cannot_replace_independent_families(self):
        spec = {'primary': ['indexed', 'original'], 'seeds': [1, 2],
                'cases': [{'name': name, 'prior_use': name == 'old'} for name in ('one', 'two', 'old')]}
        rows = [{'name': case['name'], 'seed': seed,
                 'contrasts': {'indexed-original': {'paired_95_interval': [0.01, 0.02]}}}
                for case in spec['cases'] for seed in spec['seeds']]
        self.assertTrue(gate(spec, rows)['passed'])
        rows[2]['contrasts']['indexed-original']['paired_95_interval'] = [0., 0.]
        self.assertFalse(gate(spec, rows)['passed'])
        with self.assertRaises(ValueError):
            gate(spec, rows[:-1])
