"""Verify that proposals cannot replace supervised selection or silently change its budget."""

import copy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_system import ballot, plan_run, selection_audit, workflow
from ml_system.campaign.research_index import DEFAULT, materialize
from ml_system.fit_budget import sha
from ml_system.sealed import read, write
from benchmarks.system import ballot_trial as trial
from benchmarks.system import ballot_audit


def simulate(packet):
    rows = []
    for row in ballot.prompts(packet):
        favorite = 'hist_ordinal' if row['arm'] == 'alphabetical' else 'linear_rare'
        logits = [50 * (i == 0) + (name == favorite) for i, name in enumerate(row['order'])]
        rows.append({**row, 'prompt_sha256': sha256(row['prompt'].encode()).hexdigest(), 'logits': logits})
    return rows


class BallotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = read(trial.SPEC)
        cls.contract = trial.base(spec['cases'][0], spec, 'balanced')
        with materialize(DEFAULT) as db:
            cls.contract['ballot']['index_sha256'] = sha(db)
        cls.packet = ballot.register(cls.contract, DEFAULT)

    def test_positions_and_menus(self):
        packet = self.packet
        rows = simulate(packet)
        self.assertEqual(len(rows), 4 * len(packet['choices']))
        self.assertEqual(len({tuple(row['order']) for row in rows}), len(rows))
        for design in ballot.DESIGNS:
            for position in range(len(packet['choices'])):
                options = [row['order'][position] for row in rows if row['arm'] == design]
                self.assertCountEqual(options, packet['choices'].keys())
        result = ballot.select(packet, rows)
        self.assertTrue(result['disagreement'])
        self.assertEqual(result['candidates'], ['linear_onehot', 'linear_rare', 'hist_ordinal'])
        self.assertEqual(result['wins'], {'hist_ordinal': 1, 'linear_rare': 3})
        with self.assertRaises(ValueError):
            ballot.select(packet, rows[:-1])
        rows[0]['logits'][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'score'):
            ballot.select(packet, rows)
        with self.assertRaisesRegex(ValueError, 'order'):
            ballot.select(packet, rows[::-1])

    def test_candidate_panel_bound_before_preparation(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict('os.environ', {workflow.INDEX_ENV: str(DEFAULT)}):
            root = Path(temp)
            contract = self.contract
            ballot.prepare(contract, root / 'plan')
            header = {'prompts_sha256': sha(root / 'plan/prompts.json'),
                      'model_files': {'model.safetensors': self.packet['weights_sha256']}}
            votes = root / 'logits.jsonl'
            votes.write_text(''.join(json.dumps(row) + '\n' for row in [header, *simulate(self.packet)]))
            compiled = ballot.compile_contract(contract, votes)
            compiled['search']['seed'] = 999
            ballot.verify(compiled, DEFAULT)
            for key, value in [('max_fits', 11), ('candidates', ['linear_onehot', 'hist_ordinal', 'linear_rare'])]:
                modified = copy.deepcopy(compiled)
                modified['search'][key] = value
                with self.assertRaises(ValueError):
                    ballot.verify(modified, DEFAULT)
            compiled['planning_receipt']['rows'][0]['logits'][0] += 1
            write(root / 'contract.json', compiled)
            (root / 'input.csv').write_text('x,y\n1,2\n')
            with patch('ml_system.workflow.command', side_effect=AssertionError('fit must not start')):
                with self.assertRaisesRegex(ValueError, 'Planning decision'):
                    workflow.run(root / 'contract.json', root / 'input.csv', root / 'run', isolation='phases')
            self.assertFalse((root / 'run').exists())

    def test_incomplete_or_inconclusive_results_never_pass(self):
        spec = read(trial.SPEC)
        rows = [{'name': case['task']['name'], 'seed': seed, 'contrasts': {
                '-'.join(pair): {'paired_95_interval': [0.1, 0.3]} for pair in spec['comparisons']}}
                for case in spec['cases'] for seed in spec['seeds']]
        self.assertTrue(trial.gate(spec, rows)['passed'])
        with self.assertRaises(ValueError):
            trial.gate(spec, rows[:-1])
        rows[0]['contrasts']['balanced-guided']['paired_95_interval'] = [-0.1, -0.02]
        self.assertFalse(trial.gate(spec, rows)['passed'])
        rows[0]['contrasts']['balanced-guided']['paired_95_interval'] = None
        self.assertFalse(trial.gate(spec, rows)['passed'])
        del rows[-1]['contrasts']['balanced-no_index']
        with self.assertRaises(ValueError):
            trial.gate(spec, rows)

    @unittest.skipUnless(workflow.MACOS_SANDBOX.is_file(), 'requires the macOS sandbox')
    def test_one_command_resumes_and_preserves_a_masked_peer(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict('os.environ', {workflow.INDEX_ENV: str(DEFAULT)}):
            root = Path(temp)
            peer = root / 'another-run'
            peer.mkdir()
            (peer / 'labels').write_text('private')
            contract = root / 'contract.json'
            write(contract, self.contract)
            csv = root / 'table.csv'
            csv.write_text(','.join([*self.contract['task']['features'], 'rings']) + '\n' +
                           ''.join('A,' + ','.join(str(i+j) for j in range(8)) + '\n' for i in range(60)))
            ballot.prepare(self.contract, root / 'plan')
            header = {'prompts_sha256': sha(root / 'plan/prompts.json'),
                      'model_files': {'model.safetensors': self.packet['weights_sha256']}}
            votes = root / 'votes.jsonl'
            votes.write_text(''.join(json.dumps(row) + '\n' for row in [header, *simulate(self.packet)]))
            dest = root / 'output'
            result = plan_run.run(contract, csv, dest, votes=votes, held_copies=[peer])
            self.assertEqual(result['isolation']['additional_held_denials_probed'], 1)
            self.assertEqual(result, plan_run.run(contract, csv, dest, held_copies=[peer]))
            self.assertEqual((peer / 'labels').read_text(), 'private')
            (dest / 'plan/votes.jsonl').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'Cannot resume'):
                plan_run.run(contract, csv, dest, held_copies=[peer])

    def test_trial_links_scores_and_costs_to_receipts(self):
        source = read(ballot_audit.REPORT)
        spec = read(trial.SPEC)
        receipt = ballot_audit.audit(spec, source)
        self.assertEqual(receipt['attempts'], 274)
        self.assertFalse(receipt['gate']['passed'])
        source['results'][0]['arms']['balanced']['metric_value'] += .1
        with self.assertRaisesRegex(ValueError, 'Inconsistent comparison'):
            ballot_audit.audit(spec, source)

    def test_selection_replays_without_any_holdout_labels_and_rejects_changed_forecasts(self):
        from ml_system.sealed import prepare, fit
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            csv = root / 'train.csv'
            csv.write_text('day,x,y\n' + ''.join(f'{i},{i%5},{i%5 + i//8}\n' for i in range(80)))
            contract = {'task': {'name': 'demo', 'target': 'y', 'metric': 'rmse', 'split': 'time',
                                 'time': 'day', 'gap': 1},
                        'search': {'slots': 2, 'folds': 3, 'finalists': 2, 'max_fits': 8}}
            location = root / 'study'
            prepare(contract, csv, location)
            (location / 'private').rename(root / 'denied')
            csv.unlink()
            fit(location)
            result = selection_audit.audit(location)
            self.assertEqual(len(result['folds']), 3)
            self.assertEqual(len(result['pairs']), 1)
            self.assertLess(result['folds'][0]['window'][1], result['folds'][1]['window'][0])
            with next((location / 'search/attempts').glob('*.npy')).open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'predictions changed'):
                selection_audit.audit(location)
