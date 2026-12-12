from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmarks.system import distinct_audit, distinct_trial, subset_audit, subset_trial
from ml_system import ensemble_audit, sealed
from ml_system.screening import distinct
from ml_system.sealed import read
from ml_system.subsets import choose
from ml_system.task import Task


class ScreeningTests(unittest.TestCase):
    def run_screen(self, task, y, preds, count=2):
        half = len(y)//2
        a = np.arange(half)
        folds = [(a, a+half), (a+half, a)]
        calls = set()

        def run(name, fold):
            self.assertNotIn((name, fold), calls)
            calls.add((name, fold))
            return preds[name]

        result = distinct(list(preds), run, folds, task, y,
                          np.unique(y) if task.classification else None, count, .001)
        return result['distinct_forecasts'], calls

    def test_probabilities_and_no_repeat_fits(self):
        task = Task('classes', 'target', 'accuracy', 'group')
        y = np.array([0, 1, 0, 1])
        a = np.array([[.9, .1], [.2, .8]])
        screen, calls = self.run_screen(task, y, {'a': a, 'near': a + [.0001, -.0001],
                                                 'other': a[:, ::-1], 'failed': None})
        self.assertEqual(screen['retained'], ['a', 'other'])
        self.assertEqual(screen['promoted'], ['other'])
        self.assertEqual(screen['discarded'], ['near'])
        self.assertEqual(len(calls), 6)
        self.assertNotIn(('near', 1), calls)

    def test_no_backfill_and_constant_training_target(self):
        task = Task('r', 'target', 'rmse', 'time')
        preds = dict(a=np.zeros(2), b=np.full(2, .001))
        screen, calls = self.run_screen(task, np.array([-1., 1., 0., 0.]), preds)
        self.assertEqual(screen['retained'], ['a'])
        self.assertEqual(len(calls), 3)
        screen, _ = self.run_screen(task, np.array([0., 0., -100., 100.]), preds)
        self.assertCountEqual(screen['retained'], ['a', 'b'])

    def test_output_specific_distance_and_rmsle(self):
        task = Task('r', ['p', 'q'], 'rmsle', 'group')
        train = np.array([[0., 1.], [1e6, 2.]])
        a = np.array([[1e6, 1.], [1e6, 2.]])
        screen, _ = self.run_screen(task, np.vstack([train, a]),
                                    dict(a=a, b=a + [500., 0.], c=a + [0., .1]))
        self.assertEqual(screen['retained'], ['a', 'c'])
        self.assertEqual(screen['discarded'], ['b'])

    def test_c66_integrity(self):
        spec = read(distinct_trial.SPEC)
        report = read(distinct_audit.REPORT)
        rows = report['results']
        self.assertEqual(distinct_audit.summarize(spec, rows), report['summary'])
        with self.assertRaisesRegex(ValueError, 'Missing'):
            distinct_audit.summarize(spec, rows[:-1])
        rows[0]['arms']['registered']['screen_sha256']['linear_onehot'] = 'edited'
        with self.assertRaisesRegex(ValueError, 'screen_sha256'):
            distinct_audit.summarize(spec, rows)


class SubsetTests(unittest.TestCase):
    task = Task('r', 'target', 'rmse', 'time')

    def test_sensitivity_scores_raw_rows_and_detects_reversal(self):
        forecasts = dict(a=np.array([10., 2., 2.]), b=np.array([0., 2., 3.]))
        result = ensemble_audit.sensitivity(self.task, np.zeros(3), None, [1, 1, 1], forecasts, ['a'], ['a', 'b'])
        self.assertEqual(result['nonpositive_when_omitted'], [0])
        self.assertGreater(result['pooled_gain'], 0)
        self.assertLess(result['fold_gains'][-1], 0)

    def test_audit_works_with_only_development_data(self):
        with tempfile.TemporaryDirectory() as temp:
            location = Path(temp) / 'run'
            csv = Path(temp) / 'train.csv'
            csv.write_text('day,x,y\n' + ''.join(f'{i},{i%5},{i%5 + i//8}\n' for i in range(80)))
            contract = {'task': {'name': 'demo', 'target': 'y', 'metric': 'rmse', 'split': 'time',
                                 'time': 'day', 'gap': 1},
                        'search': {'slots': 3, 'folds': 3, 'finalists': 3, 'max_fits': 13,
                                   'policy': 'distinct_forecasts'}}
            sealed.prepare(contract, csv, location)
            (location / 'private').rename(Path(temp) / 'denied')
            csv.unlink()
            sealed.fit(location)
            (location / 'sealed').rename(Path(temp) / 'exports')
            selected = location / 'search/selection.json'
            before = selected.read_bytes()
            report = ensemble_audit.audit(location)
            self.assertEqual(report['scope'], 'development_only')
            self.assertEqual(report['original'], read(selected)['frozen_holdout_recipes'])
            self.assertEqual(before, selected.read_bytes())
            with next((location / 'search/attempts').glob('*.npy')).open('ab') as stream:
                stream.write(b'edited')
            with self.assertRaisesRegex(ValueError, 'predictions changed'):
                ensemble_audit.audit(location)

    def test_pair_can_beat_triple_without_tuning(self):
        a = np.ones(6)
        result = choose(self.task, np.zeros(6), None, [2, 2, 2], dict(a=a, b=-a, c=9*a))
        self.assertEqual(result['selected'], ['a', 'b'])
        self.assertEqual(len(result['trials']), 4)
        self.assertFalse(result['trials'][-1]['eligible'])
        with self.assertRaises(ValueError):
            choose(self.task, np.zeros(6), None, [2, 2, 1], dict(a=a, b=-a))

    def test_one_large_fold_cannot_force_a_blend(self):
        a = np.array([10., 1., 1.])
        b = np.array([-10., 2., 2.])
        result = choose(self.task, np.zeros(3), None, [1, 1, 1], dict(a=a, b=b))
        self.assertGreater(result['trials'][0]['gain'], 0)
        self.assertEqual(result['selected'], ['a'])

    def test_archive_and_fold_influence(self):
        result = subset_audit.audit()
        self.assertEqual(result['summary']['extra_fits'], 4)
        pm = result['sensitivity']['pm-2014-271']
        self.assertGreater(pm['pooled_gain'], 0)
        self.assertLess(pm['gain_omitting_each_fold'][0], 0)
        self.assertLess(pm['held_interval'][1], 0)
        self.assertAlmostEqual(subset_audit.pooled('rmse', [1., 3.], [3, 1]), np.sqrt(3.))
        with self.assertRaises(ValueError):
            subset_audit.pooled('auc', [.1, .9], [3, 1])
        row = read(subset_trial.REPORT)['results'][0]
        row['choice']['decision']['trials'][0]['pooled'] += 1
        with self.assertRaisesRegex(ValueError, 'fold aggregation'):
            subset_audit.diagnose(row, read(distinct_audit.REPORT)['results'][0]['arms']['registered'])
