import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.system import stability_audit as audit, stability_trial as trial
from ml_system import stability as s
from ml_system.sealed import read, write


class StabilityTests(unittest.TestCase):
    def test_decision_is_relative_to_the_actual_incumbent(self):
        x = dict(original=['a','b','c'], proposal={'selected':['b','c']}, folds=[{}, {}, {}], split='group',
                 comparison=dict(pooled_gain=.2, gain_omitting_each_fold=[.2,.3,.4], fold_gains=[.4,.4,-.01]))
        self.assertEqual(s.decide(x)[0]['stable'], ['b','c'])
        x['split'] = 'time'
        self.assertEqual(s.decide(x)[1], ['latest_window'])
        x['comparison']['gain_omitting_each_fold'][0] = 0.
        self.assertEqual(s.decide(x)[1], ['depends_on_one_fold','latest_window'])
        x['comparison']['gain_omitting_each_fold'][0] = float('nan')
        with self.assertRaises(ValueError):
            s.decide(x)

    def test_product_and_text_connected_groups(self):
        groups = trial.review_groups(['a','b','b','c','d','e'], ['same','same','other','other','',''])
        self.assertEqual(len(set(groups[:4])), 1)
        self.assertEqual(len(set(groups)), 3)

    def test_reconstruct_scores_and_intervals_and_fail_closed(self):
        summary = audit.audit()
        self.assertEqual(summary['attempts'], 144)
        self.assertFalse(summary['passed'])
        self.assertEqual(summary['comparisons']['stable-incumbent'], dict(wins=1,losses=1,ties=10))
        report = read(audit.REPORT)
        spec = read(trial.SPEC)
        losses = json.loads(gzip.decompress(audit.LOSSES.read_bytes()))
        with self.assertRaisesRegex(ValueError, 'coverage'):
            audit.summarize(spec, report, {})
        losses['airfoil-all-307'][0][-1] += 10
        with self.assertRaisesRegex(ValueError, 'held metric'):
            audit.summarize(spec, report, losses)

    def test_no_inadequate_or_incompatible_budget(self):
        spec = read(trial.SPEC)
        contract = trial.contract(spec, spec['cases'][0], None, 307)
        s.validate(contract)
        contract['search']['max_fits'] = 11
        with self.assertRaisesRegex(ValueError, 'budget'):
            s.validate(contract)

    @unittest.skipUnless(s.workflow.MACOS_SANDBOX.is_file(), 'macOS isolation required')
    def test_isolated_export_resume_and_grade_without_loading_models(self):
        spec = read(trial.SPEC)
        contract = trial.contract(spec, spec['cases'][0], None, 307)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            write(path/'test.json', contract)
            csv = path/'train.csv'
            csv.write_text('setting,x,pressure\n'+''.join(f'{i//2},{i%7},{i%9}\n' for i in range(120)))
            run = path/'run'
            s.run(path/'test.json', csv, run, defer=True)
            self.assertFalse((run/'result.json').exists())
            with patch('joblib.load', side_effect=AssertionError('grader cannot deserialize models')):
                first = s.finish(run)
            self.assertEqual(s.run(path/'test.json', csv, run), first)
            self.assertEqual(first['receipt']['budget']['attempts'], 12)
            with (run/'comparison/stable.parquet').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                s.finish(run)
