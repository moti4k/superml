import re
import tempfile
import unittest
from pathlib import Path

from ml_system.campaign import scorecard as s


class ScorecardTests(unittest.TestCase):
    def test_deadline_cohort_receipts_and_generated_documents(self):
        table = s.build()
        self.assertEqual(table, s.read(s.ROOT/'reports/scorecard-c69.json'))
        self.assertEqual(s.markdown(table), (s.ROOT/'SCORECARD.md').read_text())
        self.assertEqual(table['verified_plans'], 10)
        self.assertEqual(table['official_ranks'], 0)
        for item in table['cases']:
            self.assertTrue(item.get('access') or item['disabled'])
            self.assertTrue(item['measurements'])
            self.assertIsNone(item['rank'])
        self.assertEqual(table['cases'][7]['measurements'][0]['scores']['ordered (selected)'],
                         0.9572668210913529)
        self.assertEqual(table['cases'][5]['measurements'][1]['scores']['objects'], 0.)
        for ref in re.findall(r'\]\(([^)]+)\)', s.markdown(table)):
            self.assertTrue((s.ROOT/ref).is_file(), ref)

    def test_csv_coverage_and_values(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'test.csv'
            for body in ['1,.2\n1,.3\n','1,nan\n2,.1\n','1,.2\n','1,.3\n2,1.1\n']:
                path.write_text('id,score\n'+body)
                with self.assertRaises(ValueError):
                    s.verify_csv(path, dict(sha256=s.sha(path), rows=2, fit_rows=1), 'score')
            path.write_text('id,score\n1,.2\n2,.3\n')
            expected = dict(sha256=s.sha(path), rows=2, fit_rows=1)
            s.verify_csv(path, expected, 'score')
            path.write_text('id,score\n1,.2\n2,.4\n')
            with self.assertRaisesRegex(ValueError, 'Unmatched'):
                s.verify_csv(path, expected, 'score')
