import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.system import anchor_predict, anchor_transfer, anchor_trial, origins_audit as audit
from ml_system import anchor, forecast, origins, workflow
from ml_system.fit_budget import sha
from ml_system.sealed import read


class OriginsTests(unittest.TestCase):
    def setUp(self):
        study = read(audit.SPEC)
        self.spec = audit.contract(study,study['cases'][0],'2020-03-01')
        dates = pd.date_range('2012-01-01','2020-03-31')
        self.data = pd.DataFrame(dict(date=dates,value=dates.month+np.sin(np.arange(len(dates)))))

    def test_future_and_gap_have_no_effect(self):
        history, labels = forecast.split(self.data,self.spec)
        self.assertEqual(str(history.index[-1].date()),'2020-02-28')
        other = self.data.copy()
        other.loc[other.date>='2020-02-29','value'] = 1e5
        prefix, changed = forecast.split(other,self.spec)
        self.assertFalse(labels.equals(changed))
        self.assertTrue(prefix.equals(history))
        blocks, (_,_,test), plan = origins.make(prefix,self.spec)
        self.assertEqual(plan,origins.make(history,self.spec)[2])
        self.assertEqual(test.lag35.iloc[-1],history.loc['2020-02-22'])
        for folds in blocks.values():
            for x,_,valid,_ in folds:
                self.assertEqual(len(x),728)
                self.assertLess(x.index[-1]+pd.Timedelta(days=1),valid.index[0])
                self.assertLess(valid.index[-1],labels.index[0])
        with self.assertRaises(ValueError):
            origins.make(origins.series(other),self.spec)

    def test_calendar_offsets_survive_missing_rows(self):
        history,_ = forecast.split(self.data,self.spec)
        date = pd.Timestamp(self.spec['origin'])
        day = date - pd.Timedelta(days=35)
        x = origins.features(history.drop(day),pd.date_range(date,periods=2))
        self.assertTrue(np.isnan(x.lag35.iloc[0]))
        self.assertEqual(x.lag35.iloc[1],history.loc[day+pd.Timedelta(days=1)])
        with self.assertRaisesRegex(ValueError,'Incomplete historical'):
            origins.make(history.drop(day),self.spec)

    def test_fail_closed(self):
        for bad in (dict(gap=-1),dict(horizon=35),dict(max_fits=29),dict(minimum_gain=np.nan),
                    dict(offset_days=dict(self.spec['offset_days'],recent=[85,40,35]))):
            with self.assertRaises(ValueError):
                origins.validate({**self.spec,**bad})
        for frame in (self.data.iloc[::-1],pd.concat([self.data,self.data.tail(1)]),self.data.iloc[:-8]):
            with self.assertRaises(ValueError):
                forecast.split(frame,self.spec)
        history,_ = forecast.split(self.data,self.spec)
        with self.assertRaises(ValueError):
            origins.make(history.iloc[-1000:],self.spec)
        with self.assertRaises(ValueError):
            forecast.split(self.data,dict(self.spec,mode='forecast'))

    def test_closed_form(self):
        a = np.zeros(2)
        p = np.array([1.,2.])
        for target,expected in [(p,1.),(-p,0.),(p*.4,.4),(p*2,1.)]:
            self.assertAlmostEqual(anchor.weight([anchor.moments(target,a,p)]),expected)
        self.assertEqual(anchor.weight([anchor.moments(a,p,p)]),1.)
        # A long segment contributes more than a short one with the same residual ratio.
        self.assertAlmostEqual(anchor.weight([anchor.moments(p,a,p),anchor.moments(a,a,2*p)]),.2)
        with self.assertRaises(ValueError):
            anchor.moments([np.nan], [0], [1])
        with self.assertRaises(ValueError):
            anchor.blend(a,p,1.1)

    def test_archived_study(self):
        report = read(audit.REPORT)
        stats = audit.summarize(report)
        self.assertEqual(stats['fits'],480)
        self.assertFalse(any(stats['gates'].values()))
        self.assertEqual(stats['matched'],{'season':16})
        report['panels'][0]['sse']['recent'] += 1
        with self.assertRaises(ValueError):
            audit.summarize(report)
        report['panels'].pop()
        with self.assertRaises(ValueError):
            audit.summarize(report)

    def test_weight_replay(self):
        report = read(anchor_trial.REPORT)
        results = anchor_trial.summarize(report)
        wins = sum(r['rmse']['model']>r['rmse']['recent_weight'] for r in results.values())
        self.assertEqual(wins,3)
        report['panels'][0]['held']['ax'] += 100
        with self.assertRaises(ValueError):
            anchor_trial.summarize(report)

    def test_external_panel_replay(self):
        study = read(anchor_transfer.REPORT)
        summary = anchor_transfer.summarize(study)
        self.assertEqual(len(summary['results']),4)
        self.assertEqual(sum(r['rows'] for r in study['panels']),448)
        self.assertEqual(sum(r['parent']['receipt']['fits']['attempts'] for r in study['panels']),480)
        for r in study['panels']:
            blocks = r['choice']['blocks']['recent']
            self.assertEqual([b['rows'] for b in blocks],[28]*3)
            self.assertAlmostEqual(r['choice']['weights']['recent_weight'],anchor.weight(blocks))
        study['panels'][0]['choice']['weights']['recent_weight'] += .001
        with self.assertRaises(ValueError):
            anchor_transfer.summarize(study)

    @unittest.skipUnless(workflow.MACOS_SANDBOX.is_file(),'macOS isolation integration')
    def test_history_only_export_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder, cfg, csv = root/'work',root/'contract.json',root/'series.csv'
            forecast.pin(cfg,dict(self.spec,mode='forecast'))
            self.data[self.data.date<'2020-02-29'].to_csv(csv,index=False)
            result = forecast.run(cfg,csv,folder)
            self.assertNotIn('scores',result)
            self.assertFalse((folder/'private/targets.parquet').exists())
            output = folder/'export/forecast.csv'
            self.assertEqual(len(pd.read_csv(output)),28)
            first = sha(output)
            self.assertEqual(forecast.run(cfg,csv,folder),result)
            self.assertEqual(first,sha(output))
            alt = anchor_predict.export(folder)
            self.assertEqual(alt,anchor_predict.export(folder))
            self.assertEqual(len(pd.read_csv(alt)),28)
            self.assertEqual(first,sha(output))
            alt.write_text('broken')
            with self.assertRaisesRegex(ValueError,'blend export'):
                anchor_predict.export(folder)
            output.write_text('broken')
            with self.assertRaisesRegex(ValueError,'seal'):
                forecast.finish(folder)

    def test_evaluation_labels_are_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'series.csv'
            self.data.to_csv(path,index=False)
            forecast.prepare(root/'work',path,self.spec)
            target = root/'work/private/targets.parquet'
            self.assertEqual(len(pd.read_parquet(target)),28)
            forecast.check_inputs(root/'work',self.spec)
            target.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'inputs'):
                forecast.check_inputs(root/'work',self.spec)
