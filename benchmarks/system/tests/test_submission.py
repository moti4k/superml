import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system import submission as sub, views, workflow
from ml_system.sealed import read


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(name='fixture',id='key',target='outcome',split='group',group='bundle',
                         metric='auc',positive_label='yes',numeric=['x'],extra=['length'],text='text',
                         candidates=['metadata','style','word','mixed','trees'],folds=3,seed=12,
                         max_fits=20,minimum_gain=.001,
                         research=dict(contest='fixture',description='Numeric and short text signals'))
        i = np.arange(120)
        self.data = pd.DataFrame(dict(key=['R'+str(k) for k in i],bundle=i//4,x=i%7,length=i%3,
                                      text=np.where(i%2,'useful text','common phrase'),
                                      outcome=np.where(i%2,'yes','no')))

    def test_require_matched_control_and_budget(self):
        for opt in [dict(max_fits=19),dict(candidates=['metadata','word']),dict(extra=['outcome']),
                    dict(group='text'),dict(folds=1),dict(numeric=['key']),dict(minimum_gain=np.nan)]:
            with self.assertRaises(ValueError):
                views.validate({**self.spec,**opt})

    def test_units_and_gap(self):
        frame = self.data.assign(outcome=np.arange(len(self.data))%2)
        folds = views.blocks(frame,views.validate(self.spec),self.spec)
        self.assertEqual(len(folds),3)
        self.assertEqual(len(np.unique(np.concatenate([b for a,b in folds]))),len(frame))
        for a,b in folds:
            self.assertFalse(set(frame.bundle.iloc[a]) & set(frame.bundle.iloc[b]))
        spec = dict(self.spec,split='time',group=None,time='bundle',gap=2)
        for a,b in views.blocks(frame,views.validate(spec),spec):
            self.assertLess(frame.bundle.iloc[a].max()+2,frame.bundle.iloc[b].min())

    def test_unavailable_fields_and_positive_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'train.csv'
            self.data.assign(after_the_fact=1).to_csv(path,index=False)
            train = sub.table(path,self.spec,'train')
            self.assertNotIn('after_the_fact',train)
            self.assertEqual(train.outcome.iloc[:2].tolist(),[0,1])
            with self.assertRaisesRegex(ValueError,'target'):
                sub.table(path,self.spec,'test')
            with self.assertRaisesRegex(ValueError,'label'):
                sub.table(path,dict(self.spec,positive_label='missing'),'train')
            self.data.assign(key='duplicate').to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,'unique'):
                sub.table(path,self.spec,'train')

    @unittest.skipUnless(workflow.MACOS_SANDBOX.is_file(),'macOS sandbox')
    def test_mask_resume_reorder_and_reject_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cfg,train,test,sample,out,held = [root/k for k in ('contract','train','test','template','run','held')]
            held.write_text('no access')
            self.data.to_csv(train,index=False)
            scoring = self.data.head(3).drop(columns=['outcome','bundle']).assign(key=['0002','0003','0001'])
            scoring.to_csv(test,index=False)
            pd.DataFrame(dict(key=['0003','0001','0002'],outcome=0.)).to_csv(sample,index=False)
            sub.pin(cfg,self.spec)
            report = sub.run(cfg,train,test,sample,out,hide=[held])
            self.assertIsNone(report['external_grade'])
            self.assertEqual(report['refit']['budget']['attempts'],20)
            self.assertEqual(report['refit']['refit_rows'],120)
            result = out/'export/selected.csv'
            saved = pd.read_csv(result,dtype={'key':str})
            self.assertEqual(saved.key.tolist(),['0003','0001','0002'])
            self.assertTrue(saved.outcome.between(0,1).all())
            self.assertEqual(report,sub.run(cfg,train,test,sample,out,hide=[held]))
            with self.assertRaises(ValueError):
                sub.run(cfg,train,test,sample,out,hide=[])
            result.write_text('key,outcome\n0002,0\n')
            with self.assertRaisesRegex(ValueError,'prediction'):
                sub.serve(out,train,test,sample,self.spec,True)
            (out/'selection.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'selection'):
                sub.learn(out,train,self.spec,False)

    def test_regression_and_sample_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            spec = dict(self.spec,candidates=['metadata'],metric='rmse',max_fits=4,split='iid')
            for k in ['text','extra','group','positive_label']:
                del spec[k]
            train,test,sample = [folder/k for k in ('train','test','sample')]
            self.data.assign(outcome=self.data.x*2).to_csv(train,index=False)
            pd.DataFrame(dict(key=['a','b'],x=[1,4])).to_csv(test,index=False)
            pd.DataFrame(dict(key=['b','a'],outcome=0)).to_csv(sample,index=False)
            sub.learn(folder,train,spec,True)
            sub.serve(folder,train,test,sample,spec,False)
            saved = pd.read_csv(folder/'export/selected.csv')
            self.assertGreater(saved.outcome.iloc[0],saved.outcome.iloc[1])
            self.assertEqual(read(folder/'freeze.json')['budget']['attempts'],4)
            pd.DataFrame(dict(key=['b','c'],outcome=0)).to_csv(sample,index=False)
            with self.assertRaisesRegex(ValueError,'Test IDs'):
                sub.serve(folder,train,test,sample,spec,True)
