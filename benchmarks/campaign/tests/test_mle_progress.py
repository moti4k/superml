import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.campaign import mle_progress as prog
from benchmarks.campaign import mle_pizza_trial as pizza
from benchmarks.campaign.mle_pizza_audit import auc, replay
from ml_system.sealed import read
from ml_system.campaign import trial_lookup


class CoverageTests(unittest.TestCase):
    def test_controlled_outcomes_and_exclusion(self):
        self.assertEqual(trial_lookup.build(),read(trial_lookup.STORE))
        query = 'binary request metadata word and character features'
        features = ['text-input','tabular-input']
        trials = trial_lookup.context(query,features,['short-text-variation'])['trials']
        self.assertEqual(len(trials),4)
        mixed = next(t for t in trials if t['candidate']=='mixed')
        self.assertEqual(mixed['blocked_by'],['short-text-variation'])
        self.assertLess(mixed['observations'][0]['gain'],0)
        self.assertEqual(trial_lookup.context(query,features,exclude=['random-acts-of-pizza'])['trials'],[])

    def test_transfer_failure_remains_visible(self):
        trials = trial_lookup.context('annual seasonal weight for daily forecasts',
                                      ['target-history','time-order','daily-frequency'])['trials']
        self.assertEqual([x['decision'] for x in trials],['exploratory','failed_transfer_gate'])
        self.assertIn('historical-fold-predictions',trials[1]['missing'])

    def test_complete_denominators(self):
        r = prog.build()
        self.assertEqual(r,read(prog.OUTPUT))
        observed = {v['task'] for v in r['measured']}
        missing = [k for names in r['unmeasured'].values() for k in names]
        self.assertEqual((len(observed),len(set(missing))), (6,69))
        self.assertFalse(observed.intersection(missing))
        self.assertEqual(r['tasks_passing_every_seed'],3)
        self.assertEqual(r['measured'][-1]['distinct_exports'],1)

    def test_changed_threshold(self):
        s,r,h = prog.sources('pizza-c73')
        r['results']['42']['benchmark']['bronze_threshold'] = .99
        with patch.object(prog,'sources',return_value=(s,r,h)),self.assertRaisesRegex(ValueError,'tier'):
            prog.panel('pizza-c73',read(prog.INVENTORY))

    def test_mismatched_selection(self):
        s,r,_ = prog.sources('pizza-c73')
        r['results']['41']['receipt']['refit']['members'] = ['trees']
        with self.assertRaisesRegex(ValueError,'selection'):
            prog.extract('pizza-c73',s,r,41)

    def test_no_outcome_features(self):
        d = {'requester_'+k+'_at_request':1 for k in pizza.NUMERIC}
        d.update(request_id='test',request_title='Please',request_text_edit_aware='Thank you!',
                 unix_timestamp_of_request_utc=12345678,requester_received_pizza=True)
        a = pizza.row(d,False)
        d.update(requester_received_pizza=False,giver_username_if_known='future',request_text='outcome',
                 requester_user_flair='shroom',requester_username='private',request_number_of_comments_at_retrieval=12)
        self.assertEqual(a,pizza.row(d,False))
        self.assertNotIn(pizza.LABEL,a)
        self.assertEqual({pizza.LABEL,'text_group'},set(pizza.row(d,True))-set(a))

    def test_rank_sum_ties(self):
        self.assertEqual(auc([0,1],[.5,.5]),.5)
        self.assertEqual(auc([0,0,1,1],[0.,.5,.5,1.]),.875)
        for values in ([.4,1.5],[.4,np.nan],[0.]):
            with self.assertRaises(ValueError):
                auc([0,1],values)

    def test_grouped_decision(self):
        cfg = {'candidates':['metadata','style','word'],'minimum_gain':.001}
        folds = [(None,np.arange(2*i,2*i+2)) for i in range(3)]
        cache = {(k,i):np.array([.25,.75] if k=='style' else [.9,.1]) for k in cfg['candidates'] for i in range(3)}
        names,scores = replay(cfg,folds,np.array([0,1]*3),cache)
        self.assertEqual(names,['style'])
        self.assertEqual(scores['style'],1.)
        with self.assertRaisesRegex(ValueError,'coverage'):
            replay(cfg,folds[:-1],np.array([0,1]*3),cache)
