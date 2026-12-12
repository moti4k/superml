import unittest

import pandas as pd

from ml_system.binary_ledger import audit


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame([
            dict(market='m',id='a',side='yes',decision_us=1,close_us=5,outcome_us=6,fill_us=2,
                 p_yes=.8,mid_yes=.6,yes_won=1,ask=.65,requested=10,filled=5,price=.7,fee=.01,net_cash=1.49),
            dict(market='m',id='b',side='no',decision_us=2,close_us=5,outcome_us=6,fill_us=3,
                 p_yes=.7,mid_yes=.65,yes_won=1,ask=.34,requested=3,filled=3,price=.3,fee=.02,net_cash=-.92),
            dict(market='n',id='c',side='yes',decision_us=1,close_us=6,outcome_us=7,fill_us=None,
                 p_yes=.6,mid_yes=.5,yes_won=0,ask=.53,requested=4,filled=0,price=None,fee=0.,net_cash=0.)
        ])

    def test_partial_pair_and_unfilled(self):
        x = audit(self.rows)
        self.assertAlmostEqual(x['net_cash'],.57)
        self.assertAlmostEqual(x['expected_at_ask'],.63)
        self.assertAlmostEqual(x['execution_difference'],-.13)
        self.assertAlmostEqual(x['forecast_error'],.1)
        self.assertEqual((x['partial'],x['unfilled'],x['unmatched_units']),(1,1,2))
        self.assertNotEqual(x['brier'],x['filled_brier'])
        self.assertIsNone(audit(self.rows.iloc[[2]])['filled_brier'])

    def test_mismatch_and_impossible_outcomes(self):
        for k,v in [('id','b'),('net_cash',0.),('outcome_us',3),('price',float('nan')),('fill_us',5),
                    ('filled',12),('yes_won',0),('decision_us',5),('mid_yes',1.1)]:
            d = self.rows.copy()
            d.loc[0,k] = v
            with self.assertRaises(ValueError):
                audit(d)
