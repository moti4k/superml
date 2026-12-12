import unittest

from ml_system.campaign import temporal_cards, trial_lookup
from ml_system.sealed import read


class TemporalEvidenceTests(unittest.TestCase):
    def test_registered_comparisons_rebuild(self):
        store = temporal_cards.build()
        self.assertEqual(store, read(temporal_cards.RECORD))
        self.assertCountEqual([c['id'] for c in store['trials']], [
            'C76-queue','C76-flow','C77-recursive','C78-season','C78-week',
            'C79-move','C79-risk','C79-risk-history','C79-cost','C79-queue'])
        for t in store['trials']:
            self.assertTrue(t['references'] and t['code'] and t['observations'])

    def test_no_profit_claim_and_capability_gate(self):
        records = trial_lookup.context('HFT trading', ['time-order'], ['receipt-clock'])['trials']
        audit = next(x for x in records if x['id']=='C79-cost')
        self.assertEqual(audit['decision'],'no_trade')
        self.assertIn('receipt-clock',audit['blocked_by'])
        self.assertIsNone(audit['observations']['ETHUSDT-move']['diagnostic']['50']['quote_net'])
        self.assertLess(audit['observations']['BTCUSDT-move']['diagnostic']['50']['resolved_net_mean_bps'],0)
        self.assertFalse(any(x['study'] in ['C76','C79'] for x in
                             trial_lookup.context('HFT trading',exclude=['binance-futures'])['trials']))

    def test_exclusion(self):
        q = 'часовые ряды сезонность'
        self.assertIn('C78-week',{t['id'] for t in trial_lookup.context(q)['trials']})
        for excluded in ('m4','etth1','ett'):
            rows = trial_lookup.context(q,exclude=[excluded])['trials']
            self.assertFalse(any(t['study']=='C78' for t in rows))
        cards = read(temporal_cards.RECORD)['trials']
        for card in cards:
            if card['id']=='C79-risk':
                self.assertFalse(temporal_cards.relevant(card,'risk volatility',set(),set(),
                                                         ['optiver-realized-volatility-prediction']))

    def test_paper_only_guides_and_private_ledger(self):
        for topic, terms, refs, scope, _ in temporal_cards.GUIDES:
            guides = temporal_cards.references(terms.split()[0], [])
            row = next(r for r in guides if r['topic']==topic)
            self.assertEqual(len(row['references']),len(refs.split()))
            self.assertFalse(any(r['topic']==topic for r in temporal_cards.references(terms,scope)))
        item = trial_lookup.context('Polymarket Kalshi')['reviews'][0]
        self.assertEqual(item['code']['function'],'audit')
        self.assertEqual(item['evidence'],'source review only')
