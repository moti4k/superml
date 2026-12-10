"""Check candidate boundaries and grading for the fixed-budget retrieval panel."""

import unittest

import numpy as np

from benchmarks.system.retrieval_candidates import BM25, document_order, grade_panel, query_metrics, rrf


class CandidateTests(unittest.TestCase):
    def test_self_matches_do_not_consume_a_candidate_slot(self):
        docs = ["q", "b", "a", "c"]
        self.assertEqual(document_order(np.array([1., .5, .5, 0.]), docs, "q", 2), ["b", "a"])
        self.assertEqual(document_order(np.array([1., .5, .5, 0.]), docs, "different", 2), ["q", "b"])

    def test_fusion_ties_use_the_corpus_order_and_cap(self):
        order = {"a": 0, "b": 1, "c": 2}
        options = {"depth": 2, "input_weights": [1, 1], "rrf_k": 60}
        self.assertEqual(rrf(["b", "a", "c"], ["a", "b"], order, options, 1), ["a"])
        bm25 = BM25(["word shared", "rare word", "word common"], 1.2, .75)
        self.assertEqual(int(bm25.scores("rare").argmax()), 1)
        np.testing.assert_array_equal(bm25.scores("missing"), [0, 0, 0])

    def test_grading_preserves_full_judgments_and_rejects_repeated_candidates(self):
        self.assertEqual(query_metrics(["a"], {"a": 1, "b": 2})[0], .5)
        spec = {"arms": ["tfidf"], "recall_k": 2, "bootstrap": {"seed": 2, "draws": 20}}
        corpus = [{"_id": item} for item in ("a", "b", "c")]
        judged = grade_panel(spec, {"q": "words"}, corpus, {"q": {"a": 1, "absent": 1}},
                             {"tfidf": {"q": ["a", "b"]}})
        self.assertEqual(judged["unreachable_positive_qrels"], 1)
        self.assertEqual(judged["scores"]["tfidf"]["recall_at_50"], .5)
        with self.assertRaisesRegex(ValueError, "candidate budget"):
            grade_panel(spec, {"q": "words"}, corpus, {"q": {"a": 1}}, {"tfidf": {"q": ["a", "a"]}})
