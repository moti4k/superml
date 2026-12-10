"""Regression tests for the Insults representation comparison."""

from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from benchmarks.campaign.mle_insults_trial import predict_file
from ml_system.campaign.insults import decode_text, learn, text_group


class InsultsTrialTests(unittest.TestCase):
    def test_transport_cleanup_preserves_unicode_and_unknown_escapes(self):
        self.assertEqual(decode_text(r'café\xc2\xa0&quot;yes&quot;\n\xff'), 'café "yes" \\xff')
        self.assertEqual(decode_text(r"\xc3\xa9"), "é")
        self.assertEqual(text_group(r" Café\xc2\xa0YES! "), text_group("café yes"))
        self.assertNotEqual(text_group("yes"), text_group("no"))

    def test_reload_preserves_comment_order_and_identical_duplicates(self):
        comments = ["orange juice", "red orange", "spring leaves", "green leaves"]
        labels = np.array([0, 0, 1, 1])
        options = {"word_max_features": 100, "char_max_features": 100, "min_df": 1, "C": 1}
        model = learn(comments, labels, {"decode": True, "weight": "nb"}, options, 41)
        test = pd.DataFrame({"Date": ["one", "two", "three"], "Comment": ["new text", "green", "new text"]})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            joblib.dump(model, root / "model.joblib")
            first = predict_file(test, root / "model.joblib", root / "first.csv")
            second = predict_file(test, root / "model.joblib", root / "second.csv")
            self.assertEqual(first, second)
            output = pd.read_csv(root / "first.csv")
            self.assertEqual(list(output), ["Insult", "Date", "Comment"])
            self.assertTrue(output["Comment"].equals(test["Comment"]))
            self.assertEqual(output.loc[0, "Insult"], output.loc[2, "Insult"])
            self.assertTrue(output["Insult"].between(0, 1).all())
