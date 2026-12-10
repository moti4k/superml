"""Exercise the shared workflow's retrieval contract and independent grader."""

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.sealed_retrieval import grade, query_split
from ml_system.workflow import run


def bundle(path):
    raw = path / "raw"
    raw.mkdir()
    terms = ["sensor", "magnet", "battery", "rotor", "filter", "screen"]
    documents = [{"_id": f"d{i}", "title": term, "text": f"The system {term} has a guide and a manual"}
                 for i, term in enumerate(terms * 2)]
    queries = [{"_id": f"q{i}", "text": f"system manual {term}"} for i, term in enumerate(terms)]
    files = {"corpus": "corpus.parquet", "queries": "queries.parquet", "train": "train.tsv", "test": "test.tsv"}
    for key, rows in (("corpus", documents), ("queries", queries)):
        pd.DataFrame(rows).to_parquet(raw / files[key], index=False)
    for key, indices in (("train", range(4)), ("test", range(4, 6))):
        content = "query-id\tcorpus-id\tscore\n" + "".join(f"q{i}\td{i}\t1\n" for i in indices)
        (raw / files[key]).write_text(content)
    spec = {"adapter": "retrieval", "task": {"name": "fixture", "metric": "ndcg10", "split": "query"},
            "data": {key: {"file": name, "sha256": sha(raw / name)} for key, name in files.items()},
            "search": {"seed": 42, "max_fits": 2, "pool_size": 10, "word_weight": .5, "negatives": 2,
                       "recipes": ["mixed"], "development_fraction": .25, "minimum_gain": 1, "bootstrap_draws": 20}}
    contract = path / "contract.json"
    contract.write_text(json.dumps(spec))
    return contract, raw


class RetrievalWorkflowTests(unittest.TestCase):
    def test_query_text_duplicates_stay_out_of_held_training(self):
        descriptions = {"a": "Same words", "b": "same   words", "c": "Different", "d": "Third", "t": " SAME Words "}
        fit, development, held = query_split(dict.fromkeys("abcd"), {"t": {}}, descriptions,
                                             {"seed": 1, "development_fraction": .25})
        self.assertEqual(set(fit + development), {"c", "d"})
        self.assertEqual(set(held), {"t"})

    def test_contract_exports_and_resumes_with_independent_candidate_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contract, raw = bundle(root)
            destination = root / "retrieval"
            result = run(contract, raw, destination, isolation="phases")
            self.assertEqual(result["export"]["checks"], {"selected": "exact", "baseline": "exact"})
            self.assertEqual(result["evaluation"]["held_rows"], 2)
            self.assertEqual(result["evaluation"]["sealed"]["recipe"], "lexical")
            self.assertEqual(result["evaluation"]["sealed"]["fit_budget"]["attempts"], 1)
            self.assertFalse(pd.read_parquet(destination / "public/held.parquet")["relevant"].any())
            self.assertEqual(run(contract, raw, destination, isolation="phases"), result)
            sealed = destination / "sealed"
            predictions = read(sealed / "predictions.json")
            selected = predictions["q4"]
            selected[1] = selected[0]
            (sealed / "predictions.json").write_text(json.dumps(predictions))
            receipt = read(sealed / "receipt.json")
            receipt["files"]["predictions.json"] = sha(sealed / "predictions.json")
            (sealed / "receipt.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "distinct members"):
                grade(destination, root / "grade.json")
