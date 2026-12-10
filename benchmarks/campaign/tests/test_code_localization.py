"""Check that file ranking and grading preserve the frozen context boundary."""

from pathlib import Path
import unittest

from ml_system.campaign.code_localization import graph_context, import_graph, lexical_and_semantic, paired_effect
from ml_system.campaign.code_snapshot import edit_paths
from ml_system.sealed import read


PROTOCOL = Path(__file__).resolve().parents[1] / "tasks" / "gemma-localization-c32.json"


class CodeLocalizationTests(unittest.TestCase):
    def test_graph_uses_resolved_imports_and_preserves_fixed_context(self):
        documents = {
            "src/pkg/alpha.py": "from .beta import painter\n",
            "src/pkg/beta.py": "def painter(): return 42\n",
            "src/pkg/gamma.py": "from external_package import painter\n",
        }
        graph = import_graph(documents)
        self.assertEqual(graph, {0: {1}, 1: {0}})
        self.assertEqual(graph_context([0, 2, 1], graph, 1, 2), [0, 1])
        self.assertEqual(graph_context([0, 2, 1], {}, 1, 2), [0, 2])

    def test_out_of_vocabulary_query_falls_back_to_lexical(self):
        spec = read(PROTOCOL)
        documents = {"a.py": "pen pen", "b.py": "paint paint", "c.py": "crayon"}
        lexical, fusion, _, _, _ = lexical_and_semantic(
            documents, ["paint", "scribble"], spec["retrieval"], spec["context"]
        )
        self.assertEqual(lexical[0][0], 1)
        self.assertEqual(lexical[1], fusion[1])

    def test_oracle_targets_exclude_tests_and_new_python_files(self):
        self.assertEqual(edit_paths("diff --git a/a.py b/a.py\ndiff --git a/tests/check.py b/tests/check.py\n"), ["a.py"])
        self.assertEqual(edit_paths("diff --git a/a.py b/a.py\nnew file mode 100644\n"), [])

    def test_one_repository_cannot_pass_even_on_consistent_pairs(self):
        result = paired_effect([1.0, 1.0], ["a", "a"], {"seed": 2, "draws": 100})
        self.assertEqual(result["paired_95_interval"], [1.0, 1.0])
        self.assertFalse(result["supported"])
