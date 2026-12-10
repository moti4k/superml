import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
from textwrap import dedent
import unittest
from unittest.mock import patch

from ml_system.campaign import code_flow, kaggle_sources, ranked_sources, research_index


def extract(code):
    rows, errors = code_flow.extract(Path("source.py"), dedent(code).encode())
    if errors:
        raise AssertionError(f"Test fixture had {errors} parse errors")
    return {(relation, left, right) for relation, left, right, _, _ in rows}


class CodeFlowTests(unittest.TestCase):
    def test_dependency_passes_through_alias_and_library_wrapper(self):
        actual = extract("""
            from sklearn.preprocessing import StandardScaler as Scale
            import lightgbm as lgb
            train = Scale().fit_transform(raw)
            alias = train
            input_matrix = lgb.Dataset(alias, label=y)
            model = lgb.train(params, train_set=input_matrix)
            prediction = model.predict(raw)
        """)
        self.assertIn(("passes_explicit_value", "preprocessing:standardization", "model:lightgbm"), actual)
        self.assertIn(("uses_fitted_estimator", "model:lightgbm", "model:lightgbm"), actual)

    def test_libraries_shadowing_and_control_flow(self):
        actual = extract("""
            from sklearn.preprocessing import StandardScaler
            from sklearn.linear_model import Ridge
            transform = StandardScaler()
            X = transform.fit_transform(raw)
            if flag:
                X = something_else
            Ridge().fit(X, y)

            def with_shadowed_import(StandardScaler):
                X = StandardScaler().fit_transform(raw)
                Ridge().fit(X, y)

            def with_local_assignment():
                X = StandardScaler().fit_transform(raw)
                StandardScaler = user_class
                Ridge().fit(X, y)

            StandardScaler = user_class
            data = StandardScaler().fit_transform(raw)
            Ridge().fit(data, y)
        """)
        self.assertFalse(actual)

    def test_reassignment_and_fitting_another_object_does_not_link_predictions(self):
        actual = extract("""
            from sklearn.linear_model import Ridge
            model = Ridge()
            alias = model
            model.fit(X, y)
            alias.set_params(alpha=8)
            result = model.predict(X)
            model = Ridge()
            next_result = model.predict(X)
        """)
        self.assertFalse(actual)

    def test_declaration_records_order_but_never_runtime_execution(self):
        actual = extract("""
            from sklearn.preprocessing import StandardScaler
            from sklearn.linear_model import Ridge
            from sklearn.pipeline import Pipeline, make_pipeline
            import torch.nn as nn
            declared = Pipeline([("scale", StandardScaler()), ("fit", Ridge())])
            bad = Pipeline([("r", Ridge()), ("s", StandardScaler())])
            unknown = make_pipeline(StandardScaler(), custom_estimator)
            sequence = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Dropout(.1))
        """)
        self.assertEqual(actual, {
            ("declared_step_order", "preprocessing:standardization", "model:ridge-regression"),
            ("declared_step_order", "architecture:affine-layer", "architecture:relu"),
            ("declared_step_order", "architecture:relu", "architecture:dropout"),
        })

    def test_explicit_tensor_flow_through_module_fields_and_functional_calls(self):
        actual = extract("""
            import torch.nn as nn
            import torch.nn.functional as F

            class Net(nn.Module):
                def __init__(self):
                    self.conv = nn.Conv2d(3, 8, 3)
                    self.norm = nn.BatchNorm2d(8)
                    self.head = nn.Linear(8, 2)

                def forward(self, sample):
                    x = F.relu(self.norm(self.conv(sample)))
                    y = x.reshape(-1, 8)
                    return self.head(y)
        """)
        self.assertIn(("passes_explicit_value", "architecture:spatial-convolution", "architecture:batch-normalization"),
                      actual)
        self.assertIn(("passes_explicit_value", "architecture:batch-normalization", "architecture:relu"), actual)
        self.assertIn(("passes_explicit_value", "architecture:relu", "architecture:affine-layer"), actual)

    def test_tensor_flow_skips_fields_with_alternate_bindings(self):
        actual = extract("""
            from torch import nn

            class Net(nn.Module):
                def __init__(self):
                    self.first = nn.Conv2d(3, 8, 3)
                    self.head = nn.Linear(8, 2)

                def swap_head(self):
                    self.head = unknown_head

                def forward(self, sample):
                    x = self.first(sample)
                    return self.head(x)
        """)
        self.assertEqual(actual, set())

    def test_splits_and_pandas_flow(self):
        actual = extract("""
            import pandas as pd
            from sklearn.model_selection import GroupKFold, train_test_split
            from sklearn.linear_model import Ridge
            data = pd.read_csv("train.csv").fillna(0)
            agg = data.groupby('customer')['value'].transform('mean')
            X_fit, X_val, y_fit, y_val = train_test_split(agg, y)
            Ridge().fit(X_fit, y_fit)
            folds = GroupKFold(5)
            for fit, valid in folds.split(agg, y, groups=groups):
                Ridge().fit(agg.iloc[fit], y.iloc[fit])
        """)
        self.assertIn(("passes_explicit_value", "preprocessing:missing-value-fill", "features:group-aggregation"),
                      actual)
        self.assertIn(("passes_explicit_value", "features:group-aggregation", "validation:holdout-split"), actual)
        self.assertIn(("passes_explicit_value", "validation:holdout-split", "model:ridge-regression"), actual)
        self.assertIn(("passes_explicit_value", "validation:grouped-cv", "model:ridge-regression"), actual)

    def test_notebook_cell_locations_and_magic_barrier(self):
        cells = [
            {"cell_type": "code", "source": "from sklearn.linear_model import Ridge\nmodel = Ridge().fit(x,y)"},
            {"cell_type": "markdown", "source": "Heading"},
            {"cell_type": "code", "source": "model.predict(x)"},
            {"cell_type": "code", "source": "%%bash\necho hello"},
            {"cell_type": "code", "source": "model.predict(z)"},
        ]
        rows, errors = code_flow.extract(Path("source.ipynb"), json.dumps({"cells": cells}).encode())
        self.assertEqual(errors, 0)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "uses_fitted_estimator")
        self.assertEqual([json.loads(item)["cell"] for item in rows[0][3:]], [1, 3])

    def test_cited_source_replays_and_keeps_rank_and_blind_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "train.py"
            source.write_text(dedent("""
                from sklearn.preprocessing import StandardScaler
                from sklearn.linear_model import Ridge
                data = StandardScaler().fit_transform(X)
                Ridge().fit(data, y)
            """))
            receipt = {
                "provider": "kaggle", "contest": "held-contest", "repository": "sample/repo", "commit": "a" * 40,
                "local": source.name, "path": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
            manifest = root / "sources.json"
            manifest.write_text(json.dumps([receipt]))
            cite = {"rank": 4, "team_id": 45, "topic": 42, "body_sha256": "b" * 64,
                    "url": "https://www.kaggle.com/competitions/held-contest/discussion/42"}
            additional = root / "additional.json"
            additional.write_text(json.dumps([
                {**receipt, "cited_in": [cite]},
                {**receipt, "contest": "other-contest", "repository": "other/repo"},
            ]))
            intermediate = root / "flow.sqlite3"
            result = code_flow.build(manifest, root, intermediate, additional=[(additional, root)])
            self.assertEqual(result["sources"], 2)
            self.assertEqual(result["cited_sources_with_edges"], 1)
            joined = root / "research.sqlite3"
            research_index.build(joined, flows=intermediate)
            with research_index.connect(joined) as db:
                graph, = research_index.code_graphs(db, "held-contest")
                self.assertEqual([node["method"] for node in graph["nodes"]],
                                 ["preprocessing:standardization", "model:ridge-regression"])
                self.assertIsNone(graph["source"]["rank"])
                self.assertEqual(graph["source"]["cited_in"], [cite])
                self.assertEqual(research_index.code_graphs(db, "held-contest", ranked_only=True), [])
                self.assertEqual(research_index.coverage(db)["static_code_transitions"], 2)
                self.assertEqual(len(research_index.code_graphs(db, "other-contest")), 1)
                with sqlite3.connect(":memory:") as primary:
                    primary.executescript(ranked_sources.SCHEMA)
                    primary.executemany("""
                        insert into writeup (contest,rank,team_id,team,topic,url,topic_status,body_sha256)
                        values (?,?,?,?,?,?,?,?)
                    """, [
                        ("held-contest", 4, team, "Sample", cite["topic"], cite["url"],
                         "primary_text_available", cite["body_sha256"]) for team in (45, 99)
                    ])
                    queue = research_index.graph_backlog(db, batch=1, size=1, primary=primary)
                    self.assertEqual(queue["queued_with_cross_method_graphs"], 1)
                    matched, unrelated = queue["items"][0]["official_topic_links"]
                    self.assertEqual(len(matched["cited_source_graphs"]), 1)
                    self.assertEqual(unrelated["cited_source_graphs"], [])
                found = research_index.lookup(db, "standardization ridge", limit=20, exclude=["held-contest"])
                self.assertTrue(all(source["contest"] not in {"held-contest", "other-contest"}
                                    for match in found for source in match["sources"]))
                self.assertTrue(all(edge["contest"] not in {"held-contest", "other-contest"}
                                    for match in found for edge in match["transitions"]))
            changed = root / "changed.sqlite3"
            source.write_text("# revised upstream bytes")
            with self.assertRaises(RuntimeError):
                code_flow.build(manifest, root, changed)
            self.assertFalse(changed.exists())

    def test_linked_sources_uses_citations_instead_of_source_placement(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript(ranked_sources.SCHEMA)
            draft = {"code_links": [
                "https://www.kaggle.com/code/name/kernel/2", "https://github.com/f-example/source/blob/main/model.py",
                "https://kaggle.com/kernels/name/kernel/2",
            ]}
            db.execute("""
                insert into writeup (contest,rank,team_id,team,topic,url,topic_status,body_sha256,draft)
                values (?,?,?,?,?,?,?,?,?)
            """, ("demo", 3, 10, "Sample", 20, "https://www.kaggle.com/competitions/demo/discussion/20",
                  "primary_text_available", "c" * 64, json.dumps(draft)))
            notebook, = ranked_sources.linked_sources(db, "notebooks")
            self.assertEqual(notebook["ref"], "name/kernel/2")
            self.assertNotIn("rank", notebook)
            self.assertEqual(notebook["cited_in"][0]["rank"], 3)
            repo, = ranked_sources.linked_sources(db, "repositories")
            self.assertEqual(repo["repository"], "f-example/source")


    def test_notebook_collector_stops_on_provider_rate_limit(self):
        plan = [{"ref": "sample/one", "contest": "held-contest"},
                {"ref": "sample/two", "contest": "another-contest"}]
        limited = subprocess.CompletedProcess([], 1, b"", b"429 Client Error: Too Many Requests")
        with tempfile.TemporaryDirectory() as temp, patch.object(kaggle_sources.subprocess, "run",
                                                                 return_value=limited) as request:
            rows, failures = kaggle_sources.collect(plan, Path(temp), "kaggle")
        self.assertEqual(rows, [])
        self.assertEqual(failures[0]["kind"], "rate_limited")
        self.assertEqual(request.call_count, 1)
