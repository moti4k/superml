"""Regression checks for campaign boundaries and provenance."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml_system.campaign.arc import grid, solve
from ml_system.campaign.arc_interactive import Explorer, legal_actions
from ml_system.campaign.assessment import auc_pair_partition, promote, rank_evidence
from ml_system.campaign.blind import audit_events, validate_brief
from ml_system.campaign.blend_transfer import choose_weight, percentile
from ml_system.campaign.catalog import freeze
from ml_system.campaign.cohort_review import audit as audit_cohort
from ml_system.campaign.harvest import Throttled, collect, snapshot
from ml_system.campaign.method_graph import align, verified_standings, verify_graph, verify_plan
from ml_system.campaign.mle_replay import group_posterior
from ml_system.campaign.orbit import clear_sun, predict_position
from ml_system.campaign.retrieval_trial import ndcg10
from ml_system.campaign.search_racing import budgets
from ml_system.campaign.target_encoding import add_target_stats
from ml_system.campaign.techniques import create_index, extract, search


class CatalogueTests(unittest.TestCase):
    def test_freeze_is_newest_verified_and_independent_of_access(self):
        def row(n, day, verified=True, teams=30, accessible=False):
            return {"id": str(n), "slug": f"test-{n}", "closed_at": f"2026-12-{day:02d}T12:00:00+00:00",
                    "leaderboard": True, "final_verified": verified, "teams": teams,
                    "accessible": accessible}
        cohort = freeze([row(1, 2, accessible=True), row(2, 3), row(3, 5, verified=False),
                         row(4, 4, teams=9), row(5, 6)], datetime(2026, 12, 6, tzinfo=timezone.utc), size=2)
        self.assertEqual([x["slug"] for x in cohort["selected"]], ["test-2", "test-1"])


class SourceTests(unittest.TestCase):
    def test_import_alias_spans_and_filesystem_join(self):
        code = ("from sklearn.model_selection import GroupKFold as GK\n"
                "import os.path\n"
                "GK(n_splits=4)\n"
                "os.path.join('a', 'b')\n"
                "table.merge(history, on=['group'], how='left')\n"
                "table.value.shift(-2)\n")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "pipeline.py"
            path.write_text(code)
            _, records, errors = extract(path)
        self.assertEqual(errors, [])
        self.assertEqual([r["technique"] for r in records], ["grouped-cv", "table-join", "lag-or-lead"])
        self.assertEqual([r["line"] for r in records], [3, 5, 6])
        self.assertEqual(records[2]["settings"]["first_argument"], -2)

    def test_notebook_does_not_run_cell_commands(self):
        notebook = {"cells": [{"cell_type": "code", "source": ["!echo something\n", "df.rolling(2)\n"]}]}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "workflow.ipynb"
            path.write_text(json.dumps(notebook))
            _, records, _ = extract(path)
        self.assertEqual(records[0]["cell"], 1)
        self.assertEqual(records[0]["line"], 2)

    def test_partial_harvest_resumes_and_preserves_input_reference(self):
        class FakeSource:
            requests = 0

            def __init__(self, fail_on=()):
                self.fail_on = set(fail_on)
                self.listed = []

            def list(self, slug, size):
                self.requests += 1
                self.listed.append(slug)
                if slug in self.fail_on:
                    raise Throttled("Provider returned HTTP 429")
                return [SimpleNamespace(ref=f"{slug}/pipeline")]

            def get(self, ref):
                self.requests += 1
                slug = ref.split("/")[0]
                return SimpleNamespace(
                    metadata=SimpleNamespace(
                        ref=ref, is_private=False, language="python", competition_data_sources=[slug],
                        kernel_data_sources=["owner/input/4"], current_version_number=3, total_votes=4, id=1,
                    ),
                    blob=SimpleNamespace(kernel_type="script", source="from scipy.stats import rankdata\nrankdata(p)"),
                )

        registration = {"competition_count": 2, "contests": [{"slug": slug} for slug in ("first", "second")]}
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            stopped = collect(registration, directory, FakeSource(("second",)), 2, 1)
            self.assertEqual(stopped["statuses"], {"covered": 1, "retryable": 1})
            retry = FakeSource()
            resumed = collect(registration, directory, retry, 2, 1)
            self.assertEqual(retry.listed, ["second"])
            self.assertEqual(resumed["sources"], 2)
            receipts, state = snapshot(directory, registration)
            self.assertEqual(len(receipts), 2)
            self.assertEqual(state["statuses"], {"covered": 2})
            dbfile = directory / "index.sqlite"
            summary = create_index(directory / "sources.json", directory / "code-cache", dbfile)
            self.assertEqual(summary["counts"]["declared_notebook_inputs"], 2)
            with sqlite3.connect(dbfile) as db:
                self.assertEqual(db.execute("select distinct version from notebook_metadata").fetchall(), [(3,)])
                self.assertEqual(db.execute("select distinct input_ref from declared_input").fetchall(),
                                 [("owner/input/4",)])

    def test_same_contest_preserves_unranked_authors_separately(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            manifests = []
            for idx, owner in enumerate(("author-one", "author-two")):
                raw = f"from scipy.stats import rankdata\nrankdata(p{idx})".encode()
                checksum = sha256(raw).hexdigest()
                (directory / f"{owner}.py").write_bytes(raw)
                receipt = {"provider": "kaggle", "contest": "same-contest", "rank": None,
                           "repository": f"{owner}/pipeline", "commit": checksum, "sha256": checksum,
                           "path": "pipeline.py", "local": f"{owner}.py", "source_type": "kaggle-notebook"}
                manifest = directory / f"{owner}.json"
                manifest.write_text(json.dumps([receipt]))
                manifests.append((manifest, directory))
            dbfile = directory / "index.sqlite"
            create_index(*manifests[0], dbfile, additional=manifests[1:])
            with sqlite3.connect(dbfile) as db:
                self.assertEqual(len(search(db, technique="rank-transform", contest="same-contest")), 2)
                self.assertEqual(search(db, technique="rank-transform", rank_from=1, rank_to=10), [])


class InteractiveExplorationTests(unittest.TestCase):
    def test_graph_uses_frontier_route_and_drops_inconsistent_edge(self):
        explorer = Explorer("graph", 41)
        route, fallback = (1, None, None), (2, None, None)
        current, frontier = ("current",), ("frontier",)
        explorer.actions[frontier] = (route,)
        explorer.observe(current, route, frontier)
        explorer.observe(current, fallback, current)
        self.assertEqual(explorer.choose(current, (route, fallback)), route)
        self.assertEqual(explorer.routes_taken, 1)
        explorer.observe(current, route, ("unexpected",))
        self.assertEqual(explorer.choose(current, (route, fallback)), fallback)
        self.assertEqual(explorer.routes_taken, 1)
        self.assertEqual(explorer.route_queries, 2)
        explorer.reset()
        self.assertEqual(explorer.known_moves, {})

    def test_click_coordinates_and_legal_action_set(self):
        actions = legal_actions((0, 6, 2, 2))
        self.assertEqual(actions[0], (2, None, None))
        self.assertEqual(len(actions), 65)
        self.assertTrue(all(kind == 6 and 0 <= x < 64 and 0 <= y < 64 for kind, x, y in actions[1:]))


class TransferTests(unittest.TestCase):
    def test_percentile_uses_fit_distribution_and_midpoints_for_ties(self):
        reference = np.array([3.0, 3.0, 5.0, 7.0])
        evaluation = np.array([0.0, 3.0, 5.0, 6.0, 8.0])
        expected = np.array([0.0, .25, .625, .75, 1.0])
        np.testing.assert_array_equal(percentile(reference, evaluation), expected)
        np.testing.assert_array_equal(percentile(reference, evaluation[:2]), expected[:2])

    def test_blend_weight_keeps_fixed_default_on_calibration_tie(self):
        prediction = np.array([.2, .4, .6, .8])
        target = np.array([0, 0, 1, 1])
        weights = [.75, .5, .25]
        self.assertEqual(choose_weight((prediction, prediction), target, weights, .005)[0], .75)
        self.assertEqual(choose_weight((1 - prediction, prediction), target, weights, .005)[0], .25)

    def test_group_posterior_uses_training_labels_and_preserves_unseen_group(self):
        train = pd.DataFrame({"PassengerGroup": ["g", "g"], "Transported": [True, False]})
        test = pd.DataFrame({"PassengerGroup": ["g", "new", "g"]})
        adjusted, overlap = group_posterior(np.array([.8, .8, .2]), train, test, 4)
        np.testing.assert_allclose(adjusted, [.7, .8, .3])
        np.testing.assert_array_equal(overlap, [True, False, True])


class BlindTests(unittest.TestCase):
    def test_browse_or_command_event_fails_the_audit(self):
        output = '\n'.join((
            json.dumps({"type": "item.completed", "item": {"type": "command_execution"}}),
            json.dumps({"type": "turn.completed"}),
        ))
        self.assertEqual(audit_events(output)["unexpected_item_types"], ["command_execution"])

    def test_reject_identifying_context(self):
        brief = {"case": "case-01", "modality": "text", "objective": "predict label",
                 "available_data": "training and test CSV", "metric": "accuracy",
                 "deployment_constraints": "offline", "uncertainties": "unknown"}
        validate_brief(brief)
        with self.assertRaises(ValueError):
            validate_brief({**brief, "available_data": "From https://invalid.example/"})

    def test_target_encoder_uses_only_training_information_and_defaults_for_unknown(self):
        x = pd.DataFrame({"category": [str(i) for i in range(32)], "pair": ["a", "b"] * 16})
        y = np.arange(32) % 2
        encoded, test = add_target_stats(x, y, pd.DataFrame({"category": ["new"], "pair": ["c"]}),
                                         [("category",), ("category", "pair")])
        np.testing.assert_array_equal(encoded["_target_mean_0"], np.full(len(x), .5))
        self.assertEqual(test["_target_mean_1"].iat[0], .5)


def measurement(score=.84, evidence="official_private"):
    return {"task": "test", "metric": "auc", "direction": "max", "precision": 5,
            "test_population_sha256": "a" * 64, "evaluator_sha256": "b" * 64,
            "artifact_sha256": "c" * 64, "score": score, "evidence": evidence}


class EvaluationAdapterTests(unittest.TestCase):
    def test_grid_spec_and_demonstration_fit(self):
        with self.assertRaises(ValueError):
            grid([[256]])
        examples = [(grid([[1, 0]]), grid([[2, 0]]))]
        result, _, _ = solve(examples, [grid([[0, 1]])], "shape-and-color")
        np.testing.assert_array_equal(result[0][0], [[0, 2]])

    def test_orbital_projection_and_geometry(self):
        x, y = predict_position((70, 50), np.pi / 2, 1)
        self.assertAlmostEqual(x, 50)
        self.assertAlmostEqual(y, 70)
        self.assertFalse(clear_sun((0, 50), (100, 50)))
        self.assertTrue(clear_sun((0, 10), (100, 10)))


class MethodGraphTests(unittest.TestCase):
    def test_published_graphs_preserve_plan_and_verified_rank(self):
        directory = Path(__file__).resolve().parents[1]
        plans, refs, boards = (json.loads((directory / f"fast-audit-{name}-20261210.json").read_text())
                               for name in ("superml", "references", "scoreboards"))
        for graph in plans + refs:
            verify_graph(graph)
        for plan in plans:
            verify_plan(plan, directory)
        standings = verified_standings(plans, refs, boards)
        self.assertEqual(standings["case-201"]["fifth_score"], "0.59765")
        result = align(plans, refs)
        gap = next(row for row in result["reference_gaps"] if row["method"] == "retrieved-hard-negatives")
        self.assertEqual(gap["code_anchored_ranks"], [1, 5, 8])
        with self.assertRaises(ValueError):
            verified_standings(plans, [{**refs[0], "team": refs[1]["team"]}], boards)

    def test_graph_rejects_cycles_and_traversal(self):
        plan = {"case": "case-1", "slug": "one-task", "role": "superml_plan", "nodes": [
            {"id": "early", "stage": "model", "method": "test", "label": "Early",
             "evidence": "receipt", "requires": ["early"]}]}
        with self.assertRaisesRegex(ValueError, "cycle"):
            verify_graph(plan)
        with self.assertRaisesRegex(ValueError, "identifier"):
            verify_graph({**plan, "case": "../receipt"})

    def test_alignment_compares_edges_even_when_methods_match(self):
        first = {"id": "split", "stage": "validation", "method": "split", "requires": []}
        second = {"id": "model", "stage": "model", "method": "learner", "requires": []}
        graph = {"case": "case-1", "slug": "one-task", "nodes": [first, second]}
        reference = {**graph, "rank": 1, "team": "Winner", "nodes": [
            {**first, "evidence_kind": "code"},
            {**second, "evidence_kind": "code", "requires": ["split"]}]}
        result, = align([graph], [reference])["comparisons"]
        self.assertEqual(len(result["shared"]), 2)
        self.assertEqual(len(result["different_reference_dependencies"]), 1)
        self.assertFalse(result["shared_dependencies"])

    def test_ndcg_includes_unretrieved_relevant_documents_in_the_ideal(self):
        self.assertAlmostEqual(ndcg10(["weak"], {"weak": 1, "strong": 4}),
                               1 / (4 + 1 / np.log2(3)))


class AssessmentTests(unittest.TestCase):
    def test_rank_guard_and_tie(self):
        board = {**measurement(), "evidence": "official_final_leaderboard", "scores": [.91] * 8 + [.84] * 2,
                 "complete": False}
        self.assertEqual(rank_evidence(measurement(evidence="local_holdout"), board)["status"], "incomparable")
        tied = rank_evidence(measurement(), board)
        self.assertEqual(tied["rank_from"], 9)
        self.assertEqual(tied["top10"], "undetermined")
        win = rank_evidence(measurement(.85), board)
        self.assertEqual((win["rank_from"], win["rank_to"], win["top10"]), (9, 9, "within"))
        miss = rank_evidence(measurement(.83), board)
        self.assertEqual(miss["top10"], "outside")

    def test_top_five_handles_ties_across_the_boundary(self):
        board = {**measurement(), "evidence": "official_final_leaderboard",
                 "scores": [.91] * 3 + [.84] * 2 + [.83] * 5, "complete": False}
        tied = rank_evidence(measurement(), board)
        self.assertEqual((tied["rank_from"], tied["rank_to"], tied["top5"]), (4, 6, "undetermined"))
        self.assertEqual(tied["top10"], "within")
        self.assertEqual(rank_evidence(measurement(.85), board)["top5"], "within")
        self.assertEqual(rank_evidence(measurement(.83), board)["top5"], "outside")

    def test_reject_incomplete_or_contaminated_promotion(self):
        policy = {"development_families": ["first"], "confirmation_families": ["later"],
                  "minimum_positive_families": 1, "candidate_sha256": "a" * 64,
                  "confirmations": [{"task": "test", "seed": 42, "family": "later"}]}
        self.assertFalse(promote(policy, [])["promote"])
        receipt = {"task": "test", "seed": 42, "family": "later", "policy_sha256": "a" * 64,
                   "paired_gain_interval": [.001, .06], "candidate": measurement(),
                   "control": {**measurement(.82), "artifact_sha256": "d" * 64}}
        self.assertTrue(promote(policy, [receipt])["promote"])
        with self.assertRaises(ValueError):
            promote({**policy, "development_families": ["later"]}, [receipt])


class CohortEvidenceTests(unittest.TestCase):
    def test_cohort_rejects_mismatched_results_and_duplicate_game_trials(self):
        directory = Path(__file__).resolve().parents[1]
        ledger = directory / "cohort-status-20261210.json"
        seals = directory / "cohort-submission-deadline-receipts.json"

        def altered(path):
            report = json.loads(path.read_text())
            if path.name == filename and path.parent.name != "tasks":
                if filename.startswith("arc-agi-3"):
                    trials = report["confirmation_trials"]["novelty"]
                    trials[0] = trials[1]
                elif filename.startswith("arc-agi-2"):
                    report["comparison"]["variant"]["correct"] += 1
                elif filename.startswith("source-lookups"):
                    report["cases"]["fraud-s6e11-425"]["auc"]["rates"] += .001
                else:
                    report[0]["metric"] = "Substituted metric"
            return report

        for filename, expected in (("arc-agi-3-c13-20261210.json", "held game"),
                                   ("arc-agi-2-c18-20261210.json", "query counts"),
                                   ("source-lookups-c50.json", "contrast"),
                                   ("briefs-20261210.json", "blind freeze")):
            with self.subTest(filename=filename), patch("ml_system.campaign.cohort_review.read", side_effect=altered):
                with self.assertRaisesRegex(ValueError, expected):
                    audit_cohort(ledger, seals)

    def test_validate_all_frozen_cases_and_reject_unsupported_ranking(self):
        directory = Path(__file__).resolve().parents[1]
        ledger = directory / "cohort-status-20261210.json"
        seals = directory / "cohort-submission-deadline-receipts.json"
        result = audit_cohort(ledger, seals)
        self.assertEqual(result["frozen_cases"], 10)
        self.assertEqual(result["verified_blind_plans"], 10)
        self.assertEqual(result["verified_official_ranks"], 0)

        def altered(path):
            rows = json.loads(path.read_text())
            if path == ledger:
                rows["cases"][0]["official_superml_score"] = 0.9
            return rows

        with patch("ml_system.campaign.cohort_review.read", side_effect=altered):
            with self.assertRaisesRegex(ValueError, "Official claims"):
                audit_cohort(ledger, seals)

    def test_pooled_auc_can_depend_on_pairs_from_different_fits(self):
        folds = [{"exams": 2, "positives": 1, "auc": 1.0}] * 2
        result = auc_pair_partition(.75, folds)
        self.assertEqual(result, {"within_pairs": 2, "cross_pairs": 2,
                                  "within_auc": 1.0, "cross_auc": .5})

    def test_racing_only_compares_equal_screen_budgets(self):
        directory = Path(__file__).resolve().parents[1]
        spec = json.loads((directory / "tasks" / "search-racing-c19.json").read_text())
        self.assertEqual({name: row[1] for name, row in budgets(spec).items()}, {"uniform": 768, "racing": 768})
        spec["screen_rounds"] -= 1
        with self.assertRaisesRegex(ValueError, "budgets must match"):
            budgets(spec)


if __name__ == "__main__":
    unittest.main()
