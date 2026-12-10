"""Regression tests for pairing and isolation in historical trace comparisons."""

import unittest

from ml_system.campaign.agent_trace_audit import paired, prepare_panel, select_policy


def episode(task, arm, vote, *, strict=False, temperature=.2):
    return {"task_id": task, "phase": "phase1", "arm": arm, "harness_arm": None, "seed": 1,
            "pass": vote, "strict_pass": strict, "patch_submitted": strict,
            "temperature": temperature, "thinking_budget": 4096,
            "virtual_seconds": 200, "tool_calls": 3}


class AgentTraceAuditTests(unittest.TestCase):
    def test_strict_outcome_cannot_be_true_on_a_failed_task(self):
        rows = [episode("alpha_1", "control", False, strict=True)]
        with self.assertRaisesRegex(ValueError, "strict verdict"):
            prepare_panel(rows, {"tasks": 1, "repository_count": 1})

    def test_policy_excludes_the_held_repositories(self):
        rows = [episode("alpha_1", "control", False), episode("beta_1", "control", True),
                episode("alpha_1", "alternative", True), episode("beta_1", "alternative", False)]
        spec = {"arms": ["control", "alternative"], "fixed_control": "control",
                "select_seed": 1, "test_seed": 1, "temperature": .2,
                "policies": ["working_tree_pass"]}
        protocol = {"tasks": 2, "repository_count": 2, "author_virtual_budget_seconds": 420,
                    "primary_policy": spec, "bootstrap": {"seed": 42, "draws": 30}}
        panels, repos = prepare_panel(rows, protocol)
        selected = select_policy(panels, repos, protocol, spec)["policies"]["working_tree_pass"]
        self.assertEqual(selected["choice_by_held_repository"]["alpha"]["selected"], "control")
        self.assertEqual(selected["choice_by_held_repository"]["beta"]["selected"], "alternative")
        self.assertEqual(selected["score"]["working_tree_pass"], 0)

    def test_pairing_rejects_mismatched_tasks(self):
        with self.assertRaisesRegex(ValueError, "identical task ids"):
            paired({"alpha_1": {}}, {"alpha_2": {}}, {}, {"seed": 42, "draws": 30}, by_repo=False)
