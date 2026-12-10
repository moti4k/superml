import json
from math import log2
import unittest

from ml_system.campaign.ideas import CATALOG, load_catalog, search
from ml_system.sealed import link_evidence, task_from
from ml_system.sealed_search import reserve_evidence_slot, reserve_paired_slot


def measure(catalog_path, probes_path):
    cards, receipt = load_catalog(catalog_path)
    probes = json.loads(probes_path.read_bytes())
    limit = probes["limit"]
    scores = []
    for case in probes["pairs"]:
        for available in (True, False):
            relevant = case["relevant_with" if available else "relevant_without"]
            forbidden = set() if available else set(case["forbidden_without"])
            present = [*case["shared_traits"], case["trait"]] if available else case["shared_traits"]
            absent = [] if available else [case["trait"]]
            result = {"case": case["id"], "capability_available": available, "modes": {}}
            for mode in ("lexical", "context"):
                ids = [card["id"] for card in search(cards, case["description"], present, absent,
                                                     mode=mode, limit=limit)["ready"]]
                top = [relevant.get(idea, 0) for idea in ids]
                ideal = sorted(relevant.values(), reverse=True)[:limit]
                dcg = sum((2**gain - 1) / log2(i + 2) for i, gain in enumerate(top))
                idcg = sum((2**gain - 1) / log2(i + 2) for i, gain in enumerate(ideal))
                result["modes"][mode] = {
                    "results": ids,
                    "ndcg": round(dcg / idcg, 6) if idcg else None,
                    "prohibited_results": len(set(ids) & forbidden),
                    "no_viable_idea_abstained": not ids if not ideal else None,
                }
            scores.append(result)
    return {"scope": probes["scope"], "limit": limit, "catalog_sha256": receipt, "cases": scores}


class IdeaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards, _ = load_catalog()

    def test_future_covariate_availability_changes_ready_ideas(self):
        description = "forecast promotions calendar and sales"
        known = ["multi-step-forecast", "known-future-covariates"]
        ready = search(self.cards, description, known)["ready"]
        self.assertIn("calendar-release-join", [card["id"] for card in ready])
        absent = search(self.cards, description, known[:1], known[1:])
        self.assertIn("calendar-release-join", [card["id"] for card in absent["incompatible"]])
        unknown = search(self.cards, description, known[:1])
        self.assertIn("calendar-release-join", [card["id"] for card in unknown["needs_data"]])

    def test_destination_contest_cannot_supply_a_recipe_binding(self):
        constraints = ["multi-step-forecast", "known-future-covariates"]
        result = search(self.cards, "forecast using calendar", constraints, exclude=("m5-forecasting-accuracy",))
        self.assertNotIn("calendar-release-join", [card["id"] for card in result["ready"]])

    def test_paper_view_cannot_reintroduce_a_target_contest_idea(self):
        desc = "shortlist nearest neighbors candidate matching image matches retrieval"
        traits = ["candidate-retrieval", "candidate-budget"]
        key = "complementary-retrieval-fixed-budget"
        visible = search(self.cards, desc, traits, limit=40, source="paper")
        self.assertIn(key, {card["id"] for card in visible["ready"]})
        for origin in ("all", "paper", "competition"):
            result = search(self.cards, desc, traits, limit=40, source=origin,
                            exclude=("image-matching-challenge-2025",))
            self.assertNotIn(key, {card["id"] for cards in result.values() for card in cards})

    def test_evidence_slot_preserves_control_and_abstains_when_data_unavailable(self):
        proposal = {"screen": {"guided": ["linear_onehot", "hist_calendar"]},
                    "recipes": dict.fromkeys(["linear_onehot", "hist_calendar", "linear_calendar"])}
        for traits, expected in ((["multi-step-forecast"], "hist_calendar"),
                                 (["multi-step-forecast", "known-future-covariates"], "linear_calendar")):
            matches = search(self.cards, "forecast using calendar", traits)
            names, evidence = reserve_evidence_slot(proposal, {"idea_lookup": {"catalog_sha256": "pinned", **matches}})
            self.assertEqual(names, ["linear_onehot", expected])
            self.assertEqual(evidence["status"] == "changed", expected == "linear_calendar")

    def test_paired_evidence_preserves_the_guided_prefix_and_matches_its_parent(self):
        baseline = {"screen": {"guided": ["linear_onehot", "hist_calendar", "linear_calendar"]},
                    "recipes": {
                        "linear_onehot": {"model": "linear", "control": None},
                        "linear_hour_profile": {"model": "linear", "control": "linear_onehot"},
                        "hist_ordinal": {"model": "hist", "control": "linear_onehot"},
                    }}
        profile = {"catalog_sha256": "pinned", "ready": [
            {"id": "wrong-family", "execution": {"paired_recipes": ["hist_ordinal"], "paired_adaptation": "skip"}},
            {"id": "hour-profile", "execution": {"paired_recipes": ["linear_hour_profile"],
                                              "paired_adaptation": "add interaction"}},
        ]}
        names, decision = reserve_paired_slot(baseline, {"idea_lookup": profile})
        self.assertEqual(names, ["linear_onehot", "hist_calendar", "linear_hour_profile"])
        self.assertEqual(decision["matched_control"], "linear_onehot")
        self.assertEqual(decision["protected"], ["linear_onehot", "hist_calendar"])
        baseline["screen"]["guided"].pop()
        names, decision = reserve_paired_slot(baseline, {"idea_lookup": profile})
        self.assertEqual(names, ["linear_onehot", "hist_calendar"])
        self.assertEqual(decision["status"], "no_exploratory_slot")

    def test_unrelated_text_does_not_propose_catalog_cards(self):
        self.assertFalse(any(search(self.cards, "xyzzy quux").values()))

    def test_structured_data_lookup_with_empty_brief(self):
        ready = search(self.cards, "", ["target-history"])["ready"]
        self.assertEqual([card["id"] for card in ready], ["lag-features"])

    def test_overlapping_availability_is_rejected(self):
        with self.assertRaises(ValueError):
            search(self.cards, "tracking", ["video-input"], ["video-input"])

    def test_sealed_contract_records_catalog_and_missing_data(self):
        research = {
            "description": "forecast demand with a calendar",
            "traits": ["multi-step-forecast"],
            "unavailable": ["known-future-covariates"],
        }
        contract = {"task": {"name": "lookup-probe", "target": "sales", "metric": "rmse", "split": "random"}, "research": research}
        outcome = link_evidence(task_from(contract), contract, None, None, ())
        self.assertEqual(len(outcome["idea_lookup"]["catalog_sha256"]), 64)
        self.assertEqual(outcome["idea_lookup"]["incompatible"][0]["id"], "calendar-release-join")

    def test_authored_profiles_filter_known_incompatibilities(self):
        result = measure(CATALOG, CATALOG.parent / "tasks" / "idea-lookup-probes.json")
        self.assertEqual(len(result["cases"]), 16)
        self.assertGreater(sum(case["modes"]["lexical"]["prohibited_results"] for case in result["cases"]), 0)
        self.assertEqual(sum(case["modes"]["context"]["prohibited_results"] for case in result["cases"]), 0)


if __name__ == "__main__":
    print(json.dumps(measure(CATALOG, CATALOG.parent / "tasks" / "idea-lookup-probes.json"), indent=2))
