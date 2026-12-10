import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_system.campaign.ideas import CATALOG, load_catalog, search
from ml_system.campaign.literature import discover
from ml_system.sealed import link_profile


class LiteratureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards, cls.sha = load_catalog()

    def test_paper_and_competition_sources_preserve_different_evidence(self):
        description = "aggregate hierarchy forecast MinT for grouped time series"
        traits = ["hierarchy-membership", "multi-step-forecast"]
        paper = search(self.cards, description, traits, source="paper")
        competition = search(self.cards, description, traits, source="competition")
        studies = next(item for item in paper["ready"] if item["id"] == "aggregate-alignment")["evidence"]
        rankings = next(item for item in competition["ready"] if item["id"] == "aggregate-alignment")["evidence"]
        self.assertEqual([study["id"] for study in studies], ["mint"])
        self.assertTrue(all("competition" in item and "rank" in item for item in rankings))
        self.assertNotIn("rank", studies[0])

    def test_pretrained_checkpoint_and_calibration_require_declared_capabilities(self):
        requirements = ["small-table", "tabular-input"]
        available = search(self.cards, "TabPFN", requirements + ["allowed-pretrained-weights"], source="paper")
        blocked = search(self.cards, "TabPFN", requirements, ["allowed-pretrained-weights"], source="paper")
        self.assertEqual(available["ready"][0]["id"], "small-data-in-context-tabular")
        self.assertEqual(blocked["incompatible"][0]["blocking_capabilities"], ["allowed-pretrained-weights"])
        intervals = search(self.cards, "conformalized quantile intervals", ["supervised-regression"], source="paper")
        self.assertEqual(intervals["needs_data"][0]["id"], "conformalized-quantile-intervals")

    def test_workflow_binds_paper_analysis_even_without_a_description(self):
        outcome = link_profile({}, "press", ["image-input"], None, None, ())
        papers = outcome["paper_lookup"]
        self.assertEqual(papers["catalog_sha256"], self.sha)
        issue = next(idea for idea in papers["needs_data"] if idea["id"] == "frozen-visual-linear-probe")
        self.assertIn("allowed-pretrained-weights", issue["unverified_capabilities"])

    def test_paper_reviews_affect_catalog_digest_and_require_valid_pin_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            spec = json.loads(CATALOG.read_bytes())
            for name in [*spec["graph_files"], spec["paper_catalog"], CATALOG.name]:
                (directory / name).write_bytes((CATALOG.parent / name).read_bytes())
            copied = directory / CATALOG.name
            self.assertEqual(load_catalog(copied)[1], self.sha)
            papers = directory / spec["paper_catalog"]
            updated = json.loads(papers.read_bytes())
            updated["papers"][0]["limitations"] += " Verify the logged population."
            papers.write_text(json.dumps(updated))
            self.assertNotEqual(load_catalog(copied)[1], self.sha)
            updated["papers"][0].pop("snapshot_url")
            papers.write_text(json.dumps(updated))
            with self.assertRaisesRegex(ValueError, "paper catboost"):
                load_catalog(copied)

    def test_discovery_emits_bibliographic_leads_with_no_evidence_claims(self):
        records = [{"DOI": "10.1234/TEST", "title": ["Test title"], "type": "journal-article",
                    "published": {"date-parts": [[2023]]}, "container-title": ["Test Journal"]},
                   {"DOI": "10.1234/test", "title": ["Duplicate"], "type": "journal-article"},
                   {"DOI": "10.1234/other", "title": ["Book"], "type": "book"}]
        with patch("ml_system.campaign.literature.urlopen") as connection:
            connection.return_value.__enter__.return_value.read.return_value = json.dumps(
                {"message": {"items": records}}
            ).encode()
            result = discover("forecasting & time", 4)
            self.assertIn("forecasting+%26+time", connection.call_args.args[0].full_url)
        self.assertEqual(result["scope"], "bibliographic_leads_require_full_text_review")
        self.assertEqual([item["doi"] for item in result["results"]], ["10.1234/test"])
        self.assertNotIn("reported_finding", result["results"][0])
