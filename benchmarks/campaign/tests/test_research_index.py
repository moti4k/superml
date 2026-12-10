import json
import gzip
import sqlite3
from pathlib import Path
import tempfile
import unittest
from contextlib import closing
from unittest.mock import patch

from ml_system.campaign.ideas import load_catalog
from ml_system.campaign import research_index as index
from ml_system.sealed import link_profile


class ResearchIndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.db = cls.root / "unit.sqlite3"
        index.build(cls.db)

    def test_build_keeps_attributed_guides_and_ordered_pipeline_steps(self):
        with closing(index.connect(self.db)) as db:
            report = index.coverage(db)
            self.assertEqual(report["manifest"]["catalog_sha256"], load_catalog()[1])
            guide = index.details(db, "training:observed-target-masked-loss")
            self.assertEqual({"when", "benefit", "usage", "validation"}, guide["guide"].keys())
            self.assertIn("src/train.py#L57-L68", guide["sources"][0]["url"])
            flow = index.pipeline(db, "neurips-open-polymer-prediction-2025", 3)
            self.assertIn(
                ("model:graph-descriptor-fusion", "training:observed-target-masked-loss"),
                [(arc["source"], arc["destination"]) for arc in flow["transitions"]],
            )
            stages = index.gaps(db, flow["contest"])
            self.assertEqual(stages[2]["status"], "reviewed_graph")
            self.assertEqual(stages[5]["status"], "unverified")

    def test_capabilities_and_destination_protect_idea_lookup(self):
        desc = "shortlist nearest neighbors candidate matching image matches retrieval"
        key = "idea:complementary-retrieval-fixed-budget"
        traits = ["candidate-retrieval", "candidate-budget"]
        with closing(index.connect(self.db)) as db:
            matches = {r["id"]: r for r in index.lookup(db, desc, available=traits, limit=40)}
            self.assertEqual(matches[key]["status"], "experimental_candidate")
            self.assertEqual({s["kind"] for s in matches[key]["sources"]},
                             {"ranked_author_report", "paper_analysis"})
            denied = {r["id"]: r for r in index.lookup(db, desc, available=traits[:1],
                                                       unavailable=traits[1:], limit=40)}
            self.assertEqual(denied[key]["blocked_by"], ["candidate-budget"])
            excluded = index.lookup(db, desc, available=traits, limit=40,
                                    exclude={"image-matching-challenge-2025"})
            self.assertNotIn(key, {r["id"] for r in excluded})
            self.assertTrue(all(source["contest"] != "image-matching-challenge-2025"
                                for item in excluded for source in item["sources"]))

    def test_runtime_receipt_pins_the_index_inside_qualified_task_workflow(self):
        with patch.object(index, "DEFAULT", self.db):
            source = link_profile({"description": "masked loss partial labels sparse targets"}, "private-demo",
                                  ["multiple-targets", "partially-observed-targets"], None, None, ())
        self.assertEqual(source["research_index"]["sha256"], index.sha(self.db))
        self.assertTrue(source["research_index"]["references"])

    def test_derived_report_scope_can_exclude_a_card_without_rank_links(self):
        desc = "multi-target regression shared extra trees independent forest partitions"
        key = "idea:shared-vs-independent-forest-partitions"
        traits = ["tabular-input", "supervised-regression", "multiple-targets", "fully-observed-targets"]
        with closing(index.connect(self.db)) as db:
            normal = index.lookup(db, desc, available=traits, limit=20)
            self.assertIn(key, {item["id"] for item in normal})
            excluded = index.lookup(db, desc, available=traits, limit=20,
                                    exclude=("nomad2018-predict-transparent-conductors",))
            self.assertNotIn(key, {item["id"] for item in excluded})

    def test_builder_never_overwrites_an_existing_snapshot(self):
        with self.assertRaises(FileExistsError):
            index.build(self.db)

    def test_packed_index_preserves_database_and_lookup(self):
        first = self.root / "first.sqlite3.gz"
        second = self.root / "second.sqlite3.gz"
        receipt = index.pack(self.db, first)
        self.assertEqual(receipt, index.pack(self.db, second))
        self.assertEqual(receipt["sqlite_sha256"], index.sha(self.db))
        self.assertEqual(first.read_bytes(), second.read_bytes())
        profile = {"description": "masked loss partial labels sparse targets"}
        traits = ["multiple-targets", "partially-observed-targets"]
        with patch.object(index, "DEFAULT", self.db):
            raw = index.profile_lookup(profile, traits, "private-demo")
        with patch.object(index, "DEFAULT", first):
            bundled = index.profile_lookup(profile, traits, "private-demo")
        self.assertEqual(raw, bundled)
        extracted = self.root / "unpacked.sqlite3"
        index.unpack(first, extracted, expected=receipt["sqlite_sha256"])
        self.assertEqual(extracted.read_bytes(), self.db.read_bytes())
        with self.assertRaises(FileExistsError):
            index.pack(self.db, first)
        with self.assertRaises(FileExistsError):
            index.unpack(first, extracted)

    def test_bad_packed_index_does_not_publish_a_database(self):
        packed = self.root / "truncated.sqlite3.gz"
        output = self.root / "should-not-exist.sqlite3"
        index.pack(self.db, packed)
        with self.assertRaisesRegex(ValueError, "different SHA256"):
            index.unpack(packed, output, expected="0" * 64)
        self.assertFalse(output.exists())
        data = packed.read_bytes()
        packed.write_bytes(data[:-5])
        with self.assertRaises(EOFError):
            index.unpack(packed, output)
        self.assertFalse(output.exists())
        packed.write_bytes(gzip.compress(b"not a database"))
        with self.assertRaisesRegex(ValueError, "does not contain a SQLite database"):
            index.unpack(packed, output)
        self.assertFalse(output.exists())
        unrelated = self.root / "other.sqlite3"
        with closing(sqlite3.connect(unrelated)) as db:
            db.execute("create table unrelated(x text)")
        packed.write_bytes(gzip.compress(unrelated.read_bytes()))
        with self.assertRaisesRegex(ValueError, "Invalid research index"):
            index.unpack(packed, output)
        self.assertFalse(output.exists())

    def test_final_team_rank_without_score_is_a_verified_placement(self):
        board = self.root / "rank-only.json"
        board.write_text(json.dumps({
            "slug": "rank-only-contest",
            "scope": "verified_final_rank_only",
            "source": "https://www.kaggle.com/competitions/rank-only-contest/leaderboard",
            "teams": [{"rank": 1, "team": "Example", "team_id": 123}],
        }))
        snapshot = self.root / "rank-only.sqlite3"
        index.build(snapshot, boards=[board, board])
        with closing(index.connect(snapshot)) as db:
            gap = index.gaps(db, "rank-only-contest")[0]
            self.assertEqual(gap["status"], "placement_only")
            self.assertEqual(gap["placement"][0][:2], ["Example", None])
            self.assertEqual(index.coverage(db)["official_rank_only_slots"], 1)
            self.assertEqual(index.coverage(db)["official_reference_slots"], 0)
            backlog = index.graph_backlog(db, batch=1, size=1)
            self.assertEqual(backlog["items"][0]["needs"], "review_primary_solution")

    def test_archive_lead_and_board_do_not_become_method_claims(self):
        archive = self.root / "archive.sqlite3"
        with sqlite3.connect(archive) as db:
            db.executescript("""
                create table competitions(competition_slug text, year integer);
                create table solutions(competition_slug text,rank integer,writeup_id integer,writeup_url text,
                                       rank_status text, writeup_kind text);
                create table strategies(writeup_id integer,technique_id text,technique_name text,pipeline_stage text,
                                        usage_status text,review_status text);
                insert into competitions values('independent-case',2025);
                insert into solutions values('independent-case',4,1,'https://www.kaggle.com/discussion/123',
                                              'official_meta_kaggle','solution_writeup');
                insert into strategies values(1,'lstm','LSTM','modeling','used','unreviewed');
                insert into solutions values('independent-case',4,2,'https://www.kaggle.com/discussion/234',
                                              'official_meta_kaggle','solution_writeup');
                insert into strategies values(2,'lstm','LSTM','modeling','used','unreviewed');
            """)
        board = self.root / "placement.json"
        board.write_text(json.dumps({"slug": "independent-case", "scope": "provider_default_after_catalogue_close",
            "source": "https://www.kaggle.com/competitions/independent-case/leaderboard",
            "teams": [{"rank": 1, "team": "Example", "score": "0.8500"}]}))
        merged = self.root / "archive-test.sqlite3"
        index.build(merged, archive=archive, boards=[board])
        with closing(index.connect(merged)) as db:
            self.assertEqual(index.gaps(db, "independent-case")[0]["status"], "placement_only")
            self.assertEqual(index.gaps(db, "independent-case")[3]["status"], "archive_writeup_lead")
            self.assertEqual(index.leads(db, "lstm")[0]["method"], "architecture:lstm")
            self.assertEqual(index.review_queue(db, 3)[0]["archive_annotations"], 1)
            first = index.graph_backlog(db, batch=1, size=1)
            second = index.graph_backlog(db, batch=2, size=1)
            self.assertEqual(first["queued"], 2)
            self.assertEqual(first["items"][0]["rank"], 4)
            self.assertEqual(len(first["items"][0]["writeup_leads"]), 2)
            self.assertEqual(second["items"][0]["placements"][0]["scope"], "provider_default_after_catalogue_close")
            self.assertEqual(second["items"][0]["needs"], "verify_final_placement")
            self.assertTrue(all(source["contest"] != "independent-case"
                                for item in index.lookup(db, "LSTM") for source in item["sources"]))
