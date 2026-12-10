import csv
from hashlib import sha256
from pathlib import Path
import sqlite3
import tempfile
import unittest

from ml_system.campaign.ranked_sources import build, draft, entries
from ml_system.campaign import research_index as index
from ml_system.campaign.research_index import SCHEMA, connect, graph_backlog


class RankedSourcesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.files = {}

    def table(self, name, columns, records):
        path = self.root / f"{name}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns.split())
            writer.writerows(records)
        self.files[name] = sha256(path.read_bytes()).hexdigest()

    def fixture(self):
        self.table("Competitions", "Id Slug Title ForumId FinalLeaderboardHasBeenVerified", [
            (1, "checked-contest", "A test competition", 50, True),
            (2, "unfinished-contest", "Another competition", 51, False),
        ])
        self.table("Teams", "CompetitionId Id TeamName IsBenchmark PrivateLeaderboardRank WriteUpForumTopicId", [
            (1, 200, "Winner", False, 1, 90),
            (1, 201, "Second", False, 2, 91),
            (1, 202, "Third", False, 3, 92),
            (1, 203, "Third tied", False, 3, 93),
            (1, 204, "Reference", True, 4, 94),
            (2, 205, "Unverified", False, 1, 95),
        ])
        self.table("ForumTopics", "Id ForumId FirstForumMessageId Title", [
            (90, 50, 900, "Winning method"),
            (91, 51, 901, "Same topic ID from the wrong forum"),
            (92, 50, 902, "Third place"),
            (93, 50, 903, "Third place"),
        ])
        self.table("ForumMessages", "Id ForumTopicId RawMarkdown Message", [
            (900, 90, "TF-IDF -> LightGBM", ""),
            (901, 91, "CatBoost", ""),
            (902, 91, "Wrong opener linkage", ""),
            (903, 93, "", "<p>LSTM followed by probability averaging.</p>"),
            (905, 90, "A later reply that mentions XGBoost", ""),
        ])

    def test_exact_team_topic_opener_association(self):
        self.fixture()
        path = self.root / "topics.sqlite3"
        receipt = build({"files": self.files}, self.root, path)
        self.assertEqual(receipt["states"], {"missing_opener": 1, "primary_text_available": 2})
        self.assertEqual(receipt["observations"]["different_forum"], 1)
        self.assertEqual(receipt["observations"]["organizer_verification_flag_missing"], 1)
        with connect(path) as db:
            winner, = entries(db, "checked-contest", 1)
            self.assertEqual(winner["first_post"], 900)
            self.assertEqual(len(winner["draft"]["edges"]), 1)
            self.assertEqual(winner["draft"]["edges"][0]["from"], "features:tfidf")
            self.assertEqual(entries(db, "checked-contest", 2), [])
        with self.assertRaises(FileExistsError):
            build({"files": self.files}, self.root, path)

    def test_backlog_keeps_tied_teams_and_excludes_completed(self):
        self.fixture()
        path = self.root / "topics.sqlite3"
        build({"files": self.files}, self.root, path)
        with sqlite3.connect(":memory:") as db, connect(path) as primary:
            db.executescript(SCHEMA)
            db.execute("insert into evidence values ('curated','ranked_code','checked-contest',1,'u','{}')")
            row, = graph_backlog(db, batch=1, size=1, primary=primary)["items"]
            self.assertEqual(row["rank"], 3)
            self.assertEqual(row["needs"], "resolve_rank_tie")
            self.assertEqual(len(row["official_topic_links"]), 2)

    def test_portable_review_graph_keeps_provenance_without_promoting_mentions(self):
        self.fixture()
        primary = self.root / "source.sqlite3"
        build({"files": self.files}, self.root, primary)
        snapshot = self.root / "index.sqlite3"
        index.build(snapshot, primary_writeups=primary)
        with connect(snapshot) as db, connect(primary) as external:
            local_queue = graph_backlog(db, batch=1, size=6)
            self.assertEqual(local_queue, graph_backlog(db, batch=1, size=6, primary=external))
            self.assertEqual(index.pipeline(db, "checked-contest", 1)["nodes"], [])
            self.assertEqual(index.gaps(db, "checked-contest")[0]["status"], "placement_only")
            packet, = index.review_graphs(db, "checked-contest", 1)
            self.assertEqual(packet["source"]["first_post"], 900)
            self.assertEqual(packet["classification"], "unreviewed_author_evidence")
            nodes = {node["id"]: node for node in packet["document_graph"]["nodes"]}
            connector, = [e for e in packet["document_graph"]["edges"]
                          if e["relation"] == "unreviewed_pipeline_connector"]
            self.assertEqual(nodes[connector["from"]]["method"], "features:tfidf")
            self.assertEqual(nodes[connector["to"]]["method"], "model:lightgbm")
            absent, = index.review_graphs(db, "checked-contest", 3, team_id=202)
            self.assertIsNone(absent["document_graph"])
            self.assertEqual(len(index.review_graphs(db, "checked-contest", 3)), 2)

    def test_changed_original_post_blocks_index_publication(self):
        self.fixture()
        primary = self.root / "source.sqlite3"
        build({"files": self.files}, self.root, primary)
        with sqlite3.connect(primary) as db:
            db.execute("update writeup set body='changed' where first_post=900")
        snapshot = self.root / "index.sqlite3"
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            index.build(snapshot, primary_writeups=primary)
        self.assertFalse(snapshot.exists())

    def test_draft_does_not_infer_edges_from_mention_order(self):
        text = """
        <p>TF-IDF made a difference. CatBoost is a separate model.</p>
        <p>XGBoost -> CatBoost -> probability averaging</p>
        <p>We did not use LightGBM and then logistic regression.</p>
        <script>LightGBM -> CatBoost</script>
        """
        result = draft(text, "html")
        self.assertEqual([(edge["from"], edge["to"]) for edge in result["edges"]],
                         [("model:xgboost", "model:catboost"), ("model:catboost", "ensemble:score-averaging")])
        self.assertEqual(result["classification"], "unreviewed_author_text")
        self.assertFalse(any(mention["line"] == 4 for mention in result["mentions"]))

    def test_resume_reproduces_primary_drafts_and_preserves_pipeline_outline(self):
        self.fixture()
        manifest = {"files": self.files}
        topics = self.root / "rank-only.sqlite3"
        ordinary = self.root / "ordinary.sqlite3"
        resumed = self.root / "resumed.sqlite3"
        build(manifest, self.root, topics, topics_only=True)
        self.assertEqual(build(manifest, self.root, ordinary),
                         build(manifest, self.root, resumed, rank_topics=topics))
        with connect(ordinary) as original, connect(resumed) as replay:
            self.assertEqual(entries(original, "checked-contest", 1, include_text=True),
                             entries(replay, "checked-contest", 1, include_text=True))
        parsed = draft("## Inference pipeline\n1. TF-IDF\n2. CatBoost\n## Limitations", "markdown")
        self.assertEqual(len(parsed["ordered_pipeline_steps"]), 2)
        self.assertEqual(parsed["edges"], [])
