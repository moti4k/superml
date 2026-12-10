"""Build and query the joined catalogue of methods, evidence and pipeline steps."""

import argparse
from contextlib import closing, contextmanager
import csv
from decimal import Decimal
import gzip
from hashlib import file_digest, sha256
import json
from os import environ
from pathlib import Path
from shutil import copyfileobj
import sqlite3
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from ml_system.archive import OFFICIAL, REAL_WRITEUP, PIN, SOURCE

from .code_flow import summarize as summarize_flows
from .file_flow import summarize as summarize_handoffs
from .harvest import RESTRICTED
from .ideas import CATALOG, PAPER_STOP_WORDS, load_catalog, tags, terms
from .ranked_sources import document_graph, normal_text

DEFAULT = CATALOG.with_name("research-index.sqlite3.gz")
VERSION = 1

SCHEMA = """
pragma foreign_keys=on;
create table metadata(name text primary key, body text not null);
create table method(id text primary key, stage text not null, title text not null, maturity text not null, body text not null);
create table evidence(id text primary key, kind text not null, contest text, rank integer, url text not null, body text not null);
create table method_evidence(method text references method(id), evidence text references evidence(id), primary key(method,evidence));
create table source_scope(contest text not null, url text not null, digest text not null, primary key(contest,url,digest));
create table transition(source text references method(id), destination text references method(id),
                        pipeline text not null, relation text not null, evidence text references evidence(id),
                        primary key(source,destination,pipeline,relation,evidence));
create table placement(contest text, rank integer, team text, score text, source text, scope text, body text,
                       primary key(contest,rank,scope));
create table primary_writeup(
    contest text not null, rank integer not null check(rank between 1 and 10),
    team_id integer not null, team text not null, topic integer not null, url text not null,
    topic_status text not null, first_post integer, body_sha256 text, draft text,
    primary key(contest,rank,team_id));
create table contest(slug text primary key, body text not null);
create table lead(contest text, rank integer, writeup text, technique text, concept text, stage text,
                  usage text, review text, method text references method(id));
create index evidence_contest on evidence(contest,rank);
create index transition_destination on transition(destination);
create index transition_evidence on transition(evidence);
create index placements_contest on placement(contest,rank);
create index lead_contest on lead(contest,rank);
create index lead_technique on lead(technique);
create virtual table lead_text using fts5(concept,technique,stage,content=lead,content_rowid=rowid);
"""

STAGES = {"modeling": "model", "feature-engineering": "features", "data-selection": "data"}
# Use only reviewed equivalences. Archive categories and names remain available verbatim.
LEAD_LINKS = {
    ("validation", "group-k-fold"): "validation:grouped-cv",
    ("validation", "stratified-k-fold"): "validation:stratified-cv",
    ("validation", "k-fold-cross-validation"): "validation:row-kfold",
    ("features", "aggregation-features"): "features:group-aggregation",
    ("features", "target-encoding"): "preprocessing:target-encoding",
    ("features", "rolling-window-features"): "features:rolling-window",
    ("ensemble", "prediction-averaging"): "ensemble:score-averaging",
    ("model", "lstm"): "architecture:lstm",
    ("model", "gru"): "architecture:gru",
}
KIND_ORDER = (
    "ranked_code", "paper_analysis", "independent_experiment",
    "ranked_author_report", "static_code_dependency", "static_code_call", "static_code_heuristic",
    "primary_research",
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def connect(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def snapshot_checksum(path):
    if path is None:
        return None
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Close or checkpoint the research index before taking a snapshot")
    return sha(path)


@contextmanager
def materialize(path, *, directory=None):
    """Provide a local SQLite path for a packed or unpacked research index."""
    if path is None:
        yield None
        return
    path = Path(path).expanduser().resolve(strict=True)
    if path.suffix != ".gz":
        yield path
        return
    with TemporaryDirectory(prefix="superml-research-index-", dir=directory) as temp:
        database = Path(temp) / "research-index.sqlite3"
        with gzip.open(path, "rb") as source, database.open("xb") as target:
            header = source.read(16)
            if header != b"SQLite format 3\0":
                raise ValueError("Packed research index does not contain a SQLite database")
            target.write(header)
            copyfileobj(source, target, 1024 * 1024)
        yield database


def validate_snapshot(path):
    try:
        with closing(connect(path)) as db:
            row = db.execute("select body from metadata where name='manifest'").fetchone()
            manifest = json.loads(row[0]) if row is not None else None
            valid = isinstance(manifest, dict) and manifest.get("version") == VERSION
            if valid and db.execute("pragma quick_check").fetchone()[0] == "ok":
                return
    except (sqlite3.Error, json.JSONDecodeError) as error:
        raise ValueError("Invalid research index") from error
    raise ValueError("Invalid research index")


def pack(source, output):
    source = Path(source).expanduser().resolve(strict=True)
    if source.suffix == ".gz" or output.suffix != ".gz":
        raise ValueError("Pack a SQLite database to a .gz destination")
    if output.exists():
        raise FileExistsError(output)
    checksum = snapshot_checksum(source)
    validate_snapshot(source)
    size = source.stat().st_size
    with TemporaryDirectory(prefix=".superml-pack-", dir=output.parent) as temp:
        staging = Path(temp) / "research-index.sqlite3.gz"
        with source.open("rb") as stream, staging.open("xb") as target:
            with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0, compresslevel=9) as encoded:
                copyfileobj(stream, encoded, 1024 * 1024)
        with gzip.open(staging, "rb") as decoded:
            if file_digest(decoded, "sha256").hexdigest() != checksum or snapshot_checksum(source) != checksum:
                raise ValueError("The research index changed while packing")
        output.hardlink_to(staging)
    return {"sqlite_sha256": checksum, "sqlite_bytes": size,
            "gzip_sha256": sha(output), "gzip_bytes": output.stat().st_size}


def unpack(source, output, *, expected=None):
    if Path(source).resolve().suffix != ".gz" or output.suffix == ".gz":
        raise ValueError("Unpack a .gz research index to a SQLite destination")
    if output.exists():
        raise FileExistsError(output)
    with materialize(source, directory=output.parent) as database:
        checksum = sha(database)
        if expected is not None and checksum != expected:
            raise ValueError("The unpacked research index has a different SHA256")
        validate_snapshot(database)
        output.hardlink_to(database)
    return {"sqlite_sha256": checksum, "sqlite_bytes": output.stat().st_size}


def http_url(value):
    return isinstance(value, str) and urlsplit(value).scheme == "https" and urlsplit(value).hostname


def graph_evidence(graph, node):
    return f'graph:{graph["slug"]}:{graph["rank"]}:{node["id"]}'


def add_evidence(db, key, kind, url, body, contest=None, rank=None):
    if not http_url(url) and not (kind == "independent_experiment" and Path(url).parts[0] == "benchmarks"):
        raise ValueError(f"Unattributed evidence {key}")
    db.execute("insert into evidence values (?,?,?,?,?,?)", (key, kind, contest, rank, url, canonical(body)))


def known_methods(db):
    return {row[0] for row in db.execute("select id from method")}


def load_guides(db, path):
    with path.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            key = record.pop("id")
            stage, _, name = key.partition(":")
            if not stage or not name or not all(record.values()):
                raise ValueError(f"Incomplete method guide: {key}")
            db.execute("insert into method values (?,?,?,?,?)",
                       (key, stage, name.replace("-", " "), "method_guide", canonical(record)))


def load_graphs(db, base, graph_files):
    methods = known_methods(db)
    for name in graph_files:
        for graph in read(base / name):
            node_keys = {node["id"]: f'{node["stage"]}:{node["method"]}' for node in graph["nodes"]}
            for node in graph["nodes"]:
                key = node_keys[node["id"]]
                if key not in methods:
                    raise ValueError(f"Ranked mechanism needs a concrete guide: {key}")
                ev = graph_evidence(graph, node)
                kind = "ranked_code" if node["evidence_kind"] == "code" else "ranked_author_report"
                pipeline = f'{graph["slug"]}/{graph["rank"]}'
                add_evidence(db, ev, kind, node["evidence"],
                             {"node": node, "team": graph["team"], "rank_source": graph["rank_evidence"],
                              "pipeline": pipeline, "graph_file": name}, graph["slug"], graph["rank"])
                db.execute("insert into method_evidence values (?,?)", (key, ev))
                db.executemany("insert into transition values (?,?,?,?,?)",
                               ((node_keys[parent], key, pipeline, "feeds", ev) for parent in node["requires"]))


def add_cards(db, base, cards):
    for card in cards:
        key = f'idea:{card["id"]}'
        body = {k: v for k, v in card.items() if k != "evidence"}
        body.update(when="Requires " + ", ".join(card["requires"]) + ".",
                    benefit=card["mechanism"], usage=card["experiment"], validation=card["scope"])
        db.execute("insert into method values (?,?,?,?,?)",
                   (key, card["stage"], card["title"], "curated_experiment", canonical(body)))
        for index, ev in enumerate(card["evidence"]):
            if "node" in ev:
                evidence_id = f'graph:{ev["competition"]}:{ev["rank"]}:{ev["node"]["id"]}'
                node = ev["node"]
                source = f'{node["stage"]}:{node["method"]}'
                db.execute("insert or ignore into transition values (?,?,?,?,?)",
                           (source, key, "catalogue", "supports_hypothesis", evidence_id))
            elif ev.get("kind") == "paper_analysis":
                evidence_id = f'paper:{ev["id"]}'
                db.execute("insert or ignore into evidence values (?,?,?,?,?,?)",
                           (evidence_id, "paper_analysis", None, None, ev["url"], canonical(ev)))
            else:
                evidence_id = f'{key}:primary:{index}'
                add_evidence(db, evidence_id, "primary_research", ev["url"], ev)
            db.execute("insert or ignore into method_evidence values (?,?)", (key, evidence_id))
        if "transfer_report" in card:
            relative = card["transfer_report"]
            path = (base / relative).resolve()
            if not path.is_relative_to(base.resolve().parent) or not path.is_file():
                raise ValueError(f"Missing measured transfer report: {relative}")
            ev = f'{key}:transfer'
            add_evidence(db, ev, "independent_experiment", str(path.relative_to(base.resolve().parents[1])),
                         {"report_sha256": sha(path), "outcome": card["scope"], "scope": "registered_local_experiment"})
            db.execute("insert into method_evidence values (?,?)", (key, ev))


def load_source_scope(target, source):
    target.executemany("insert or ignore into source_scope values (?,?,?)", (
        (contest, url, digest)
        for contest, url, digest in source.execute("select contest,url,source_sha256 from source order by id")
        if not RESTRICTED.search(contest + " " + url)
    ))


def add_observations(db, index):
    valid = known_methods(db)
    with closing(connect(index)) as source:
        load_source_scope(db, source)
        source.row_factory = sqlite3.Row
        rows = source.execute("""select s.provider,s.contest,s.rank,s.rank_source,s.url,s.source_sha256,
            s.repository,s.revision,s.path,o.stage,o.technique,o.call_name,o.cell,o.line,o.end_line,o.evidence,o.settings
            from source s join observation o on s.id=o.source_id order by s.id,o.cell,o.line,o.technique,o.call_name""")
        for idx, row in enumerate(rows):
            if RESTRICTED.search(row["contest"] + " " + row["url"]):
                continue
            key = f'{row["stage"]}:{row["technique"]}'
            if key not in valid:
                raise ValueError(f"Observed technique needs a concrete guide: {key}")
            evidence = dict(row)
            evidence["settings"] = json.loads(evidence["settings"])
            kind = "static_code_heuristic" if row["evidence"] == "code-heuristic" else "static_code_call"
            name = f"static:{idx}"
            add_evidence(db, name, kind, row["url"], evidence, row["contest"], row["rank"])
            db.execute("insert into method_evidence values (?,?)", (key, name))
        return {
            "files": source.execute("select count(*) from source").fetchone()[0],
            "contests": source.execute("select count(*) from (select distinct provider,contest from source)").fetchone()[0],
        }


def add_flows(db, index):
    valid = known_methods(db)
    with closing(connect(index)) as source:
        load_source_scope(db, source)
        source.row_factory = sqlite3.Row
        rows = source.execute("""
            select s.*,d.relation,d.upstream,d.downstream,d.upstream_site,d.downstream_site
            from source s join dependency d on s.id=d.source_id
            order by s.id,d.relation,d.upstream_site,d.downstream_site,d.upstream,d.downstream
        """)
        for idx, row in enumerate(rows):
            item = dict(row)
            path_id = item.pop("id")
            if RESTRICTED.search(item["contest"] + " " + item["repository"]):
                continue
            upstream, downstream = item["upstream"], item["downstream"]
            if not {upstream, downstream} <= valid:
                raise ValueError(f"Code flow requires method guides: {upstream} → {downstream}")
            for key in ("upstream_site", "downstream_site", "cited_in"):
                item[key] = json.loads(item[key])
            name = f"flow:{idx}"
            pipeline = f'{item["contest"]}/code/{item["provider"]}/{path_id}'
            add_evidence(db, name, "static_code_dependency", item["url"], item, item["contest"], item["rank"])
            db.executemany("insert into method_evidence values (?,?)",
                           ((method, name) for method in sorted({upstream, downstream})))
            db.execute("insert into transition values (?,?,?,?,?)",
                       (upstream, downstream, pipeline, item["relation"], name))
        return summarize_flows(source)


def add_handoffs(db, index):
    with closing(connect(index)) as source:
        load_source_scope(db, source)
        source.row_factory = sqlite3.Row
        rows = source.execute("""
            select p.provider,p.contest,p.repository,p.revision,h.artifact,h.encoding,h.write_site,h.read_site,
                   p.path as writer,p.url as writer_url,p.source_sha256 as writer_sha256,p.cited_in as writer_cited_in,
                   c.path as reader,c.url as reader_url,c.source_sha256 as reader_sha256,c.cited_in as reader_cited_in
            from handoff h join source p on h.producer=p.id join source c on h.consumer=c.id
            order by p.provider,p.contest,p.repository,p.revision,p.path,c.path,h.artifact,h.write_site,h.read_site
        """)
        for idx, row in enumerate(rows):
            item = dict(row)
            if RESTRICTED.search(item["contest"] + " " + item["repository"]):
                continue
            for key in ("write_site", "read_site", "writer_cited_in", "reader_cited_in"):
                item[key] = json.loads(item[key])
            add_evidence(db, f"handoff:{idx}", "static_file_handoff", item["writer_url"], item, item["contest"])
        return summarize_handoffs(source)


def add_archive(db, archive, since, until):
    valid = known_methods(db)
    with closing(connect(archive)) as source:
        rows = source.execute(f"""select distinct s.competition_slug,s.rank,s.writeup_url,t.technique_id,
                t.technique_name,t.pipeline_stage,t.usage_status,t.review_status
            from strategies t join solutions s using(writeup_id) join competitions c using(competition_slug)
            where {OFFICIAL} and {REAL_WRITEUP} and s.rank between 1 and 10
            and c.year between ? and ?
            order by s.competition_slug,s.rank,s.writeup_url,t.technique_id,t.usage_status""", (since, until))
        for slug, rank, url, technique, concept, stage, usage, review in rows:
            if not http_url(url) or RESTRICTED.search(slug) or RESTRICTED.search(f"{technique} {concept}"):
                continue
            stage = STAGES.get(stage, stage)
            key = LEAD_LINKS.get((stage, technique), f"{stage}:{technique}")
            db.execute("insert into lead values (?,?,?,?,?,?,?,?,?)",
                       (slug, rank, url, technique, concept, stage, usage, review, key if key in valid else None))
    db.execute("insert into lead_text(lead_text) values ('rebuild')")


def add_boards(db, paths):
    for path in paths:
        payload = read(path)
        captured = payload if isinstance(payload, list) else [payload]
        for board in captured:
            url = board["source"]
            if not http_url(url):
                raise ValueError("Leaderboard source must be HTTPS")
            slug = board.get("slug") or urlsplit(url).path.split("/")[-2]
            teams = board.get("teams", board.get("top10", board.get("top_ten", [])))
            if [x["rank"] for x in teams] != list(range(1, len(teams) + 1)):
                raise ValueError(f"Invalid leaderboard order: {slug}")
            teams = teams[:10]
            if board.get("scope") == "provider_default_after_catalogue_close" and not board.get("slug"):
                raise ValueError(f"Invalid leaderboard prefix: {slug}")
            scope = board.get("scope", "verified_final_reference")
            source_hash = sha(path)
            available_at = board.get("at") or board.get("capture_time_utc") or board.get("retrieved_utc")
            if scope == "provider_default_after_catalogue_close" and not teams:
                db.execute("insert or ignore into metadata values (?,?)",
                           (f"board_unavailable:{slug}", canonical({"status": board.get("status"), "url": url})))
            for team in teams:
                prior = db.execute("select team,score from placement where contest=? and rank=? and scope=?",
                                   (slug, team["rank"], scope)).fetchone()
                raw_score = team.get("score", team.get("displayed_score"))
                if scope == "verified_final_rank_only":
                    if raw_score is not None:
                        raise ValueError(f"Rank-only records cannot include scores: {slug}")
                    score = None
                elif raw_score is None or not Decimal(str(raw_score)).is_finite():
                    raise ValueError(f"Invalid score for {slug} rank {team['rank']}")
                else:
                    score = str(raw_score)
                if prior:
                    previous = Decimal(prior[1]) if prior[1] is not None else None
                    current = Decimal(score) if score is not None else None
                    if prior[0] != team["team"] or previous != current:
                        raise ValueError(f"Conflicting source records for {slug} rank {team['rank']} ({scope})")
                db.execute("insert or ignore into placement values (?,?,?,?,?,?,?)",
                           (slug, team["rank"], team["team"], score, url, scope,
                            canonical({"metric": board.get("metric"), "team_id": team.get("team_id"),
                                       "source_sha256": source_hash, "captured_at": available_at})))


PRIMARY_FIELDS = "contest,rank,team_id,team,topic,url,topic_status,first_post,body_sha256"


def has_primary_writeups(db):
    return db.execute("select 1 from sqlite_master where name='primary_writeup'").fetchone() is not None


def checked_primary_writeups(db, path):
    """Keep attribution and source locators, omitting the original post bodies."""
    digest = snapshot_checksum(path)
    with closing(connect(path)) as source:
        manifest = json.loads(source.execute("select body from metadata where name='report'").fetchone()[0])
        if manifest["topics_only"]:
            raise ValueError("Build the primary-writeup catalogue with its opener pass before indexing it")
        for row in source.execute(f"""
            select {PRIMARY_FIELDS},draft,body,body_kind,text_sha256
            from writeup order by contest,rank,team_id
        """):
            slug, _, _, _, topic, url, status, first_post, body_hash, draft, body, kind, text_hash = row
            if RESTRICTED.search(slug + " " + url):
                continue
            if url != f"https://www.kaggle.com/competitions/{slug}/discussion/{topic}":
                raise ValueError(f"Unexpected primary writeup locator: {url}")
            if status == "primary_text_available":
                if (not first_post or not body or sha256(body.encode()).hexdigest() != body_hash
                        or sha256(normal_text(body, kind).encode()).hexdigest() != text_hash
                        or json.loads(draft)["text_sha256"] != text_hash):
                    raise ValueError(f"Primary writeup digest mismatch: {url}")
            elif status not in {"missing_opener", "missing_topic"} or any((draft, body, body_hash, text_hash)):
                raise ValueError(f"Unexpected primary writeup state: {url}")
            db.execute("insert into primary_writeup values (?,?,?,?,?,?,?,?,?,?)", row[:10])
    if snapshot_checksum(path) != digest:
        raise ValueError("Primary writeup catalogue changed while indexing it")
    return {"database_sha256": digest, "export": manifest["manifest"]}


def build(output, *, catalog=CATALOG, guides=None, observations=None, flows=None, handoffs=None, archive=None,
          boards=(), registration=None, primary_writeups=None, since=2016, until=2026):
    if output.exists():
        raise FileExistsError(output)
    base = catalog.parent
    guides = guides or base / "method-guides.tsv"
    raw = read(catalog)
    cards, card_sha = load_catalog(catalog)
    staging = output.with_suffix(output.suffix + ".building")
    with staging.open("xb"):
        pass
    try:
        with sqlite3.connect(staging) as db:
            db.executescript(SCHEMA)
            load_guides(db, guides)
            load_graphs(db, base, raw["graph_files"])
            add_cards(db, base, cards)
            static = add_observations(db, observations) if observations else {}
            dependencies = add_flows(db, flows) if flows else {}
            file_dependencies = add_handoffs(db, handoffs) if handoffs else {}
            if registration:
                for contest in read(registration)["contests"]:
                    if not RESTRICTED.search(contest["slug"] + " " + contest["title"]):
                        db.execute("insert into contest values (?,?)", (contest["slug"], canonical(contest)))
            add_boards(db, boards)
            primary = checked_primary_writeups(db, primary_writeups) if primary_writeups else None
            if archive:
                add_archive(db, archive, since, until)
            manifest = {
                "version": VERSION, "catalog_sha256": card_sha, "guides_sha256": sha(guides),
                "observations_sha256": sha(observations) if observations else None,
                "flows_sha256": sha(flows) if flows else None, "code_flow_coverage": dependencies,
                "handoffs_sha256": sha(handoffs) if handoffs else None, "file_flow_coverage": file_dependencies,
                "registration_sha256": sha(registration) if registration else None,
                "primary_writeups": primary,
                "archive": {"url": SOURCE, "revision": PIN, "database_sha256": sha(archive),
                            "years": [since, until]} if archive else None,
                "static_coverage": static,
                "builder_sha256": sha(Path(__file__)),
            }
            db.execute("insert into metadata values ('manifest',?)", (canonical(manifest),))
            if db.execute("pragma integrity_check").fetchone()[0] != "ok" or db.execute("pragma foreign_key_check").fetchone():
                raise ValueError("Index integrity check failed")
        output.hardlink_to(staging)
    finally:
        staging.unlink()


def coverage(db):
    def scalar(sql):
        return db.execute(sql).fetchone()[0]

    primary = (dict(db.execute("select topic_status,count(*) from primary_writeup group by topic_status"))
               if has_primary_writeups(db) else {})
    return {
        "manifest": json.loads(db.execute("select body from metadata where name='manifest'").fetchone()[0]),
        "method_guides": scalar("select count(*) from method where maturity='method_guide'"),
        "curated_experiments": scalar("select count(*) from method where maturity='curated_experiment'"),
        "evidence_by_kind": dict(db.execute("select kind,count(*) from evidence group by kind")),
        "pipeline_transitions": scalar("select count(*) from transition where relation='feeds'"),
        "static_code_transitions": scalar("select count(*) from evidence where kind='static_code_dependency'"),
        "static_file_handoffs": scalar("select count(*) from evidence where kind='static_file_handoff'"),
        "hypothesis_links": scalar("select count(*) from transition where relation='supports_hypothesis'"),
        "reviewed_ranked_solutions": scalar(
            "select count(*) from (select distinct contest,rank from evidence where kind like 'ranked_%')"),
        "reviewed_ranked_contests": scalar("select count(distinct contest) from evidence where kind like 'ranked_%'"),
        "registered_with_board": scalar("select count(*) from contest c where exists"
                                        " (select 1 from placement p where p.contest=c.slug)"),
        "registered_with_reviewed_graph": scalar("select count(*) from contest c where exists"
                                                 " (select 1 from evidence e where e.contest=c.slug"
                                                 " and e.kind like 'ranked_%')"),
        "unavailable_provider_boards": scalar("select count(*) from metadata where name like 'board_unavailable:%'"),
        "official_reference_slots": scalar("select count(*) from placement where scope='verified_final_reference'"),
        "official_rank_only_slots": scalar("select count(*) from placement where scope='verified_final_rank_only'"),
        "official_writeup_links": primary,
        "official_writeup_contests": (scalar("select count(distinct contest) from primary_writeup")
                                     if primary else 0),
        "default_provider_slots": scalar("select count(*) from placement where scope='provider_default_after_catalogue_close'"),
        "registered_competitions": scalar("select count(*) from contest"),
        "archive_top10_slots": scalar("select count(*) from (select distinct contest,rank from lead)"),
        "archive_top10_contests": scalar("select count(distinct contest) from lead"),
        "archive_annotation_rows": scalar("select count(*) from lead"),
        "archive_distinct_labels": scalar("select count(distinct technique) from lead"),
        "archive_labels_with_guide": scalar("select count(distinct technique) from lead where method is not null"),
    }


def held_source_identities(db, contests):
    if not contests or not db.execute("select 1 from sqlite_master where name='source_scope'").fetchone():
        return set(), set()
    rows = db.execute("select contest,url,digest from source_scope")
    urls, digests = set(), set()
    for contest, url, digest in rows:
        if contest in contests:
            urls.add(url)
            digests.add(digest)
    return urls, digests


def evidence_for(db, key, exclude, limit, *, held=(frozenset(), frozenset())):
    rows = db.execute("""select e.* from method_evidence m join evidence e on e.id=m.evidence
                         where m.method=? order by e.rank is null,e.rank,e.id""", (key,))
    seen, answer, available = set(), [], []
    for row in rows:
        item = dict(row)
        item["body"] = json.loads(item["body"])
        if (item["contest"] in exclude or item["url"] in held[0]
                or item["body"].get("source_sha256") in held[1]):
            continue
        signature = (item["kind"], item["contest"], item["rank"], item["url"])
        if signature not in seen:
            seen.add(signature)
            available.append(item)
    for kind in KIND_ORDER:
        answer.extend([row for row in available if row["kind"] == kind][:limit])
    return answer[:limit]


def lookup(db, description, *, available=(), unavailable=(), exclude=(), stage=None, limit=8):
    if limit < 1:
        raise ValueError("Use a positive result limit")
    available, unavailable = tags(available), tags(unavailable)
    if available & unavailable:
        raise ValueError("A capability cannot be both available and unavailable")
    excluded = set(exclude)
    held = held_source_identities(db, excluded)
    db.row_factory = sqlite3.Row
    words = terms(description) - PAPER_STOP_WORDS
    matched = []
    for row in db.execute("select * from method order by id"):
        if stage and row["stage"] != stage:
            continue
        info = json.loads(row["body"])
        if not excluded.isdisjoint(info.get("competitions", ())):
            continue
        title = terms(row["title"] + " " + row["id"] + " " + info.get("keywords", ""))
        narrative = terms(" ".join(info[key] for key in ("usage", "when", "benefit")))
        score = 4 * len(title & words) + len(narrative & words)
        if not score:
            continue
        if row["maturity"] == "curated_experiment":
            # Use explicit availability checks for authored cards. The index never triggers training.
            required, conflicts = set(info["requires"]), set(info["conflicts"])
            blocked = sorted((required & unavailable) | (conflicts & available))
            missing = sorted(required - available - unavailable)
        else:
            missing, blocked = [], []
        matched.append((score, row, info, blocked, missing))
    excluded_cards = set()
    for contest in sorted(excluded):
        excluded_cards.update(row[0] for row in db.execute(
            """select m.method from method_evidence m join evidence e on e.id=m.evidence
               where e.contest=? and m.method like 'idea:%'""", (contest,)))
    results = []
    for score, row, info, blocked, missing in sorted(matched, key=lambda x: (-x[0], x[1]["id"])):
        key = row["id"]
        if key in excluded_cards:
            continue
        evidence = evidence_for(db, key, excluded, 6, held=held)
        if not evidence:
            continue
        transitions = []
        for edge in db.execute(
            """select source,destination,pipeline,relation,e.contest as contest,e.url,
                      json_extract(e.body,'$.source_sha256') as digest
                from transition t join evidence e on t.evidence=e.id
                where (source=? or destination=?) and e.contest is not null
                order by e.kind='static_code_dependency',pipeline,source,destination""",
            (key, key),
        ):
            if edge["contest"] not in excluded and edge["url"] not in held[0] and edge["digest"] not in held[1]:
                transitions.append({field: edge[field] for field in ("source", "destination", "pipeline", "relation", "contest")})
            if len(transitions) == 16:
                break
        status = "blocked" if blocked else ("needs_data" if missing else
                 ("experimental_candidate" if row["maturity"] == "curated_experiment" else "review_source"))
        results.append({"id": key, "stage": row["stage"], "title": row["title"], "status": status,
                        "score": score, "blocked_by": blocked, "missing": missing, "guide": info,
                        "sources": evidence, "transitions": transitions})
        if len(results) >= limit:
            break
    return results


def leads(db, description, *, limit=20, contest=None):
    if limit < 1:
        raise ValueError("Use a positive result limit")
    words = terms(description) - PAPER_STOP_WORDS
    query = " OR ".join(f'"{word}"' for word in sorted(words))
    if not query and not contest:
        raise ValueError("Supply query terms or a contest")
    db.row_factory = sqlite3.Row
    values = []
    if query:
        condition = "lead_text match ?"
        table = "lead_text join lead l on l.rowid=lead_text.rowid"
        values.append(query)
        order = "bm25(lead_text),"
    else:
        condition, table, order = "1=1", "lead l", ""
    if contest:
        condition += " and l.contest=?"
        values.append(contest)
    rows = db.execute(f"select l.* from {table} where {condition} order by {order} l.rank,l.contest,l.technique limit ?",
                      [*values, limit])
    return [dict(row) for row in rows]


def gaps(db, slug):
    results = []
    embedded = has_primary_writeups(db)
    for rank in range(1, 11):
        value = {"rank": rank}
        for table, columns, where in (
                ("placement", "team,score,source,scope", ""),
                ("evidence", "kind,url", " and kind like 'ranked_%'"),
                ("lead", "distinct writeup,rank", "")):
            rows = db.execute(f"select {columns} from {table} where contest=? and rank=?{where} order by 1,2 limit 20", (slug, rank))
            value[table] = [list(row) for row in rows]
        if embedded:
            origins = db.execute(f"select {PRIMARY_FIELDS} from primary_writeup where contest=? and rank=? order by team_id",
                                 (slug, rank))
            value["official_topic_links"] = [dict(zip(PRIMARY_FIELDS.split(","), row, strict=True)) for row in origins]
        value["status"] = ("reviewed_graph" if value["evidence"] else "archive_writeup_lead" if value["lead"]
                           else "placement_only" if value["placement"] or value.get("official_topic_links")
                           else "unverified")
        results.append(value)
    return results


def review_queue(db, limit):
    if limit < 1:
        raise ValueError("Use a positive result limit")
    db.row_factory = sqlite3.Row
    return [dict(row) for row in db.execute("""
        with primary_review as (
            select distinct contest, rank from evidence where kind like 'ranked_%'
        ), unreviewed as (
            select contest,rank,writeup,count(*) as archive_annotations
            from lead group by contest,rank,writeup
        )
        select u.*, exists(select 1 from placement p where p.contest=u.contest and p.rank=u.rank)
               as has_placement_record
        from unreviewed u left join primary_review r using(contest,rank)
        where r.rank is null
        order by has_placement_record desc,u.rank,u.contest,u.writeup limit ?
    """, (limit,))]


def source_graph_citations(db):
    result = {}
    for contest, rank, team, topic, post, url, digest, edges, cross_method in db.execute("""
        select e.contest, json_extract(c.value,'$.rank'), json_extract(c.value,'$.team_id'),
               json_extract(c.value,'$.topic'), json_extract(c.value,'$.body_sha256'), e.url,
               json_extract(e.body,'$.source_sha256'), count(*),
               sum(json_extract(e.body,'$.upstream') != json_extract(e.body,'$.downstream'))
        from evidence e, json_each(e.body,'$.cited_in') c
        where e.kind='static_code_dependency'
        group by 1,2,3,4,5,6,7 order by 1,2,3,4,5,9 desc,8 desc,6,7
    """):
        result.setdefault((contest, rank, team, topic, post), []).append({
            "url": url, "source_sha256": digest, "edges": edges, "cross_method_edges": cross_method,
        })
    return result


def graph_backlog(db, *, batch, size, primary=None):
    """Batch rank slots without counting alternative writeups as extra solutions."""
    if batch < 1 or size < 1:
        raise ValueError("Batch and size must be positive")
    db.row_factory = sqlite3.Row
    rows = db.execute("""
        with ranked as (
            select contest,rank,count(*) as evidence_nodes
            from evidence where kind like 'ranked_%' group by contest,rank
        ), slots as (
            select contest,rank from lead union
            select contest,rank from placement union
            select contest,rank from ranked
        )
        select s.contest,s.rank,coalesce(r.evidence_nodes,0) as evidence_nodes,
               exists(select 1 from lead l where l.contest=s.contest and l.rank=s.rank) as has_lead,
               exists(select 1 from placement p where p.contest=s.contest and p.rank=s.rank
                      and p.scope in ('verified_final_reference','verified_final_rank_only')) as has_final_reference
        from slots s left join ranked r using(contest,rank)
    """)
    slots = {(row["contest"], row["rank"]): dict(row) for row in rows}
    linked = {}
    embedded = has_primary_writeups(db)
    if primary is not None or embedded:
        source_graphs = source_graph_citations(db)
        source, table = (db, "primary_writeup") if primary is None else (primary, "writeup")
        source.row_factory = sqlite3.Row
        rows = source.execute(f"select {PRIMARY_FIELDS} from {table} order by contest,rank,team_id")
        for row in rows:
            if RESTRICTED.search(row["contest"] + " " + row["url"]):
                continue
            key = row["contest"], row["rank"]
            identity = (*key, row["team_id"], row["topic"], row["body_sha256"])
            linked.setdefault(key, []).append({**dict(row), "cited_source_graphs": source_graphs.get(identity, [])})
            slots.setdefault(key, {"has_lead": False, "has_final_reference": False, "evidence_nodes": 0})

    def cited_graphs(key):
        return [g for link in linked.get(key, ()) for g in link["cited_source_graphs"]]

    def priority(key):
        slot, links = slots[key], linked.get(key, [])
        available = any(link["topic_status"] == "primary_text_available" for link in links)
        return (not available, not any(g["cross_method_edges"] for g in cited_graphs(key)),
                not bool(links), not slot["has_lead"], not slot["has_final_reference"], key[1], key[0])

    queue = sorted((key for key, row in slots.items() if not row["evidence_nodes"]), key=priority)
    result = []
    for key in queue[(batch - 1) * size:batch * size]:
        writeups = [dict(item) for item in db.execute("""
            select writeup,count(*) as annotations from lead where contest=? and rank=?
            group by writeup order by writeup
        """, key)]
        placements = [dict(item) for item in db.execute("""
            select team,score,source,scope from placement where contest=? and rank=?
            order by scope,team
        """, key)]
        links = linked.get(key, [])
        if len(links) > 1:
            next_step = "resolve_rank_tie"
        elif links and links[0]["topic_status"] != "primary_text_available":
            next_step = "recover_primary_writeup"
        elif links or slots[key]["has_final_reference"]:
            next_step = "review_primary_solution"
        else:
            next_step = "verify_final_placement"
        item = {"contest": key[0], "rank": key[1], "needs": next_step,
                "writeup_leads": writeups, "placements": placements}
        if primary is not None or embedded:
            item["official_topic_links"] = links
        result.append(item)
    return {"batch": batch, "batch_size": size, "rank_slots": len(slots),
            "contests": len({key[0] for key in slots}),
            "reviewed_graphs": len(slots) - len(queue), "queued": len(queue),
            "queued_with_cited_source_graphs": sum(bool(cited_graphs(key)) for key in queue),
            "queued_with_cross_method_graphs": sum(any(g["cross_method_edges"] for g in cited_graphs(key))
                                                    for key in queue),
            "batches": (len(queue) + size - 1) // size, "items": result}


def details(db, key):
    db.row_factory = sqlite3.Row
    row = db.execute("select * from method where id=?", (key,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown method: {key}")
    info = dict(row)
    info["guide"] = json.loads(info.pop("body"))
    info["sources"] = evidence_for(db, key, (), 12)
    info["source_count"] = db.execute("select count(*) from method_evidence where method=?", (key,)).fetchone()[0]
    info["transitions"] = [dict(edge) for edge in db.execute(
        """select * from transition where source=? or destination=? order by pipeline,source,destination,evidence""",
        (key, key))]
    return info


def pipeline(db, slug, rank):
    db.row_factory = sqlite3.Row
    return {"contest": slug, "rank": rank, "nodes": [json.loads(row[0]) for row in db.execute(
        "select body from evidence where contest=? and rank=? and kind like 'ranked_%' order by id", (slug, rank))],
        "transitions": [dict(row) for row in db.execute(
            "select * from transition where pipeline=? order by source,destination", (f"{slug}/{rank}",))]}


def code_graphs(db, contest, *, ranked_only=False):
    """Return one partial source graph per pinned file, with occurrence nodes."""
    graphs = {}
    for graph_id, payload in db.execute("""
        select t.pipeline,e.body from transition t join evidence e on t.evidence=e.id
        where e.kind='static_code_dependency' and e.contest=? and (?=0 or e.rank is not null)
        order by t.pipeline,t.evidence
    """, (contest, ranked_only)):
        item = json.loads(payload)
        if graph_id not in graphs:
            graphs[graph_id] = {
                "classification": "static_partial_source",
                "source": {key: item[key] for key in (
                    "provider", "contest", "repository", "revision", "path", "url",
                    "source_sha256", "rank", "rank_source", "cited_in")},
                "nodes": {}, "edges": [],
            }
        graph = graphs[graph_id]
        endpoints = []
        for term in ("upstream", "downstream"):
            site = item[term + "_site"]
            key = item[term], canonical(site)
            node = graph["nodes"].setdefault(key, {
                "id": len(graph["nodes"]) + 1, "method": item[term], **site,
            })
            endpoints.append(node["id"])
        graph["edges"].append({"from": endpoints[0], "to": endpoints[1], "relation": item["relation"]})
    return [{**graph, "nodes": list(graph["nodes"].values())} for graph in graphs.values()]


def repository_graphs(db, contest):
    """Return repository-revision graphs of exact relative file handoff candidates."""
    groups = {}
    for (payload,) in db.execute(
        "select body from evidence where kind='static_file_handoff' and contest=? order by id", (contest,)
    ):
        item = json.loads(payload)
        key = tuple(item[field] for field in ("provider", "contest", "repository", "revision"))
        graph = groups.setdefault(key, {
            "classification": "static_relative_file_handoff",
            **dict(zip(("provider", "contest", "repository", "revision"), key, strict=True)),
            "nodes": {}, "edges": [],
        })
        for role in ("writer", "reader"):
            path = item[role]
            graph["nodes"][path] = {
                "id": path, "url": item[f"{role}_url"], "sha256": item[f"{role}_sha256"],
                "cited_in": item[f"{role}_cited_in"],
            }
        graph["edges"].append({
            "from": item["writer"], "to": item["reader"], "artifact": item["artifact"], "encoding": item["encoding"],
            "write_site": item["write_site"], "read_site": item["read_site"],
        })
    return [{**graph, "nodes": list(graph["nodes"].values())} for graph in groups.values()]


def review_graphs(db, contest, rank, *, team_id=None):
    """Present exact document structure and cited code for provenance review."""
    if not has_primary_writeups(db):
        raise ValueError("This snapshot has no primary-writeup table")
    db.row_factory = sqlite3.Row
    records = db.execute(f"""
        select {PRIMARY_FIELDS},draft from primary_writeup where contest=? and rank=?
        and (? is null or team_id=?) order by team_id
    """, (contest, rank, team_id, team_id)).fetchall()
    if not records:
        return []
    candidates = code_graphs(db, contest)
    results = []
    for row in records:
        source = dict(row)
        packed = source.pop("draft")
        draft = json.loads(packed) if packed else {}
        cited = [graph for graph in candidates if any(
            all(item.get(field) == source[field] for field in ("rank", "team_id", "topic", "body_sha256"))
            for item in graph["source"]["cited_in"])]
        results.append({"classification": "unreviewed_author_evidence", "source": source,
                        "normalized_text_sha256": draft.get("text_sha256"),
                        "document_graph": document_graph(draft) if packed else None,
                        "code_links": draft.get("code_links", []), "cited_source_graphs": cited})
    return results


def profile_index(profile):
    """Resolve the index used by a profile with a research brief."""
    if not profile.get("description"):
        return None
    configured = environ.get("SUPERML_RESEARCH_INDEX_PATH")
    if configured == "":
        return None
    if configured is None:
        return DEFAULT.resolve() if DEFAULT.is_file() else None
    return Path(configured).expanduser().resolve(strict=True)


def profile_lookup(profile, traits, contest):
    """Offer source-grounded references alongside the executable idea lookup."""
    path = profile_index(profile)
    if path is None:
        return None
    with materialize(path) as database, closing(connect(database)) as db:
        manifest = json.loads(db.execute("select body from metadata where name='manifest'").fetchone()[0])
        if manifest["version"] != VERSION:
            raise ValueError("Unsupported research index")
        return {"sha256": sha(database), "references": lookup(db, profile["description"], available=traits,
                unavailable=profile.get("unavailable", []), exclude={contest}, limit=4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="SQLite database or packed .gz snapshot")
    commands = parser.add_subparsers(dest="action", required=True)
    importer = commands.add_parser("build")
    for option in ("observations", "flows", "handoffs", "archive", "registration", "primary-writeups"):
        importer.add_argument(f"--{option}", type=Path)
    importer.add_argument("--board", type=Path, action="append", default=[])
    packing = commands.add_parser("pack")
    packing.add_argument("output", type=Path)
    unpacking = commands.add_parser("unpack")
    unpacking.add_argument("output", type=Path)
    unpacking.add_argument("--sha256", help="Expected SHA256 of the unpacked SQLite database")
    commands.add_parser("coverage")
    query = commands.add_parser("search")
    query.add_argument("text")
    query.add_argument("--stage")
    query.add_argument("--available", action="append", default=[])
    query.add_argument("--unavailable", action="append", default=[])
    query.add_argument("--exclude", action="append", default=[])
    query.add_argument("--limit", type=int, default=8)
    discovery = commands.add_parser("leads")
    discovery.add_argument("text", nargs="?", default="")
    discovery.add_argument("--contest")
    discovery.add_argument("--limit", type=int, default=20)
    inspect = commands.add_parser("method")
    inspect.add_argument("id")
    graph = commands.add_parser("pipeline")
    graph.add_argument("contest")
    graph.add_argument("rank", type=int, choices=range(1, 11))
    review = commands.add_parser("review-graph")
    review.add_argument("contest")
    review.add_argument("rank", type=int, choices=range(1, 11))
    review.add_argument("--team-id", type=int)
    source_graph = commands.add_parser("code-graphs")
    source_graph.add_argument("contest")
    source_graph.add_argument("--ranked-only", action="store_true")
    repository_graph = commands.add_parser("repository-graphs")
    repository_graph.add_argument("contest")
    backlog = commands.add_parser("queue")
    backlog.add_argument("--limit", type=int, default=20)
    bulk = commands.add_parser("graph-backlog")
    bulk.add_argument("--batch", type=int, default=1)
    bulk.add_argument("--size", type=int, default=50)
    bulk.add_argument("--primary-writeups", type=Path)
    missing = commands.add_parser("gaps")
    missing.add_argument("contest")
    args = parser.parse_args()
    if args.action == "pack":
        if args.db is None:
            parser.error("pack requires --db with the SQLite input path")
        print(json.dumps(pack(args.db, args.output), indent=2))
        return
    if args.action == "unpack":
        print(json.dumps(unpack(args.db or DEFAULT, args.output, expected=args.sha256), indent=2))
        return
    if args.action == "build":
        if args.db is None or args.db.suffix == ".gz":
            parser.error("build requires --db with an unpacked SQLite output path")
        build(args.db, observations=args.observations, flows=args.flows, handoffs=args.handoffs,
              archive=args.archive, boards=args.board, registration=args.registration,
              primary_writeups=args.primary_writeups)
    with materialize(args.db or DEFAULT) as database, closing(connect(database)) as db:
        if args.action in {"build", "coverage"}:
            value = coverage(db)
        elif args.action == "search":
            value = lookup(db, args.text, stage=args.stage, available=args.available, unavailable=args.unavailable,
                           exclude=args.exclude, limit=args.limit)
        elif args.action == "leads":
            value = leads(db, args.text, contest=args.contest, limit=args.limit)
        elif args.action == "queue":
            value = review_queue(db, args.limit)
        elif args.action == "graph-backlog":
            if args.primary_writeups:
                with materialize(args.primary_writeups) as writeups, closing(connect(writeups)) as primary:
                    value = graph_backlog(db, batch=args.batch, size=args.size, primary=primary)
                    value["primary_writeups_sha256"] = sha(writeups)
            else:
                value = graph_backlog(db, batch=args.batch, size=args.size)
            value["snapshot_sha256"] = sha(database)
        elif args.action == "method":
            value = details(db, args.id)
        elif args.action == "code-graphs":
            value = code_graphs(db, args.contest, ranked_only=args.ranked_only)
        elif args.action == "repository-graphs":
            value = repository_graphs(db, args.contest)
        elif args.action == "pipeline":
            value = pipeline(db, args.contest, args.rank)
        elif args.action == "review-graph":
            value = review_graphs(db, args.contest, args.rank, team_id=args.team_id)
        else:
            value = gaps(db, args.contest)
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
