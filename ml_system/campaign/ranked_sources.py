"""Link final Meta Kaggle teams to first-party writeups and extract local review drafts."""

import argparse
from collections import Counter
from contextlib import closing, contextmanager
import csv
import gzip
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sqlite3

from .harvest import RESTRICTED
from .kaggle_sources import REF


VERSION = 1
TOPIC = "https://www.kaggle.com/competitions/{slug}/discussion/{topic}"
SCHEMA = """
create table metadata (name text primary key, body text not null);
create table writeup (
    contest text not null, rank integer not null, team_id integer not null, team text not null,
    topic int not null, url text not null, topic_status text not null,
    first_post int, title text, body_kind text, body_sha256 text, text_sha256 text,
    body text, draft text, primary key (contest, rank, team_id)
);
create index writeup_topic on writeup(topic);
"""
METHODS = {
    "preprocessing:standardization": r"(?<!-)\b(?:standardscaler|z[- ]score(?: scaling| normalization))\b",
    "preprocessing:target-encoding": r"\b(?:target encod(?:ing|er)|targetencoder|mean target encod(?:ing|er))\b",
    "preprocessing:one-hot-encoding": r"\b(?:one[- ]hot(?: encoding| encoder)|onehotencoder|get_dummies)\b",
    "preprocessing:quantile-transform": r"\b(?:quantile transform(?:er|ation)?|quantile normalization)\b",
    "preprocessing:missing-value-imputation": r"\b(?:simpleimputer|(?:mean|median) imputation)\b",
    "features:group-aggregation": r"\b(?:groupby|group[- ]wise aggregations?)\b",
    "features:rolling-window": r"\brolling (?:means?|stats|statistics|windows?)\b",
    "features:tfidf": r"\b(?:tf[- ]idf|tfidfvectorizer)\b",
    "architecture:gru": r"\b(?:bi[- ]?)?grus?\b",
    "architecture:lstm": r"\b(?:bi[- ]?)?lstms?\b",
    "model:catboost": r"\bcatboost(?:classifier|regressor)?\b",
    "model:lightgbm": r"\b(?:lightgbm|lgbm)(?:classifier|regressor)?\b",
    "model:xgboost": r"\b(?:xgboost|xgbclassifier|xgbregressor)\b",
    "model:extra-trees": r"\b(?:extra[- ]?trees|extratrees(?:classifier|regressor))\b",
    "model:random-forest": r"\brandom[- ]forest(?:s|classifier|regressor)?\b",
    "model:logistic-regression": r"\b(?:logistic regression|logisticregression)\b",
    "model:unet-raster-segmentation": r"\b(?:u[- ]net\+\+|u[- ]?net)\b",
    "validation:stratified-grouped-cv": r"\bstratified ?group ?k[- ]?fold\b",
    "validation:grouped-cv": r"(?<!stratified )\bgroup(?:ed)?[- ]?k[- ]?fold\b",
    "validation:stratified-cv": r"\bstratified ?k[- ]?fold\b",
    "validation:time-series-cv": r"\b(?:time series split|timeseriessplit|walk[- ]forward validation)\b",
    "training:binary-cross-entropy": r"\b(?:binary cross[- ]entropy|bcewithlogitsloss)\b",
    "training:gradient-clipping": r"\b(?:gradient clipping|clip_grad_norm_)\b",
    "training:early-stopping": r"\bearly stopp?ing\b",
    "ensemble:stacking": r"\b(?:oof stack(?:ing|er)?|stacking classifier|stacking regressor)\b",
    "ensemble:score-averaging": r"\b(?:probability averag(?:e|ing)|rank averag(?:e|ing)|prediction averag(?:e|ing))\b",
    "ensemble:parameter-averaging": r"\b(?:model soup|weight-space averag(?:e|ing))\b",
    "postprocessing:probability-calibration": r"\b(?:platt scaling|probability calibration|calibratedclassifiercv)\b",
    "postprocessing:isotonic-regression": r"\bisotonic ?regression\b",
    "training:retrieved-hard-negatives": r"\bhard[- ]negative (?:mining|sampling)\b",
    "retrieval:bm25": r"\bBM25\b",
    "retrieval:reciprocal-rank-fusion": r"\breciprocal rank fusion\b",
    "ranking:listwise-reranker": r"\b(?:listwise rerank(?:er|ing)?|multiple-choice rerank(?:er|ing)?)\b",
    "ranking:llm-pointwise-reranker": r"\bpointwise rerank(?:er|ing)?\b",
    "model:column-token-transformer": r"\b(?:FT[- ]Transformer|column[- ]token transformer)\b",
    "model:ctc-tdt-asr-pool": r"\b(?:WavLM|HuBERT|Parakeet[- ]TDT)\b",
    "inference:minimum-bayes-risk-transcript": r"\bminimum bayes risk\b",
    "ensemble:asr-aligned-voting": r"\bROVER\b",
    "training:squared-denominator-dice": r"\bsquared[- ]denominator dice\b",
    "training:focal-tversky-for-masks": r"\bfocal tversky\b",
}
PATTERNS = [(name, re.compile(pattern, re.I)) for name, pattern in METHODS.items()]
FLOW = re.compile(r"\s*(?:→|->|\bfollowed by\b|\band then\b|[,;]\s*then\b)\s*", re.I)
QUALIFIER = re.compile(r"\b(?:did not|didn.t|do not|not used|failed|removed|discarded|rejected|could have|might|instead of)\b", re.I)
HEADING = re.compile(r"^(#{1,6})\s+.+")
STEP = re.compile(r"^(?:step\s+)?([1-9]\d{0,2})[.):]\s+", re.I)
PIPELINE_HEADING = re.compile(r"\b(?:modeling|inference|training|solution|main) pipeline\b|\bworkflow\b", re.I)
CODE_LINK = re.compile(
    r"https://(?:github\.com/[\w.-]+/[\w.-]+(?:/[^\s<>()\]\"?#]+)?"
    r"|(?:www\.)?kaggle\.com/(?:code|kernels)/[\w.-]+/[\w.-]+(?:/\d+)?)", re.I
)


def canonical(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class DocumentText(HTMLParser):
    """Render a stable text locator space without executing any markup."""

    blocks = {"p", "br", "li", "ul", "ol", "div", "pre", "blockquote", "h1", "h2", "h3", "h4", "tr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = set()

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden.add(tag)
        elif tag in self.blocks and not self.hidden:
            self.parts.append("\n")
            if tag[0] == "h":
                self.parts.append("#" * int(tag[1]) + " ")

    def handle_endtag(self, tag):
        if tag in self.blocks and not self.hidden:
            self.parts.append("\n")
        self.hidden.discard(tag)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def normal_text(body, kind):
    if kind == "html":
        parser = DocumentText()
        parser.feed(body)
        body = "".join(parser.parts)
    return "\n".join(" ".join(line.split()) for line in body.splitlines() if line.strip())


def outline(lines):
    """Record document structure as review context, independently from semantic edges."""
    sections, stack, owners, steps = [], [], {}, []
    parent, previous_number = None, 0
    fenced = False
    for line_no, line in enumerate(lines, 1):
        if line.startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            continue
        heading = HEADING.match(line)
        if heading:
            level = len(heading.group(1))
            while stack and stack[-1][1] >= level:
                stack.pop()
            sections.append({"line": line_no, "level": level, "parent": stack[-1][0] if stack else None})
            stack.append((line_no, level))
            parent, previous_number = (line_no if PIPELINE_HEADING.search(line) else None), 0
        if stack:
            owners[line_no] = stack[-1][0]
        if parent is not None and (step := STEP.match(line)):
            number = int(step.group(1))
            if number == previous_number + 1:
                steps.append({"heading": parent, "line": line_no, "order": number})
                previous_number = number
    grouped = Counter(step["heading"] for step in steps)
    steps = [step for step in steps if grouped[step["heading"]] >= 2]
    return sections, owners, steps


def draft(body, kind):
    text = normal_text(body, kind)
    lines = text.splitlines()
    sections, owners, steps = outline(lines)
    mentions, edges = [], []
    for line_no, line in enumerate(lines, 1):
        if RESTRICTED.search(line):
            continue
        hits = {}
        for name, pattern in PATTERNS:
            for match in pattern.finditer(line):
                hits.setdefault(name, []).append((match.start(), match.end()))
        if not hits:
            continue
        for name, spans in sorted(hits.items()):
            for start, end in spans:
                mentions.append({"method": name, "line": line_no, "start": start, "end": end,
                                 "section": owners.get(line_no),
                                 "requires_context_review": bool(QUALIFIER.search(line))})
        if QUALIFIER.search(line):
            continue
        connectors = list(FLOW.finditer(line))
        starts = [0, *(m.end() for m in connectors)]
        ends = [*(m.start() for m in connectors), len(line)]
        adjacent = [
            {name for name, spans in hits.items() if any(lo <= start and end <= hi for start, end in spans)}
            for lo, hi in zip(starts, ends, strict=True)
        ]
        for index, link in enumerate(connectors):
            left, right = adjacent[index:index + 2]
            if len(left) == len(right) == 1 and left != right:
                edges.append({"from": next(iter(left)), "to": next(iter(right)), "line": line_no,
                              "connector_start": link.start(), "connector_end": link.end()})
    return {"text_sha256": sha256(text.encode()).hexdigest(), "mentions": mentions, "edges": edges,
            "sections": sections, "ordered_pipeline_steps": steps,
            "code_links": sorted({match.group().rstrip(".,;:") for match in CODE_LINK.finditer(body)}),
            "classification": "unreviewed_author_text"}


def raw_input(path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


@contextmanager
def rows(source, manifest, table, required):
    filename = source / f"{table}.csv"
    if not filename.is_file():
        filename = filename.with_suffix(".csv.gz")
    with raw_input(filename) as stream:
        actual = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            actual.update(block)
    if actual.hexdigest() != manifest["files"][table]:
        raise ValueError(f"{table} differs from its pinned decompressed digest")
    read_text = gzip.open if filename.suffix == ".gz" else open
    with read_text(filename, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"Unexpected columns in {table}")
        yield reader


def competition_map(manifest, source):
    columns = {"Id", "Slug", "Title", "ForumId", "FinalLeaderboardHasBeenVerified"}
    with rows(source, manifest, "Competitions", columns) as records:
        return {row["Id"]: (row["Slug"], row["ForumId"], row["FinalLeaderboardHasBeenVerified"] == "True")
                for row in records if re.fullmatch(r"[a-z0-9][a-z0-9-]*", row["Slug"] or "")
                and row["ForumId"] and not RESTRICTED.search(f'{row["Slug"]} {row["Title"]}')}


def load_rank_topics(manifest, source, contests):
    columns = {"CompetitionId", "Id", "TeamName", "IsBenchmark", "PrivateLeaderboardRank", "WriteUpForumTopicId"}
    ranked = {}
    counts = Counter()
    with rows(source, manifest, "Teams", columns) as records:
        for record in records:
            identity = contests.get(record["CompetitionId"])
            if not identity or record["IsBenchmark"] != "False":
                continue
            slug, forum, final_verified = identity
            place, topic = record["PrivateLeaderboardRank"], record["WriteUpForumTopicId"]
            if not (place.isdigit() and 1 <= int(place) <= 10 and topic.isdigit() and int(topic) > 0):
                continue
            if not final_verified:
                counts["organizer_verification_flag_missing"] += 1
                continue
            link = int(topic)
            ranked.setdefault(link, []).append((slug, forum, int(place), int(record["Id"]), record["TeamName"]))
    counts["ambiguous_topic_links"] = sum(len(items) for items in ranked.values() if len(items) != 1)
    return {link: items[0] for link, items in ranked.items() if len(items) == 1}, counts


def topic_headers(manifest, source, teams):
    columns = {"Id", "ForumId", "FirstForumMessageId", "Title"}
    with rows(source, manifest, "ForumTopics", columns) as records:
        for record in records:
            topic = int(record["Id"])
            if topic in teams and not RESTRICTED.search(record["Title"] or ""):
                yield topic, record


def read_posts(manifest, source, topics):
    columns = {"Id", "ForumTopicId", "RawMarkdown", "Message"}
    with rows(source, manifest, "ForumMessages", columns) as records:
        for row in records:
            post = int(row["Id"])
            if post not in topics or str(topics[post]) != row["ForumTopicId"]:
                continue
            raw_body, html = row["RawMarkdown"], row["Message"]
            kind = "markdown" if raw_body.strip() else "html"
            body = raw_body if kind == "markdown" else html
            if body.strip():
                yield post, body, kind


def coverage(db):
    summary = json.loads(db.execute("select body from metadata where name='report'").fetchone()[0])
    counts = dict(db.execute("select topic_status,count(*) from writeup group by topic_status"))
    summary.update(states=counts, ranked_scopes=db.execute("select count(distinct contest) from writeup").fetchone()[0],
                   team_links=sum(counts.values()))
    return summary


def register_links(db, manifest, source):
    contests = competition_map(manifest, source)
    teams, counts = load_rank_topics(manifest, source, contests)
    headings = dict(topic_headers(manifest, source, teams))
    for topic, (slug, forum, rank, team_id, team) in sorted(teams.items()):
        heading = headings.get(topic)
        if heading and heading["ForumId"] != forum:
            counts["different_forum"] += 1
            continue
        opener = heading["FirstForumMessageId"] if heading else ""
        first_post = int(opener) if opener.isdigit() else None
        db.execute("insert into writeup values (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (slug, rank, team_id, team, topic, TOPIC.format(slug=slug, topic=topic),
                    "opener_pending" if first_post else "missing_topic", first_post,
                    heading["Title"] if heading else None, None, None, None, None, None))
    return counts


def attach_openers(db, manifest, source, counts):
    rows = db.execute("select first_post,topic from writeup where first_post is not null").fetchall()
    posts = dict(rows)
    if len(posts) != len(rows):
        raise ValueError("Multiple official topics claim the same first post")
    for post, body, kind in read_posts(manifest, source, posts):
        review = draft(body, kind)
        counts["candidate_mentions"] += len(review["mentions"])
        counts["candidate_edges"] += len(review["edges"])
        counts["drafts_with_edges"] += bool(review["edges"])
        counts["writeups_with_mentions"] += bool(review["mentions"])
        counts["writeups_with_sections"] += bool(review["sections"])
        counts["writeups_with_ordered_pipeline_steps"] += bool(review["ordered_pipeline_steps"])
        counts["writeups_with_code_links"] += bool(review["code_links"])
        db.execute("""update writeup set topic_status='primary_text_available',
                      body_kind=?,body_sha256=?,text_sha256=?,body=?,draft=? where topic=? and first_post=?""",
                   (kind, sha256(body.encode()).hexdigest(), review["text_sha256"], body,
                    canonical(review), posts[post], post))
    db.execute("update writeup set topic_status='missing_opener' where topic_status='opener_pending'")


def build(manifest, source, out, *, topics_only=False, rank_topics=None):
    if out.exists():
        raise FileExistsError(out)
    if topics_only and rank_topics is not None:
        raise ValueError("Resume from rank topics only when attaching primary text")
    csv.field_size_limit(32 * 1024 ** 2)
    scratch = out.with_suffix(out.suffix + ".partial")
    with scratch.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(scratch)) as db, db:
            if rank_topics is None:
                db.executescript(SCHEMA)
                counts = register_links(db, manifest, source)
            else:
                uri = rank_topics.resolve(strict=True).as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True)) as parent:
                    receipt = coverage(parent)
                    if (receipt["manifest"] != manifest or receipt["format"] != VERSION
                            or not receipt["topics_only"]):
                        raise ValueError("The topic catalogue must come from the same Meta Kaggle snapshot")
                    counts = Counter(receipt["observations"])
                    parent.backup(db)
            if not topics_only:
                attach_openers(db, manifest, source, counts)
            summary = {"format": VERSION, "manifest": manifest, "topics_only": topics_only,
                       "observations": dict(sorted(counts.items()))}
            db.execute("insert or replace into metadata values ('report',?)", (canonical(summary),))
            result = coverage(db)
        out.hardlink_to(scratch)
    finally:
        scratch.unlink(missing_ok=True)
    return result


def entries(db, contest, rank, *, include_text=False):
    db.row_factory = sqlite3.Row
    columns = "contest,rank,team_id,team,topic,url,topic_status,first_post,title,body_sha256,draft"
    if include_text:
        columns += ",body_kind,body"
    result = []
    for row in db.execute(f"select {columns} from writeup where contest=? and rank=? order by team_id", (contest, rank)):
        record = dict(row)
        if record["draft"] is not None:
            record["draft"] = json.loads(record["draft"])
        if include_text:
            body = record.pop("body")
            record["normalized_text"] = normal_text(body, record["body_kind"]) if body else None
        result.append(record)
    return result


def document_graph(review):
    """Keep structural links and tentative pipeline connectors distinguishable."""
    nodes = [{"id": "opener", "kind": "original_writeup"}]
    edges = []
    methods = {}
    steps = {}
    for section in review.get("sections", []):
        key = f'section:{section["line"]}'
        nodes.append({"id": key, "kind": "section", "line": section["line"], "level": section["level"]})
        parent = "opener" if section["parent"] is None else f'section:{section["parent"]}'
        edges.append({"from": parent, "to": key, "relation": "contains_section"})
    for step in review.get("ordered_pipeline_steps", []):
        key = steps.setdefault(step["line"], f'step:{step["line"]}')
        nodes.append({"id": key, "kind": "numbered_step", **step})
        edges.append({"from": f'section:{step["heading"]}', "to": key, "relation": "contains_numbered_step"})
    for i, mention in enumerate(review.get("mentions", []), 1):
        key = f"mention:{i}"
        node = {"id": key, "kind": "method_mention", **mention}
        nodes.append(node)
        methods.setdefault((mention["line"], mention["method"]), []).append(node)
        parent = "opener" if mention["section"] is None else f'section:{mention["section"]}'
        edges.append({"from": steps.get(mention["line"], parent), "to": key, "relation": "contains_mention"})
    for candidate in review.get("edges", []):
        line = candidate["line"]
        before = candidate["connector_start"]
        after = candidate["connector_end"]
        left = [node for node in methods.get((line, candidate["from"]), ()) if node["end"] <= before]
        right = [node for node in methods.get((line, candidate["to"]), ()) if node["start"] >= after]
        if not left or not right:
            raise ValueError(f"Pipeline connector without matching spans on line {line}")
        source = max(left, key=lambda node: node["end"])
        destination = min(right, key=lambda node: node["start"])
        edges.append({"from": source["id"], "to": destination["id"], "relation": "unreviewed_pipeline_connector",
                      "line": line, "start": before, "end": after})
    return {"nodes": nodes, "edges": edges}


def linked_sources(db, source_type):
    """Round-robin across contests. A citation never assigns the author's rank to a source."""
    grouped = {}
    for contest, rank, team_id, topic, url, body_sha, link in db.execute("""
        select contest,rank,team_id,topic,url,body_sha256,value
        from writeup,json_each(writeup.draft,'$.code_links')
        where topic_status='primary_text_available'
        order by contest,rank,team_id,value
    """):
        if RESTRICTED.search(contest + " " + link):
            continue
        if source_type == "notebooks":
            match = re.fullmatch(r"https://(?:www\.)?kaggle\.com/(?:code|kernels)/(.+)", link, re.I)
            if not match or not REF.fullmatch(match[1]):
                continue
            field, ref = "ref", match[1]
        else:
            match = re.fullmatch(r"https://github\.com/([\w.-]+/[\w.-]+)(?:/[^\s]+)?", link, re.I)
            if not match or any(part in {".", ".."} for part in match[1].split("/")):
                continue
            field, ref = "repository", match[1].removesuffix(".git").lower()
        entries = grouped.setdefault(contest, {})
        entry = entries.setdefault(ref, {field: ref, "contest": contest, "cited_in": []})
        origin = {"rank": rank, "team_id": team_id, "topic": topic, "url": url, "body_sha256": body_sha}
        if origin not in entry["cited_in"]:
            entry["cited_in"].append(origin)
    ordered = [list(grouped[contest].values()) for contest in sorted(grouped)]
    return [batch[index] for index in range(max(map(len, ordered), default=0))
            for batch in ordered if index < len(batch)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("build")
    create.add_argument("manifest", type=Path)
    create.add_argument("source", type=Path)
    create.add_argument("out", type=Path)
    create.add_argument("--topics-only", action="store_true")
    create.add_argument("--rank-topics", type=Path)
    for source_type in ("notebooks", "repositories"):
        links = commands.add_parser(f"linked-{source_type}")
        links.add_argument("catalog", type=Path)
    status = commands.add_parser("coverage")
    status.add_argument("catalog", type=Path)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("catalog", type=Path)
    inspect.add_argument("contest")
    inspect.add_argument("rank", type=int, choices=range(1, 11))
    inspect.add_argument("--include-text", action="store_true")
    args = parser.parse_args()
    if args.action == "build":
        result = build(json.loads(args.manifest.read_text()), args.source, args.out,
                       topics_only=args.topics_only, rank_topics=args.rank_topics)
    else:
        with closing(sqlite3.connect(args.catalog.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
            if args.action == "coverage":
                result = coverage(db)
            elif args.action.startswith("linked-"):
                result = linked_sources(db, args.action.removeprefix("linked-"))
            else:
                result = entries(db, args.contest, args.rank, include_text=args.include_text)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
