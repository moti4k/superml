"""Find potential file handoffs between pinned scripts sharing a repository revision."""

import argparse
import ast
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import sqlite3

from .code_flow import Tabular, Trace, argument, trace_source
from .harvest import RESTRICTED
from .techniques import LIMIT, provenance, source_receipts


READERS = {
    "pandas.read_csv": (0, "csv", ("filepath_or_buffer",)),
    "pandas.read_feather": (0, "feather", ("path",)),
    "pandas.read_parquet": (0, "parquet", ("path",)),
    "pandas.read_pickle": (0, "pickle", ("filepath_or_buffer",)),
    "numpy.load": (0, "numpy", ("file",)),
    "numpy.loadtxt": (0, "text", ("fname",)),
    "joblib.load": (0, "joblib", ("filename",)),
    "torch.load": (0, "torch", ("f",)),
}
WRITERS = {
    "numpy.save": (0, "numpy", ("file",)), "numpy.savez": (0, "numpy", ("file",)),
    "numpy.savez_compressed": (0, "numpy", ("file",)), "numpy.savetxt": (0, "text", ("fname",)),
    "joblib.dump": (1, "joblib", ("filename",)), "torch.save": (1, "torch", ("f",)),
}
FRAME_WRITERS = {"to_csv": "csv", "to_parquet": "parquet", "to_feather": "feather", "to_pickle": "pickle"}
TYPES = {
    "csv": (".csv", ".csv.zip", ".csv.gz"), "feather": (".feather",), "parquet": (".parquet",),
    "pickle": (".pkl", ".pickle", ".pkl.gz"), "numpy": (".npy", ".npz"),
    "text": (".txt", ".csv"), "joblib": (".joblib", ".pkl"), "torch": (".pt", ".pth", ".ckpt", ".bin"),
}
PATH_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_. -]{0,99}")
PRIVATE_PATH = re.compile(r"(?:^|[/_.-])(?:secret|secrets|credentials|api-key|token|password)(?:$|[/_.-])", re.I)


@dataclass(frozen=True)
class PathValue:
    value: str
    is_path_object: bool = False


@dataclass(frozen=True, order=True)
class FileIO:
    direction: str
    artifact: str
    encoding: str
    site: str


def match_path(path, encoding, api):
    if not isinstance(path, PathValue):
        return None
    original = path.value
    if not original or len(original) > 256 or original.startswith("/") or PRIVATE_PATH.search(original):
        return None
    pieces = PurePosixPath(original).parts
    if not pieces or any(not PATH_COMPONENT.fullmatch(part) for part in pieces):
        return None
    value = PurePosixPath(*pieces).as_posix()
    if api == "numpy.save" and not value.endswith(".npy"):
        value += ".npy"
    if api in {"numpy.savez", "numpy.savez_compressed"} and not value.endswith(".npz"):
        value += ".npz"
    suffixes = TYPES[encoding]
    return value if value.endswith(suffixes) else None


class FileTrace(Trace):
    def __init__(self):
        super().__init__()
        self.files = set()
        self.cwd_changed = False

    def edge(self, relation, upstream, downstream):
        # The local source graph is built separately.
        return None

    def container(self, node, env):
        super().container(node, env)
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in {"os", "os.path", "pathlib", "joblib"}:
            for alias in node.names:
                if alias.name != "*":
                    env[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in {"os", "os.path", "pathlib", "joblib"}:
                    env[alias.asname or alias.name.split(".")[0]] = (
                        alias.name if alias.asname else alias.name.split(".")[0]
                    )

    def value(self, node, env):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return PathValue(node.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add)):
            left, right = self.value(node.left, env), self.value(node.right, env)
            if isinstance(left, PathValue) and isinstance(right, PathValue):
                has_path_object = left.is_path_object or right.is_path_object
                if isinstance(node.op, ast.Div) and has_path_object:
                    return PathValue(posixpath.join(left.value, right.value), is_path_object=True)
                if isinstance(node.op, ast.Add) and not has_path_object:
                    return PathValue(left.value + right.value)
        if isinstance(node, ast.JoinedStr):
            chunks = []
            for part in node.values:
                item = part.value if isinstance(part, ast.FormattedValue) else part
                if isinstance(part, ast.FormattedValue) and (part.conversion != -1 or part.format_spec):
                    return None
                chunk = self.value(item, env)
                if not isinstance(chunk, PathValue):
                    return None
                chunks.append(chunk.value)
            return PathValue("".join(chunks))
        return super().value(node, env)

    def call(self, node, env):
        api = self.api(node.func, env)
        if api in {"pathlib.Path", "pathlib.PurePosixPath", "os.path.join"} and node.args and not node.keywords:
            parts = [self.value(arg, env) for arg in node.args]
            return PathValue(posixpath.join(*(part.value for part in parts)),
                             is_path_object=api.startswith("pathlib.")) if all(
                isinstance(part, PathValue) for part in parts
            ) else None
        if api in {"os.chdir", "os.fchdir"} or (
                isinstance(node.func, ast.Attribute) and node.func.attr in {"chdir", "fchdir"}):
            self.cwd_changed = True
        if api in READERS:
            self.record(node, env, api, "read", READERS[api])
            return Tabular() if api.startswith("pandas.") else None
        if api in WRITERS:
            self.record(node, env, api, "write", WRITERS[api])
            return None
        if isinstance(node.func, ast.Attribute) and (encoding := FRAME_WRITERS.get(node.func.attr)):
            receiver = self.value(node.func.value, env)
            modes = [kw.value for kw in node.keywords if kw.arg in {"mode", None}]
            if (isinstance(receiver, Tabular) and all(isinstance(m, ast.Constant) and m.value in {"w", "wb"}
                                                      for m in modes)):
                self.record(node, env, f"pandas.DataFrame.{node.func.attr}", "write",
                            (0, encoding, ("path", "path_or_buf")))
            return None
        return super().call(node, env)

    def record(self, node, env, api, direction, spec):
        position, encoding, keywords = spec
        if candidate := match_path(self.value(argument(node, position, *keywords), env), encoding, api):
            loc = self.site("data:generated-file-handoff", api, node).locator()
            self.files.add(FileIO(direction, candidate, encoding, loc))


SCHEMA = """
pragma foreign_keys=on;
create table source (
    id integer primary key, provider text not null, contest text not null, repository text not null,
    revision text not null, path text not null, url text not null, source_sha256 text not null,
    cited_in text not null, unique(provider,contest,repository,revision,path)
);
create table file_io (
    source_id integer not null references source(id), direction text not null,
    artifact text not null, encoding text not null, site text not null,
    primary key(source_id,direction,artifact,encoding,site)
) without rowid;
create table handoff (
    producer integer not null references source(id), consumer integer not null references source(id),
    artifact text not null, encoding text not null, write_site text not null, read_site text not null,
    primary key(producer,consumer,artifact,encoding,write_site,read_site)
) without rowid;
"""

MATCH = """
with outputs as (
    select s.provider,s.contest,s.repository,s.revision,f.artifact,f.encoding
    from file_io f join source s on f.source_id=s.id where f.direction='write'
    group by s.provider,s.contest,s.repository,s.revision,f.artifact,f.encoding having count(*)=1
)
select p.id,c.id,w.artifact,w.encoding,w.site,r.site
from outputs o join source p using (provider,contest,repository,revision)
join file_io w on w.source_id=p.id and w.artifact=o.artifact and w.encoding=o.encoding and w.direction='write'
join source c on (c.provider,c.contest,c.repository,c.revision)=(p.provider,p.contest,p.repository,p.revision)
join file_io r on r.source_id=c.id and r.artifact=w.artifact and r.encoding=w.encoding and r.direction='read'
where p.id != c.id
"""


def collect_inputs(db, inputs):
    issues = Counter()
    seen = set()
    for rec, path in source_receipts(inputs):
        if rec.get("source_type") == "kaggle-notebook" or RESTRICTED.search(rec["contest"] + " " + rec["repository"]):
            continue
        url = provenance(rec)
        ident = (rec["provider"], rec["contest"], rec["repository"], rec["commit"], rec["path"])
        if ident in seen:
            continue
        try:
            with path.open("rb") as stream:
                raw = stream.read(LIMIT + 1)
            if len(raw) > LIMIT:
                issues["too_large"] += 1
                continue
            digest = sha256(raw).hexdigest()
            if digest != rec["sha256"]:
                raise RuntimeError(f"Source bytes changed: {url}")
            trace = FileTrace()
            issues["unparsed_code_units"] += trace_source(path, raw, trace)
        except (OSError, UnicodeError, ValueError, TypeError, KeyError) as error:
            issues[type(error).__name__] += 1
            continue
        seen.add(ident)
        source_id = db.execute("insert into source values (null,?,?,?,?,?,?,?,?)", (
            *ident, url, digest, json.dumps(rec.get("cited_in", []), sort_keys=True),
        )).lastrowid
        if trace.cwd_changed:
            issues["cwd_changes_discarded"] += 1
            continue
        db.executemany("insert into file_io values (?,?,?,?,?)", (
            (source_id, f.direction, f.artifact, f.encoding, f.site) for f in sorted(trace.files)
        ))
    return issues


def summarize(db):
    return {
        "source_files": db.execute("select count(*) from source").fetchone()[0],
        "io_by_direction": dict(db.execute("select direction,count(*) from file_io group by direction order by direction")),
        "handoffs": db.execute("select count(*) from handoff").fetchone()[0],
        "repositories_with_handoffs": db.execute("""
            select count(*) from (select distinct provider,contest,repository,revision from handoff join source on source.id=producer)
        """).fetchone()[0],
        "contests_with_handoffs": db.execute("""
            select count(*) from (select distinct provider,contest from handoff join source on source.id=producer)
        """).fetchone()[0],
    }


def build(manifest, cache, database, *, additional=()):
    if database.exists():
        raise FileExistsError(database)
    staging = database.with_suffix(database.suffix + ".building")
    with staging.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(staging)) as db, db:
            db.executescript(SCHEMA)
            issues = collect_inputs(db, [(manifest, cache), *additional])
            db.execute("insert into handoff " + MATCH)
            results = summarize(db)
            if db.execute("pragma integrity_check").fetchone()[0] != "ok" or db.execute(
                    "pragma foreign_key_check").fetchone():
                raise RuntimeError("Handoff database integrity check failed")
        database.hardlink_to(staging)
    finally:
        staging.unlink(missing_ok=True)
    return {**results, "issues": dict(issues)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--additional", type=Path, action="append", nargs=2, default=[])
    args = parser.parse_args()
    print(json.dumps(build(args.manifest, args.cache, args.output, additional=args.additional), indent=2))


if __name__ == "__main__":
    main()
