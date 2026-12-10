"""Extract and query techniques from pinned Python or notebook source without running it."""

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sqlite3
import warnings
from urllib.parse import quote

LIMIT = 2 * 1024 * 1024

# Keys are AST call names. Values identify the stage and the specific mechanism.
CALLS = {
    "merge": ("features", "table-join"),
    "join": ("features", "table-join"),
    "merge_asof": ("features", "as-of-join"),
    "rolling": ("features", "rolling-window"),
    "shift": ("features", "lag-or-lead"),
    "ewm": ("features", "exponential-window"),
    "diff": ("features", "differences"),
    "pivot_table": ("features", "pivot-aggregation"),
    "resample": ("features", "time-resampling"),
    "groupby": ("features", "group-aggregation"),
    "TfidfVectorizer": ("features", "tfidf"),
    "CountVectorizer": ("features", "count-vectors"),
    "SnowballStemmer": ("preprocessing", "stemming"),
    "fillna": ("preprocessing", "missing-value-fill"),
    "SimpleImputer": ("preprocessing", "missing-value-imputation"),
    "StandardScaler": ("preprocessing", "standardization"),
    "RobustScaler": ("preprocessing", "robust-scaling"),
    "QuantileTransformer": ("preprocessing", "quantile-transform"),
    "OneHotEncoder": ("preprocessing", "one-hot-encoding"),
    "get_dummies": ("preprocessing", "one-hot-encoding"),
    "OrdinalEncoder": ("preprocessing", "ordinal-encoding"),
    "TargetEncoder": ("preprocessing", "target-encoding"),
    "StratifiedKFold": ("validation", "stratified-cv"),
    "GroupKFold": ("validation", "grouped-cv"),
    "StratifiedGroupKFold": ("validation", "stratified-grouped-cv"),
    "TimeSeriesSplit": ("validation", "time-series-cv"),
    "KFold": ("validation", "row-kfold"),
    "train_test_split": ("validation", "holdout-split"),
    "CatBoostClassifier": ("model", "catboost"),
    "CatBoostRegressor": ("model", "catboost"),
    "LGBMClassifier": ("model", "lightgbm"),
    "LGBMRegressor": ("model", "lightgbm"),
    "XGBClassifier": ("model", "xgboost"),
    "XGBRegressor": ("model", "xgboost"),
    "ExtraTreesRegressor": ("model", "extra-trees"),
    "ExtraTreesClassifier": ("model", "extra-trees"),
    "RandomForestClassifier": ("model", "random-forest"),
    "RandomForestRegressor": ("model", "random-forest"),
    "LogisticRegression": ("model", "logistic-regression"),
    "Ridge": ("model", "ridge-regression"),
    "LSTM": ("architecture", "lstm"),
    "GRU": ("architecture", "gru"),
    "Conv1d": ("architecture", "temporal-convolution"),
    "MultiheadAttention": ("architecture", "multihead-attention"),
    "TransformerEncoderLayer": ("architecture", "transformer-encoder"),
    "AutoModel": ("architecture", "pretrained-model"),
    "BCEWithLogitsLoss": ("training", "binary-cross-entropy"),
    "CrossEntropyLoss": ("training", "cross-entropy"),
    "AdamW": ("training", "adamw"),
    "OneCycleLR": ("training", "one-cycle-schedule"),
    "early_stopping": ("training", "early-stopping"),
    "clip_grad_norm_": ("training", "gradient-clipping"),
    "VotingClassifier": ("ensemble", "voting-ensemble"),
    "VotingRegressor": ("ensemble", "voting-ensemble"),
    "StackingClassifier": ("ensemble", "stacking"),
    "StackingRegressor": ("ensemble", "stacking"),
    "CalibratedClassifierCV": ("postprocessing", "probability-calibration"),
    "IsotonicRegression": ("postprocessing", "isotonic-regression"),
}
UNCERTAIN_RECEIVER = {
    "merge", "join", "merge_asof", "rolling", "shift", "ewm", "diff",
    "pivot_table", "resample", "groupby", "fillna",
}
DETAIL_KEYS = {
    "axis", "by", "direction", "gap", "group_keys", "how", "left_on", "min_periods",
    "n_splits", "on", "right_on", "shuffle", "validate", "window",
}
GITHUB_REPO = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")
COMMIT = re.compile(r"[0-9a-f]{40}")


def call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def as_literal(node):
    if isinstance(node, ast.Constant) and type(node.value) in (str, bool, int, float, type(None)):
        if isinstance(node.value, float) and not math.isfinite(node.value):
            return None
        if not isinstance(node.value, str) or len(node.value) <= 80:
            return node.value
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) <= 8:
        if all(isinstance(item, ast.Constant) and isinstance(item.value, str)
               and len(item.value) <= 80 for item in node.elts):
            return [item.value for item in node.elts]
    return None


def code_units(path, raw):
    if path.suffix == ".py":
        yield None, raw.decode("utf-8-sig")
        return
    if path.suffix != ".ipynb":
        raise ValueError(f"Unsupported source type: {path.suffix}")
    notebook = json.loads(raw)
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise ValueError("Invalid notebook cell structure")
    for position, cell in enumerate(notebook["cells"], 1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source")
        if isinstance(source, list) and all(isinstance(line, str) for line in source):
            source = "".join(source)
        if not isinstance(source, str):
            raise ValueError("Invalid notebook code cell")
        if source.lstrip().startswith("%%"):
            # Cell-wide magics may change the code language.
            continue
        lines = ["" if line.lstrip().startswith(("%", "!", "?")) else line
                 for line in source.splitlines()]
        yield position, "\n".join(lines)


def extract(path):
    with path.open("rb") as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError(f"Source exceeds the analysis limit: {path.name}")
    observations, parse_errors = [], []
    for cell, code in code_units(path, raw):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code)
        except (SyntaxError, RecursionError, ValueError):
            parse_errors.append({"cell": cell, "kind": "parse_error"})
            continue
        aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for name in node.names:
                    full = name.name if name.asname else name.name.split(".")[0]
                    aliases[name.asname or full] = full
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                for name in node.names:
                    aliases[name.asname or name.name] = f"{node.module}.{name.name}"
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            spelling = call_name(node.func)
            prefix, dot, end = spelling.partition(".")
            qualified = aliases.get(prefix, prefix) + dot + end
            name = qualified.rsplit(".", 1)[-1]
            if qualified in {"lightgbm.train", "xgboost.train"}:
                stage, technique = "model", qualified.split(".")[0]
            elif name == "from_pretrained" and qualified.startswith("transformers."):
                stage, technique = "architecture", "pretrained-model"
            elif name in CALLS:
                if name in UNCERTAIN_RECEIVER and "." not in qualified:
                    continue
                if name == "join" and (
                    qualified in {"os.path.join", "posixpath.join", "ntpath.join"} or
                    (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Constant))
                ):
                    continue
                stage, technique = CALLS[name]
            else:
                continue
            settings = {
                kw.arg: as_literal(kw.value) for kw in node.keywords if kw.arg in DETAIL_KEYS
                and as_literal(kw.value) is not None
            }
            if technique in {"lag-or-lead", "rolling-window"} and node.args:
                first = node.args[0]
                value = as_literal(first)
                if isinstance(first, ast.UnaryOp) and isinstance(first.op, ast.USub):
                    magnitude = as_literal(first.operand)
                    value = -magnitude if type(magnitude) in (int, float) else None
                if value is not None:
                    settings["first_argument"] = value
            observations.append({
                "stage": stage, "technique": technique, "call": qualified,
                "cell": cell, "line": node.lineno, "end_line": node.end_lineno,
                "evidence": "code-call" if name not in UNCERTAIN_RECEIVER else "code-heuristic",
                "settings": settings,
            })
    return hashlib.sha256(raw).hexdigest(), observations, parse_errors


def provenance(record):
    repository, commit, location = record["repository"], record["commit"], record["path"]
    if not GITHUB_REPO.fullmatch(repository):
        raise ValueError("A source must identify a valid public author and repository or notebook")
    relative = PurePosixPath(location)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix not in {".py", ".ipynb"}:
        raise ValueError(f"Invalid source path: {location}")
    rank, rank_source = record.get("rank"), record.get("rank_source")
    if rank is not None and (type(rank) is not int or rank < 1 or not rank_source):
        raise ValueError("A rank requires a positive integer and an attribution source")
    if record.get("source_type") == "kaggle-notebook":
        if not re.fullmatch(r"[a-f0-9]{64}", commit) or commit != record["sha256"]:
            raise ValueError("Pin the exact public notebook source bytes by digest")
        return f"https://www.kaggle.com/code/{repository}"
    if not COMMIT.fullmatch(commit):
        raise ValueError("A GitHub source requires a full immutable commit")
    return f"https://github.com/{repository}/blob/{commit}/{quote(location)}"


def create_index(manifest, cache, database):
    """Import source receipts and observations transactionally into a new database."""
    manifest = json.loads(Path(manifest).read_text())
    database = Path(database)
    cache = Path(cache).resolve()
    seen = set()
    with database.open("xb"):
        pass
    errors, counter = [], Counter()
    try:
        with sqlite3.connect(database) as db:
            db.executescript("""
                pragma foreign_keys=on;
                create table source (
                    id integer primary key, provider text not null, contest text not null,
                    repository text not null, revision text not null, path text not null,
                    url text not null, source_sha256 text not null, rank integer, rank_source text,
                    unique (provider, contest, repository, revision, path)
                );
                create table observation (
                    source_id integer references source(id), stage text not null, technique text not null,
                    call_name text not null, cell integer, line integer not null, end_line integer,
                    evidence text not null, settings text not null
                );
                create index technique_lookup on observation (technique, stage);
                create index contest_lookup on source (provider, contest, rank);
            """)
            for record in manifest:
                url = provenance(record)
                local = (cache / record["local"]).resolve()
                if not local.is_relative_to(cache):
                    raise ValueError("Source path escapes the cache")
                key = (record["provider"], record["contest"], url, record["commit"])
                if key in seen:
                    raise ValueError(f"Duplicate source receipt: {key}")
                seen.add(key)
                try:
                    digest, rows, issues = extract(local)
                except (OSError, UnicodeError, ValueError, KeyError) as error:
                    errors.append({"source": url, "kind": type(error).__name__})
                    continue
                if digest != record["sha256"]:
                    raise ValueError(f"Source bytes changed: {url}")
                source_id = db.execute("insert into source values (null, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                    record["provider"], record["contest"], record["repository"], record["commit"],
                    record["path"], url, digest, record.get("rank"), record.get("rank_source"),
                )).lastrowid
                db.executemany("insert into observation values (?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                    (source_id, row["stage"], row["technique"], row["call"], row["cell"], row["line"],
                     row["end_line"], row["evidence"], json.dumps(row["settings"], allow_nan=False))
                    for row in rows
                ))
                errors.extend({"source": url, **issue} for issue in issues)
                counter.update({"sources": 1, "code_observations": len(rows)})
            counter["contests"] = db.execute(
                "select count(*) from (select distinct provider, contest from source)"
            ).fetchone()[0]
            counter["ranked_entries"] = db.execute("""
                select count(*) from (select distinct provider, contest, rank from source where rank is not null)
            """).fetchone()[0]
            counter["distinct_techniques"] = db.execute(
                "select count(distinct technique) from observation"
            ).fetchone()[0]
    except Exception:
        database.unlink()
        raise
    return {"counts": dict(counter), "errors": errors}


def search(db, *, stage=None, technique=None, provider=None, contest=None, exclude=(), limit=40):
    db.row_factory = sqlite3.Row
    conditions, values = [], []
    for column, value in (("o.stage", stage), ("o.technique", technique),
                          ("s.provider", provider), ("s.contest", contest)):
        if value is not None:
            conditions.append(f"{column} = ?")
            values.append(value)
    for key in exclude:
        conditions.append("s.provider || '/' || s.contest != ?")
        values.append(key)
    where = f"where {' and '.join(conditions)}" if conditions else ""
    rows = db.execute(f"""
        with ranked as (
            select s.provider, s.contest, s.rank, s.rank_source, s.url, s.source_sha256,
                   o.technique, o.stage, o.call_name, o.cell, o.line, o.end_line, o.evidence, o.settings,
                   row_number() over (
                       partition by s.provider,s.contest,s.rank,o.technique
                       order by o.evidence,s.url,o.cell,o.line
                   ) as receipt_order
            from source s join observation o on s.id = o.source_id
            {where}
        )
        select * from ranked where receipt_order=1
        order by provider,contest,rank is null,rank,stage,technique limit ?
    """, [*values, limit])
    results = []
    for row in rows:
        result = dict(row)
        del result["receipt_order"]
        result["settings"] = json.loads(result["settings"])
        if result["cell"] is None and not result["url"].startswith("https://www.kaggle.com/"):
            result["anchor"] = f'{result["url"]}#L{result["line"]}-L{result["end_line"]}'
        elif result["cell"] is not None:
            result["anchor"] = f'{result["url"]} (code cell {result["cell"]}, line {result["line"]})'
        else:
            result["anchor"] = f'{result["url"]} (source line {result["line"]})'
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("manifest", type=Path)
    build.add_argument("cache", type=Path)
    build.add_argument("database", type=Path)
    query = sub.add_parser("search")
    query.add_argument("database", type=Path)
    for field in ("stage", "technique", "provider", "contest"):
        query.add_argument(f"--{field}")
    query.add_argument("--exclude", action="append", default=[])
    query.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()
    if args.command == "build":
        result = create_index(args.manifest, args.cache, args.database)
    else:
        if args.limit < 1 or not args.database.is_file():
            parser.error("Provide an existing index and a positive limit")
        with sqlite3.connect(args.database) as db:
            result = search(db, stage=args.stage, technique=args.technique, provider=args.provider,
                            contest=args.contest, exclude=args.exclude, limit=args.limit)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
