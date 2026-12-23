"""Read-only, task-scoped stores and a versioned projection of sanctioned metadata."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import subprocess
from time import monotonic

import duckdb
from pymongo import MongoClient
import psycopg
from psycopg.rows import dict_row
import sqlglot
from sqlglot import exp
import yaml


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
SOURCE_REVISION = "bf0751f801daf90ccf8bcc2b7910313a5e66e4f6"
LIMIT = 500
TEXT_LIMIT = 8000
DIALECTS = {"sqlite": "sqlite", "duckdb": "duckdb", "postgres": "postgres"}


def sources(dataset):
    base = UPSTREAM / f"query_{dataset}"
    config = yaml.safe_load((base / "db_config.yaml").read_text())["db_clients"]
    for spec in config.values():
        for key in ("db_path", "sql_file", "dump_folder"):
            if key in spec:
                asset = (base / spec[key]).resolve(strict=True)
                if not asset.is_relative_to(base / "query_dataset"):
                    raise ValueError(f"{dataset}: store is outside the sanctioned dataset")
                spec[key] = asset
    return config


def make_catalog(dataset, description, aliases):
    from examples.sql_benchmark.bird import new_release
    from ontograph.sql_context import project_sql_context

    terms = {}
    alias = None
    for line in description.splitlines():
        stripped = line.strip()
        found = [name for name in aliases if re.fullmatch(rf"(?:\d+\.\s*|[-#* ]*){re.escape(name)}\s*:?", stripped)]
        if found:
            alias = found[0]
        if alias and stripped:
            index = 1 + sum(key.startswith(alias + ".") for key in terms)
            terms[f"{alias}.definition_{index:03d}"] = stripped
    if not terms:
        terms = {f"{dataset}.definition_{index:03d}": line.strip()
                 for index, line in enumerate(description.splitlines(), 1) if line.strip()}
    folder = ROOT / "catalogs"
    folder.mkdir(exist_ok=True, mode=0o700)
    target = folder / f"{dataset}.json"
    metadata = sha256(description.encode()).hexdigest()
    if target.is_file():
        saved = json.loads(target.read_text())
        if saved["metadata_sha256"] != metadata or saved["allowed"] != sorted(terms):
            raise RuntimeError(f"{dataset}: prepared catalog differs from pinned metadata")
    else:
        bundle, release = new_release(
            folder / f"{dataset}.sqlite", dataset, terms, metadata,
            benchmark="DataAgentBench", dialect="DataAgentBench documentation",
            source_uri=f"https://github.com/ucbepic/DataAgentBench/blob/{SOURCE_REVISION}/query_{dataset}/db_description.txt",
            source_description="Verbatim lines from the sanctioned dataset description. Identifiers index documentation lines.",
            scope_prefix="dab", owner="DataAgentBench maintainers",
        )
        saved = {"metadata_sha256": metadata, "release": release, "allowed": sorted(terms), "bundle": bundle}
        target.write_text(json.dumps(saved) + "\n")
    catalog = project_sql_context(saved["bundle"], saved["release"], set(saved["allowed"]))
    if {(term["term"], term["definition"]) for term in catalog["terms"]} != set(terms.items()):
        raise RuntimeError(f"{dataset}: projection differs from sanctioned metadata")
    return catalog


def search_catalog(catalog, text):
    if catalog is None:
        return {"available": False}
    tokens = set(re.findall(r"\w+", text.lower()))
    if not tokens:
        raise ValueError("Provide a table name, column or term to look up.")
    hits = []
    for term in catalog["terms"]:
        overlap = len(tokens & set(re.findall(r"\w+", (term["term"] + " " + term["definition"]).lower())))
        if overlap:
            hits.append((-overlap, term["term"], term["definition"]))
    return {"release": catalog["release"], "definitions": [
        {"reference": label, "description": definition} for _, label, definition in sorted(hits)[:12]
    ]}


def sqlite_connection(spec):
    connection = sqlite3.connect(spec["db_path"].as_uri() + "?mode=ro&immutable=1", uri=True)
    connection.row_factory = sqlite3.Row
    deadline = monotonic() + 15
    connection.set_progress_handler(lambda: monotonic() > deadline, 20000)
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    connection.set_authorizer(
        lambda action, _first, function, _db, _source:
        sqlite3.SQLITE_OK if action in allowed and function != "load_extension" else sqlite3.SQLITE_DENY
    )
    return connection


def database_credentials():
    return json.loads((ROOT / "local-databases.json").read_text())


def query_rows(spec, statement):
    kind = spec["db_type"]
    if kind == "mongo":
        return mongo_rows(spec, statement)
    statements = [item for item in sqlglot.parse(statement, read=DIALECTS[kind]) if item]
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise ValueError("Use one read-only SELECT or UNION query.")
    if kind == "sqlite":
        with closing(sqlite_connection(spec)) as connection:
            return [dict(row) for row in connection.execute(statement).fetchmany(LIMIT)]
    if kind == "duckdb":
        with closing(duckdb.connect(str(spec["db_path"]), read_only=True, config={
            "enable_external_access": "false", "threads": "2", "memory_limit": "512MB"
        })) as connection:
            result = connection.execute(statement)
            names = [entry[0] for entry in result.description]
            return [dict(zip(names, row)) for row in result.fetchmany(LIMIT)]
    with psycopg.connect(dbname=spec["db_name"], row_factory=dict_row,
                        options="-c default_transaction_read_only=on -c statement_timeout=15000",
                        **database_credentials()["postgres"]) as connection:
        return connection.execute(statement).fetchmany(LIMIT)


def mongo_rows(spec, request):
    body = json.loads(request)
    allowed = {"collection", "filter", "projection", "limit", "sort", "pipeline"}
    if not set(body) <= allowed or not isinstance(body.get("collection"), str):
        raise ValueError("MongoDB accepts collection and a filter/projection/sort/limit or an aggregation pipeline.")
    for token in ("$where", "$function", "$accumulator"):
        if f'"{token}"' in json.dumps(body):
            raise ValueError("MongoDB query-side code is disabled.")
    with MongoClient(database_credentials()["mongo"], serverSelectionTimeoutMS=5000) as client:
        db = client[spec["db_name"]]
        if body["collection"] not in db.list_collection_names():
            raise ValueError("Unknown collection.")
        if "pipeline" in body:
            stages = {"$match", "$project", "$group", "$sort", "$limit", "$skip", "$unwind", "$count",
                      "$set", "$unset", "$addFields", "$replaceRoot", "$sortByCount", "$sample"}
            pipeline = body["pipeline"]
            if (set(body) != {"collection", "pipeline"} or not isinstance(pipeline, list) or len(pipeline) > 24
                or any(not isinstance(stage, dict) or len(stage) != 1 or not set(stage) <= stages for stage in pipeline)):
                raise ValueError("Use a read-only aggregation pipeline with supported top-level stages.")
            return list(db[body["collection"]].aggregate([*pipeline, {"$limit": LIMIT}], maxTimeMS=15000))
        cursor = db[body["collection"]].find(body.get("filter", {}), body.get("projection"), max_time_ms=15000)
        if body.get("sort"):
            cursor = cursor.sort(list(body["sort"].items()))
        return list(cursor.limit(max(1, min(int(body.get("limit", LIMIT)), LIMIT))))


def schema(spec):
    kind = spec["db_type"]
    if kind == "sqlite":
        with closing(sqlite_connection(spec)) as connection:
            return [dict(row) for row in connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )]
    if kind == "mongo":
        with MongoClient(database_credentials()["mongo"], serverSelectionTimeoutMS=5000) as client:
            return client[spec["db_name"]].list_collection_names()
    return query_rows(spec, """SELECT table_name, column_name, data_type FROM information_schema.columns
        WHERE table_schema NOT IN ('information_schema', 'pg_catalog')
        ORDER BY table_name, ordinal_position""")


def compute(code, results, folder):
    """Run generated analytics in a networkless container with only this attempt's rows."""
    sandbox = folder / "sandbox"
    sandbox.mkdir(exist_ok=True)
    (sandbox / "results.json").write_text(json.dumps(results, default=str, ensure_ascii=False))
    (sandbox / "compute.py").write_text("import json\nwith open('results.json') as file:\n    results = json.load(file)\n\n" + code)
    name = "ontograph-dab-" + sha256(str(sandbox).encode()).hexdigest()[:20]
    try:
        result = subprocess.run(
            ["docker", "run", "--rm", "--name", name, "--network=none", "--read-only",
             "--cap-drop=ALL", "--security-opt=no-new-privileges", "--memory=768m", "--pids-limit=64",
             "--cpus=1", "--tmpfs=/tmp:rw,noexec,size=32m", "--volume",
             f"{sandbox}:/work:ro", "-w", "/work",
             "ontograph-dab-python:3.12", "python", "/work/compute.py"],
            capture_output=True, timeout=40, check=False,
        )
        return {"output": result.stdout[:TEXT_LIMIT].decode(errors="replace"),
                "error": result.stderr[:TEXT_LIMIT].decode(errors="replace"), "exit_code": result.returncode}
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True, timeout=10, check=False)
        return {"output": "", "error": "Time limit exceeded", "exit_code": 124}
