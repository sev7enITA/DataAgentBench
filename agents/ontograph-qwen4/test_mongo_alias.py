"""Test the candidate alias on fresh synthetic data in a disposable local mongod.

Run: python test_mongo_alias.py --mongod /path/to/mongod --report mongo-functional.json
By default the test starts its own loopback server. For an existing staging server,
use --uri-env NAME and optionally --database STAGING_DB. The URI is never printed.
Each run creates and later drops only its own uniquely named collections.
"""

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
from time import monotonic
from uuid import uuid4

from pymongo import MongoClient
from pymongo.errors import ServerSelectionTimeoutError
from unittest.mock import patch

import adapter
from mongo_alias import normalize_mongo


@contextmanager
def isolated_server(binary):
    with tempfile.TemporaryDirectory(prefix="dab-mongo-synthetic-") as directory:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        uri = f"mongodb://127.0.0.1:{port}/?directConnection=true"
        command = [
            binary, "--bind_ip", "127.0.0.1", "--port", str(port),
            "--dbpath", directory, "--nounixsocket", "--wiredTigerCacheSizeGB", "0.25",
        ]
        server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            with MongoClient(uri, serverSelectionTimeoutMS=500) as client:
                deadline = monotonic() + 30
                while server.poll() is None:
                    try:
                        client.admin.command("ping")
                        break
                    except ServerSelectionTimeoutError:
                        if monotonic() >= deadline:
                            raise RuntimeError("The synthetic Mongo server did not become ready.")
                if server.poll() is not None:
                    raise RuntimeError(f"Synthetic mongod exited with status {server.returncode}.")
                yield client, uri
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


@contextmanager
def staging_server(uri):
    with MongoClient(uri, serverSelectionTimeoutMS=5000) as client:
        client.admin.command("ping")
        yield client, uri


def documents(seed):
    branches = ["bay", "hill", "lake", "park"]
    subjects = ["history", "art", "language", "science", "design"]
    return [
        {"_id": i, "branch": branches[(i + seed) % 4], "day": 1 + (i // 4 + seed) % 28,
         "quantity": (i * 7 + seed) % 13, "closed": (i + seed) % 3 != 0,
         "subjects": [subjects[(i + seed) % 5], subjects[(i + seed + 2) % 5]]}
        for i in range(621 + seed)
    ]


def cases(rows):
    by_branch = Counter()
    by_subject = Counter()
    for row in rows:
        if row["closed"] and 7 <= row["day"] <= 14:
            by_branch[row["branch"]] += row["quantity"]
        if row["closed"]:
            by_subject.update(row["subjects"])
    yield "weekly_quantity_by_branch", [
        {"$match": {"closed": True, "day": {"$gte": 7, "$lte": 14}}},
        {"$group": {"_id": "$branch", "quantity": {"$sum": "$quantity"}}},
        {"$sort": {"_id": 1}},
    ], [{"_id": branch, "quantity": by_branch[branch]} for branch in sorted(by_branch)]
    yield "two_most_frequent_subjects", [
        {"$match": {"closed": True}}, {"$unwind": "$subjects"},
        {"$group": {"_id": "$subjects", "n": {"$sum": 1}}},
        {"$sort": {"n": -1, "_id": 1}}, {"$limit": 2},
    ], [{"_id": subject, "n": n} for subject, n in sorted(by_subject.items(), key=lambda item: (-item[1], item[0]))[:2]]
    yield "high_quantity_open_count", [
        {"$match": {"closed": False, "quantity": {"$gte": 9}}}, {"$count": "n"},
    ], [{"n": sum(not row["closed"] and row["quantity"] >= 9 for row in rows)}]
    yield "empty_result", [{"$match": {"day": 40}}, {"$count": "n"}], []
    yield "ordered_ids_retention_limit", [
        {"$sort": {"_id": 1}}, {"$project": {"_id": 1}},
    ], [{"_id": row["_id"]} for row in sorted(rows, key=lambda row: row["_id"])[:500]]


def rejected(spec, text):
    try:
        adapter.mongo_rows(spec, text)
    except (ValueError, KeyError) as error:
        return type(error), str(error)
    raise AssertionError("A rejected input unexpectedly succeeded.")


def run(binary, staging_uri=None, database_name=None):
    case_counts = Counter()
    normal_forms = [
        '{"collection":"loans","filter":{},"limit":1}',
        '{"collection":"loans","pipeline":[]}', '{"collection":"loans","aggregate":[],"limit":2}',
        '{"collection":"loans","aggregate":[],"pipeline":[]}', '{"aggregate":[]}', '[1,2]', '', '{broken',
    ]
    for text in normal_forms:
        if normalize_mongo(text) != text:
            raise AssertionError(f"Native or ambiguous input was rewritten: {text!r}")
    endpoint = staging_server(staging_uri) if staging_uri else isolated_server(binary)
    with endpoint as (client, uri), ExitStack() as cleanup:
        cleanup.enter_context(patch.object(adapter, "database_credentials", return_value={"mongo": uri}))
        mongo_version = client.server_info()["version"]
        identifier = uuid4().hex
        spec = {"db_name": database_name or f"synthetic_library_{identifier}"}
        database = client[spec["db_name"]]
        for seed in (2, 9, 17):
            name = f"loans_{identifier}_{seed}"
            database.create_collection(name)
            cleanup.callback(database.drop_collection, name)
            rows = documents(seed)
            database[name].insert_many(rows)
            for task, pipeline, expected in cases(rows):
                canonical = json.dumps({"collection": name, "pipeline": pipeline})
                alias = json.dumps({"collection": name, "aggregate": pipeline})
                if rejected(spec, alias)[1] != "MongoDB accepts collection and a filter/projection/sort/limit or an aggregation pipeline.":
                    raise AssertionError("Historical alias rejection changed.")
                for treatment in (canonical, normalize_mongo(canonical), normalize_mongo(alias)):
                    if adapter.mongo_rows(spec, treatment) != expected:
                        raise AssertionError(f"Synthetic task failed: {task}, seed {seed}")
                case_counts[task] += 1
            query = json.dumps({"collection": name, "filter": {"_id": 17}, "projection": {"_id": 1}})
            if adapter.mongo_rows(spec, normalize_mongo(query)) != [{"_id": 17}]:
                raise AssertionError("Existing find operation changed.")
        owned_name = f"loans_{identifier}_2"
        invalid = [
            (owned_name, "not a list"), (owned_name, [{"$unwind": "$subjects", "$limit": 2}]),
            (owned_name, [{"$limit": 1}] * 25), (owned_name, [{"$bucket": {}}]),
            (f"missing_{identifier}", []), (123, []),
        ]
        for collection, pipeline in invalid:
            canonical = json.dumps({"collection": collection, "pipeline": pipeline})
            alias = json.dumps({"collection": collection, "aggregate": pipeline})
            if rejected(spec, normalize_mongo(alias)) != rejected(spec, canonical):
                raise AssertionError("Candidate and canonical validation differ.")
    n = sum(case_counts.values())
    return {
        "suite": "synthetic library Mongo aggregation tasks", "mongo_version": mongo_version,
        "server_mode": "external staging URI" if staging_uri else "disposable loopback mongod",
        "fixture_seeds": [2, 9, 17], "questions": len(case_counts), "question_fixture_pairs": n,
        "passing_pairs_per_question": dict(case_counts), "passed_against_python_oracle": {
            "historical_canonical": n, "historical_alias": 0, "candidate_canonical": n, "candidate_alias": n},
        "historical_alias_rejections_verified": n, "passthrough_string_checks": len(normal_forms),
        "native_find_checks": 3, "matched_negative_validation_checks": len(invalid),
        "inference_calls": 0, "benchmark_questions_used": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    server = parser.add_mutually_exclusive_group()
    server.add_argument("--mongod", default="mongod", help="Path to a local mongod executable")
    server.add_argument("--uri-env", metavar="NAME", help="Environment variable holding the staging Mongo URI")
    parser.add_argument("--database", help="Existing staging database allowed for the staging user; default: unique database")
    parser.add_argument("--report", type=Path, help="Optional JSON result destination")
    args = parser.parse_args()
    uri = os.environ.get(args.uri_env) if args.uri_env else None
    if args.uri_env and not uri:
        parser.error(f"Missing Mongo URI in variable {args.uri_env}")
    if args.database and not args.uri_env:
        parser.error("--database applies to --uri-env")
    output = json.dumps(run(args.mongod, uri, args.database), indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
