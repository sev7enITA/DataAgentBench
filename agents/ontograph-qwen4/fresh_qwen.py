r"""Paired Qwen4 ablations on four new synthetic analytic questions.

From the activated runner environment, with the verified compute image and pinned
model server ready, run:

    python fresh_qwen.py --mongod /path/to/mongod --engine /path/to/OntoGraph \
        --key-file /private/path/v3-inference.key --output /private/path/fresh

The default runs two seeds, four questions and two arms (16 episodes). Pass
--prepare-only to verify the fixtures against independent Python oracles, without
an API key, model calls or Docker. Resume with the same output directory and
settings. New configurations need a new output directory. configuration.json
fingerprints the fixtures, question text, source and inference settings.
score.json records each ablation and whether a correct answer used its change.
Raw per-episode traces remain in arm-specific private directories.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import tempfile

import duckdb
from openai import OpenAI

from compare_candidate import inspect_trace
from run_candidate import configure_resources, run_episode
from run_v3 import (ANSWER_TOKENS, ENDPOINT, LOOKUP_TOKENS, MODEL, MODEL_REPO, MODEL_REVISION,
                    REASONING_BUDGET, SHARDS, TEMPERATURE, TOOL_TOKENS, TOOL_TURNS)
from test_mongo_alias import isolated_server


PACKAGE = Path(__file__).resolve().parent


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


@dataclass
class Task:
    name: str
    variant: str
    question: str
    descriptions: dict
    databases: dict
    data_hash: str
    oracle: int

    @property
    def description(self):
        return "\n".join(f"{alias}:\n" + "\n".join(lines)
                         for alias, lines in self.descriptions.items())


def mongodb_tasks(client):
    rng = random.Random(19071)
    documents = [{"_id": i, "crew": rng.randrange(41), "outcome": rng.choice(["done", "cancelled"]),
                  "wait": rng.randrange(60), "cycle": rng.randrange(1, 10)} for i in range(741)]
    db = client["fresh_dock"]; db.slots.insert_many(documents)
    qualifying = Counter(r["crew"] for r in documents
                         if r["outcome"] == "done" and r["wait"] >= 21 and 2 <= r["cycle"] <= 7)
    oracle = sum(n >= 4 for n in qualifying.values())
    pipeline = [{"$match": {"outcome": "done", "wait": {"$gte": 21}, "cycle": {"$gte": 2, "$lte": 7}}},
                {"$group": {"_id": "$crew", "n": {"$sum": 1}}}, {"$match": {"n": {"$gte": 4}}},
                {"$count": "n"}]
    verify_oracle(next(db.slots.aggregate(pipeline))["n"], oracle, "dock")
    yield Task("dock", "mongo",
               "In cycles 2 through 7 inclusive, how many distinct crews had at least four completed slots with a wait of 21 minutes or more? Return a single integer.",
               {"dock": ["Collection slots has one document per scheduled slot.",
                         "crew is a numeric crew identifier. cycle is the operating cycle. wait is in minutes.",
                         "outcome is done for a completed slot and cancelled for a cancellation."]},
               {"dock": {"db_type": "mongo", "db_name": db.name}}, digest(documents), oracle)

    documents = [{"_id": i, "approved": rng.choice([False, True]), "sector": rng.choice(["reef", "shelf", "shore"]),
                  "loads": [rng.randrange(17) for _ in range(rng.randrange(1, 7))]} for i in range(669)]
    db = client["fresh_tide"]; db.reports.insert_many(documents)
    oracle = sum(x for r in documents if r["approved"] and r["sector"] == "reef" for x in r["loads"] if x >= 9)
    pipeline = [{"$match": {"approved": True, "sector": "reef"}}, {"$unwind": "$loads"},
                {"$match": {"loads": {"$gte": 9}}}, {"$group": {"_id": None, "total": {"$sum": "$loads"}}}]
    verify_oracle(next(db.reports.aggregate(pipeline))["total"], oracle, "tide")
    yield Task("tide", "mongo",
               "Across approved reef reports, what is the sum of all individual loads weighing at least 9 kg? Count repeated loads separately. Return a single integer.",
               {"tide": ["Collection reports holds survey documents.",
                         "approved is boolean, sector identifies the surveyed area, and loads is an array of integer masses in kg."]},
               {"tide": {"db_type": "mongo", "db_name": db.name}}, digest(documents), oracle)


def verify_oracle(observed, expected, task):
    if observed != expected:
        raise ValueError(f"{task}: physical fixture disagrees with independent Python oracle.")


def sql_tasks(root):
    rng = random.Random(774211)
    shipments = [(f"u{i:04}", rng.choice(["open", "closed"]), rng.choice(["south", "west", "east"]))
                 for i in range(187)]
    # Multiple decision records can identify the same shipment.
    eligibility = shipments + shipments[3::19]
    charges = [(rng.choice(shipments)[0], rng.choice(["repair", "storage", "handling"]), rng.randrange(1, 89))
               for _ in range(815)]
    a, b = root / "eligibility.sqlite", root / "charges.duckdb"
    with closing(sqlite3.connect(a)) as db:
        db.execute("CREATE TABLE decisions (unit TEXT, state TEXT, lane TEXT)")
        db.executemany("INSERT INTO decisions VALUES (?,?,?)", eligibility)
        db.commit()
        selected = {row[0] for row in db.execute("SELECT DISTINCT unit FROM decisions WHERE state='open' AND lane='west'")}
    allowed = {unit for unit, state, lane in eligibility if state == "open" and lane == "west"}
    oracle = sum(amount for unit, label, amount in charges if unit in allowed and label == "storage")
    with closing(duckdb.connect(str(b))) as db:
        db.execute("CREATE TABLE charges (unit VARCHAR, type VARCHAR, amount INTEGER)")
        db.executemany("INSERT INTO charges VALUES (?,?,?)", charges)
        value = db.execute("SELECT sum(amount) FROM charges WHERE type='storage' AND unit=ANY(?)", [list(selected)]).fetchone()[0]
        verify_oracle(value, oracle, "depots")
    yield Task("depots", "batch",
               "Sum the storage charge amount for all units with at least one open decision in the west lane. Count each charge record once even when a unit has multiple decisions. Return a single integer.",
               {"registry": ["Table decisions records unit, state and lane. A unit can occur several times."],
                "ledger": ["Table charges records unit, type and integer amount. Each row is a separate charge."]},
               {"registry": {"db_type": "sqlite", "db_path": a}, "ledger": {"db_type": "duckdb", "db_path": b}},
               digest([eligibility, charges]), oracle)

    a, b = root / "stations.duckdb", root / "readings.sqlite"
    station_rows = [(f"s{rng.randrange(1000000):06}", i % 4 != 2, i % 5 != 3) for i in range(18)]
    if len({s[0] for s in station_rows}) != len(station_rows):
        raise ValueError("Synthetic station identifiers must be unique.")
    with closing(duckdb.connect(str(a))) as db:
        db.execute("CREATE TABLE stations (physical_table VARCHAR, staffed BOOLEAN, calibrated BOOLEAN)")
        db.executemany("INSERT INTO stations VALUES (?,?,?)", station_rows)
        listed = [r[0] for r in db.execute("SELECT physical_table FROM stations WHERE staffed AND calibrated").fetchall()]
    readings = {}
    with closing(sqlite3.connect(b)) as db:
        for table, _, _ in station_rows:
            rows = [(rng.randrange(10, 70), rng.randrange(0, 60), rng.choice(["valid", "void"])) for _ in range(43)]
            readings[table] = rows
            db.execute(f'CREATE TABLE "{table}" (actual INTEGER, reference INTEGER, review TEXT)')
            db.executemany(f'INSERT INTO "{table}" VALUES (?,?,?)', rows)
        db.commit()
        value = sum(db.execute(f'SELECT count(*) FROM "{table}" WHERE review=? AND reference>0 AND 4*abs(actual-reference)>reference',
                               ["valid"]).fetchone()[0] for table in listed)
    oracle = sum(1 for table, staff, calibrated in station_rows if staff and calibrated
                 for actual, ref, review in readings[table] if review == "valid" and ref > 0 and abs(actual-ref)/ref > 0.25)
    verify_oracle(value, oracle, "gauges")
    yield Task("gauges", "batch",
               "Across staffed and calibrated stations, how many valid readings have an absolute deviation from the reference strictly greater than 25% of that reference? Omit zero references. Return a single integer.",
               {"stations": ["Table stations identifies one physical_table per station and its staffed and calibrated boolean flags."],
                "readings": ["Each named physical table contains reading rows with integer actual and reference and the review status.",
                             "A valid reading has review equal to valid."]},
               {"stations": {"db_type": "duckdb", "db_path": a}, "readings": {"db_type": "sqlite", "db_path": b}},
               digest([station_rows, readings]), oracle)


def catalog_for(task, root):
    from examples.sql_benchmark.bird import new_release
    from ontograph.sql_context import project_sql_context
    terms = {f"{alias}.definition_{i:03d}": line for alias, lines in task.descriptions.items()
             for i, line in enumerate(lines, 1)}
    doc_hash = sha256(task.description.encode()).hexdigest()
    bundle, release = new_release(root / f"{task.name}.sqlite", task.name, terms, doc_hash,
                                  benchmark="Synthetic analytical questions", dialect="synthetic store documentation",
                                  source_uri=f"urn:synthetic:fresh-qwen:{task.name}:{doc_hash}",
                                  source_description="Dataset documentation from the synthetic fixture generator.",
                                  owner="Synthetic benchmark author", scope_prefix="fresh")
    return project_sql_context(bundle, release, set(terms))


def configuration(tasks, args, version):
    files = ("fresh_qwen.py", "run_candidate.py", "compare_candidate.py", "mongo_alias.py", "reference_batch.py",
             "run_v3.py", "duckdb_v3.py", "run_v2.py", "run.py", "adapter.py", "test_mongo_alias.py")
    engine = {p.relative_to(args.engine).as_posix(): sha256(p.read_bytes()).hexdigest()
              for subdir in ("ontograph", "examples/sql_benchmark")
              for p in (args.engine / subdir).rglob("*.py")}
    return {"suite": "fresh synthetic analytic questions v1", "model": MODEL, "model_repo": MODEL_REPO,
            "model_revision": MODEL_REVISION, "weight_sha256_by_shard": {str(n): s[1] for n, s in SHARDS.items()},
            "temperature": TEMPERATURE, "max_tool_turns": TOOL_TURNS, "tool_tokens": TOOL_TOKENS,
            "lookup_tokens": LOOKUP_TOKENS, "answer_tokens": ANSWER_TOKENS, "reasoning_budget_per_call": REASONING_BUDGET,
            "matched_seed_bases": [20261222 + (TOOL_TURNS + 1) * trial for trial in range(args.repetitions)],
            "seeds_increment_by_turn": True, "variants_by_question": {t.name: ["control", t.variant] for t in tasks},
            "workers": args.workers, "mongo_version": version, "duckdb_version": duckdb.__version__,
            "sqlite_version": sqlite3.sqlite_version, "catalog_engine_sources_sha256": digest(engine),
            "source_sha256": {p: sha256((PACKAGE / p).read_bytes()).hexdigest() for p in files},
            "inputs": {t.name: {"fixture_sha256": t.data_hash, "description_sha256": digest(t.description),
                                "question_sha256": digest(t.question)} for t in tasks}}


def inspect_episode(output, task, trial, variant, cfg):
    folder = output / variant / f"{task.name}-query1-{trial}-catalog"
    receipt = json.loads((folder / "result.json").read_text())
    trace = folder / receipt["attempt"] / "trace.jsonl"
    with trace.open("rb") as stream:
        metrics = inspect_trace(stream, (task.name, "1", trial), receipt["answer"], cfg, receipt["catalog_lookups"])
    action_histogram = Counter(event.get("action") or "invalid" for event in map(json.loads, trace.read_text().splitlines())
                               if event["event"] == "tool")
    tracked = metrics["actions"]["reference_batch" if task.variant == "batch" else "mongo_aggregate_alias"]
    attempted = tracked["calls"]
    accepted = tracked["completed"]
    answer_turn = metrics["model_calls"] - 1 if receipt["answer"] else None
    answer = receipt["answer"].strip()
    passed = bool(re.fullmatch(r"[+-]?[0-9]+", answer)) and int(answer) == task.oracle
    return dict(**metrics, question=task.name, trial=trial, variant=variant, passed=passed, action_histogram=dict(action_histogram),
                answer_turn=answer_turn, extension_attempts=attempted, extension_successes=accepted,
                correct_without_extension=passed and not accepted,
                early_correct_without_extension=passed and not accepted and answer_turn is not None and answer_turn < TOOL_TURNS,
                trace_sha256=sha256(trace.read_bytes()).hexdigest())


def experiment(args):
    with isolated_server(args.mongod) as (mongo, uri), tempfile.TemporaryDirectory(dir=args.output, prefix=".fixtures-") as tmp:
        resources = Path(tmp)
        configure_resources(resources, resources, args.engine)
        # This private URI disappears with the disposable server and temporary directory.
        write_json(resources / "local-databases.json", {"mongo": uri})
        tasks = [*mongodb_tasks(mongo), *sql_tasks(resources)]
        catalogs = {t.name: catalog_for(t, resources) for t in tasks}
        cfg = configuration(tasks, args, mongo.server_info()["version"])
        cfg["catalog_release_sha256"] = {name: digest(cat["release"]) for name, cat in catalogs.items()}
        manifest = args.output / "configuration.json"
        if manifest.is_file() and json.loads(manifest.read_text()) != cfg:
            raise ValueError("Existing experiment has a different configuration. Choose a new output directory.")
        write_json(manifest, cfg)
        config_hash = sha256(manifest.read_bytes()).hexdigest()
        if args.prepare_only:
            print(f"Verified four physical fixtures, independent oracles and catalogs. Configuration SHA-256 {config_hash}.")
            return

        jobs = []
        for i, t in enumerate(tasks):
            case = resources / t.name / "query1"
            case.mkdir(parents=True)
            write_json(case / "query.json", t.question)
            for trial in range(args.repetitions):
                order = ("control", t.variant) if (trial+i) % 2 == 0 else (t.variant, "control")
                for variant in order:
                    (args.output / variant).mkdir(exist_ok=True)
                    jobs.append((t, trial, variant, case))
        with OpenAI(base_url=ENDPOINT, api_key=args.key_file.read_text().strip(), timeout=600, max_retries=1) as client:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(run_episode, client, args.output / variant, t.name, case, trial, "catalog",
                                       t.description, t.databases, catalogs[t.name], variant)
                           for t, trial, variant, case in jobs]
                for future in futures:
                    future.result()
        rows = [inspect_episode(args.output, t, trial, variant, cfg) for t, trial, variant, _ in jobs]
        by_key = {(r["question"], r["trial"], r["variant"]): r for r in rows}
        summaries = {}
        for variant in ("mongo", "batch"):
            paired = [(by_key[t.name, trial, "control"], by_key[t.name, trial, variant])
                      for t in tasks if t.variant == variant for trial in range(args.repetitions)]
            summaries[variant] = {"pairs": len(paired), "control_passes": sum(c["passed"] for c, _ in paired),
                                  "candidate_passes": sum(v["passed"] for _, v in paired),
                                  "paired_gains": sum(v["passed"] and not c["passed"] for c, v in paired),
                                  "paired_losses": sum(c["passed"] and not v["passed"] for c, v in paired),
                                  "candidate_correct_without_extension": sum(v["correct_without_extension"] for _, v in paired),
                                  "candidate_early_correct_without_extension": sum(v["early_correct_without_extension"] for _, v in paired)}
        write_json(args.output / "score.json", {"configuration_sha256": config_hash, "ablations": summaries, "episodes": rows})
        print(json.dumps(summaries, indent=2))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mongod", default="mongod")
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--repetitions", type=int, choices=range(1, 6), default=2)
    args = parser.parse_args()
    if not args.prepare_only and (args.key_file is None or not args.key_file.is_file()):
        parser.error("A real inference run requires a readable --key-file.")
    args.output = args.output.resolve()
    args.engine = args.engine.resolve(strict=True)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.output / ".fresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        experiment(args)


if __name__ == "__main__":
    main()
