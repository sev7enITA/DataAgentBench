"""Paired Qwen4 experiment on new two-store arithmetic questions.

Run with --engine PATH --output PATH and --prepare-only or --key-file PATH.
The combined control, plan and join arms share four questions and two seeds.
The grader is offline. The solver receives database descriptions and questions.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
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

from openai import OpenAI

from compare_candidate import inspect_trace
from fresh_qwen import Task, catalog_for, configuration, digest, verify_oracle, write_json
from run_v3 import ENDPOINT, WORKERS

ARMS = ("combined", "plan", "join")
PACKAGE = Path(__file__).resolve().parent


@dataclass
class Table:
    alias: str
    name: str
    columns: str
    rows: list
    description: str


@dataclass
class Fixture:
    name: str
    question: str
    left: Table
    right: Table
    expected: int
    check_sql: str


def questions():
    rng = random.Random(689531)
    # A missing lookup and an extra lookup cancel in raw join row counts.
    orders = [(f"w{i:03}", f"s{i:02}", rng.randrange(3, 110)) for i in range(40)]
    sites = [(site, "licensed") for _, site, _ in orders[1:]]
    sites.append(sites[0])
    licensed = {site for site, status in sites if status == "licensed"}
    expected = sum(minutes for _, site, minutes in orders if site in licensed)
    joined = [minutes for _, site, minutes in orders for listed, _ in sites if site == listed]
    assert len(joined) == len(orders) and sum(joined) != expected
    yield Fixture("workorders", "What is the total billed time on work orders at sites with a licensed registration? Count each eligible work order once. Return a single integer in minutes.",
                  Table("service", "work_orders", "work_id TEXT, site TEXT, minutes INTEGER", orders,
                        "work_orders contains one billed job per work_id at a site. minutes is the billed time."),
                  Table("permits", "registrations", "site TEXT, status TEXT", sites,
                        "registrations contains site registration records. status identifies the license status."),
                  expected, "SELECT sum(minutes) FROM work_orders w WHERE EXISTS (SELECT 1 FROM other.registrations p WHERE p.site=w.site AND status='licensed')")

    # Multiple lines for the same tariff are real obligations, even if rates match.
    trips = [(f"d{i:03}", f"p{i % 29:02}", rng.randrange(2, 15)) for i in range(94)]
    rates = [(f"r{i:03}", f"p{i:02}", rng.randrange(2, 10)) for i in range(23)]
    rates += [(f"a{i:03}", pool, rate) for i, (_, pool, rate) in enumerate(rates[:8])]
    expected = 0
    for _, pool, units in trips:
        applicable = [rate for _, p, rate in rates if p == pool]
        expected += units * (sum(applicable) if applicable else 3)
    yield Fixture("dispatch", "Find the total charge for all dispatches. For each dispatch, multiply its units by the sum of all matching tariff-line rates, including separate lines with the same rate. If the pool has no tariff line use a rate of 3 once. Return one integer.",
                  Table("fleet", "dispatches", "ticket TEXT, pool TEXT, units INTEGER", trips,
                        "dispatches contains one ticket per dispatch, its pool and its billable units."),
                  Table("tariffs", "tariff_lines", "line_id TEXT, pool TEXT, rate INTEGER", rates,
                        "tariff_lines contains separately chargeable tariff components identified by line_id."),
                  expected, "SELECT sum(units*coalesce(t.total,3)) FROM dispatches d LEFT JOIN (SELECT pool,sum(rate) AS total FROM other.tariff_lines GROUP BY pool) t USING(pool)")

    # A label history can have old positive rows and newer negative rows, or no prior row.
    events = [(f"a{i:03}", f"b{i % 19:02}", 3 + i % 17, rng.randrange(1, 45)) for i in range(74)]
    labels = [(f"b{i:02}", day, label) for i in range(16)
              for day, label in [(5, "eligible"), (9, "hold"), (14, "eligible" if i % 2 else "hold")]]
    expected = 0
    for _, bin_id, day, units in events:
        prior = [(effect, label) for b, effect, label in labels if b == bin_id and effect <= day]
        if prior and max(prior)[1] == "eligible":
            expected += units
    yield Fixture("reclaims", "How many units were reclaimed at events whose bin was eligible on the event day? Use the latest status effective on or before that day; an unclassified bin is ineligible. Return one integer.",
                  Table("returns", "reclaims", "event_id TEXT, bin TEXT, day INTEGER, units INTEGER", events,
                        "reclaims records returned units, event day and the bin at each event."),
                  Table("classification", "status_log", "bin TEXT, effective_day INTEGER, status TEXT", labels,
                        "status_log records effective status changes by bin and day. Each bin-day has at most one change."),
                  expected, "SELECT sum(units) FROM reclaims r WHERE (SELECT status FROM other.status_log s WHERE s.bin=r.bin AND s.effective_day<=r.day ORDER BY effective_day DESC LIMIT 1)='eligible'")

    # Clean reference: unique, fully covered keys and a simple population filter.
    lots = [(f"l{i:03}", f"z{i:02}", rng.randrange(1, 71)) for i in range(36)]
    sectors = [(zone, "upland" if i % 3 == 2 else "valley") for i, (_, zone, _) in enumerate(lots)]
    target = {zone for zone, sector in sectors if sector == "upland"}
    yield Fixture("harvest", "What is the total crate count for lots from upland zones? Return one integer.",
                  Table("harvest", "lots", "lot_id TEXT, zone TEXT, crates INTEGER", lots,
                        "lots records the zone and number of crates for each distinct harvested lot."),
                  Table("land", "zones", "zone TEXT, sector TEXT", sectors,
                        "zones gives one sector for each zone. Upland zones have sector upland."),
                  sum(n for _, zone, n in lots if zone in target),
                  "SELECT sum(crates) FROM lots JOIN other.zones USING(zone) WHERE sector='upland'")


def prepare(root, fixture):
    descriptions = {}
    stores = {}
    fingerprints = []
    for table in (fixture.left, fixture.right):
        file = root / f"{fixture.name}-{table.alias}.sqlite"
        with closing(sqlite3.connect(file)) as db:
            db.execute(f"CREATE TABLE {table.name} ({table.columns})")
            placeholders = ",".join("?" for _ in table.rows[0])
            db.executemany(f"INSERT INTO {table.name} VALUES ({placeholders})", table.rows)
            db.commit()
            actual = db.execute(f"SELECT * FROM {table.name} ORDER BY rowid").fetchall()
            if actual != table.rows:
                raise ValueError(f"{fixture.name}: stored rows differ from generator")
        fingerprints.append([table.alias, table.name, table.columns, actual])
        stores[table.alias] = {"db_type": "sqlite", "db_path": file}
        descriptions[table.alias] = [table.description]
    with closing(sqlite3.connect(stores[fixture.left.alias]["db_path"])) as db:
        db.execute("ATTACH DATABASE ? AS other", [str(stores[fixture.right.alias]["db_path"])])
        verify_oracle(db.execute(fixture.check_sql).fetchone()[0], fixture.expected, fixture.name)
    return Task(fixture.name, "join-suite", fixture.question, descriptions, stores, digest(fingerprints), fixture.expected)


def score_episode(output, task, trial, arm, cfg):
    folder = output / arm / f"{task.name}-query1-{trial}-catalog"
    receipt = json.loads((folder / "result.json").read_text())
    trace = folder / receipt["attempt"] / "trace.jsonl"
    with trace.open("rb") as stream:
        metrics = inspect_trace(stream, (task.name, "1", trial), receipt["answer"], cfg, receipt["catalog_lookups"])
    counts = Counter()
    for line in trace.read_bytes().splitlines():
        event = json.loads(line)
        if event["event"] == "tool" and event["action"] in ("analysis_plan", "join_check"):
            name = event["action"]
            if {"analysis_plan": "plan", "join_check": "join"}[name] != arm:
                raise ValueError("Unexpected intervention outside its arm")
            counts[name + "_attempts"] += 1
            if isinstance(event["observation"], dict) and "error" not in event["observation"]:
                counts[name + "_successes"] += 1
                if name == "join_check":
                    obs = event["observation"]
                    missing = obs["unmatched_left_rows_including_nulls"] > 0
                    fanout = obs["matched_left_rows_with_multiple_right_matches"] > 0
                    counts["checks_reporting_missing_matches"] += int(missing)
                    counts["checks_reporting_multiple_matches"] += int(fanout)
                    counts["checks_reporting_either"] += int(missing or fanout)
    answer = receipt["answer"].strip()
    numeric = int(answer) if re.fullmatch(r"[+-]?[0-9]{1,18}", answer) else None
    return dict(**metrics, question=task.name, trial=trial, arm=arm, passed=numeric == task.oracle,
                numeric_answer=numeric, expected=task.oracle, extension=dict(counts),
                elapsed_seconds=receipt["elapsed_seconds"], trace_sha256=sha256(trace.read_bytes()).hexdigest(),
                incomplete_attempts=len(list(folder.glob("attempt-*"))) - 1)


def write_summary(path, public):
    rows = public["episodes"]
    lines = ["# Paired Qwen4 evaluation on new analytic questions", "",
             "Four questions, two seeds per question, three arms and 24 completed trials. "
             "All arms used the same Qwen4 revision, sampling, seed schedule and per-turn budgets. "
             "Each arm produced one integer answer per trial, checked against an independent Python oracle.", "",
             "| Arm | Correct / 8 | Gains vs combined | Losses vs combined | Model calls | Input tokens | Output tokens |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        change = public["ablations"].get(arm, {})
        totals = [sum(r[key] for r in group) for key in ("model_calls", "prompt_tokens", "completion_tokens")]
        lines.append(f"| {arm} | {sum(r['passed'] for r in group)} | {change.get('paired_gains','—')} | "
                     f"{change.get('paired_losses','—')} | {totals[0]} | {totals[1]} | {totals[2]} |")
    lines += ["", "| Question | Combined / 2 | Plan / 2 | Join / 2 |", "|---|---:|---:|---:|"]
    for question, scores in public["per_question"].items():
        lines.append(f"| {question} | {scores['combined']} | {scores['plan']} | {scores['join']} |")
    dx = public["join_diagnostics"]
    lines += ["", f"Join checks completed in {dx['trials_with_successful_check']}/8 join-arm trials. "
              f"In {dx['trials_observing_missing_or_multiple_matches']}/8 trials, at least one check measured "
              f"an unmatched left row or multiple right matches. Among those trials, {dx['paired_gains_with_signal']} "
              f"changed an incorrect control answer to correct and {dx['paired_losses_with_signal']} changed "
              "a correct control answer to incorrect. These are associations. Some questions deliberately require "
              "multiple matches or an unmatched-row fallback. The measurements describe only the selected evidence.", "",
              f"Accepted calculation plans appeared in {sum(bool(r['extension'].get('analysis_plan_successes')) for r in rows if r['arm']=='plan')}/8 plan trials.",
              "", "Each arm ran eight trials across four questions. The two seeds for a question reuse its data. "
              "The scores describe the fixed fixtures and do not estimate benchmark-wide accuracy."]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(path)


def experiment(args):
    from experiment_join_runner import EXPERIMENT_SOURCES, configure_resources, run_episode
    with tempfile.TemporaryDirectory(dir=args.output, prefix=".fixtures-") as tmp:
        resources = Path(tmp)
        configure_resources(resources, resources, args.engine)
        tasks = [prepare(resources, fixture) for fixture in questions()]
        catalogs = {task.name: catalog_for(task, resources) for task in tasks}
        cfg = configuration(tasks, args, None)
        cfg.pop("mongo_version")
        cfg.update(suite="New two-store plan and join experiment v1",
                   variants_by_question={t.name: list(ARMS) for t in tasks},
                   catalog_release_sha256={k: digest(v["release"]) for k, v in catalogs.items()},
                   ordering="Latin rotation by task index plus seed index",
                   score_rule="Exact integer; one answer per trial")
        for f in (*EXPERIMENT_SOURCES, "fresh_join_qwen.py"):
            cfg["source_sha256"][f] = sha256((PACKAGE / f).read_bytes()).hexdigest()
        manifest = args.output / "configuration.json"
        if manifest.is_file() and json.loads(manifest.read_text()) != cfg:
            raise ValueError("Existing manifest differs; use a new output directory")
        write_json(manifest, cfg)
        if args.prepare_only:
            print("Checked four two-store fixtures against independent Python oracles, validated catalogs and froze the manifest.")
            return
        jobs = []
        for i, task in enumerate(tasks):
            case = resources / task.name / "query1"
            case.mkdir(parents=True)
            write_json(case / "query.json", task.question)
            for trial in range(args.repetitions):
                offset = (i + trial) % len(ARMS)
                for arm in ARMS[offset:] + ARMS[:offset]:
                    (args.output / arm).mkdir(exist_ok=True)
                    jobs.append((task, trial, arm, case))
        with OpenAI(base_url=ENDPOINT, api_key=args.key_file.read_text().strip(), timeout=600, max_retries=1) as client:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                futures = [pool.submit(run_episode, client, args.output / arm, t.name, case, trial, "catalog",
                                       t.description, t.databases, catalogs[t.name], arm)
                           for t, trial, arm, case in jobs]
                for future in as_completed(futures):
                    future.result()
        rows = [score_episode(args.output, t, trial, arm, cfg) for t, trial, arm, _ in jobs]
        indexed = {(r["question"], r["trial"], r["arm"]): r for r in rows}
        summaries = {}
        for arm in ("plan", "join"):
            pairs = [(indexed[t.name, trial, "combined"], indexed[t.name, trial, arm])
                     for t in tasks for trial in range(args.repetitions)]
            summaries[arm] = {"pairs": len(pairs), "control_passes": sum(c["passed"] for c, _ in pairs),
                              "candidate_passes": sum(a["passed"] for _, a in pairs),
                              "paired_gains": sum(a["passed"] and not c["passed"] for c, a in pairs),
                              "paired_losses": sum(c["passed"] and not a["passed"] for c, a in pairs)}
        public = {"configuration_sha256": sha256(manifest.read_bytes()).hexdigest(),
                  "ablations": summaries, "episodes": rows,
                  "per_question": {t.name: {a: sum(r["passed"] for r in rows if r["question"] == t.name and r["arm"] == a)
                                            for a in ARMS} for t in tasks}}
        join_rows = [r for r in rows if r["arm"] == "join"]
        signals = [r for r in join_rows if r["extension"].get("checks_reporting_either")]
        public["join_diagnostics"] = {
            "trials_with_successful_check": sum(bool(r["extension"].get("join_check_successes")) for r in join_rows),
            "trials_observing_missing_or_multiple_matches": len(signals),
            "paired_gains_with_signal": sum(r["passed"] and not indexed[r["question"], r["trial"], "combined"]["passed"] for r in signals),
            "paired_losses_with_signal": sum(not r["passed"] and indexed[r["question"], r["trial"], "combined"]["passed"] for r in signals)}
        write_summary(args.output / "fresh-summary.md", public)
        write_json(args.output / "score.json", public)
        print(json.dumps(summaries, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.repetitions, args.workers = 2, WORKERS
    if not args.prepare_only and (not args.key_file or not args.key_file.is_file()):
        parser.error("Pass --key-file for inference or --prepare-only for fixture verification")
    args.engine = args.engine.resolve(strict=True)
    args.output = args.output.resolve()
    os.umask(0o077)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.output / ".fresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        experiment(args)


if __name__ == "__main__":
    main()
