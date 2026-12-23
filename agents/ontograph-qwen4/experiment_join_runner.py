"""Qwen4 matched analysis-plan and equijoin-check arms against the frozen combined runner."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

from openai import OpenAI
import psycopg
from pymongo.errors import ConnectionFailure

import adapter
from adapter import compute, make_catalog, schema, sources
from join_diagnostics import JOIN_PROMPT, PLAN_PROMPT, join_check, parse_plan
from run_candidate import configure_resources, run_episode as combined_episode
from mongo_alias import normalize_mongo
from reference_batch import BATCH_PROMPT, reference_batch
from run import json_line
from run_v2 import encoded, observation_text
from run_v3 import (ANSWER_TOKENS, ENDPOINT, LOOKUP_TOKENS, MODEL, SYSTEM, TEMPERATURE,
                    TOOL_TOKENS, TOOL_TURNS, WORKERS, format_for, lookup_catalog, query)

PACKAGE = Path(__file__).resolve().parent
VARIANTS = ("combined", "plan", "join")
EXPERIMENT_SOURCES = ("experiment_join_runner.py", "join_diagnostics.py", "run_candidate.py",
                      "reference_batch.py", "mongo_alias.py")


def run_episode(client, output, dataset, case, trial, arm, description, databases, catalog, variant):
    if variant == "combined":
        return combined_episode(client, output, dataset, case, trial, arm, description, databases, catalog, "combined")
    if variant not in ("plan", "join"):
        raise ValueError("Unknown experiment variant")
    name = f"{dataset}-{case.name}-{trial}-{arm}"
    episode = output / name
    episode.mkdir(exist_ok=True)
    receipt = episode / "result.json"
    if receipt.is_file():
        return
    start = time.monotonic()
    attempt = episode / f"attempt-{1 + len(list(episode.glob('attempt-*'))):02d}"
    attempt.mkdir()
    question_data = json.loads((case / "query.json").read_text())
    question = question_data if isinstance(question_data, str) else question_data["query"]
    aliases = ", ".join(f"{key} ({value['db_type']})" for key, value in databases.items())
    prompt = f"Database aliases: {aliases}\n\nDataset documentation:\n{description}\n\nQuestion:\n{question}"
    system = "\n".join((SYSTEM, BATCH_PROMPT, PLAN_PROMPT if variant == "plan" else JOIN_PROMPT))
    actions = ["schema", "sql", "mongo", "compute", "answer", "reference_batch"]
    if variant == "join":
        actions.append("join_check")
    contract = None
    initial = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    metadata_action = "catalog" if arm == "catalog" else "inspect"
    metadata = []
    recent = []
    results = {}
    rejected = {}
    lookup_count = 0
    answer = ""
    for turn in range(TOOL_TURNS + 1):
        last_turn = turn == TOOL_TURNS
        needs_metadata = not metadata and not last_turn
        if needs_metadata:
            instruction = f"Choose one database and the specific concepts to inspect. Call {metadata_action} with the alias and a brief search phrase in input."
            expected = format_for([metadata_action], databases)
        elif last_turn:
            instruction = "The action budget is complete. Return the final answer now."
            expected = format_for(["answer"])
        elif variant == "plan" and contract is None:
            instruction = "Record the calculation plan now with analysis_plan and the five requested fields."
            expected = format_for(["analysis_plan"])
        else:
            instruction = f"Choose one action. {TOOL_TURNS - turn} tool turns remain. Saved result keys: {', '.join(results)}."
            expected = format_for(actions)
        body = {"model": MODEL, "messages": initial + metadata + recent[-6:] + [{"role": "user", "content": instruction}],
                "max_tokens": ANSWER_TOKENS if last_turn else LOOKUP_TOKENS if needs_metadata else TOOL_TOKENS,
                "temperature": TEMPERATURE, "seed": 20261222 + (TOOL_TURNS + 1) * trial + turn,
                "response_format": expected}
        json_line(attempt, "trace.jsonl", {"event": "request", "turn": turn, "parameters": body})
        response = client.chat.completions.create(**body)
        if response.model != MODEL:
            raise RuntimeError(f"Model identity mismatch: {response.model}")
        json_line(attempt, "trace.jsonl", {"event": "response", "turn": turn, "response": response.to_dict()})
        text = response.choices[0].message.content or ""
        action = None
        key = None
        visible = None
        try:
            parsed = json.loads(text)
            action, alias, value = (parsed[field] for field in ("action", "database", "input"))
            if not all(isinstance(item, str) for item in (action, alias, value)):
                raise ValueError("Each action field must contain a string.")
            if needs_metadata:
                if action != metadata_action or not value.strip():
                    raise ValueError("Choose a database alias and meaningful search terms for the metadata request.")
                observation = {"database": alias, "schema_preview": observation_text(schema(databases[alias]), 1100)}
                if arm == "catalog":
                    projection = lookup_catalog(catalog, alias, value.strip())
                    if not projection["definitions"]:
                        raise RuntimeError("The versioned dataset catalog returned no definitions.")
                    observation["catalog"] = projection
                    lookup_count += 1
                visible = "Metadata observation:\n" + encoded(observation)
                metadata = [{"role": "assistant", "content": text}, {"role": "user", "content": visible}]
            elif variant == "plan" and contract is None and not last_turn:
                if action != "analysis_plan":
                    raise ValueError("The calculation plan is required before execution.")
                contract = parse_plan(value)
                observation = {"plan": contract}
                visible = "Recorded calculation plan:\n" + encoded(contract)
                metadata.append({"role": "assistant", "content": text})
                metadata.append({"role": "user", "content": visible})
            elif action == "join_check" and variant == "join" and not last_turn:
                observation = join_check(value, results)
            elif action == "answer" and results and value.strip():
                answer = value.strip()
                break
            elif last_turn:
                break
            elif action == "schema":
                observation = schema(databases[alias])
            elif action == "reference_batch" and action in actions:
                observation = reference_batch(alias, value, databases, results, turn)
            elif action in {"sql", "mongo"}:
                key = (action, alias, value.strip())
                if key in rejected:
                    raise ValueError(f"This exact query already failed: {rejected[key]}. Inspect the schema or change the query.")
                statement = normalize_mongo(value) if action == "mongo" else value
                observation = query(action, alias, statement, databases, results, turn)
            elif action == "compute":
                observation = compute(value, results, attempt)
            else:
                observation = {"error": "Gather data evidence before returning an answer."}
        except ConnectionFailure:
            raise
        except Exception as error:
            if isinstance(error, psycopg.OperationalError) and (not error.sqlstate or error.sqlstate.startswith("08")):
                raise
            observation = {"error": f"{type(error).__name__}: {error}"[:500]}
            if key is not None and key not in rejected:
                rejected[key] = observation["error"]
        if action == "compute" and isinstance(observation, dict) and observation.get("exit_code") == 125:
            message = observation.get("error", "").lower()
            if "docker:" in message or "error response from daemon" in message:
                raise RuntimeError("The compute container could not start. Resume after restoring Docker.")
        if visible is None:
            visible = "Observation:\n" + observation_text(observation, 1800)
            recent.extend([{"role": "assistant", "content": text[:2600] or "[Empty action.]"}, {"role": "user", "content": visible}])
        json_line(attempt, "trace.jsonl", {"event": "tool", "turn": turn, "action": action, "observation": observation, "visible": visible})
    json_line(attempt, "trace.jsonl", {"event": "answer", "answer": answer})
    entry = {"dataset": dataset, "query": case.name.removeprefix("query"), "run": trial, "arm": arm,
             "attempt": attempt.name, "answer": answer, "catalog_lookups": lookup_count, "elapsed_seconds": round(time.monotonic() - start, 3)}
    temporary = episode / "result.tmp"
    temporary.write_text(encoded(entry) + "\n")
    temporary.replace(receipt)
    print(f"Completed {name} in {entry['elapsed_seconds']:.1f}s (answer={bool(answer)}, catalog={lookup_count})", flush=True)


def full_run(args):
    import fcntl
    configure_resources(args.resources, args.benchmark, args.engine)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args)


def run_locked(args):
    manifest = json.loads((PACKAGE / "configuration.json").read_text())
    for name, digest in manifest["source_sha256"].items():
        if sha256((PACKAGE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Historical source mismatch: {name}")
    manifest.update(arms=["catalog"], variant=args.variant,
                    candidate_source_sha256={f: sha256((PACKAGE / f).read_bytes()).hexdigest()
                                             for f in EXPERIMENT_SOURCES})
    path = args.output / "configuration.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing experiment has a different configuration")
    path.write_text(json.dumps(manifest, indent=2) + "\n")

    tasks = []
    datasets = {}
    for location, digest in manifest["input_sha256"].items():
        dataset, question = location.split("/")
        directory = adapter.UPSTREAM / f"query_{dataset}"
        case = directory / question
        if sha256((case / "query.json").read_bytes()).hexdigest() != digest:
            raise ValueError(f"Question checksum mismatch: {location}")
        if dataset not in datasets:
            description = (directory / "db_description.txt").read_text()
            databases = sources(dataset)
            datasets[dataset] = description, databases, make_catalog(dataset, description, databases)
        tasks.append((dataset, case))
    with OpenAI(base_url=ENDPOINT, api_key=args.key_file.read_text().strip(), timeout=600, max_retries=1) as client:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            jobs = [pool.submit(run_episode, client, args.output, dataset, case, trial, "catalog",
                                *datasets[dataset], args.variant)
                    for trial in range(manifest["repetitions"]) for dataset, case in tasks]
            try:
                for job in as_completed(jobs):
                    job.result()
            except BaseException:
                for job in jobs:
                    job.cancel()
                raise


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", type=Path, default=PACKAGE, help="directory with credentials and prepared catalogs")
    parser.add_argument("--benchmark", type=Path, default=PACKAGE / "upstream")
    parser.add_argument("--engine", type=Path, default=PACKAGE / "candidate")
    parser.add_argument("--key-file", type=Path, default=PACKAGE / "v3-inference.key")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    full_run(parser.parse_args())
