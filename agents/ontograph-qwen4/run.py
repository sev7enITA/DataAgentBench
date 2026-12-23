"""Execute a resumable, paired DataAgentBench comparison with a local backbone."""

import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

from openai import OpenAI

from adapter import ROOT, UPSTREAM, SOURCE_REVISION, TEXT_LIMIT, compute, make_catalog, query_rows, schema, search_catalog, sources


MODEL = "qwen3.8-27b-uncensored"
CANDIDATE = "5f668c46f4aee0d19cc0cf2c2194097fcdba8aba"
ENDPOINT = "http://127.0.0.1:1234/v1"
MAX_TURNS = 16
MAX_TOKENS = 1600
TEMPERATURE = 0.1
COHORT = (
    "bookreview", "crmarenapro", "DEPS_DEV_V1", "GITHUB_REPOS", "googlelocal",
    "PANCANCER_ATLAS", "PATENTS", "stockindex", "stockmarket", "yelp", "agnews",
    "music_brainz_20k",
)
FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "data_action", "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["schema", "query", "compute", "catalog", "answer"]},
                "database": {"type": "string"}, "input": {"type": "string"},
            },
            "required": ["action", "database", "input"],
            "additionalProperties": False,
        },
    },
}
SYSTEM = """Answer the user's data question by computing the result from the given dataset. Use only the listed databases and supplied descriptions. Return JSON with an action, database alias and input, using empty strings for unused fields.
- schema describes a database. Set database to an alias.
- query runs one read-only SQL statement in the database's native dialect. For MongoDB, input is JSON containing collection and optionally filter, projection, limit, or sort. Results are saved in the compute session.
- compute runs Python with pandas and pyarrow available. Access the prior query results via the dictionary results using the result keys provided by the query tool. Print the result you need to inspect. Use compute to join results across databases.
- catalog looks up sanctioned definitions by a table, column, or term. Set input to your lookup. Availability depends on the experiment arm.
- answer ends the session. Put the complete final answer in input, following any requested format. Give only the requested answer with the appropriate rows, units and rounding.
Query returns at most 500 rows. Aggregate in the database before fetching larger results. Check column names and interpretation against the provided descriptions. Do not assume values that you can check. Use schema or query to get evidence before returning an answer."""


def json_line(folder, filename, data):
    with (folder / filename).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, default=str, ensure_ascii=False) + "\n")


def preview(data):
    payload = json.dumps(data, default=str, ensure_ascii=False)
    if len(payload) <= TEXT_LIMIT:
        return payload
    return payload[:TEXT_LIMIT] + "\n[Display truncated. Query results remain available to compute.]"


def run_episode(client, identifier, dataset, case, trial, arm, description, databases, catalog, outputs):
    episode = outputs / identifier
    episode.mkdir(parents=True, mode=0o700, exist_ok=True)
    receipt = episode / "result.json"
    if receipt.is_file():
        return
    attempt = episode / f"attempt-{1 + len(list(episode.glob('attempt-*'))):02d}"
    attempt.mkdir()
    query = json.loads((case / "query.json").read_text())
    question = query if isinstance(query, str) else query["query"]
    available = catalog if arm == "catalog" else None
    aliases = ", ".join(f"{key} ({value['db_type']})" for key, value in databases.items())
    messages = [
        {"role": "system", "content": SYSTEM + f"\nCatalog available: {'yes' if available else 'no'}."},
        {"role": "user", "content": f"Database aliases: {aliases}\n\nDataset documentation:\n{description}\n\nQuestion:\n{question}"},
    ]
    results = {}
    start = time.monotonic()
    answer = ""
    seen = False
    for turn in range(MAX_TURNS):
        body = {"model": MODEL, "messages": messages, "response_format": FORMAT, "max_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE, "seed": 20261221 + trial * MAX_TURNS + turn}
        json_line(attempt, "trace.jsonl", {"event": "request", "turn": turn, "parameters": body})
        response = client.chat.completions.create(**body)
        json_line(attempt, "trace.jsonl", {"event": "response", "turn": turn, "response": response.to_dict()})
        if response.model != MODEL:
            raise RuntimeError(f"Local model identity changed during the run: {response.model}")
        model_text = response.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": model_text})
        action_name = None
        try:
            action = json.loads(model_text)
            action_name, alias, value = action["action"], action["database"], action["input"]
            if action_name == "answer":
                if seen:
                    answer = value
                    json_line(attempt, "trace.jsonl", {"event": "answer", "answer": answer})
                    break
                observation = {"error": "Gather evidence from the dataset before finalizing."}
            elif action_name == "schema":
                observation = schema(databases[alias])
            elif action_name == "query":
                rows = query_rows(databases[alias], value)
                key = f"result_{turn}"
                results[key] = rows
                seen = True
                observation = {"result_key": key, "rows": rows, "row_limit_reached": len(rows) == 500}
            elif action_name == "compute":
                observation = compute(value, results, attempt)
            elif action_name == "catalog":
                observation = search_catalog(available, value)
            else:
                raise ValueError("Unknown action")
        except (KeyError, ValueError, TypeError) as error:
            observation = {"error": str(error)}
        except Exception as error:
            observation = {"error": f"{type(error).__name__}: {error}"}
        json_line(attempt, "trace.jsonl", {"event": "tool", "turn": turn, "action": action_name, "observation": observation})
        messages.append({"role": "user", "content": preview(observation)})
    result = {"dataset": dataset, "query": case.name.removeprefix("query"), "run": trial, "answer": answer,
              "arm": arm, "attempt": attempt.name, "elapsed_seconds": round(time.monotonic() - start, 3)}
    temporary = episode / "result.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False) + "\n")
    temporary.replace(receipt)
    print(f"Completed {identifier} in {result['elapsed_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run the same configuration on one matched pair.")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "candidate"))
    all_cases = [(dataset, case) for dataset in COHORT
                 for case in sorted((UPSTREAM / f"query_{dataset}").glob("query[0-9]*"),
                                    key=lambda item: int(item.name.removeprefix("query")))
                 if (case / "query.json").is_file()]
    if len(all_cases) != 54:
        raise RuntimeError(f"Expected 54 official queries, found {len(all_cases)}.")
    cases = all_cases if not args.pilot else [(dataset, case) for dataset, case in all_cases
                                             if dataset == "stockindex" and case.name == "query2"]
    output = ROOT / ("pilot" if args.pilot else "run")
    output.mkdir(exist_ok=True, mode=0o700)
    manifest = {
        "benchmark_revision": SOURCE_REVISION, "catalog_engine": CANDIDATE, "model": MODEL,
        "model_endpoint": ENDPOINT, "arms": ["baseline", "catalog"],
        "official_hints": False, "tasks": len(cases), "repetitions": 1 if args.pilot else 5,
        "max_turns": MAX_TURNS, "max_completion_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
        "input_sha256": {f"{dataset}/{case.name}": sha256((case / "query.json").read_bytes()).hexdigest()
                         for dataset, case in cases},
    }
    manifest_path = output / "configuration.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("The launch configuration does not match the saved run.")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    configurations = {}
    for dataset in {dataset for dataset, _ in cases}:
        description = (UPSTREAM / f"query_{dataset}/db_description.txt").read_text()
        databases = sources(dataset)
        configurations[dataset] = (description, databases, make_catalog(dataset, description, databases))

    client = OpenAI(base_url=ENDPOINT, api_key="local-lm-studio", timeout=240, max_retries=2)
    seeds = range(manifest["repetitions"])
    for (dataset, case), trial in product(cases, seeds):
        arms = manifest["arms"][:: -1 if trial % 2 else 1]
        for arm in arms:
            identifier = f"{dataset}-{case.name}-{trial}-{arm}"
            run_episode(client, identifier, dataset, case, trial, arm, *configurations[dataset], output)
    print(f"Saved {len(cases) * len(seeds) * 2} paired episodes in {output}.", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
