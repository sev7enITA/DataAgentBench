"""Verify matched budgets and prove that catalog results reached the model."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from run_v3 import ARMS, MODEL, ROOT


def load(path):
    return json.loads(path.read_text())


def inspect(row, trace):
    payload = trace.read_bytes()
    events = [json.loads(line) for line in payload.splitlines()]
    requests = {event["turn"]: event["parameters"] for event in events if event["event"] == "request"}
    responses = {event["turn"]: event["response"] for event in events if event["event"] == "response"}
    if not requests or requests.keys() != responses.keys() or events[-1] != {"event": "answer", "answer": row["answer"]}:
        raise ValueError(f"Incomplete or mismatched trace for {trace}")
    if any(response["model"] != MODEL for response in responses.values()):
        raise ValueError(f"Unexpected model for {trace}")
    calls = []
    for event in events:
        if event["event"] != "tool" or event["action"] not in {"catalog", "inspect"} or "database" not in event["observation"]:
            continue
        turn = event["turn"]
        content = json.loads(responses[turn]["choices"][0]["message"]["content"])
        details = event["observation"].get("catalog")
        if not requests.get(turn + 1) or not any(message["content"] == event["visible"] for message in requests[turn + 1]["messages"]):
            raise ValueError(f"Metadata result never reached the model for {trace}")
        if content["action"] != event["action"] or content["database"] != event["observation"]["database"]:
            raise ValueError(f"Metadata request does not match the model action for {trace}")
        if event["action"] == "catalog" and not (details and details["release"] and details["definitions"] and details["query_terms"] == content["input"].strip()):
            raise ValueError(f"Catalog result lacks versioned evidence for {trace}")
        calls.append((event["action"], details))
    expected_action = "catalog" if row["arm"] == "catalog" else "inspect"
    if [action for action, _ in calls] != [expected_action] or row["catalog_lookups"] != (expected_action == "catalog"):
        raise ValueError(f"No unique, delivered {expected_action} event for {trace}")
    metadata = calls[0][1]
    version = sha256(json.dumps(metadata["release"], sort_keys=True).encode()).hexdigest() if metadata else None
    queries = [event["observation"] for event in events if event["event"] == "tool" and event["action"] in {"sql", "mongo"}]
    query_errors = [value["error"] for value in queries if isinstance(value, dict) and "error" in value]
    budget = {turn: (parameters["model"], parameters["temperature"], parameters["seed"], parameters["max_tokens"])
              for turn, parameters in requests.items()}
    tokens = sum((response.get("usage") or {}).get("completion_tokens", 0) for response in responses.values())
    return budget, {"answer_present": bool(row["answer"]), "version_digest": version,
                    "matching_definitions": sum(item["matched"] for item in metadata["definitions"]) if metadata else 0,
                    "successful_queries": sum("rows_retained" in value for value in queries),
                    "query_errors": len(query_errors),
                    "duckdb_timeouts": sum(error.startswith("TimeoutError: DuckDB query") for error in query_errors),
                    "elapsed_seconds": row["elapsed_seconds"], "completion_tokens": tokens}


def audit(folder):
    manifest = load(folder / "configuration.json")
    expected = {(dataset, query.removeprefix("query"), trial, arm)
                for path in manifest["input_sha256"] for dataset, query in [path.split("/")]
                for trial in range(manifest["repetitions"]) for arm in ARMS}
    episodes = {}
    samples = defaultdict(list)
    for path in folder.glob("*/result.json"):
        row = load(path)
        key = (row["dataset"], row["query"], row["run"], row["arm"])
        if key in episodes or key not in expected:
            raise ValueError(f"Unexpected or duplicate episode {key}")
        budget, counts = inspect(row, path.parent / row["attempt"] / "trace.jsonl")
        for turn, setting in budget.items():
            cap = (manifest["answer_tokens"] if turn == manifest["max_tool_turns"] else
                   manifest["lookup_tokens"] if turn == 0 else setting[3])
            if setting[:3] != (MODEL, manifest["temperature"], 20261222 + (manifest["max_tool_turns"] + 1) * row["run"] + turn) or setting[3] != cap or turn > manifest["max_tool_turns"]:
                raise ValueError(f"Unexpected inference setting in {key}, turn {turn}")
            if turn < manifest["max_tool_turns"] and setting[3] not in {manifest["lookup_tokens"], manifest["tool_tokens"]}:
                raise ValueError(f"Unexpected tool token allowance in {key}, turn {turn}")
        episodes[key] = budget
        samples[row["arm"]].append(counts)
    if episodes.keys() != expected:
        raise ValueError(f"Found {len(episodes)} receipts; expected {len(expected)}.")
    pairs = len(expected) // len(ARMS)
    metrics = {arm: {"trials": len(items), "answers": sum(item["answer_present"] for item in items),
                     "verified_catalog_deliveries": sum(item["version_digest"] is not None for item in items),
                     "lookups_with_lexical_match": sum(item["matching_definitions"] > 0 for item in items),
                     "episodes_with_successful_queries": sum(item["successful_queries"] > 0 for item in items),
                     "query_errors": sum(item["query_errors"] for item in items),
                     "duckdb_timeouts": sum(item["duckdb_timeouts"] for item in items),
                     "median_episode_seconds": median(item["elapsed_seconds"] for item in items),
                     "completion_tokens": sum(item["completion_tokens"] for item in items)} for arm, items in samples.items()}
    report = {"matched_pairs": pairs, "arms": metrics}
    (folder / "lookup-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    audit(ROOT / ("pilot-v3" if args.pilot else "run-v3"))
