"""Re-score the submitted Qwen4 answers and count observable signals in their traces.

Run with Python 3.10+ and the pinned DataAgentBench validator dependencies installed.
The replay reads the archives in memory, without extracting or executing trace content.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tarfile


PREFIX = "ontograph_qwen4_35b_a3b_"
REVISION = "bf0751f801daf90ccf8bcc2b7910313a5e66e4f6"
MONGO_ERROR = "MongoDB accepts collection and a filter/projection/sort/limit or an aggregation pipeline."
STAGES = {
    "$match", "$project", "$group", "$sort", "$limit", "$skip", "$unwind", "$count",
    "$set", "$unset", "$addFields", "$replaceRoot", "$sortByCount", "$sample",
}
DISABLED_TOKENS = ("$where", "$function", "$accumulator")


def read_json(path):
    return json.loads(path.read_bytes())


def check_benchmark(benchmark, configuration):
    revision = subprocess.check_output(
        ["git", "-C", str(benchmark), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION or revision != configuration["benchmark_revision"]:
        raise ValueError(f"Check out the submission's benchmark revision {REVISION}.")
    questions = set()
    datasets = set()
    validator_paths = ["common_scaffold/validate"]
    for location, digest in configuration["input_sha256"].items():
        dataset, query = location.split("/")
        directory = benchmark / f"query_{dataset}" / query
        if sha256((directory / "query.json").read_bytes()).hexdigest() != digest:
            raise ValueError(f"Question hash mismatch: {location}")
        questions.add((dataset, query.removeprefix("query")))
        datasets.add(dataset)
        validator_paths.append(f"query_{dataset}/{query}")
    subprocess.run(
        ["git", "-C", str(benchmark), "diff", "--quiet", "HEAD", "--",
         *validator_paths], check=True,
    )
    if len(questions) != 54 or len(datasets) != 12 or configuration["repetitions"] != 5:
        raise ValueError("Unexpected cohort in the submitted configuration.")
    return {(dataset, query, run) for dataset, query in questions for run in range(5)}


def compatible_mongo_alias(body):
    """Match the historical runner's structural checks after a hypothetical rename."""
    if set(body) != {"collection", "aggregate"} or not isinstance(body["collection"], str):
        return False
    if any(f'"{token}"' in json.dumps(body) for token in DISABLED_TOKENS):
        return False
    pipeline = body["aggregate"]
    return isinstance(pipeline, list) and len(pipeline) <= 24 and all(
        isinstance(stage, dict) and len(stage) == 1 and set(stage) <= STAGES for stage in pipeline
    )


def inspect_trace(stream, answer, last_turn):
    signals = set()
    mongo = Counter()
    final_answers = []
    responses = {}
    for line in stream:
        event = json.loads(line)
        kind = event["event"]
        if kind == "answer":
            final_answers.append(event["answer"])
        elif kind == "request" and event["turn"] == last_turn:
            signals.add("reserved_final_turn")
        elif kind == "response":
            responses[event["turn"]] = event["response"]["choices"][0]["message"]["content"]
        elif kind == "tool":
            observation = event["observation"]
            if not isinstance(observation, dict):
                continue
            error = observation.get("error", "")
            if error:
                signals.add("tool_error")
            if observation.get("exit_code", 0) != 0:
                signals.add("compute_nonzero_exit")
            if observation.get("row_limit_reached"):
                signals.add("row_limit")
            if observation.get("rows_retained") == 0:
                signals.add("empty_query_result")
            if event["action"] == "mongo" and MONGO_ERROR in error:
                mongo["wrapper_rejected"] += 1
                body = json.loads(json.loads(responses[event["turn"]])["input"])
                if isinstance(body, dict) and "aggregate" in body:
                    signals.add("mongo_wrapper_includes_aggregate")
                    if set(body) == {"collection", "aggregate"}:
                        mongo["exact_alias_fields"] += 1
                    if compatible_mongo_alias(body):
                        mongo["structurally_compatible_after_rename"] += 1
                        signals.add("mongo_structurally_compatible_after_rename")
    if final_answers != [answer]:
        raise ValueError("Trace must contain exactly one answer matching the submission.")
    return signals, mongo


def replay_arm(artifacts, benchmark, arm, expected, last_turn, validate):
    rows = read_json(artifacts / f"{PREFIX}{arm}.json")
    answers = {(row["dataset"], row["query"], row["run"]): row["answer"] for row in rows}
    if set(answers) != expected or len(answers) != len(rows):
        raise ValueError(f"{arm}: unexpected, missing or duplicate answer keys.")
    members = {f"{d}-query{q}-{r}-{arm}/trace.jsonl": (d, q, r) for d, q, r in expected}
    verdicts = {}
    signals = defaultdict(Counter)
    mongo = Counter()
    by_question = defaultdict(Counter)
    with tarfile.open(artifacts / f"{PREFIX}{arm}_traces.tar.gz", "r|gz") as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile() or member.name not in members:
                raise ValueError(f"{arm}: unexpected trace member {member.name!r}")
            key = members.pop(member.name)
            dataset, query, run = key
            answer = answers[key]
            with archive.extractfile(member) as stream:
                flags, counts = inspect_trace(stream, answer, last_turn)
            passed = bool(validate(benchmark / f"query_{dataset}" / f"query{query}", answer)["is_valid"])
            verdicts[key] = passed
            by_question[dataset][query] += int(passed)
            mongo.update(counts)
            for flag in flags:
                signals[flag]["passed" if passed else "failed"] += 1
    if members:
        raise ValueError(f"{arm}: missing {len(members)} trace members.")
    datasets = {}
    for dataset, question_counts in sorted(by_question.items()):
        total = 5 * len(question_counts)
        passes = sum(question_counts.values())
        datasets[dataset] = {
            "questions": len(question_counts), "trials": total, "passed": passes,
            "pass_at_1": passes / total, "macro_headroom_pp": 100 * (1 - passes / total) / len(by_question),
            "questions_at_zero": sum(n == 0 for n in question_counts.values()),
        }
    histogram = Counter(n for counts in by_question.values() for n in counts.values())
    result = {
        "trials": len(verdicts), "passed": sum(verdicts.values()),
        "matched_trace_answers": len(verdicts),
        "macro_pass_at_1": mean(d["pass_at_1"] for d in datasets.values()),
        "macro_if_all_previously_passing_questions_always_pass":
            mean(1 - d["questions_at_zero"] / d["questions"] for d in datasets.values()),
        "questions_by_number_of_passes": {str(n): histogram[n] for n in range(6)},
        "datasets": datasets, "trace_signal_episodes": dict(sorted(signals.items())),
        "mongo_calls": dict(sorted(mongo.items())),
    }
    return result, verdicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path, help="Directory holding the submitted JSONs and trace TARs")
    parser.add_argument("--benchmark", required=True, type=Path, help="Pinned upstream DataAgentBench Git checkout")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path (default: stdout)")
    args = parser.parse_args()
    artifacts = args.artifacts.resolve()
    benchmark = args.benchmark.resolve()
    published = read_json(artifacts / f"{PREFIX}comparison.json")
    configuration = published["configuration"]
    expected = check_benchmark(benchmark, configuration)
    sys.path.insert(0, str(benchmark))
    from common_scaffold.validate.validate import validate

    report = {"benchmark_revision": REVISION, "arms": {}}
    verdicts = {}
    for arm in ("baseline", "catalog"):
        report["arms"][arm], verdicts[arm] = replay_arm(
            artifacts, benchmark, arm, expected, configuration["max_tool_turns"], validate
        )
        if abs(report["arms"][arm]["macro_pass_at_1"] - published["macro_pass_at_1"][arm]) > 1e-12:
            raise ValueError(f"{arm}: replayed macro differs from submitted comparison.")
    pairs = Counter((verdicts["baseline"][key], verdicts["catalog"][key]) for key in expected)
    report["paired"] = {
        "both_passed": pairs[True, True], "both_failed": pairs[False, False],
        "catalog_only": pairs[False, True], "baseline_only": pairs[True, False],
    }
    if (pairs[False, True], pairs[True, False]) != (published["paired_gains"], published["paired_losses"]):
        raise ValueError("Replayed paired gains and losses differ from submitted comparison.")
    result = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        sys.stdout.write(result)


if __name__ == "__main__":
    main()
