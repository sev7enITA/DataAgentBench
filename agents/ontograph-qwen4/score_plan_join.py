"""Score three complete Qwen4 runs on matching questions, datasets and seeds."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys
import tempfile

from compare_candidate import (MATCH_FIELDS, METRICS, candidate_episodes, check,
                               check_benchmark, episode_name, read_json)
from experiment_join_runner import EXPERIMENT_SOURCES, PACKAGE

ARMS = ("combined", "plan", "join")
ACTIONS = {"plan": "analysis_plan", "join": "join_check"}


def evidence(directory, key, arm):
    episode = directory / episode_name(key)
    receipt = read_json(episode / "result.json")
    trace = episode / receipt["attempt"] / "trace.jsonl"
    counts = Counter()
    for line in trace.read_bytes().splitlines():
        event = json.loads(line)
        if event["event"] == "tool" and event.get("action") in ACTIONS.values():
            check(event["action"] == ACTIONS.get(arm), "An arm used another treatment")
            counts["attempts"] += 1
            if "error" not in event["observation"]:
                counts["completed"] += 1
    return dict(tool_attempts=counts["attempts"], tool_completions=counts["completed"],
                elapsed_seconds=receipt["elapsed_seconds"], trace_sha256=sha256(trace.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*ARMS, "benchmark", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    base = read_json(PACKAGE / "configuration.json")
    expected = check_benchmark(args.benchmark.resolve(), base)
    sys.path.insert(0, str(args.benchmark.resolve()))
    from common_scaffold.validate.validate import validate
    rows = {key: {} for key in expected}
    by_dataset = defaultdict(list)
    retries, manifests = {}, {}
    for arm in ARMS:
        path = getattr(args, arm)
        cfg = read_json(path / "configuration.json")
        check(cfg["variant"] == arm, "Incorrect treatment")
        for field in MATCH_FIELDS:
            check(cfg[field] == base[field], f"{arm}: mismatch in {field}")
        check(cfg["arms"] == ["catalog"], "Unexpected catalog condition")
        source_names = ("run_candidate.py", "reference_batch.py", "mongo_alias.py") if arm == "combined" else EXPERIMENT_SOURCES
        verified = {name: sha256((PACKAGE / name).read_bytes()).hexdigest() for name in source_names}
        check(cfg["candidate_source_sha256"] == verified, f"{arm}: source hashes differ")
        manifests[arm] = sha256((path / "configuration.json").read_bytes()).hexdigest()
        answers, metrics, retries[arm] = candidate_episodes(path, expected, cfg)
        for key in sorted(expected):
            ds, query, seed = key
            if arm == "combined":
                by_dataset[ds].append(key)
            verdict = validate(args.benchmark / ("query_" + ds) / ("query" + query), answers[key])
            rows[key][arm] = dict(passed=bool(verdict["is_valid"]), **metrics[key],
                                  **evidence(path, key, arm))
    summary = {}
    for arm in ARMS:
        dataset = {}
        for ds, keys in by_dataset.items():
            n = len(keys)
            passed = sum(rows[k][arm]["passed"] for k in keys)
            gains = sum(rows[k][arm]["passed"] and not rows[k]["combined"]["passed"] for k in keys)
            losses = sum(not rows[k][arm]["passed"] and rows[k]["combined"]["passed"] for k in keys)
            dataset[ds] = dict(trials=n, passed=passed, pass_rate=passed/n, gains=gains, losses=losses)
        measured = [r[arm] for r in rows.values()]
        macro = mean(d["pass_rate"] for d in dataset.values())
        summary[arm] = dict(macro=macro, delta_pp=100*(macro-summary["combined"]["macro"]) if arm!="combined" else 0,
                            passed=sum(r["passed"] for r in measured),
                            gains=sum(d["gains"] for d in dataset.values()), losses=sum(d["losses"] for d in dataset.values()),
                            cost={k: sum(r[k] for r in measured) for k in METRICS},
                            median_seconds=median(r["elapsed_seconds"] for r in measured), datasets=dataset,
                            trials_with_extension=sum(r["tool_completions"]>0 for r in measured))
    report = dict(benchmark_revision=base["benchmark_revision"], trials=len(expected), summary=summary,
                  manifest_sha256=manifests, incomplete_attempts=retries)
    args.out.mkdir(parents=True, exist_ok=True)
    results = [dict(dataset=k[0], query=k[1], repetition=k[2], **rows[k]) for k in sorted(rows)]
    lines = ["# Matched Qwen4 evaluation", "",
             "All three arms use the catalog, MongoDB normalization and cross-database result references. Scores are author-run, equally weighted across 12 datasets. Each arm covers 54 questions and five repetitions.", "",
             "| Arm | Macro Pass@1 | Change (pp) | Correct / 270 | Gains | Losses | Trials using added action successfully |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, result in summary.items():
        lines.append(f"| {arm} | {result['macro']:.2%} | {result['delta_pp']:+.2f} | {result['passed']} | {result['gains']} | {result['losses']} | {result['trials_with_extension']} |")
    lines += ["", "Both differences use the completed combined arm as the paired comparator. See the JSON for actual model calls, prompt and completion tokens, elapsed time, dataset-specific gains and losses and interrupted attempts.",
              "", "[Comparison](comparison.json) · [Paired trial metrics](trials.json) · [Protocol](../../PLAN-JOIN.md)"]
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        stage = Path(temp)
        for name, value in [("comparison.json",report),("trials.json", results)]:
            (stage/name).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")
        (stage/"README.md").write_text("\n".join(lines)+"\n")
        for p in stage.iterdir():
            p.replace(args.out / p.name)


if __name__ == "__main__":
    main()
