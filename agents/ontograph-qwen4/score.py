"""Score the two DAB arms offline with the official validators and assemble evidence."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import sys


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
ARMS = ("baseline", "catalog")


def emit(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--v2", action="store_true")
    parser.add_argument("--v3", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(UPSTREAM))
    from common_scaffold.validate.validate import validate

    folder_name = "pilot" if args.pilot else "run"
    folder_name += "-v3" if args.v3 else "-v2" if args.v2 else ""
    folder = ROOT / folder_name
    configuration = json.loads((folder / "configuration.json").read_text())
    keys = [(dataset, query.removeprefix("query")) for key in configuration["input_sha256"]
            for dataset, query in [key.split("/")]]
    expected = {(dataset, query, trial, arm) for dataset, query in keys
                for trial in range(configuration["repetitions"]) for arm in ARMS}
    episodes = {}
    for path in folder.glob("*/result.json"):
        row = json.loads(path.read_text())
        key = (row["dataset"], row["query"], row["run"], row["arm"])
        if key in episodes:
            raise ValueError(f"Duplicate episode {key}")
        trace = path.parent / row["attempt"] / "trace.jsonl"
        episodes[key] = row, trace
    if set(episodes) != expected:
        raise ValueError(f"Completed {len(episodes)} of {len(expected)} planned episodes.")

    scores = defaultdict(list)
    verdicts = {}
    payloads = {arm: [] for arm in ARMS}
    traces = {arm: [] for arm in ARMS}
    for key, (row, trace) in sorted(episodes.items()):
        dataset, query, trial, arm = key
        location = UPSTREAM / f"query_{dataset}" / f"query{query}"
        result = validate(location, row["answer"], reason="no final answer")
        passed = bool(result["is_valid"])
        verdicts[key] = passed
        scores[arm, dataset, query].append(passed)
        payloads[arm].append({name: row[name] for name in ("dataset", "query", "run", "answer")})
        trace_content = trace.read_bytes()
        traces[arm].append({"dataset": dataset, "query": query, "run": trial,
                            "file": str(trace.relative_to(folder)), "sha256": sha256(trace_content).hexdigest(),
                            "passed": passed})

    macro = {}
    for arm in ARMS:
        per_dataset = defaultdict(list)
        for (scored_arm, dataset, _), runs in scores.items():
            if scored_arm == arm:
                per_dataset[dataset].append(mean(runs))
        macro[arm] = mean(mean(queries) for queries in per_dataset.values())
        emit(folder / f"submission-{arm}.json", payloads[arm])
        emit(folder / f"trace-index-{arm}.json", traces[arm])
    paired = [(passed, verdicts[dataset, query, trial, "catalog"])
              for (dataset, query, trial, arm), passed in verdicts.items() if arm == "baseline"]
    summary = {"configuration": configuration, "scored_trials": len(verdicts), "macro_pass_at_1": macro,
               "paired_gains": paired.count((False, True)), "paired_losses": paired.count((True, False))}
    emit(folder / "comparison.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "configuration"}, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    main()
