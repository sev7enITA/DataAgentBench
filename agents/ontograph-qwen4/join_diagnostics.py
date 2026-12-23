"""Plan validation and exact equijoin diagnostics over retained trial results."""

from collections import Counter
from decimal import Decimal
import json
import math
import re

from reference_batch import MAX_ROWS


PLAN_FIELDS = ("population", "grain", "measure", "joins", "output")
PLAN_PROMPT = """After the initial catalog lookup, use one action to write an analysis_plan.
Its input is a JSON object with five short strings: population (eligible records), grain (what one observation represents), measure (calculation), joins (intended links or 'none'), output (shape of the primary answer). The recorded plan remains visible during this trial. Revise your reasoning if observations contradict it."""
JOIN_PROMPT = """join_check: measure an equijoin before relying on its result. First save the two sides with ordinary queries, preserving duplicate keys and nulls. Input is a JSON object such as {"left":"result_1","left_on":"id","right":"result_2","right_on":"account_id"}. For composite keys use same-length arrays of column names. Reports missing matches, duplicates and exact joined row counts over those saved rows only. It does not read other tables. Null keys do not match, numbers compare by numeric value, text compares exactly. Check that the selected rows cover the population asked for. Choose this action when its checks would help."""


def parse_plan(payload):
    if len(payload) > 2048:
        raise ValueError("Keep the plan below 2048 characters.")
    plan = json.loads(payload)
    if not isinstance(plan, dict) or set(plan) != set(PLAN_FIELDS):
        raise ValueError("Supply the five plan fields: " + ", ".join(PLAN_FIELDS))
    if any(not isinstance(s, str) or not 1 <= len(s.strip()) <= 240 for s in plan.values()):
        raise ValueError("Each plan field needs 1 to 240 characters.")
    return {key: plan[key].strip() for key in PLAN_FIELDS}


def columns(value):
    names = [value] if isinstance(value, str) else value
    if not isinstance(names, list) or not 1 <= len(names) <= 4:
        raise ValueError("Use one to four key columns on each side.")
    if any(not isinstance(name, str) or not 1 <= len(name) <= 256 for name in names) or len(set(names)) != len(names):
        raise ValueError("Use distinct nonempty column names.")
    return names


def component(value):
    if type(value) is str and len(value) <= 8192:
        return ("text", value)
    if type(value) is bool:
        return ("bool", value)
    if type(value) is int or (type(value) is float and math.isfinite(value)) or (isinstance(value, Decimal) and value.is_finite()):
        return ("number", value)
    raise ValueError("Use finite numbers, booleans or text keys. Cast other types explicitly before checking.")


def key_counts(results, name, names):
    if not isinstance(name, str) or not re.fullmatch(r"result_\d+", name) or name not in results:
        raise ValueError("Supply an existing saved result key.")
    rows = results[name]
    if not isinstance(rows, list) or len(rows) > MAX_ROWS or not getattr(rows, "complete", len(rows) < MAX_ROWS):
        raise ValueError("A result was truncated or reached the retention cap. Narrow both populations explicitly.")
    counts = Counter()
    for row in rows:
        if not isinstance(row, dict) or any(col not in row for col in names):
            raise ValueError("A requested key column is missing from a saved row.")
        if all(row[col] is not None for col in names):
            counts[tuple(component(row[col]) for col in names)] += 1
    return counts, len(rows)


def join_check(payload, results):
    if len(payload) > 4096:
        raise ValueError("Join-check input exceeds 4096 characters.")
    request = json.loads(payload)
    if not isinstance(request, dict) or set(request) != {"left", "right", "left_on", "right_on"}:
        raise ValueError("Supply left, left_on, right and right_on.")
    left_columns, right_columns = columns(request["left_on"]), columns(request["right_on"])
    if len(left_columns) != len(right_columns):
        raise ValueError("Both keys need the same number of columns.")
    left, n_left = key_counts(results, request["left"], left_columns)
    right, n_right = key_counts(results, request["right"], right_columns)
    shared = left.keys() & right.keys()
    matched_left = sum(left[k] for k in shared)
    inner = sum(left[k] * right[k] for k in shared)
    return {
        "scope": "Saved rows only; query filters and explicit LIMIT can restrict either input.",
        "left_rows": n_left, "right_rows": n_right,
        "left_null_key_rows": n_left - sum(left.values()), "right_null_key_rows": n_right - sum(right.values()),
        "distinct_left_nonnull_keys": len(left), "distinct_right_nonnull_keys": len(right),
        "matched_distinct_keys": len(shared), "missing_distinct_left_keys": len(left) - len(shared),
        "duplicate_left_keys": sum(n > 1 for n in left.values()), "duplicate_right_keys": sum(n > 1 for n in right.values()),
        "matched_left_rows": matched_left, "unmatched_left_rows_including_nulls": n_left - matched_left,
        "matched_left_rows_with_multiple_right_matches": sum(left[k] for k in shared if right[k] > 1),
        "inner_join_rows": inner, "left_join_rows": inner + n_left - matched_left,
    }
