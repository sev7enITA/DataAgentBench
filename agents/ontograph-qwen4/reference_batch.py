"""Bounded read-only lookups and summaries driven by previously observed rows."""

from contextlib import closing
from datetime import date
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time


MAX_ROWS = 500
MAX_SECONDS = 25
MAX_BYTES = 1_048_576
COMPARISONS = {"eq": "=", "ne": "<>", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
AGGREGATES = {"count": "COUNT", "sum": "SUM", "avg": "AVG", "min": "MIN", "max": "MAX"}

BATCH_PROMPT = """reference_batch: choose a SQLite or DuckDB destination alias. Input is a JSON object.
Filter rows of one table by distinct non-null keys from a saved result:
{"result_key":"result_1","source_column":"customer_id","table":"customers","match_column":"id","columns":["id","region"]}.
To summarize named partitions, use {"mode":"tables","result_key":"result_2","source_column":"partition_name","metric":{"op":"count"},"filters":[{"column":"status","op":"eq","value":"active"}]}.
This returns {table,value} for each distinct observed table. Metric count counts rows; sum, avg, min and max require a column. Up to eight filters are ANDed; comparisons eq/ne/lt/le/gt/ge accept bound scalar values. For example {"left":{"op":"abs_relative_difference","columns":["measured","reference"]},"op":"gt","value":0.05} compares abs((measured-reference)/reference) with 0.05. Other arithmetic operators: difference, abs_difference, ratio, relative_difference. A zero denominator or a nonnumeric operand yields NULL. Comparisons with a null literal use eq/ne.
Use saved complete key sets only. A 500-row result from an ordinary query has unknown coverage; narrow or aggregate it first. Probe results describe retained source rows, not unseen records. In mode in, duplicate source keys do not multiply destination rows. A truncated target result is partial and cannot supply another batch. Do not treat partial rows as a complete aggregate."""


class _BatchRows(list):
    """Preserve selection completeness for later reference calls in this trial."""

    def __init__(self, rows, complete):
        super().__init__(rows)
        self.complete = complete


def _identifier(value):
    if not isinstance(value, str) or not value or len(value) > 256 or "\0" in value:
        raise ValueError("Expected a nonempty identifier of at most 256 characters.")
    return value


def _quoted(name):
    return '"' + name.replace('"', '""') + '"'


def _fields(obj, required, optional=()):
    if not isinstance(obj, dict) or set(obj) - set(required) - set(optional) or not set(required) <= obj.keys():
        raise ValueError(f"Expected fields {', '.join(required)}; optional fields: {', '.join(optional)}.")


def _scalar(value):
    if isinstance(value, (date, Decimal)):
        value = str(value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int) and -(2**63) <= value < 2**63:
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, str) and len(value) <= 8192:
        return value
    raise ValueError("Expected null, a bounded string, or a finite supported numeric key/value.")


def _parse(payload):
    if not isinstance(payload, str) or len(payload) > 16384:
        raise ValueError("Batch input must be a JSON string of at most 16384 characters.")
    req = json.loads(payload)
    if not isinstance(req, dict):
        raise ValueError("Batch input must be a JSON object.")
    mode = req.get("mode", "in")
    core = ("source_column", "result_key")
    if mode == "in":
        _fields(req, (*core, "table", "match_column", "columns"), ("mode",))
        _identifier(req["table"])
        _identifier(req["match_column"])
        columns = req["columns"]
        if not isinstance(columns, list) or not 1 <= len(columns) <= 16:
            raise ValueError("Select between one and sixteen explicit output columns.")
        for col in columns:
            _identifier(col)
        if len(set(columns)) != len(columns):
            raise ValueError("Output column names must be distinct.")
    elif mode == "tables":
        _fields(req, (*core, "mode", "metric"), ("filters",))
        metric = req["metric"]
        if not isinstance(metric, dict) or metric.get("op") not in AGGREGATES:
            raise ValueError("Unknown metric.")
        _fields(metric, ("op",) if metric["op"] == "count" else ("op", "column"))
        if "column" in metric:
            _identifier(metric["column"])
        fs = req.get("filters", [])
        if not isinstance(fs, list) or len(fs) > 8:
            raise ValueError("Use up to eight filters.")
        for cond in fs:
            item = "left" if isinstance(cond, dict) and "left" in cond else "column"
            _fields(cond, (item, "op", "value"))
            if cond["op"] not in COMPARISONS:
                raise ValueError("Unknown comparison.")
            value = _scalar(cond["value"])
            if value is None and cond["op"] not in ("eq", "ne"):
                raise ValueError("Null comparisons support eq and ne.")
            if item == "column":
                _identifier(cond["column"])
                continue
            expr = cond["left"]
            _fields(expr, ("op", "columns"))
            if expr["op"] not in ("difference", "abs_difference", "ratio", "relative_difference", "abs_relative_difference"):
                raise ValueError("Unknown arithmetic operator.")
            if not isinstance(expr["columns"], list) or len(expr["columns"]) != 2:
                raise ValueError("Arithmetic comparisons need exactly two numeric columns.")
            for col in expr["columns"]:
                _identifier(col)
            if value is not None and (type(value) not in (int, float)):
                raise ValueError("Arithmetic comparisons require a numeric threshold.")
    else:
        raise ValueError("Mode must be in or tables.")
    _identifier(req["source_column"])
    if not isinstance(req["result_key"], str) or not re.fullmatch(r"result_[0-9]+", req["result_key"]):
        raise ValueError("Use a saved result key such as result_1.")
    return req


def _keys(req, rows):
    if not isinstance(rows, list) or len(rows) > MAX_ROWS or not getattr(rows, "complete", len(rows) < MAX_ROWS):
        raise ValueError("The saved source may be incomplete. Obtain a complete key set before using it.")
    unique = {}
    nulls = 0
    for row in rows:
        if not isinstance(row, dict) or req["source_column"] not in row:
            raise ValueError("Source column is missing from a saved row.")
        value = _scalar(row[req["source_column"]])
        if req.get("mode") == "tables":
            _identifier(value)
        if value is None:
            nulls += 1
        else:
            unique[type(value), value] = value
    return list(unique.values()), nulls


def _filters(req, available, engine):
    def column(name):
        if name not in available:
            raise ValueError(f"Unknown column: {name}")
        return _quoted(name)

    clauses, args = [], []
    for cond in req.get("filters", []):
        if "column" in cond:
            left = column(cond["column"])
        else:
            expr = cond["left"]
            operands = [column(name) for name in expr["columns"]]
            if engine == "sqlite":
                numeric = " AND ".join(f"typeof({op}) IN ('integer','real')" for op in operands)
            else:
                numeric = " AND ".join(
                    f"regexp_full_match(typeof({op}), 'U?(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT)|FLOAT|DOUBLE|DECIMAL[(][0-9]+,[0-9]+[)]')"
                    for op in operands)
            a, b = [f"CAST({op} AS DOUBLE)" for op in operands]
            operator = expr["op"]
            arithmetic = f"{a} - {b}"
            if operator in ("relative_difference", "abs_relative_difference", "ratio"):
                numerator = a if operator == "ratio" else f"({arithmetic})"
                arithmetic = f"{numerator} / NULLIF({b}, 0)"
            if operator.startswith("abs_"):
                arithmetic = f"ABS({arithmetic})"
            left = f"(CASE WHEN {numeric} THEN {arithmetic} ELSE NULL END)"
        if cond["value"] is None:
            clauses.append(left + (" IS NULL" if cond["op"] == "eq" else " IS NOT NULL"))
        else:
            clauses.append(f"{left} {COMPARISONS[cond['op']]} ?")
            args.append(cond["value"])
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), args


def _connect(spec):
    path = Path(spec["db_path"])
    if spec["db_type"] == "sqlite":
        from adapter import sqlite_connection
        conn = sqlite_connection({"db_path": path})
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_BYTES)
        return conn
    import duckdb
    return duckdb.connect(str(path), read_only=True, config={
        "enable_external_access": "false", "threads": "1", "memory_limit": "128MB",
        "max_temp_directory_size": "0B",
    })


def _select(req, keys, spec):
    engine = spec["db_type"]
    partitions = req.get("mode") == "tables"
    tables = keys if partitions else [req["table"]]
    result = {"rows": [], "truncated": False, "data_queries": 0, "catalog_queries": 0}
    if not tables:
        return result
    with closing(_connect(spec)) as conn:
        marks = ",".join("?" for _ in tables)
        if engine == "sqlite":
            catalog = f"SELECT name FROM main.sqlite_master WHERE type='table' AND name IN ({marks}) AND name NOT GLOB 'sqlite_*' AND upper(ltrim(sql)) NOT LIKE 'CREATE VIRTUAL TABLE%'"
        else:
            catalog = f"SELECT table_name FROM information_schema.tables WHERE table_catalog=current_database() AND table_schema='main' AND table_type='BASE TABLE' AND table_name IN ({marks})"
        found = {row[0] for row in conn.execute(catalog, tables).fetchall()}
        result["catalog_queries"] += 1
        if found != set(tables):
            raise ValueError("Unknown or unsupported base table: " + next(t for t in tables if t not in found))
        used_bytes = 0
        for table in tables:
            source = "main." + _quoted(table)
            columns = {s[0] for s in conn.execute(f"SELECT * FROM {source} LIMIT 0").description}
            result["catalog_queries"] += 1
            if partitions:
                metric = req["metric"]
                field = metric.get("column")
                if field is not None and field not in columns:
                    raise ValueError(f"Unknown metric column in {table}: {field}")
                agg = AGGREGATES[metric["op"]] + "(" + (_quoted(field) if field else "*") + ")"
                where, args = _filters(req, columns, engine)
                cursor = conn.execute(f"SELECT {agg} FROM {source}{where}", args)
                rows = [{"table": table, "value": cursor.fetchone()[0]}]
            else:
                names = req["columns"]
                if not set([req["match_column"], *names]) <= columns:
                    raise ValueError("The match column or a projection column is absent from the table.")
                if not keys:
                    continue
                select = ", ".join(map(_quoted, names))
                params = ",".join("?" for _ in keys)
                cursor = conn.execute(f"SELECT {select} FROM {source} WHERE {_quoted(req['match_column'])} IN ({params}) LIMIT {MAX_ROWS + 1}", keys)
                rows = (dict(zip(names, row)) for row in iter(cursor.fetchone, None))
            result["data_queries"] += 1
            for row in rows:
                if len(result["rows"]) == MAX_ROWS:
                    result["truncated"] = True
                    break
                packed = json.dumps(row, ensure_ascii=False, default=str, allow_nan=False)
                used_bytes += len(packed.encode("utf-8"))
                if used_bytes > MAX_BYTES:
                    raise ValueError("Batch output exceeds the byte limit. Narrow the projection or input set.")
                result["rows"].append(json.loads(packed))
    return result


def reference_batch(alias, payload_string, databases, results, turn):
    """Execute within one wall-clock deadline; publish a result only on complete success."""
    started = time.monotonic()
    req = _parse(payload_string)
    if not isinstance(turn, int) or isinstance(turn, bool) or turn < 0:
        raise ValueError("Expected a nonnegative turn number.")
    key = f"result_{turn}"
    if key in results:
        raise ValueError("The destination result key already exists.")
    if alias not in databases or databases[alias]["db_type"] not in ("sqlite", "duckdb"):
        raise ValueError("Select a sanctioned SQLite or DuckDB alias.")
    if req["result_key"] not in results:
        raise ValueError("Unknown saved result key.")
    source = results[req["result_key"]]
    keys, nulls = _keys(req, source)
    spec = databases[alias]
    deadline = started + (min(MAX_SECONDS, 15) if spec["db_type"] == "sqlite" else MAX_SECONDS)
    data = json.dumps({"req": req, "keys": keys, "spec": {"db_type": spec["db_type"], "db_path": str(spec["db_path"])}}, ensure_ascii=False)
    if len(data.encode("utf-8")) > MAX_BYTES:
        raise ValueError("Batch input exceeds the byte limit. Narrow the key set.")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Reference batch deadline exceeded.")
    try:
        job = subprocess.run([sys.executable, __file__], input=data, capture_output=True,
                             text=True, timeout=remaining, check=True)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Reference batch deadline exceeded.") from exc
    response = json.loads(job.stdout)
    if "error" in response:
        raise ValueError(response["error"])
    rows = _BatchRows(response.pop("rows"), not response["truncated"])
    from run_v2 import query_observation
    observation = query_observation(rows, key)
    observation.update(response, source_rows=len(source), distinct_keys=len(keys), source_nulls=nulls,
                       complete=rows.complete)
    if time.monotonic() >= deadline:
        raise TimeoutError("Reference batch deadline exceeded.")
    results[key] = rows
    return observation


if __name__ == "__main__":
    try:
        args = json.load(sys.stdin)
        reply = _select(**args)
    except Exception as exc:
        reply = {"error": f"{type(exc).__name__}: {exc}"[:500]}
    print(json.dumps(reply, ensure_ascii=False, allow_nan=False))
