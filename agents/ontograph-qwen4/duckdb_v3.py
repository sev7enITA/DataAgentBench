"""Bound the lifetime of a read-only DuckDB query in an isolated worker process."""

import json
from pathlib import Path
import subprocess
import sys

from adapter import query_rows


DUCKDB_TIMEOUT = 25


def bounded_duckdb(spec, statement, timeout=DUCKDB_TIMEOUT):
    payload = json.dumps({"database": str(spec["db_path"]), "statement": statement})
    try:
        proc = subprocess.run([sys.executable, __file__], input=payload, capture_output=True,
                              text=True, timeout=timeout, check=True)
    except subprocess.TimeoutExpired as error:
        raise TimeoutError(f"DuckDB query exceeded {timeout} seconds. Filter or aggregate earlier and try a cheaper query.") from error
    result = json.loads(proc.stdout)
    if "error" in result:
        raise ValueError(result["error"])
    return result["rows"]


if __name__ == "__main__":
    request = json.load(sys.stdin)
    database = {"db_type": "duckdb", "db_path": Path(request["database"])}
    try:
        output = {"rows": query_rows(database, request["statement"])}
    except Exception as error:
        output = {"error": f"{type(error).__name__}: {error}"}
    print(json.dumps(output, default=str, ensure_ascii=False))
