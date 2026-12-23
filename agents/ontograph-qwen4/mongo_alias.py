"""Normalize the unambiguous Mongo aggregation alias before historical validation."""

import json


def normalize_mongo(request: str) -> str:
    """Preserve native inputs and defer all request validation to adapter.mongo_rows."""
    try:
        body = json.loads(request)
    except json.JSONDecodeError:
        return request
    if isinstance(body, dict) and body.keys() == {"collection", "aggregate"}:
        return json.dumps({"collection": body["collection"], "pipeline": body["aggregate"]})
    return request
