"""Deterministic checks for retained-result semantics and the charged plan action."""

import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest

from compare_candidate import inspect_trace
from experiment_join_runner import MODEL, run_episode
from join_diagnostics import PLAN_FIELDS, join_check, parse_plan
from reference_batch import _BatchRows


def probe(left, right, keys="k"):
    request = json.dumps(dict(left="result_1", right="result_2", left_on=keys, right_on=keys))
    return join_check(request, {"result_1": left, "result_2": right})


class JoinDiagnosticsTest(unittest.TestCase):
    def test_counts_against_sql_oracle_even_when_join_row_count_is_unchanged(self):
        left = [(1,), (2,), (3,), (None,)]
        right = [(1,), (1,), (2,), (None,), (4,)]
        with sqlite3.connect(":memory:") as db:
            for name, rows in (("l", left), ("r", right)):
                db.execute(f"create table {name} (k integer)")
                db.executemany(f"insert into {name} values (?)", rows)
            got = probe([{"k": r[0]} for r in left], [{"k": r[0]} for r in right])
            self.assertEqual(got["inner_join_rows"], db.execute("select count(*) from l join r using(k)").fetchone()[0])
            self.assertEqual(got["left_join_rows"], db.execute("select count(*) from l left join r using(k)").fetchone()[0])
            self.assertEqual(got["left_null_key_rows"], 1)
            self.assertEqual(got["missing_distinct_left_keys"], 1)
            self.assertEqual(got["matched_left_rows_with_multiple_right_matches"], 1)
            self.assertEqual(got["duplicate_right_keys"], 1)
            three = probe([{"k": 1}, {"k": 2}, {"k": 3}], [{"k": 1}, {"k": 1}, {"k": 2}])
            self.assertEqual(three["inner_join_rows"], three["left_rows"])
            self.assertEqual(three["unmatched_left_rows_including_nulls"], 1)

    def test_composite_nulls_and_typed_keys(self):
        left = [{"k": 1, "v": "a"}, {"k": True, "v": "a"}, {"k": 1, "v": None}]
        right = [{"k": 1.0, "v": "a"}, {"k": "1", "v": "a"}, {"k": 1, "v": None}]
        got = probe(left, right, ["k", "v"])
        self.assertEqual(got["matched_left_rows"], 1)
        self.assertEqual(got["left_join_rows"], 3)
        self.assertEqual(probe([], [])["inner_join_rows"], 0)

    def test_rejects_truncated_results_and_missing_fields(self):
        for bad in ([{"k": 1}]*500, _BatchRows([{"k": 1}], False), [{"other": "x"}]):
            with self.assertRaises(ValueError):
                probe(bad, [])
        self.assertEqual(probe(_BatchRows([{"k": 1}]*500, True), [{"k": 1}])["inner_join_rows"], 500)
        with self.assertRaises(ValueError):
            parse_plan(json.dumps({"grain": "one row"}))

    def test_control_plan_and_join_follow_their_action_contracts(self):
        cfg = json.loads((Path(__file__).parent / "configuration.json").read_text())
        plan = dict.fromkeys(PLAN_FIELDS, "one count")
        for arm in ("combined", "plan", "join"):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                db_path = folder / "data.sqlite"
                with sqlite3.connect(db_path) as db:
                    db.execute("CREATE TABLE entry(k INTEGER)")
                    db.execute("INSERT INTO entry VALUES (1)")
                case = folder / "query1"
                case.mkdir()
                (case / "query.json").write_text(json.dumps("Count the keys."))
                script = [("catalog", "keys")]
                if arm == "plan":
                    script.append(("analysis_plan", json.dumps(plan)))
                sql_turn = len(script)
                script.append(("sql", "select k from entry"))
                if arm == "join":
                    key = f"result_{sql_turn}"
                    script.append(("join_check", json.dumps(dict(left=key, right=key, left_on="k", right_on="k"))))
                script.append(("answer", "1"))
                calls = []
                def create(**params):
                    action, value = script[len(calls)]
                    calls.append(params)
                    allowed = params["response_format"]["json_schema"]["schema"]["properties"]["action"]["enum"]
                    self.assertIn(action, allowed)
                    self.assertEqual("join_check" in allowed, arm == "join" and len(calls) > 1)
                    if action == "analysis_plan":
                        self.assertEqual(allowed, ["analysis_plan"])
                    if action == "sql" and arm == "plan":
                        self.assertTrue(any("Recorded calculation plan" in m["content"] for m in params["messages"]))
                    content = json.dumps(dict(action=action, database="main", input=value))
                    data = dict(model=MODEL, choices=[dict(message=dict(content=content))],
                                usage=dict(prompt_tokens=5, completion_tokens=1, total_tokens=6))
                    return SimpleNamespace(model=MODEL, choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                                           to_dict=lambda:data)
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
                run_episode(client, folder, "mini", case, 0, "catalog", "Table of keys.",
                            {"main": {"db_type": "sqlite", "db_path": db_path}},
                            {"release": "test", "terms": [{"term": "main.entry", "definition": "Keys."}]}, arm)
                directory = folder / "mini-query1-0-catalog"
                receipt = json.loads((directory / "result.json").read_text())
                with (directory / receipt["attempt"] / "trace.jsonl").open("rb") as trace:
                    stats = inspect_trace(trace, ("mini", "1", 0), "1", cfg, 1)
                self.assertEqual(stats["model_calls"], len(script))


if __name__ == "__main__":
    unittest.main()
