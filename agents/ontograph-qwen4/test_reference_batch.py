"""Cross-store questions with independent Python oracles, using synthetic data."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import duckdb

from reference_batch import reference_batch


class ReferenceBatchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.catalog = {
            "warehouse": {"db_type": "duckdb", "db_path": root / "warehouse.duckdb"},
            "dispatch": {"db_type": "sqlite", "db_path": root / "dispatch.db"},
        }
        self.cases = [("north", 9.0, 10.0, "charged"), ("north", 15.0, 10.0, "charged"),
                      ("north", 9.0, 0.0, "charged"), ("east", 23.0, 20.0, "charged"),
                      ("east", 8.0, 10.0, "void"), ("east", None, 4.0, "charged")]
        self.skus = [("PX'1", "cold", 7), ("AL.2", "dry", 4), ("AL.2", "cold", 6), ("X", "cold", 28)]
        for alias, spec in self.catalog.items():
            make = duckdb.connect if alias == "warehouse" else sqlite3.connect
            with closing(make(str(spec["db_path"]))) as conn:
                conn.execute('CREATE TABLE "sku lots" (sku VARCHAR, zone VARCHAR, units INTEGER)')
                conn.executemany('INSERT INTO "sku lots" VALUES(?,?,?)', self.skus)
                for site in ("north", "east"):
                    conn.execute(f'CREATE TABLE "{site}" (meter DOUBLE, target DOUBLE, state VARCHAR)')
                    conn.executemany(f'INSERT INTO "{site}" VALUES (?,?,?)',
                                     [row[1:] for row in self.cases if row[0] == site])
                conn.execute('CREATE TABLE recall (sku VARCHAR)')
                conn.executemany('INSERT INTO recall VALUES (?)', [("PX'1",), ("AL.2",), ("AL.2",), (None,)])
                conn.execute('CREATE TABLE directory (site VARCHAR)')
                conn.executemany('INSERT INTO directory VALUES (?)', [("north",), ("east",), ("north",)])
                conn.execute('CREATE TABLE samples (run_id INTEGER, n INTEGER)')
                conn.executemany('INSERT INTO samples VALUES (?,?)', [(1, i) for i in range(501)])
                conn.commit()

    def call(self, alias, args, results, turn=2):
        return reference_batch(alias, json.dumps(args), self.catalog, results, turn)

    def test_recalled_lot_units_by_zone_in_a_different_store(self):
        # Which cold storage zones hold recalled units, and how many?
        source = self.catalog["dispatch"]["db_path"]
        with closing(sqlite3.connect(source)) as conn:
            rows = [{"sku": sku} for (sku,) in conn.execute("SELECT sku FROM recall")]
        results = {"result_1": rows}
        request = {"result_key": "result_1", "source_column": "sku", "table": "sku lots",
                   "match_column": "sku", "columns": ["sku", "zone", "units"]}
        obs = self.call("warehouse", request, results)
        recalled = {r["sku"] for r in rows if r["sku"] is not None}
        oracle = sum(n for sku, zone, n in self.skus if sku in recalled and zone == "cold")
        self.assertEqual(sum(r["units"] for r in results["result_2"] if r["zone"] == "cold"), oracle)
        self.assertEqual((obs["source_nulls"], obs["distinct_keys"], obs["data_queries"]), (1, 2, 1))
        self.assertTrue(obs["complete"])

    def test_meter_departures_across_observed_partitions(self):
        # Which sites had charged readings that deviated by more than 12% of the target?
        source = self.catalog["warehouse"]["db_path"]
        with closing(duckdb.connect(str(source), read_only=True)) as conn:
            rows = [{"site": site} for (site,) in conn.execute("SELECT site FROM directory").fetchall()]
        request = {"mode": "tables", "result_key": "result_1", "source_column": "site",
                   "metric": {"op": "count"}, "filters": [
                       {"column": "state", "op": "eq", "value": "charged"},
                       {"left": {"op": "abs_relative_difference", "columns": ["meter", "target"]},
                        "op": "gt", "value": 0.12}]}
        oracle = {site: sum(1 for s, m, base, state in self.cases if s == site and state == "charged"
                            and m is not None and base and abs((m-base)/base) > 0.12)
                  for site in {r["site"] for r in rows}}
        for alias in self.catalog:
            with self.subTest(alias=alias):
                results = {"result_1": rows}
                obs = self.call(alias, request, results)
                self.assertEqual({r["table"]: r["value"] for r in results["result_2"]}, oracle)
                self.assertEqual((obs["data_queries"], obs["catalog_queries"]), (2, 3))

    def test_partial_sources_and_unregistered_partitions_are_atomic(self):
        request = {"mode": "tables", "result_key": "result_1", "source_column": "site",
                   "metric": {"op": "sum", "column": "meter"}}
        for rows in ([{"site": "north"}, {"site": "unregistered partition"}],
                     [{"site": "north"}] * 500, [{"site": None}], [{"wrong_column": "north"}]):
            results = {"result_1": rows}
            with self.assertRaises(ValueError):
                self.call("dispatch", request, results)
            self.assertEqual(list(results), ["result_1"])

    def test_target_truncation_and_followup_rejection(self):
        req = {"result_key": "result_1", "source_column": "run", "table": "samples",
               "match_column": "run_id", "columns": ["n"]}
        results = {"result_1": [{"run": 1}]}
        obs = self.call("dispatch", req, results)
        self.assertEqual(len(results["result_2"]), 500)
        self.assertTrue(obs["truncated"])
        self.assertFalse(obs["complete"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.call("dispatch", {**req, "result_key": "result_2", "source_column": "n"}, results, turn=3)
        self.assertNotIn("result_3", results)

    def test_null_only_and_deadline(self):
        req = {"result_key": "result_1", "source_column": "sku", "table": "sku lots",
               "match_column": "sku", "columns": ["units"]}
        results = {"result_1": [{"sku": None}]}
        obs = self.call("warehouse", req, results)
        self.assertEqual((obs["rows_retained"], obs["data_queries"], obs["source_nulls"]), (0, 0, 1))
        with patch("reference_batch.MAX_SECONDS", 0.005), self.assertRaises(TimeoutError):
            self.call("warehouse", req, results, turn=3)
        self.assertNotIn("result_3", results)


if __name__ == "__main__":
    unittest.main()
