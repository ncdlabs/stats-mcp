#!/usr/bin/env python3
"""Batch/chaining tests: $ref substitution, failure policy, caps."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import server  # noqa: E402
from core import StatsError  # noqa: E402

batch = server.TOOLS["batch"][0]


class Batch(unittest.TestCase):
    def test_chain_ref_result(self):
        out = batch(steps=[
            {"id": "d", "tool": "describe",
             "arguments": {"values": [1, 2, 3, 4]}},
            {"id": "p", "tool": "percent_ratio",
             "arguments": {"op": "percent_of",
                           "a": {"$ref": "d.mean"}, "b": 10}}])
        self.assertTrue(out["ok"])
        self.assertEqual(out["completed"], 2)
        self.assertIn("25.00%", out["formatted"])

    def test_ref_whole_result_and_list_index(self):
        out = batch(steps=[
            {"id": "t", "tool": "timeseries",
             "arguments": {"op": "deltas", "values": [100, 110, 121]}},
            {"id": "s", "tool": "describe",
             "arguments": {"values": {"$ref": "t.result"}}}])
        self.assertTrue(out["ok"], out["formatted"])

    def test_default_ids(self):
        out = batch(steps=[{"tool": "arithmetic",
                            "arguments": {"op": "add", "a": 1, "b": 2}}])
        self.assertEqual(out["steps"][0]["id"], "step1")
        self.assertEqual(out["steps"][0]["result"]["result"], 3.0)

    def test_stop_on_error(self):
        out = batch(steps=[
            {"id": "bad", "tool": "arithmetic",
             "arguments": {"op": "divide", "a": 1, "b": 0}},
            {"id": "never", "tool": "arithmetic",
             "arguments": {"op": "add", "a": 1, "b": 2}}])
        self.assertFalse(out["ok"])
        self.assertEqual(len(out["steps"]), 1)
        self.assertIn("ERROR", out["formatted"])

    def test_continue_skips_dependents_only(self):
        out = batch(on_error="continue", steps=[
            {"id": "bad", "tool": "arithmetic",
             "arguments": {"op": "divide", "a": 1, "b": 0}},
            {"id": "dep", "tool": "arithmetic",
             "arguments": {"op": "add", "a": {"$ref": "bad.result"},
                           "b": 1}},
            {"id": "free", "tool": "arithmetic",
             "arguments": {"op": "add", "a": 1, "b": 2}}])
        self.assertFalse(out["ok"])
        self.assertTrue(out["steps"][1]["skipped"])
        self.assertTrue(out["steps"][2]["ok"])

    def test_unknown_ref_and_tool_fail_loud(self):
        with self.assertRaises(StatsError):
            batch(steps=[{"tool": "arithmetic",
                          "arguments": {"op": "add",
                                        "a": {"$ref": "nope.result"},
                                        "b": 1}}])
        out = batch(steps=[{"tool": "no_such_tool", "arguments": {}}])
        self.assertFalse(out["ok"])

    def test_nested_batch_refused(self):
        with self.assertRaises(StatsError):
            batch(steps=[{"tool": "batch", "arguments": {"steps": []}}])

    def test_caps_and_validation(self):
        with self.assertRaises(StatsError):
            batch(steps=[])
        with self.assertRaises(StatsError):
            batch(steps=[{"tool": "arithmetic", "arguments": {}}] * 51)
        with self.assertRaises(StatsError):
            batch(steps=[{"id": "x", "tool": "arithmetic",
                          "arguments": {"op": "add", "a": 1, "b": 2}},
                         {"id": "x", "tool": "arithmetic",
                          "arguments": {"op": "add", "a": 1, "b": 2}}])
        with self.assertRaises(StatsError):
            batch(steps=[{"tool": "arithmetic"}], on_error="shrug")


if __name__ == "__main__":
    unittest.main()
