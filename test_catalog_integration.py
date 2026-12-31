"""Wire-level tests for canonical discovery and legacy compatibility."""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class CatalogStdioTests(unittest.TestCase):
    def _run_stdio(self, profile="canonical"):
        env = dict(os.environ)
        env["STATS_MCP_DISCOVERY_PROFILE"] = profile
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "math", "arguments": {"tool": "arithmetic",
                "op": "add", "a": 2, "b": 3}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
                "name": "arithmetic", "arguments": {"op": "add", "a": 4, "b": 5}}},
        ]
        process = subprocess.run(
            [sys.executable, str(ROOT / "server.py"), "--stdio"],
            input="\n".join(json.dumps(item) for item in requests) + "\n",
            text=True, capture_output=True, timeout=30, env=env, cwd=ROOT)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stderr, "")
        return [json.loads(line) for line in process.stdout.splitlines()]

    def test_canonical_stdio_tool_list_and_both_call_surfaces(self):
        responses = self._run_stdio()
        self.assertEqual(len(responses), 4)
        tools = responses[1]["result"]["tools"]
        self.assertEqual(len(tools), 15)
        self.assertIn("association_analysis", [tool["name"] for tool in tools])
        self.assertNotIn("arithmetic", [tool["name"] for tool in tools])
        for response in responses[2:]:
            self.assertFalse(response["result"]["isError"])
            self.assertEqual(response["result"]["structuredContent"]["result"], 5 if response["id"] == 3 else 9)

    def test_legacy_profile_lists_direct_names_but_preserves_call_dispatch(self):
        responses = self._run_stdio("legacy")
        names = [tool["name"] for tool in responses[1]["result"]["tools"]]
        self.assertIn("arithmetic", names)
        self.assertIn("mixed_effects_regression", names)
        self.assertIn("timeseries_model", names)
        self.assertNotIn("association_analysis", names)
        # Family aliases remain callable even when using the legacy profile.
        self.assertFalse(responses[2]["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
