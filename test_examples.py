#!/usr/bin/env python3
"""Every worked example in tools/list must actually run.

An example that rots is worse than none: the calling model copies
its shape.  These tests execute EXAMPLES through the real tool
functions (symbolic skips when the optional extra is absent).
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import server  # noqa: E402

try:
    import sympy  # noqa: F401
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False


class Examples(unittest.TestCase):
    def test_every_tool_has_example(self):
        self.assertEqual(set(server.TOOLS), set(server.EXAMPLES))

    def test_examples_execute(self):
        for name, args in sorted(server.EXAMPLES.items()):
            if name == "symbolic" and not HAS_SYMPY:
                continue
            with self.subTest(tool=name):
                result = server.TOOLS[name][0](**args)
                self.assertIsInstance(result, dict)
                self.assertTrue(
                    {"result", "formatted", "svg"} & set(result),
                    sorted(result))

    def test_tools_list_embeds_examples(self):
        status, payload = server.handle_rpc(
            {"method": "tools/list", "id": 1})
        self.assertEqual(status, 200)
        tools = payload["result"]["tools"]
        self.assertEqual(len(tools), len(server.CANONICAL_TOOLS))
        for tool in tools:
            self.assertIn("Example: ", tool["description"])
            example = tool["description"].split("Example: ", 1)[1]
            self.assertEqual(json.loads(example),
                             server.DISCOVERY_EXAMPLES[tool["name"]])


if __name__ == "__main__":
    unittest.main()
