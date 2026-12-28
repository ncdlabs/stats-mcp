"""README tool table is generated from the TOOLS registry and CI
fails when it drifts (scripts/update_readme_tools.py)."""
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import server  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "update_readme_tools",
    os.path.join(ROOT, "scripts", "update_readme_tools.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

README = os.path.join(ROOT, "README.md")


def _tools(*names):
    return {name: (lambda: None, f"registry {name} | one-liner")
            for name in names}


class TestRender(unittest.TestCase):
    def test_preserves_rich_description_and_seeds_new_tool(self):
        text = ("## Tools\n\n"
                "| Tool | What it does |\n|---|---|\n"
                "| `alpha` | Rich hand-written alpha description |\n")
        out = gen.update_readme(text, _tools("alpha", "beta"))
        self.assertIn("| `alpha` | Rich hand-written alpha "
                      "description |", out)
        # New tool seeded from the registry, pipes escaped.
        self.assertIn(r"| `beta` | registry beta \| one-liner |", out)
        self.assertIn("_2 tools.", out)

    def test_drops_removed_and_reorders_to_registry(self):
        text = ("## Tools\n\n"
                "| Tool | What it does |\n|---|---|\n"
                "| `gone` | Removed tool |\n"
                "| `beta` | Beta row |\n"
                "| `alpha` | Alpha row |\n")
        out = gen.update_readme(text, _tools("alpha", "beta"))
        self.assertNotIn("`gone`", out)
        self.assertLess(out.index("`alpha`"), out.index("`beta`"))

    def test_regeneration_is_idempotent(self):
        with open(README, encoding="utf-8") as fh:
            once = gen.update_readme(fh.read(), server.TOOLS)
        self.assertEqual(once, gen.update_readme(once, server.TOOLS))

    def test_bootstrap_without_markers_or_table_fails_loud(self):
        with self.assertRaises(ValueError):
            gen.update_readme("# No tools here\n", _tools("alpha"))


class TestLiveReadme(unittest.TestCase):
    def test_committed_readme_matches_registry(self):
        with open(README, encoding="utf-8") as fh:
            current = fh.read()
        self.assertEqual(
            current, gen.update_readme(current, server.TOOLS),
            "README tool table is stale; run "
            "python3 scripts/update_readme_tools.py")

    def test_every_registered_tool_has_a_row(self):
        with open(README, encoding="utf-8") as fh:
            rows = dict(gen.ROW_RE.findall(fh.read()))
        self.assertEqual(list(server.TOOLS), list(rows))


class TestCheckMode(unittest.TestCase):
    def _run_check(self, text):
        with tempfile.NamedTemporaryFile(
                "w", suffix=".md", delete=False,
                encoding="utf-8") as fh:
            fh.write(text)
            path = fh.name
        try:
            return subprocess.run(
                [sys.executable,
                 os.path.join(ROOT, "scripts", "update_readme_tools.py"),
                 "--check", "--readme", path],
                capture_output=True, text=True, timeout=60)
        finally:
            os.unlink(path)

    def test_check_passes_on_current_readme(self):
        with open(README, encoding="utf-8") as fh:
            result = self._run_check(fh.read())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_check_fails_with_diff_on_stale_readme(self):
        with open(README, encoding="utf-8") as fh:
            stale = fh.read().replace("| `batch` |", "| `batch_old` |")
        result = self._run_check(stale)
        self.assertEqual(result.returncode, 1)
        self.assertIn("update_readme_tools.py", result.stderr)


if __name__ == "__main__":
    unittest.main()
