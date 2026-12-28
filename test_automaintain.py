"""Auto-maintenance tooling: version bump + link check.

The bump script must keep every pinned version in sync (the same set
test_packaging.py enforces) and roll the changelog; the link checker
must catch missing relative targets without any network.
"""
import importlib.util
import json
import os
import shutil
import tempfile
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    path = os.path.join(ROOT, "scripts", name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bump = _load("bump_version")
links = _load("check_links")


class BumpVersionTest(unittest.TestCase):
    def test_next_version(self):
        self.assertEqual(bump.next_version("1.4.0", "patch"), "1.4.1")
        self.assertEqual(bump.next_version("1.4.0", "minor"), "1.5.0")
        self.assertEqual(bump.next_version("1.4.0", "major"), "2.0.0")
        self.assertEqual(bump.next_version("1.4.0", "1.4.2"), "1.4.2")
        with self.assertRaises(ValueError):
            bump.next_version("1.4.0", "1.4.0")
        with self.assertRaises(ValueError):
            bump.next_version("1.4.0", "banana")

    def test_plan_updates_every_pinned_version(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("pyproject.toml", "server.py", "server.json",
                         "CHANGELOG.md"):
                shutil.copy(os.path.join(ROOT, name),
                            os.path.join(root, name))
            os.mkdir(os.path.join(root, "stats_mcp"))
            shutil.copy(os.path.join(ROOT, "stats_mcp", "__init__.py"),
                        os.path.join(root, "stats_mcp", "__init__.py"))
            current, new, changes = bump.plan(
                root, "minor", today="2026-12-28")
            self.assertNotEqual(current, new)
            self.assertIn(f'version = "{new}"', changes["pyproject.toml"])
            self.assertIn(f'VERSION = "{new}"', changes["server.py"])
            self.assertIn(f'__version__ = "{new}"',
                          changes[os.path.join("stats_mcp", "__init__.py")])
            server_json = json.loads(changes["server.json"])
            self.assertEqual(server_json["version"], new)
            self.assertEqual(server_json["packages"][0]["version"], new)
            self.assertIn("## [Unreleased]", changes["CHANGELOG.md"])
            self.assertIn(f"## [{new}] - 2026-12-28",
                          changes["CHANGELOG.md"])
            # plan() is pure: nothing on disk changed.
            with open(os.path.join(root, "pyproject.toml"),
                      encoding="utf-8") as fh:
                self.assertIn(f'version = "{current}"', fh.read())


class CheckLinksTest(unittest.TestCase):
    def test_extract_and_internal(self):
        text = ("[ok](README.md) [gone](nope.md) "
                "[ext](https://example.com) [anchor](#top) "
                "[mail](mailto:help@ncdlabs.com)")
        found = links.extract_links(text)
        self.assertEqual(len(found), 5)
        problems = links.internal_problems(ROOT, "README.md", found)
        self.assertEqual(problems, ["README.md: missing nope.md"])

    def test_repo_internal_links_all_resolve(self):
        for md_path in links.default_files(ROOT):
            with open(os.path.join(ROOT, md_path), encoding="utf-8") as fh:
                found = links.extract_links(fh.read())
            self.assertEqual(
                links.internal_problems(ROOT, md_path, found), [],
                md_path)


if __name__ == "__main__":
    unittest.main()
