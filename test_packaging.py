"""Packaging metadata stays in sync: pyproject, server.json, README,
and the modules server.py imports. No network, no build backend needed.
"""
import ast
import json
import os
import re
import struct
import tomllib
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))


def _read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as fh:
        return fh.read()


class PackagingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pyproject = tomllib.loads(_read("pyproject.toml"))
        cls.server_json = json.loads(_read("server.json"))
        cls.readme = _read("README.md")

    def test_versions_agree(self):
        version = self.pyproject["project"]["version"]
        self.assertEqual(version, self.server_json["version"])
        self.assertEqual(
            version, self.server_json["packages"][0]["version"])
        server_py = _read("server.py")
        self.assertIn(f'VERSION = "{version}"', server_py)
        self.assertIn(f'__version__ = "{version}"',
                      _read(os.path.join("stats_mcp", "__init__.py")))

    def test_entrypoint_and_zero_deps(self):
        project = self.pyproject["project"]
        self.assertEqual(project["name"], "stats-mcp")
        self.assertEqual(project["dependencies"], [])
        self.assertEqual(project["scripts"]["stats-mcp"],
                         "stats_mcp.server:main")
        self.assertIn("sympy", str(
            project["optional-dependencies"]["symbolic"]))

    def test_wheel_includes_every_imported_module(self):
        tree = ast.parse(_read("server.py"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        local = {m for m in imported
                 if os.path.exists(os.path.join(ROOT, m + ".py"))}
        force = self.pyproject["tool"]["hatch"]["build"]["targets"][
            "wheel"]["force-include"]
        shipped = {os.path.splitext(os.path.basename(src))[0]
                   for src in force if src.endswith(".py")}
        self.assertEqual(local | {"server"}, shipped)

    def test_server_json_pypi_stdio(self):
        pkg = self.server_json["packages"][0]
        self.assertEqual(pkg["registryType"], "pypi")
        self.assertEqual(pkg["identifier"], "stats-mcp")
        self.assertEqual(pkg["transport"]["type"], "stdio")
        self.assertEqual(pkg["packageArguments"][0]["value"], "--stdio")

    def test_readme_install_and_registry_marker(self):
        self.assertIn("pip install stats-mcp", self.readme)
        self.assertIn("uvx stats-mcp --stdio", self.readme)
        self.assertIn(
            f"<!-- mcp-name: {self.server_json['name']} -->", self.readme)
        self.assertNotIn("<this-repo>", self.readme)

    def test_readme_logo_and_sdist_asset(self):
        logo_url = (
            "https://raw.githubusercontent.com/ncdlabs/stats-mcp/main/"
            "assets/stats-mcp-logo.png")
        self.assertIn(f"![Stats MCP logo]({logo_url})", self.readme)

        with open(os.path.join(ROOT, "assets", "stats-mcp-logo.png"),
                  "rb") as fh:
            png = fh.read()
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(png[12:16], b"IHDR")
        self.assertEqual(struct.unpack(">I", png[8:12])[0], 13)
        width, height, _, color_type, _, _, _ = struct.unpack(
            ">IIBBBBB", png[16:29])
        self.assertEqual((width, height), (2017, 780))
        self.assertEqual(color_type, 6)  # RGBA includes alpha.

        sdist_force = self.pyproject["tool"]["hatch"]["build"]["targets"][
            "sdist"]["force-include"]
        self.assertEqual(
            sdist_force["assets/stats-mcp-logo.png"],
            "assets/stats-mcp-logo.png")

    def test_pypi_auto_publish_workflow(self):
        # Push to main -> tests -> publish, tokenless. The workflow
        # filename and environment are part of the PyPI Trusted
        # Publisher identity; renaming either breaks publishing.
        wf = _read(os.path.join(
            ".github", "workflows", "publish-pypi.yml"))
        self.assertIn("push:", wf)
        self.assertIn("branches: [main]", wf)
        self.assertIn("workflow_dispatch:", wf)
        # Tests gate the build, the build gates the publish.
        self.assertIn("needs: test", wf)
        self.assertIn("needs: build", wf)
        self.assertIn("python -m unittest discover", wf)
        # Immutable versions: already-published is a green no-op.
        self.assertIn("already on PyPI", wf)
        self.assertIn("needs.build.outputs.publish == 'true'", wf)
        # Trusted Publishing only: OIDC permission, pypi environment,
        # and no stored token/password anywhere in the workflow.
        self.assertIn("id-token: write", wf)
        self.assertIn("name: pypi", wf)
        self.assertIn("pypa/gh-action-pypi-publish@release/v1", wf)
        self.assertNotIn("secrets.", wf)
        self.assertNotIn("password:", wf)

    def test_github_release_isolated_and_gated(self):
        wf = _read(os.path.join(
            ".github", "workflows", "publish-pypi.yml"))
        self.assertIn("github-release:", wf)
        self.assertIn("needs: [build, publish]", wf)
        self.assertIn("needs.publish.result == 'success'", wf)
        self.assertIn("github.ref == 'refs/heads/main'", wf)
        self.assertIn("contents: write", wf)
        self.assertIn("actions: read", wf)
        self.assertIn("PUBLISH_NEW_VERSION:", wf)
        self.assertIn("ref: ${{ github.sha }}", wf)
        # The workflow remains globally read-only; only PyPI receives OIDC.
        self.assertIn("permissions:\n  contents: read", wf)
        self.assertIn("id-token: write", wf)
        self.assertEqual(wf.count("id-token: write"), 1)
        self.assertIn("GITHUB_TOKEN: ${{ github.token }}", wf)

    def test_readme_test_count_matches_suite(self):
        match = re.search(r"# (\d+) known-value tests", self.readme)
        self.assertIsNotNone(match)
        suite = unittest.defaultTestLoader.discover(
            ROOT, pattern="test_*.py", top_level_dir=ROOT)
        self.assertEqual(int(match.group(1)), suite.countTestCases())


if __name__ == "__main__":
    unittest.main()
