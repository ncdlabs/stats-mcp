#!/usr/bin/env python3
"""Bump the stats-mcp version everywhere it lives, in one step.

Version is pinned in five places (test_packaging.py enforces they
agree): pyproject.toml, server.py VERSION, stats_mcp/__init__.py
__version__, and server.json (top level + packages[0]). This script
updates all of them plus CHANGELOG.md: the "## [Unreleased]" section
becomes "## [<new>] - <today>" and a fresh empty Unreleased section
is left on top.

Usage:
    python3 scripts/bump_version.py patch|minor|major [--apply]
    python3 scripts/bump_version.py 1.5.0 [--apply]

Without --apply it prints the plan and changes nothing. Stdlib only.
"""
import argparse
import datetime
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def next_version(current, bump):
    match = SEMVER.match(current)
    if not match:
        raise ValueError(f"current version {current!r} is not X.Y.Z")
    major, minor, patch = (int(part) for part in match.groups())
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if SEMVER.match(bump):
        if tuple(int(p) for p in bump.split(".")) <= (major, minor, patch):
            raise ValueError(
                f"{bump} is not greater than current {current}")
        return bump
    raise ValueError(f"unknown bump {bump!r}: use patch|minor|major|X.Y.Z")


def _read(root, name):
    with open(os.path.join(root, name), encoding="utf-8") as fh:
        return fh.read()


def _sub_once(text, pattern, replacement, name):
    new, count = re.subn(pattern, replacement, text, count=1,
                         flags=re.M)
    if count != 1:
        raise ValueError(f"{name}: pattern {pattern!r} matched {count} times")
    return new


def plan(root, bump, today=None):
    """Return (current, new, {relative_path: new_text}). Pure; no writes."""
    pyproject = _read(root, "pyproject.toml")
    match = re.search(r'^version = "([^"]+)"', pyproject, re.M)
    if not match:
        raise ValueError("pyproject.toml: no version line")
    current = match.group(1)
    new = next_version(current, bump)
    today = today or datetime.date.today().isoformat()

    changes = {}
    changes["pyproject.toml"] = _sub_once(
        pyproject, r'^version = "[^"]+"', f'version = "{new}"',
        "pyproject.toml")
    changes["server.py"] = _sub_once(
        _read(root, "server.py"), r'^VERSION = "[^"]+"',
        f'VERSION = "{new}"', "server.py")
    init = os.path.join("stats_mcp", "__init__.py")
    changes[init] = _sub_once(
        _read(root, init), r'^__version__ = "[^"]+"',
        f'__version__ = "{new}"', init)

    server_json = json.loads(_read(root, "server.json"))
    server_json["version"] = new
    server_json["packages"][0]["version"] = new
    changes["server.json"] = json.dumps(server_json, indent=2) + "\n"

    changelog = _read(root, "CHANGELOG.md")
    if "## [Unreleased]" in changelog:
        changelog = changelog.replace(
            "## [Unreleased]",
            f"## [Unreleased]\n\n## [{new}] - {today}", 1)
    else:
        marker = re.search(r"^## \[", changelog, re.M)
        if not marker:
            raise ValueError("CHANGELOG.md: no version section found")
        changelog = (changelog[:marker.start()]
                     + f"## [Unreleased]\n\n## [{new}] - {today}\n\n"
                     + changelog[marker.start():])
    changes["CHANGELOG.md"] = changelog
    return current, new, changes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bump", help="patch|minor|major|X.Y.Z")
    parser.add_argument("--apply", action="store_true",
                        help="write the changes (default: dry run)")
    parser.add_argument("--root", default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        current, new, changes = plan(args.root, args.bump)
    except (ValueError, OSError, KeyError, IndexError) as exc:
        print(f"bump_version: {exc}", file=sys.stderr)
        return 1
    print(f"{current} -> {new}")
    for name in sorted(changes):
        print(f"  {'update' if args.apply else 'would update'} {name}")
    if args.apply:
        for name, text in changes.items():
            with open(os.path.join(args.root, name), "w",
                      encoding="utf-8") as fh:
                fh.write(text)
        print("Next: run the tests, commit, tag "
              f"v{new} after merge. PyPI/mirror follow main.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
