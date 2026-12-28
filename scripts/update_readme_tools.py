#!/usr/bin/env python3
"""Regenerate the README tool table from the server.TOOLS registry.

The registry in server.py is the source of truth for which tools
exist and in what order. The README rows carry richer hand-written
descriptions than the one-liners sent in tools/list, so this script
preserves the existing description for every tool that is still
registered, seeds a new tool's row from its registry description
(enrich it in the README afterwards -- the enriched text is then
preserved), drops rows for removed tools, and rewrites the tool
count. Everything outside the generated markers is untouched.

Usage:
    python3 scripts/update_readme_tools.py           # rewrite README.md
    python3 scripts/update_readme_tools.py --check   # CI gate: exit 1
                                                     # if README is stale

CI runs --check (and test_readme_tools.py asserts the same), so a
tool added/removed/reordered without regenerating fails the build
instead of silently drifting. There is deliberately no CI
auto-commit: the GitHub repo is a force-push mirror of Gitea, so a
commit made by CI on either side would be clobbered or diverge.
"""
import argparse
import difflib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

BEGIN = "<!-- BEGIN GENERATED: tools (scripts/update_readme_tools.py) -->"
END = "<!-- END GENERATED: tools -->"
ROW_RE = re.compile(r"^\| `([a-z0-9_]+)` \| (.*) \|$", re.M)


def render_section(tools, existing_rows):
    """Generated block (markers included) for an ordered tool registry.

    tools: mapping name -> (fn, registry_description), registry order.
    existing_rows: mapping name -> README description to preserve.
    """
    lines = [
        BEGIN,
        "",
        f"_{len(tools)} tools. This table is generated from the "
        "`TOOLS` registry in `server.py` by "
        "`scripts/update_readme_tools.py` -- do not edit its rows' "
        "membership or order by hand; CI checks it is current. "
        "Descriptions are preserved across regenerations, so enrich "
        "a new tool's row here after seeding._",
        "",
        "| Tool | What it does |",
        "|---|---|",
    ]
    for name, (_fn, registry_description) in tools.items():
        description = existing_rows.get(name)
        if description is None:
            description = registry_description.replace("|", r"\|")
        lines.append(f"| `{name}` | {description} |")
    lines += ["", END]
    return "\n".join(lines)


def update_readme(text, tools):
    """Return README text with the generated tool table refreshed."""
    existing_rows = dict(ROW_RE.findall(text))
    section = render_section(tools, existing_rows)
    if BEGIN in text and END in text:
        start = text.index(BEGIN)
        stop = text.index(END) + len(END)
        return text[:start] + section + text[stop:]
    # Bootstrap: no markers yet. Replace the existing table under
    # "## Tools" (header row through the last tool row).
    header = "| Tool | What it does |\n|---|---|\n"
    if header not in text:
        raise ValueError(
            "README has neither generated-tools markers nor a "
            "'| Tool | What it does |' table to bootstrap from")
    start = text.index(header)
    rows = list(ROW_RE.finditer(text, start))
    if not rows:
        raise ValueError("README tool table has no tool rows")
    stop = rows[-1].end()
    return text[:start] + section + text[stop:]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="exit 1 (with a diff) if the README tool "
                             "table is stale; do not write")
    parser.add_argument("--readme", default=os.path.join(ROOT, "README.md"),
                        help="README path (default: repo README.md)")
    args = parser.parse_args(argv)

    import server  # noqa: E402  (after sys.path setup)

    with open(args.readme, encoding="utf-8") as fh:
        current = fh.read()
    updated = update_readme(current, server.TOOLS)
    if updated == current:
        print(f"README tool table is current ({len(server.TOOLS)} tools).")
        return 0
    if args.check:
        diff = difflib.unified_diff(
            current.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile="README.md (committed)",
            tofile="README.md (generated)")
        sys.stdout.writelines(diff)
        print("\nREADME tool table is stale. Run: "
              "python3 scripts/update_readme_tools.py", file=sys.stderr)
        return 1
    with open(args.readme, "w", encoding="utf-8") as fh:
        fh.write(updated)
    print(f"README tool table regenerated ({len(server.TOOLS)} tools).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
