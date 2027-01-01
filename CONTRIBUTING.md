# Contributing

Thanks for helping make agent arithmetic boring and correct.

## Ground rules

- **Standard library core.** Core tools have no third-party
  dependencies. Optional dependencies must be documented separately,
  version-bounded, and covered by tests when installed. Python 3.11+.
- **Deterministic.** No RNG, no clock, no network in the compute
  core. Same input → same output, byte for byte. Anything time- or
  rate-dependent (dates, currency) takes the reference value as an
  explicit input and echoes it back.
- **Fail loud.** Invalid input is an error with a reason, never a
  guessed or silently-adjusted number.
- **Verbatim surface.** Every tool returns structured fields plus a
  `formatted` string callers can copy exactly. Rounding happens once,
  at formatting, only when the caller asks (`digits`, `rounding`).
- **Known-value tests.** Every new tool or op ships with tests pinned
  against independently known values (textbook, reference tables, or
  hand-derived exact results) — not values produced by the code
  itself.

## Development

```sh
python3 -m unittest discover -p 'test_*.py' -v
python3 server.py            # HTTP :8080, POST /mcp, GET /healthz
python3 server.py --stdio    # newline JSON-RPC for local MCP clients
```

## Adding a tool

1. Implement it in a focused module (`core.py` for general math/stats,
   or a new module like `algebra.py` / `board.py`), raising
   `core.StatsError` on bad input.
2. Register it in `TOOLS` in `server.py` with a one-line description.
3. Add known-value tests.
4. Regenerate the README tool table
   (`python3 scripts/update_readme_tools.py` -- membership, order,
   and count come from the `TOOLS` registry; CI fails if the table
   is stale), enrich the new tool's seeded row, add an example, and
   document it in `SPEC.md`.
5. Note it in `CHANGELOG.md` under Unreleased.

## Pull requests

Keep them focused: one tool/op family per PR where practical. CI runs
the full test suite on Python 3.11–3.13; it must be green.

## Releasing to PyPI

Automatic. Every push to `main` runs
`.github/workflows/publish-pypi.yml` on GitHub (main arrives there via
the Gitea mirror): full test suite first, then -- only if
`pyproject.toml`'s version is not already on PyPI -- build, `twine
check`, and upload via PyPI Trusted Publishing (OIDC, no stored
token). PyPI versions are immutable, so a push without a version bump
is a green no-op. To release: `python3 scripts/bump_version.py minor --apply` (updates
every pinned version and rolls the changelog), then merge to main.

After a new version publishes successfully, the workflow waits up to
30 minutes for the public `CI` workflow to succeed on that exact main
commit, then creates the stable GitHub release `vX.Y.Z` from the same
SHA with notes from that version's changelog section and a PyPI link.
Existing tags are never moved. If PyPI already has the version, the
workflow only verifies that its stable GitHub release exists; it will
not tag the current source for an older artifact. A failed release step
can be rerun after publish and CI succeed.

## Auto-maintenance and releases

- **Dependency bumps:** Renovate (`renovate.json`) groups Actions and
  Python-packaging updates into weekly PRs. The core is stdlib-only,
  so there is little to bump; nothing automerges — bumps pass the
  same test gate as any change. Gitea is the source of truth and
  force-mirrors to GitHub, so a bump merged only on GitHub would be
  overwritten; land bumps in Gitea.
- **Dead links:** `scripts/check_links.py` runs weekly on both
  forges (`.gitea/workflows/maintenance.yml` and its GitHub twin).
  `--internal-only` is the offline, PR-safe subset.
- **Version bump:** `python3 scripts/bump_version.py minor --apply`
  updates every pinned version (pyproject, `server.py`,
  `stats_mcp/__init__.py`, `server.json`) and rolls the changelog's
  Unreleased section into a dated release section. Dry run by
  default. Then tests, PR, and merge; the Gitea mirror to GitHub
  triggers PyPI publication and the matching GitHub release. Do not
  manually create or move the version tag.
- **Release notes:** the workflow publishes the matching version's
  `CHANGELOG.md` section. The changelog stays the human record.
