# Contributing

Thanks for helping make agent arithmetic boring and correct.

## Ground rules

- **Standard library only.** No third-party dependencies, ever — that
  is the project's supply-chain story. Python 3.11+.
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
