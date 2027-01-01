# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/);
versioning is [SemVer](https://semver.org/).

## [Unreleased]

- GitHub releases are created after successful PyPI publication and
  successful public CI on the exact same main commit; immutable tags
  are checked and never overwritten.

## [2.0.0] - 2026-12-31

### Changed
- **Breaking discovery change:** MCP `tools/list` now defaults to 15 domain-focused tools rather than listing each direct operation tool. Set `STATS_MCP_DISCOVERY_PROFILE=legacy` for the full 42-name catalog. Existing direct MCP calls, REST paths and batch tool names still work.
- The discovered tool schemas now describe validated inputs, operation selectors, useful outputs, annotations and executable examples without falsely closing variadic operation inputs. Canonical selectors distinguish signal processing from optimization; the original direct aliases are preserved.

### Added
- Deterministic PCA and k-means, Gaussian random-intercept mixed-effects regression (ML/REML), autoregressive forecasts, and seasonal decomposition/forecasting without new runtime dependencies.
- A development-only schema audit validates published examples and successful real test calls against JSON Schema Draft 2020-12 in both discovery modes.

### Added
- README tool table is generated from the `TOOLS` registry
  (`scripts/update_readme_tools.py`): membership, order, and count
  update automatically, hand-written descriptions are preserved,
  and CI (`--check` step plus `test_readme_tools.py`) fails when
  the table drifts from the registry.
- PyPI auto-publish: pushes to main run the full test suite on
  GitHub, then publish to PyPI via Trusted Publishing (no stored
  token) when the version is not already published.
- Auto-maintenance: Renovate config (grouped weekly Actions/packaging
  bumps), weekly link-check workflows, GitHub release-notes
  categories, README badges, and `scripts/bump_version.py` +
  `scripts/check_links.py` (stdlib only, tested).

## [1.4.0] - 2026-12-27

### Added
- `batch` tool: chained calls in one request with `{"$ref": ...}`
  substitution from earlier step results, so intermediates never pass
  through the model. `on_error` stop/continue; dependents of a failed
  step are skipped, never fed placeholders; 50-step cap, no nesting.
- Dimensional analysis in `units`: `dimension`, `dimensional_check`,
  and `quantity` ops parse compound unit expressions (`kg*m/s^2`,
  `N`, `kWh`, `(m/s)^2`), report dimension vectors and canonical SI
  units, do quantity arithmetic, and refuse mismatched dimensions.
- Worked example in every tool's `tools/list` description, executed
  by the test suite so examples cannot rot.
- Symbolic depth: `apart`/`together`/`cancel`/`trigsimp`/`powsimp`,
  `roots` with multiplicity, exact `summation`/`product`, and
  `dsolve` for exact ODEs with optional initial conditions.

## [1.3.1] - 2026-12-26

### Fixed
- Docker image now contains every module `server.py` imports
  (previously `exact`, `chemistry`, `signal_opt`, `plotting`, and
  `symbolic` were missing and the container could not start).
- HTTP binds `127.0.0.1` by default; a non-loopback bind requires
  bearer auth (`STATS_MCP_TOKEN` / `STATS_MCP_TOKENS_FILE`) or
  explicit `STATS_MCP_ALLOW_UNAUTHENTICATED=1`.
- Tool workers use spawn instead of Unix-only fork from the threaded
  HTTP server; the memory cap is best-effort where unsupported.
- HTTP read deadline, bounded concurrent connections (`503`), and
  invalid client requests return 4xx instead of 500.
- Invalid configuration (e.g. `STATS_MCP_CONCURRENCY=banana`) fails
  startup cleanly with an actionable error instead of a traceback.

## [1.3.0] - 2026-12-26

### Added
- Hardening: per-call isolated worker, timeout/kill, concurrency and
  memory caps, recursive input and output size caps.
- `exact`, `chemistry`, `signal`, `optimization`, `plot` (SVG+data),
  and optional isolated SymPy `symbolic` tools. Engineering design
  calculations intentionally excluded.

## [1.2.0] - 2026-12-26

### Added
- `physics` tool: general physics equations (mechanics, energy,
  momentum, rotation, gravitation, fluids, SHM, thermo, waves,
  optics, electricity/magnetism, AC circuits), SI units explicit.
- `quantum_astro` tool: quantum basics, relativity, astronomy;
  CODATA/IAU constants labelled in output.
- `advanced_math` tool: numeric calculus, vectors, complex,
  geometry/trig, eigenvalues, interpolation (approximations labelled
  with method and error estimate).
- `compsci` tool: Big-O, entropy, collisions, Amdahl, queueing,
  RAID, CRC/Hamming, CIDR, float epsilon/ULP, graphs, cache,
  availability.
- README: feature requests welcome by email (help@ncdlabs.com) for
  anyone who would rather not fork/PR.

## [1.1.0] - 2026-12-26

### Added
- `dates` tool: ISO date/datetime diff, add (with month-end clamp),
  business days with holidays, age, weekday, duration breakdown.
- `units` tool: unit conversion (length, mass, volume, area, speed,
  time, data, energy, pressure, temperature).
- `currency` tool: conversion at a caller-supplied rate (never
  fetched), formatting, exact-cent bill splitting, compound growth,
  loan payment, NPV, IRR.
- `compare` tool: absolute/relative/symmetric differences, ratio and
  fold change; Wilson and Clopper–Pearson proportion intervals;
  odds/risk ratios with intervals and Fisher exact test; Poisson
  rate interval; Fisher-z correlation interval; Theil–Sen and
  weighted regression.

## [1.0.0] - 2026-12-26

### Added
- Initial release: `evaluate`, `arithmetic`, `percent_ratio`,
  `describe`, `distribution`, `correlation`, `regression`,
  `logistic_regression`, `hypothesis`, `timeseries`, `bayes`,
  `algebra`, `board_template`, `board_stats`, `format_number`.
- HTTP (`POST /mcp`, `POST /v1/tools/<name>`, `GET /healthz`) and
  stdio transports; optional per-client bearer-token auth.
- Agent skill (`skill/SKILL.md`): numbers come from the tool, copied
  verbatim.
