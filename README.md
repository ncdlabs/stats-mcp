# stats-mcp — deterministic science & math for LLM agents

![Stats MCP logo](https://raw.githubusercontent.com/ncdlabs/stats-mcp/main/assets/stats-mcp-logo.png)

[![CI](https://github.com/ncdlabs/stats-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/ncdlabs/stats-mcp/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/stats-mcp)](https://pypi.org/project/stats-mcp/)
[![Python](https://img.shields.io/pypi/pyversions/stats-mcp)](https://pypi.org/project/stats-mcp/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![MCP](https://img.shields.io/badge/MCP-server-4a7dff)](https://modelcontextprotocol.io)
[![Dependencies](https://img.shields.io/badge/dependencies-stdlib--only-brightgreen)](#quick-start)
[![stats-mcp MCP server – quality and maintenance score on Glama](https://glama.ai/mcp/servers/ncdlabs/stats-mcp/badges/score.svg)](https://glama.ai/mcp/servers/ncdlabs/stats-mcp)

<!-- mcp-name: io.github.ncdlabs/stats-mcp -->

LLMs are fluent and bad at arithmetic — and at physics, astronomy,
advanced math, and computer-science formulas. stats-mcp is a
science MCP, usable well beyond any one agent framework: an
[MCP](https://modelcontextprotocol.io) server that does the math
deterministically, so an agent never computes in its head: call a
tool, copy the `formatted` string verbatim. Same input → same output,
byte for byte, every time.

- **Python 3.11+ standard library only.** No dependencies, no supply
  chain, nothing to install.
- **No RNG, no clock, no network** in the compute core. Dates and
  currency rates are explicit inputs, echoed back — never fetched,
  never assumed.
- **Exact where exact exists.** Rational arithmetic and polynomial
  algebra use fractions; money splitting is exact Decimal cents;
  results carry both the exact string and the float.
- **Fail loud.** Invalid input, division by zero, non-finite values,
  and sums that don't reconcile are errors with a reason — never a
  guessed or silently adjusted number.
- **Verbatim surface.** Every tool returns structured fields plus a
  `formatted` string. Rounding happens once, at formatting, only
  when the caller asks (`digits`, `rounding`).

Design notes: [SPEC.md](SPEC.md). Agent skill (the verbatim-numbers
rules): [skill/SKILL.md](skill/SKILL.md). Contributing:
[CONTRIBUTING.md](CONTRIBUTING.md). Security: [SECURITY.md](SECURITY.md).

## Quick start

```sh
pip install stats-mcp
stats-mcp --stdio            # newline-delimited JSON-RPC on stdio
stats-mcp                    # HTTP on 127.0.0.1:8080
```

Or without installing: `uvx stats-mcp --stdio`. Optional symbolic tool: `pip install 'stats-mcp[symbolic]'`.

From source:

```sh
git clone https://github.com/ncdlabs/stats-mcp && cd stats-mcp
python3 server.py            # HTTP on 127.0.0.1:8080 — POST /mcp, GET /healthz
python3 server.py --stdio    # newline-delimited JSON-RPC on stdio
python3 -m unittest discover -p 'test_*.py' -v
```

Or with Docker — prebuilt images are published on every push to
`main` to GitHub Packages and DockerHub:

```sh
docker pull ghcr.io/ncdlabs/stats-mcp:latest
# or: docker pull ncdlabs/stats-mcp:latest
```

Or build it yourself:

```sh
docker build -t stats-mcp .
# The container binds 0.0.0.0, so a bearer token is required:
docker run --rm -p 8080:8080 -e STATS_MCP_TOKEN=change-me stats-mcp
curl -s localhost:8080/v1/tools/evaluate -H 'Authorization: Bearer change-me' \
  -d '{"expression": "269/425*100", "digits": 1}' 
```

### Use it from an MCP client (stdio)

Most MCP clients accept a config like:

```json
{
  "mcpServers": {
    "stats": {
      "command": "uvx",
      "args": ["stats-mcp", "--stdio"]
    }
  }
}
```

### Use it over HTTP

```sh
curl -s localhost:8080/v1/tools/evaluate \
  -d '{"expression": "269/425*100", "digits": 1}'
# {"result": 63.294..., "exact": "1076/17", "formatted": "63.3"}
```

`POST /mcp` speaks MCP JSON-RPC (`initialize`, `ping`, `tools/list`,
`tools/call`); `POST /v1/tools/<name>` is plain JSON in/out for
non-MCP callers; `GET /healthz` reports liveness and the tool list.
MCP discovery defaults to 15 domain-focused tools with operation-specific
schemas and examples. Set `STATS_MCP_DISCOVERY_PROFILE=legacy` to list all
42 direct tool names instead. Existing names remain callable by MCP, REST,
and batch clients in either profile. Each discovered MCP tool includes
input/output schemas, safety annotations, usage guidance, alternatives, and
a tested example; input metadata covers kwargs-based operations that Python
signatures cannot describe.

## Tools

**Migration from 1.x:** the 2.0.0 default discovery list has changed. Existing direct tool names remain callable. For clients that discover and bind direct tool names, set `STATS_MCP_DISCOVERY_PROFILE=legacy` in their server environment. For new clients, prefer the canonical family schema and its `tool` selector. Legacy and canonical calls can be mixed in batch and REST.

The default MCP surface uses typed domain families to make discovery easier
without dropping operations. Family calls send the chosen legacy tool name
and its original fields alongside the selector, for example:

```json
{"name":"math","arguments":{"tool":"arithmetic","op":"add","a":2,"b":3}}
```

For operation-dispatched scientific tools, schema branches document common fields and permit other operation-specific fields listed in [SPEC.md](SPEC.md); the underlying dispatcher validates the complete argument shape.

HTTP `/v1/tools/<name>` and batch steps continue to accept the original direct
names; a full direct-name MCP listing is available with
`STATS_MCP_DISCOVERY_PROFILE=legacy`.

<!-- BEGIN GENERATED: tools (scripts/update_readme_tools.py) -->

_15 canonical MCP tools. This table is generated from the `CANONICAL_TOOLS` registry in `server.py` by `scripts/update_readme_tools.py` -- do not edit its rows' membership or order by hand; CI checks it is current. Descriptions are preserved across regenerations, so enrich a new tool's row here after seeding. Default MCP discovery uses these domain families; legacy callable names remain available (see compatibility list below)._

| Tool | What it does |
|---|---|
| `math` | Exact and approximate mathematics. Select `evaluate` for a safe expression, `arithmetic` for named numeric operations, `percent_ratio` for rates/percentages, `algebra` or `symbolic` for symbolic work, `advanced_math` for numerical calculus/vectors, `exact` for arbitrary precision, or `format_number` for presentation. Symbolic operations require the optional SymPy extra. |
| `association_analysis` | Assess relationships between observations or model outcomes. Select `correlation` for pairwise association and its CIs, `compare` for differences/ratios and their CIs, `regression` for OLS, `logistic_regression` for one predictor, `multivariate_logistic_regression` for several predictors, `count_regression` for count outcomes, or `mixed_effects_regression` for grouped random-intercept outcomes. |
| `time_analysis` | Analyze ordered time-series values or explicit calendar dates. Select `timeseries` for summaries/transforms/rolling/forecast basics, `timeseries_model` for deterministic AR or seasonal models, and `dates` for ISO date arithmetic. Dates and frequencies are caller-supplied; no hidden current time or resampling is used. |
| `physical_science` | Deterministic physical-science calculations in SI units. Select `physics` for classical mechanics, fluids, thermodynamics, waves, optics, circuits and electromagnetism; use `quantum_astro` for quantum relations, relativity and astronomy. |
| `measurement` | Convert physical units or perform caller-controlled currency calculations. Select `units` for conversion/dimensional analysis or `currency` for money math; exchange rates are supplied by the caller and are never fetched. |
| `signal_analysis` | Analyze or fit signals and numeric functions. Select `signal` for transforms, spectra, convolution, smoothing and filtering, or `optimization` for deterministic fitting and constrained optimization. |
| `board_analysis` | Prepare or calculate board metrics. Select `board_template` to generate a read-only SQL command, or `board_stats` to calculate reconciled counts, percentages and deltas from supplied rows/counts. Any configured board-query execution is read-only. |
| `descriptive_statistics` | Summarize observed numeric data or evaluate a named probability distribution. Select `describe` for sample summaries, or `distribution` for PMF/PDF/CDF/quantiles and distribution moments. |
| `inferential_statistics` | Use statistical inference methods. Select `hypothesis` for tests and effect sizes, `power_analysis` for power/sample size, `multiple_testing` to adjust p-values, `bayes` for posterior updates, `meta_analysis` to pool caller-supplied study estimates, or `survival` for Kaplan-Meier/log-rank/Cox analysis. |
| `evidence_metrics` | Quantify measurement uncertainty, inter-method agreement, or diagnostic classification performance. Select `uncertainty` for propagated input uncertainty, `agreement` for Bland-Altman/ICC, or `diagnostic` for sensitivity/specificity and ROC/AUC. |
| `compsci` | Computer science: Big-O growth/crossover, base conversion, bits/bytes, Shannon entropy, birthday/hash collisions, Amdahl/Gustafson, Little's law, M/M/1 queueing, latency/bandwidth/throughput, RAID, checksums/CRC32/Hamming, IP/CIDR subnets, float epsilon/ULP, graph basics, search/sort comparisons, cache AMAT, availability nines/downtime |
| `chemistry` | Formula parsing (parentheses/hydrates/charges), molar mass/composition, stoichiometry/limiting reagent/yield, molarity/dilution, pH, equilibrium, Nernst, radioactive decay |
| `plot` | Deterministic SVG line/scatter/bar/histogram/function plots plus underlying data and normalized spec |
| `unsupervised` | Deterministic PCA and k-means clustering for numeric data; no RNG or external dependencies |
| `batch` | Chained calls in one request: steps run server-side in order and arguments may reference earlier results as `{"$ref": "step_id.result"}`, so intermediates never pass through the model; `on_error` stop/continue, dependents of a failed step are skipped, never fed placeholders |

<!-- END GENERATED: tools -->

<!-- BEGIN GENERATED: legacy tool compatibility -->

<details><summary>Legacy direct-call surface (42 tools)</summary>

These existing names remain callable through `tools/call`, `/v1/tools/<name>`, and `batch`. Set `STATS_MCP_DISCOVERY_PROFILE=legacy` to list the full direct surface in MCP; the default is the canonical families above.

| Legacy tool | Canonical MCP tool | What it does |
|---|---|---|
| `evaluate` | `math` | Safe expression evaluator (AST allowlist, no `eval`): arithmetic, powers/roots, log/exp, trig/hyperbolic (rad/deg), factorial, gcd/lcm, constants, variables; exact rational result when possible |
| `arithmetic` | `math` | Named ops basic→advanced: power/root, log bases, combinatorics, gcd/lcm, prime test/factors, continued fractions, fraction↔decimal, scientific notation |
| `percent_ratio` | `math` | Percent of/change, percentage points, apply-percent, ratio simplify/scale, proportion solve, rates, markup/margin, weighted average |
| `describe` | `descriptive_statistics` | n, sum, mean, median, mode, quartiles/IQR, percentiles, variance/SD (population + sample), MAD, skewness, kurtosis, trimmed/geometric/harmonic means, CV, SEM, z-scores, IQR outliers |
| `distribution` | `descriptive_statistics` | Normal, binomial, Poisson, exponential, uniform, beta, gamma, chi-square, Student t, F — pdf/pmf, cdf, sf, quantile, mean, variance |
| `correlation` | `association_analysis` | Pearson, Spearman, Kendall tau-b, covariance; asymptotic or exact/seeded permutation p-values and Fisher-z, percentile-bootstrap, or BCa CIs for rank correlations |
| `regression` | `association_analysis` | OLS simple/polynomial/multiple: classical and optional HC3 robust SE, scaled-design condition estimate, leverage, studentized residuals, Cook's distance, t/p, R²/adj-R² and prediction intervals |
| `logistic_regression` | `association_analysis` | One-feature logistic regression with line-searched Newton fitting, convergence/separation diagnostics, and Wald or profile-likelihood coefficient and odds-ratio CIs |
| `multivariate_logistic_regression` | `association_analysis` | Multivariable binary logistic regression with Wald coefficient and odds-ratio CIs |
| `uncertainty` | `evidence_metrics` | First-order measurement uncertainty propagation through an expression; independent inputs or supplied covariance |
| `agreement` | `evidence_metrics` | Bland-Altman bias and limits of agreement, or one-way random single-measure ICC(1,1) |
| `meta_analysis` | `inferential_statistics` | Inverse-variance fixed or random-effects pooling; DerSimonian-Laird tau², Q, I², normal confidence interval, and random-effects prediction interval. Caller supplies study estimates and standard errors. |
| `diagnostic` | `evidence_metrics` | Sensitivity, specificity, PPV, NPV, accuracy and Wilson intervals from TP/FP/FN/TN; empirical ROC curve and trapezoidal AUC from binary labels and scores. |
| `count_regression` | `association_analysis` | Poisson and NB2 log-link regression for count outcomes, optional log exposure offset, incidence-rate ratios and Wald intervals. NB2 alpha is supplied by the caller and held fixed. |
| `hypothesis` | `inferential_statistics` | One/two-sample & paired t, Welch, z, proportion z, chi-square GOF & independence, one-way ANOVA, Kruskal–Wallis and Friedman with Dunn/Wilcoxon post-hoc comparisons adjusted by Holm/BH, Mann–Whitney, Wilcoxon, CIs and effect sizes |
| `power_analysis` | `inferential_statistics` | Normal-approximation power or required sample size for one/two-sample mean, paired mean, and one/two-proportion tests |
| `survival` | `inferential_statistics` | Kaplan-Meier survival curves and median with log-log Greenwood CIs, log-rank test, binary-group Cox hazard ratio |
| `multiple_testing` | `inferential_statistics` | Holm family-wise error and Benjamini-Hochberg false-discovery-rate p-value adjustments |
| `timeseries` | `time_analysis` | Deltas, percent changes, rolling mean/median/SD, EMA, CAGR, compound projection, linear & moving-average forecasts, autocorrelation, index rebasing |
| `bayes` | `inferential_statistics` | Bayes theorem, posterior-odds updating, Beta-binomial posterior + credible interval + predictive, Bayes factor, naive Bayes (categorical + Gaussian) |
| `algebra` | `math` | Polynomial simplify/factor/solve (exact rational + numeric), linear systems, determinant/inverse/rank, matrix multiply, compose, derivative/integral, rational-expression simplification |
| `dates` | `time_analysis` | Strict-ISO date/datetime diff & add (month-end clamp), business days with holidays, age, weekday, duration breakdown — reference dates are inputs, never "now"; fixed offsets only, no named zones/DST |
| `units` | `measurement` | Conversion across length, mass, volume, area, speed, time, data (SI vs IEC), energy, pressure, temperature; plus dimensional analysis — `dimension`/`dimensional_check`/`quantity` parse compound units (`kg*m/s^2`, `N`, `kWh`), do quantity arithmetic, and refuse mismatched dimensions on add/sub/compare |
| `currency` | `measurement` | Conversion at a caller-supplied rate (echoed with source/date, never fetched), formatting with ISO minor units, exact-cent bill splitting with tip/tax, compound growth, loan payment, NPV, IRR |
| `compare` | `association_analysis` | Absolute/relative/symmetric differences, ratio & fold change; Wilson & Clopper–Pearson proportion CIs; odds/risk ratios with CIs + Fisher exact; risk difference with NNT/NNH; Poisson rate CI; Fisher-z correlation CI; mean-difference CI; Theil–Sen & weighted regression |
| `physics` | `physical_science` | General physics (SI, op selects equation): kinematics/SUVAT, projectile, dynamics/friction/incline, energy/work/power, momentum/collisions, rotation/inertia/rolling, gravitation/orbits/escape, fluids (hydrostatic/buoyancy/Bernoulli/Poiseuille), SHM, thermo (ideal gas, Carnot, adiabatic), waves/Doppler/standing waves, optics (Snell, lens/mirror, diffraction), electricity/magnetism, AC circuits/resonance |
| `quantum_astro` | `physical_science` | Quantum basics (photon E=hf, de Broglie, uncertainty, Bohr/Rydberg, blackbody/Wien/Stefan-Boltzmann, photoelectric, Compton), relativity (gamma, dilation/contraction, E²=(pc)²+(mc²)², velocity addition, Doppler), astronomy (Kepler, vis-viva, magnitudes/distance modulus, parallax, Hubble, Schwarzschild, Roche/Hill, synodic, angular size, stellar L/R/T); CODATA/IAU constants labelled |
| `advanced_math` | `math` | Numeric calculus on expressions (derivative, adaptive-Simpson integral, root-finding, extrema, limits, Taylor, series, ODE RK4 — approximations labelled with method/error), vectors, complex numbers, triangle/geometry/trig, eigenvalues, least squares, interpolation |
| `compsci` | `compsci` | Computer science: Big-O growth/crossover, base conversion, bits/bytes, Shannon entropy, birthday/hash collisions, Amdahl/Gustafson, Little's law, M/M/1 queueing, latency/bandwidth/throughput, RAID, checksums/CRC32/Hamming, IP/CIDR subnets, float epsilon/ULP, graph basics, search/sort comparisons, cache AMAT, availability nines/downtime |
| `exact` | `math` | Exact Decimal/Fraction arithmetic, bigint factorial/combinatorics/modular/CRT, deterministic primality/factorization, arbitrary-precision evaluation, simplified radicals |
| `chemistry` | `chemistry` | Formula parsing (parentheses/hydrates/charges), molar mass/composition, stoichiometry/limiting reagent/yield, molarity/dilution, pH, equilibrium, Nernst, radioactive decay |
| `signal` | `signal_analysis` | DFT/FFT, windows, PSD, convolution/correlation, smoothing, peak detection, FIR filtering/design |
| `optimization` | `signal_analysis` | Nelder-Mead, bounded/gradient optimization, nonlinear least squares, linear programming, convergence diagnostics |
| `plot` | `plot` | Deterministic SVG line/scatter/bar/histogram/function plots plus underlying data and normalized spec |
| `symbolic` | `math` | Optional SymPy extra: simplify/expand/factor/solve/differentiate/integrate/limit/series/substitute/apart/together/cancel/trigsimp/roots/summation/product/dsolve (exact ODEs with initial conditions)/LaTeX; AST allowlist (never eval/sympify), isolated timeout, honest unavailable without `requirements-symbolic.txt` |
| `board_template` | `board_analysis` | Deterministic SQL templates for a task-board table (`tasks`: status/assignee/project/created_at) plus the exact command for your own read-only board-query tool |
| `board_stats` | `board_analysis` | Verbatim board counts/percents/deltas from caller-supplied counts or rows; stage sums are checked against the total — a mismatch is an error, never adjusted |
| `unsupervised` | `unsupervised` | Deterministic PCA and k-means clustering for numeric data; no RNG or external dependencies |
| `timeseries_model` | `time_analysis` | Deterministic autoregressive and seasonal decomposition/forecast models; input order is chronological |
| `mixed_effects_regression` | `association_analysis` | Random-intercept Gaussian linear mixed-effects regression by group; deterministic ML/REML fit and explicit diagnostics |
| `format_number` | `math` | Deterministic formatting: digits, rounding mode, thousands separators, percent |
| `batch` | `batch` | Chained calls in one request: steps run server-side in order and arguments may reference earlier results as `{"$ref": "step_id.result"}`, so intermediates never pass through the model; `on_error` stop/continue, dependents of a failed step are skipped, never fed placeholders |

</details>

<!-- END GENERATED: legacy tool compatibility -->

Every tool's `tools/list` description ends with a worked `Example:`
call; the examples are executed by the test suite, so they cannot
silently rot.

Conventions: quantiles are type-7 linear interpolation; sample
variance/SD use n−1 and are labelled; small-sample Mann–Whitney and
Wilcoxon use exact permutations when within the cap, otherwise a labelled
normal approximation. Rank-correlation permutation tests enumerate all
orders through n=8, then use seeded Monte Carlo with a plus-one correction;
results report resample count, seed, work units, and the work limit. Bootstrap
CIs report requested, valid, and invalid resample counts and support percentile
or BCa via `ci_method`; resampling is capped at five million work units.
Inputs must be finite; missing/non-finite values are rejected. Constant inputs,
insufficient samples, all-tied ranks, and singular designs return explicit
errors. Spearman uses midranks for ties; Kendall uses tau-b and tie-corrected
asymptotic variance. Logistic `ci_method="profile"` computes profile
likelihood intervals for both coefficients; Wald remains the default. OLS
reports a column-scaled infinity-norm condition estimate and per-row leverage,
studentized residual, and Cook's distance diagnostics. Kruskal–Wallis post-hoc
tests use Dunn's rank comparison; Friedman post-hoc tests use paired Wilcoxon,
with all pairwise p-values adjusted by Holm or Benjamini–Hochberg. Linear HC3
tests use a t reference with residual degrees of freedom. Logistic Wald
intervals use a normal approximation; profile intervals use a likelihood-ratio
cutoff from a chi-square distribution with one degree of freedom.
Every approximation is labelled in the result.

## Examples

```jsonc
// Percent, exact and formatted — copy "63.3", don't recompute it
// POST /v1/tools/evaluate
{"expression": "269/425*100", "digits": 1}
// -> {"result": 63.294..., "exact": "1076/17", "formatted": "63.3"}

// Board report numbers that must reconcile
// POST /v1/tools/board_stats
{"counts": {"done": 269, "open": 156}, "total": 425}
// -> {"formatted": "done: 269 (63.3%)\nopen: 156 (36.7%)\nTotal: 425", ...}
//    errors if stages don't sum to total

// Bayes: base rates done right (posterior 1/6, not 99%)
// POST /v1/tools/bayes
{"op": "theorem", "prior": 0.01, "sensitivity": 0.99, "specificity": 0.95}

// Algebra
// POST /v1/tools/algebra
{"op": "factor", "p": "x^2-5x+6"}   // -> "(x - 2) * (x - 3)"

// Dates: explicit inputs only, no hidden "today"
// POST /v1/tools/dates
{"op": "business_days", "a": "2026-12-24", "b": "2026-12-31",
 "holidays": ["2026-12-25"]}
// -> {"business_days": 4, "formatted": "4 business days", ...}

// Units
// POST /v1/tools/units
{"op": "convert", "value": 1, "from_unit": "mi", "to_unit": "km", "digits": 6}
// -> {"result": 1.609344, "formatted": "1.000000 mi = 1.609344 km"}

// Currency: you supply the rate; the server never fetches one
// POST /v1/tools/currency
{"op": "convert", "amount": 100, "rate": 0.92,
 "from_code": "USD", "to_code": "EUR"}
// -> {"result": 92.0, "exact": "92.00", "formatted": "€92.00 EUR"}

// Batch: chain server-side, intermediates never pass through the model
// POST /v1/tools/batch
{"steps": [
  {"id": "d", "tool": "describe", "arguments": {"values": [1, 2, 3, 4]}},
  {"id": "p", "tool": "percent_ratio",
   "arguments": {"op": "percent_of", "a": {"$ref": "d.mean"}, "b": 10}}]}
// -> both results + formatted lines; on_error: "stop" (default) | "continue"

// Dimensional analysis: units that check themselves
// POST /v1/tools/units
{"op": "quantity", "operation": "mul",
 "a": {"value": 2, "unit": "kg"}, "b": {"value": 3, "unit": "m/s^2"},
 "to_unit": "N"}   // -> "2.0 kg * 3.0 m/s^2 = 6.0 N"; m + s is an error

// Compare: every flavour of "how different", in one call
// POST /v1/tools/compare
{"op": "diff", "a": 80, "b": 100, "digits": 1}
// -> difference 20, relative +25.0%, symmetric 22.2%, ratio/fold 1.25

// Measurement uncertainty: first-order propagation, independent inputs
// POST /v1/tools/uncertainty
{"expression": "x*y", "values": {"x": 2, "y": 3},
 "uncertainties": {"x": 0.1, "y": 0.2}}
// -> result 6, standard uncertainty 0.5

// Method agreement: paired bias and limits of agreement
// POST /v1/tools/agreement
{"op": "bland_altman", "a": [1, 2, 3, 4], "b": [1.1, 2.1, 2.9, 4.2]}

// Multiple predictors in binary logistic regression
// POST /v1/tools/multivariate_logistic_regression
{"x": [[0,0],[0,1],[0,2],[1,0],[1,1],[1,2],[2,0],[2,1],[2,2]],
 "y": [0,0,0,0,0,1,1,0,1]}
```

## Configuration

| Env var | Default | Meaning |
|---|---|---|
| `PORT` | `8080` | HTTP listen port |
| `STATS_MCP_HOST` | `127.0.0.1` | HTTP listen address. A non-loopback bind requires auth (below) or explicit `STATS_MCP_ALLOW_UNAUTHENTICATED=1` |
| `STATS_MCP_TOKEN` | unset | Single bearer token; every POST needs `Authorization: Bearer <token>` |
| `STATS_MCP_TOKENS_FILE` | unset | Path to JSON `{client_name: {"token": "..."}}` for per-client bearer tokens (constant-time compare) |
| `STATS_MCP_ALLOW_UNAUTHENTICATED` | `0` | Explicit opt-out: allow a non-loopback bind with no token (trusted proxy/network only) |
| `STATS_MCP_BOARDS` | `default` | Comma-separated allowlist of board names for the board tools |
| `STATS_MCP_DISCOVERY_PROFILE` | `canonical` | `canonical` lists 15 canonical discovery tools; `legacy` lists the full direct-call surface |
| `BOARD_QUERY_CMD` | `board-query` | Command name printed in `board_template` output |
| `STATS_MCP_TIMEOUT_SEC` | `35` | Per-tool worker-process timeout; timed-out workers are killed |
| `STATS_MCP_CONCURRENCY` | `8` | Max concurrent tool workers (1–64; invalid values fail startup with a clear error) |
| `STATS_MCP_HTTP_CONCURRENCY` | `32` | Max concurrent HTTP connections; excess gets `503` |
| `STATS_MCP_READ_TIMEOUT_SEC` | `10` | Deadline for reading a request body; slow/incomplete bodies get `408` |
| `STATS_MCP_MEMORY_MB` | `512` | Per-worker address-space cap |
| `BOARD_QUERY_BIN` | unset (no execution) | If set, `board_stats` may execute this binary (argv only, no shell, 5s timeout) to fetch board rows. It must be your own read-only query tool accepting `--json --board <board> "<sql>"` and printing JSON rows. This server never holds database credentials. |

**Security:** HTTP binds loopback by default, and a non-loopback
bind refuses to start without a bearer token unless you explicitly
set `STATS_MCP_ALLOW_UNAUTHENTICATED=1`. Invalid configuration
(port, concurrency, timeouts, token file) fails fast at startup
with a clear error. Board execution is
off unless you explicitly configure `BOARD_QUERY_BIN`. See
[SECURITY.md](SECURITY.md).

## Why deterministic?

Agent reports full of hand-computed percentages, deltas, and totals
are wrong in ways nobody catches, because the prose sounds confident.
stats-mcp removes the arithmetic from the model entirely: the number
in the report is the number the tool returned, re-runnable by anyone
with the same inputs. The bundled [skill](skill/SKILL.md) encodes
the discipline: call the tool, copy verbatim, sums must reconcile,
stale is labelled never zero, rates/reference dates are inputs not
inventions, and a missing function is surfaced — never silently
hand-computed.

## Development

```sh
python3 -m unittest discover -p 'test_*.py' -v   # 615 known-value tests
python3 -m unittest -v test_github_release # offline release-helper regressions
# Optional release audit (install jsonschema in a development-only virtual environment)
python3 scripts/audit_tool_schemas.py
```

For a new PyPI version, the release workflow verifies successful public CI for
the exact source SHA before publishing or accepting an existing GitHub release.
When the version is already on PyPI, the no-op path instead requires the stable
release tag to resolve to source whose `pyproject.toml` declares that same
version; this check is read-only and never retags an existing release.

Tests pin special functions and statistics against independently
known values; add a known-value test with any new tool or op. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Missing a feature?

This is open source — fork it and send a pull request if you'd like.
If you'd rather not, email
[help@ncdlabs.com](mailto:help@ncdlabs.com) with the feature or
function you'd like added.

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
