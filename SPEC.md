# Deterministic Science & Math MCP — spec

Purpose: LLM agents never do arithmetic/statistics in-head. Numbers
come from this tool and are copied verbatim into reports. No
third-party code.

## Principles

- **Deterministic:** same input → same output, byte for byte. No RNG,
  no clock, no network in the compute core. Rounding only where the
  caller asks (`digits`, `rounding`: half_even default / half_up /
  down / up), applied once at formatting, never mid-computation.
- **Stdlib only** (Python 3.11+): `math`, `statistics`, `fractions`,
  `decimal`. No supply chain. Special functions (incomplete beta/gamma)
  implemented here and pinned by tests against known values.
- **Exact where exact exists:** rational arithmetic and polynomial
  algebra use `Fraction`; results carry both exact string and float.
- **Verbatim surface:** every tool returns structured fields plus a
  `formatted` string. Agents copy `formatted`/fields exactly; if a
  needed number is not in the output, call again — never derive it.
- **Fail loud:** invalid input, division by zero, non-finite values,
  oversized arrays (>10,000), and singular systems are errors with a
  reason, never a guessed number.
- **No credentials in the server.** Optional per-client bearer tokens
  come from a file the operator mounts; board data arrives as
  caller-supplied counts/rows unless the operator explicitly
  configures a read-only board-query binary.

## Transports

- HTTP: `POST /mcp` (JSON-RPC), `GET /healthz`, `POST /v1/tools/<name>`.
  Binds `127.0.0.1` by default; a non-loopback bind requires bearer
  auth (`STATS_MCP_TOKEN` or `STATS_MCP_TOKENS_FILE` JSON
  `{client: {"token": ...}}`) or explicit
  `STATS_MCP_ALLOW_UNAUTHENTICATED=1`. Request bodies have a read
  deadline, connections and tool workers are concurrency-bounded,
  invalid client requests get 4xx (never 500), and invalid operator
  configuration fails startup cleanly. Tool workers are spawned
  (not forked) for portability and thread safety.
- Stdio: `server.py --stdio`, newline JSON-RPC, for local MCP clients.

## Tools

Meta-analysis accepts study-level estimates and standard errors, pools by
inverse variance, and labels random-effects results as DerSimonian-Laird.
Its confidence and prediction intervals use normal critical values; it does
not apply a Hartung-Knapp small-sample adjustment. Diagnostic table intervals
are Wilson intervals; ROC AUC is empirical trapezoidal area with tied scores
sharing a threshold. Count regression uses Poisson or NB2 IRLS with a log link;
NB2 dispersion alpha is caller supplied and fixed, and coefficient intervals
are Wald intervals. All three tools require caller-provided observations and
make no external data requests.

| Tool | Covers |
|---|---|
| `evaluate` | Safe expression evaluator (AST allowlist, no eval): + − × ÷ mod pow roots, log/exp, trig/hyperbolic (rad/deg), factorial, gcd/lcm, floor/ceil/abs, constants pi/e/tau, variables |
| `arithmetic` | Named ops incl. advanced: power/root, log bases, combinatorics (nCr/nPr), gcd/lcm, prime test/factors, continued fraction, fraction↔decimal, scientific notation |
| `percent_ratio` | percent of, percent change, percentage points, ratio simplify/scale, proportion solve, rates (per-unit), markup/margin, weighted average |
| `describe` | n, sum, mean, median, mode, min/max/range, quartiles/IQR, percentiles, variance/SD (pop+sample), MAD, skewness, kurtosis, trimmed mean, geometric/harmonic mean, CV, SEM, z-scores, outliers (IQR rule) |
| `distribution` | normal, binomial, Poisson, exponential, uniform, beta, gamma, chi-square, Student t, F: pdf/pmf, cdf, sf, quantile where defined; mean/variance |
| `correlation` | Pearson, Spearman, Kendall tau-b, covariance, point-biserial via Pearson on 0/1; rank p-values via asymptotic or exact/permutation inference, Fisher-z, percentile-bootstrap or BCa CIs; resample count and seed reported |
| `regression` | Simple + multiple linear (OLS, classical SE and optional HC3 sandwich SE, scaled-design condition estimate, leverage, studentized residuals, Cook's distance, t/p, R²/adj-R², residuals, prediction + PI), polynomial fit, logistic (1-feature, line-searched Newton, Wald or profile-likelihood coefficient and odds-ratio CIs, convergence/separation metadata) |
| `multivariate_logistic_regression` | Binary logistic regression with 2–20 predictors, line-searched Newton fitting, Wald coefficient/odds-ratio CIs and optional prediction probability |
| `uncertainty` | First-order Taylor propagation of standard input uncertainties through a safe expression, with independent inputs or an explicit covariance matrix; numerical gradients are labelled |
| `agreement` | Bland-Altman bias and limits of agreement with confidence intervals, or balanced one-way random single-measure ICC(1,1) with F-based interval |
| `hypothesis` | One/two-sample & paired t, Welch, z-test, proportion z (1/2 sample), chi-square goodness-of-fit & independence, one-way ANOVA, Kruskal-Wallis with Dunn post-hoc and Friedman with paired Wilcoxon post-hoc (Holm or BH adjusted), Mann-Whitney U and Wilcoxon signed-rank, confidence intervals, Cohen's d / Hedges g, confidence-interval precision sample size |
| `power_analysis` | Normal-approximation power or required sample size for one-sample means, two-sample means, paired means, one proportion, and two proportions; two-sample n is per group |
| `survival` | Kaplan-Meier curve/median with log-log Greenwood CIs, Mantel-Cox log-rank test, and binary-group Cox proportional-hazards model (Breslow ties) |
| `multiple_testing` | Holm step-down family-wise error and Benjamini-Hochberg false-discovery-rate adjusted p-values; BH assumptions are returned in the method note |
| `timeseries` | Deltas, percent changes, rolling mean/median/SD, EMA, CAGR, compound growth projection, linear-trend forecast, moving-average forecast, autocorrelation (lag k), index rebasing |
| `bayes` | Bayes theorem (prior/sensitivity/specificity or likelihoods), posterior odds update (sequential evidence), Beta-binomial posterior + credible interval + predictive, naive Bayes (categorical + Gaussian) train/predict in one call, Bayes factor from marginal likelihoods |
| `algebra` | Polynomial expand/simplify/add/sub/mul/div, factor (rational roots, quadratics, difference of squares/cubes, grouping-free), solve linear/quadratic/cubic/polynomial (exact rational + numeric), linear systems (solve, determinant, inverse, rank), function evaluate/compose, derivative & integral (polynomial exact; numeric derivative/Simpson for expressions), simplify rational expressions (cancel common polynomial factor) |
| `dates` | Strict ISO date/datetime diff/add (month-end clamp), business days (a, b] with holidays, add_business_days, age, weekday, duration; fixed offsets only, no named zones/DST, no hidden today/now |
| `units` | Conversion: length/mass/volume/area/speed/time/data (SI vs IEC)/energy/pressure exact-definition factors; temperature affine via Kelvin, below absolute zero = error |
| `currency` | Convert at caller-supplied rate only (as_of/source echoed), format with ISO minor units, exact-cent split (tip+tax on subtotal), compound, loan, NPV, IRR (one root; multiple-root note) |
| `compare` | Diff (absolute/relative/symmetric/ratio/fold/log2-fold), proportion CI Wilson + Clopper-Pearson exact, odds/risk ratio + log CI + Fisher exact, risk difference and NNT/NNH with interval behavior labelled, Poisson rate CI (Garwood), Fisher-z correlation CI, mean-diff CI, Theil-Sen, weighted regression; approximations labelled |
| `physics` | General physics (SI, op selects equation): kinematics/SUVAT, projectile, dynamics/friction/incline, energy/work/power, momentum/collisions, rotation/inertia/rolling, gravitation/orbits/escape, fluids (hydrostatic/buoyancy/Bernoulli/Poiseuille), SHM, thermo (ideal gas, Carnot, adiabatic), waves/Doppler/standing waves, optics (Snell, lens/mirror, diffraction), electricity/magnetism, AC circuits/resonance |
| `quantum_astro` | Quantum basics (photon E=hf, de Broglie, uncertainty, Bohr/Rydberg, blackbody/Wien/Stefan-Boltzmann, photoelectric, Compton), relativity (gamma, dilation/contraction, E²=(pc)²+(mc²)², velocity addition, Doppler), astronomy (Kepler, vis-viva, magnitudes/distance modulus, parallax, Hubble, Schwarzschild, Roche/Hill, synodic, angular size, stellar L/R/T); CODATA/IAU constants labelled |
| `advanced_math` | Numeric calculus on expressions (derivative, adaptive-Simpson integral, root-finding, extrema, limits, Taylor, series, ODE RK4 — approximations labelled with method/error), vectors, complex numbers, triangle/geometry/trig, eigenvalues, least squares, interpolation |
| `compsci` | Computer science: Big-O growth/crossover, base conversion, bits/bytes, Shannon entropy, birthday/hash collisions, Amdahl/Gustafson, Little's law, M/M/1 queueing, latency/bandwidth/throughput, RAID, checksums/CRC32/Hamming, IP/CIDR subnets, float epsilon/ULP, graph basics, search/sort comparisons, cache AMAT, availability nines/downtime |
| `exact` | Exact Decimal/Fraction arithmetic, bigint factorial/combinatorics/modular/CRT, deterministic primality/factorization, arbitrary-precision evaluation, simplified radicals |
| `chemistry` | Formula parsing (parentheses/hydrates/charges), molar mass/composition, stoichiometry/limiting reagent/yield, molarity/dilution, pH, equilibrium, Nernst, radioactive decay |
| `signal` | DFT/FFT, windows, PSD, convolution/correlation, smoothing, peak detection, FIR filtering/design |
| `optimization` | Nelder-Mead, bounded/gradient optimization, nonlinear least squares, linear programming, convergence diagnostics |
| `plot` | Deterministic SVG line/scatter/bar/histogram/function plots plus underlying data and normalized spec |
| `symbolic` | Optional SymPy extra: simplify/expand/factor/solve/differentiate/integrate/limit/series/substitute/LaTeX; AST allowlist (never eval/sympify), isolated timeout, honest unavailable without `requirements-symbolic.txt` |
| `board_template` | Deterministic board-stat SQL templates for a read-only board-query tool (counts by status/assignee/project, done/open, decisions by owner, aging) + the exact command to run |
| `board_stats` | From counts/rows supplied by the caller (or executed via `BOARD_QUERY_BIN` when configured): totals, stage sums checked against total, percents, yesterday delta — formatted verbatim for stakeholder reports. Sum mismatch = error, never silently adjusted |
| `format_number` | Deterministic formatting: digits, rounding mode, thousands separators, percent, currency-agnostic |

## Board templates

The operator's read-only board-query tool stays the only SQL path
(SELECT-only wrapper + read-only role). This MCP never holds DB
credentials. `board_template` emits the SQL + command
(`BOARD_QUERY_CMD`, default `board-query`); `board_stats` either
takes the resulting rows/counts as input, or — only if
`BOARD_QUERY_BIN` is set in the server env — executes that exact
binary (argv, no shell, allowlisted board names from
`STATS_MCP_BOARDS`, 5s timeout) and computes from its JSON.
Default: no execution.

## Skill

`skill/SKILL.md`: numbers come from the tool, copy verbatim, never
arithmetic in head, sums must reconcile or escalate, stale source is
labelled never zero/guessed.

## Non-goals

Engineering design/code-compliance calculations are excluded.

MCMC, multivariate
distributions, live FX rates or named time zones (rates and
reference dates are caller inputs by design).
