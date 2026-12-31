#!/usr/bin/env python3
"""Deterministic math/statistics MCP server.

Transports: HTTP POST /mcp (JSON-RPC), POST /v1/tools/<name>,
GET /healthz; or --stdio newline JSON-RPC.

HTTP binds 127.0.0.1 by default. Binding a non-loopback address
requires bearer auth (STATS_MCP_TOKEN or STATS_MCP_TOKENS_FILE JSON
{client_name: {"token": "..."}}) unless the operator explicitly sets
STATS_MCP_ALLOW_UNAUTHENTICATED=1. Invalid configuration fails fast
at startup with a clear error, never a traceback or a silent default.
"""
import hmac
import ipaddress
import json
import math
import multiprocessing
import os
import queue as queue_mod
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

try:
    import resource  # Unix only; memory cap is best-effort elsewhere
except ImportError:  # pragma: no cover - Windows
    resource = None

VERSION = "2.0.0"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import algebra as algebra_mod  # noqa: E402
import board as board_mod  # noqa: E402
import compare as compare_mod  # noqa: E402
import core  # noqa: E402
import dates as dates_mod  # noqa: E402
import units as units_mod  # noqa: E402
import advanced as advanced_mod  # noqa: E402
import compsci as compsci_mod  # noqa: E402
import physics as physics_mod  # noqa: E402
import physics_em as physics_em_mod  # noqa: E402
import quantum_astro as quantum_astro_mod  # noqa: E402
import exact as exact_mod  # noqa: E402
import chemistry as chemistry_mod  # noqa: E402
import signal_opt as signal_opt_mod  # noqa: E402
import plotting as plotting_mod  # noqa: E402
import symbolic as symbolic_mod  # noqa: E402
import batch as batch_mod  # noqa: E402
import power as power_mod  # noqa: E402
import survival as survival_mod  # noqa: E402
import multiple_testing as multiple_testing_mod  # noqa: E402
import uncertainty as uncertainty_mod  # noqa: E402
import multivariate as multivariate_mod  # noqa: E402
import agreement as agreement_mod  # noqa: E402
import count_regression as count_regression_mod  # noqa: E402
import diagnostic as diagnostic_mod  # noqa: E402
import meta_analysis as meta_analysis_mod  # noqa: E402
from tool_metadata import (TOOL_METADATA, build_schema, validate_metadata, CANONICAL_OPERATION_ENUMS)  # noqa: E402
import unsupervised as unsupervised_mod  # noqa: E402
import timeseries_models as timeseries_models_mod  # noqa: E402
import mixed_effects as mixed_effects_mod  # noqa: E402


def _physics(op, digits=None, rounding="half_even", **kw):
    """General physics: mechanics/energy/momentum/rotation/gravitation/
    fluids/SHM plus thermo/waves/optics/electricity/magnetism/circuits.
    SI units; op selects the equation (see README)."""
    try:
        return physics_mod.physics(op, digits=digits, rounding=rounding, **kw)
    except core.StatsError as exc:
        if "unknown" not in str(exc):
            raise
    return physics_em_mod.physics_em(op, digits=digits, rounding=rounding, **kw)

def _dispatch_direct(name, arguments):
    if name not in TOOLS:
        raise core.StatsError(f"unknown tool {name!r}; tools: "
                              f"{sorted(TOOLS)}")
    try:
        return TOOLS[name][0](**arguments)
    except TypeError as exc:  # bad argument shape is a step error
        raise core.StatsError(str(exc)) from None


def _batch(steps, on_error="stop"):
    """Chained calls with $ref substitution between steps."""
    return batch_mod.run_batch(steps, _dispatch_direct, on_error=on_error)


TOOLS = {
    "evaluate": (core.evaluate, "Safe expression evaluator: arithmetic, "
                 "powers/roots, log/exp, trig, factorial, gcd/lcm, constants, variables"),
    "arithmetic": (core.arithmetic, "Named arithmetic basic→advanced: "
                   "add..power/root/log_base, comb/perm, prime test/factors, fractions"),
    "percent_ratio": (core.percent_ratio, "Percent of/change/points, ratio "
                      "simplify, proportion, rates, markup/margin, weighted average"),
    "describe": (core.describe, "Descriptive statistics for a number list"),
    "distribution": (core.distribution, "normal/binomial/poisson/exponential/"
                     "uniform/beta/gamma/chi_square/t/f pdf|cdf|sf|quantile|mean|variance"),
    "correlation": (core.correlation,
                    "Pearson/Spearman/Kendall; exact/seeded permutation tests and Fisher-z, percentile, or BCa rank CIs"),
    "regression": (core.regression, "OLS simple/polynomial/multiple regression "
                   "with classical/HC3 SE, conditioning and influence diagnostics, t/p/R² and prediction intervals"),
    "logistic_regression": (core.logistic_regression,
                            "1-feature logistic regression with Wald or profile-likelihood coefficient and odds-ratio CIs"),
    "multivariate_logistic_regression": (multivariate_mod.logistic_regression,
                            "Multivariable binary logistic regression with Wald coefficient and odds-ratio CIs"),
    "uncertainty": (uncertainty_mod.propagate,
                    "First-order measurement uncertainty propagation through an expression; independent inputs or supplied covariance"),
    "agreement": (agreement_mod.agreement,
                  "Bland-Altman bias and limits of agreement, or one-way random single-measure ICC(1,1)"),
    "meta_analysis": (meta_analysis_mod.meta_analysis,
                      "Inverse-variance fixed/random-effects pooling, Q, I-squared, DerSimonian-Laird tau-squared, and prediction interval"),
    "diagnostic": (diagnostic_mod.diagnostic,
                   "Diagnostic 2x2 table metrics with Wilson intervals, or empirical ROC curve and AUC from scores"),
    "count_regression": (count_regression_mod.count_regression,
                         "Poisson or NB2 log-link count regression with exposure offset, incidence-rate ratios and Wald intervals"),
    "hypothesis": (core.hypothesis, "t/z/proportion/chi-square/ANOVA/"
                   "Kruskal-Wallis/Friedman with adjusted post-hoc tests, Mann-Whitney/Wilcoxon, CIs and effect sizes"),
    "power_analysis": (power_mod.power_analysis,
                       "Normal-approximation power and required sample size for mean and proportion tests"),
    "survival": (survival_mod.survival,
                 "Kaplan-Meier, log-rank, and binary-group Cox proportional hazards"),
    "multiple_testing": (multiple_testing_mod.multiple_testing,
                         "Holm and Benjamini-Hochberg p-value adjustment"),
    "timeseries": (core.timeseries, "Deltas, % changes, rolling stats, EMA, "
                   "CAGR, forecasts, autocorrelation, index rebasing"),
    "bayes": (core.bayes, "Bayes theorem, posterior odds, Beta-binomial, "
              "Bayes factor, naive Bayes"),
    "algebra": (algebra_mod.algebra, "Polynomial simplify/factor/solve, "
                "systems, determinant/inverse/rank, compose, derivative/integral"),
    "dates": (dates_mod.dates, "ISO date/datetime diff/add, business days "
              "with holidays, age, weekday, duration; no hidden today/now"),
    "units": (units_mod.units, "Unit conversion plus dimensional "
              "analysis: dimension/dimensional_check/quantity ops parse "
              "compound units (kg*m/s^2, N, kWh), refuse mismatched "
              "dimensions on add/sub/compare"),
    "currency": (units_mod.currency, "Currency convert at caller-supplied "
                 "rate (never fetched), format, exact-cent split, compound, "
                 "loan, NPV, IRR"),
    "compare": (compare_mod.compare, "Diffs/ratio/fold change, proportion/"
                "odds/risk/rate/correlation CIs, Fisher exact, Theil-Sen and "
                "weighted regression"),
    "physics": (_physics, "General physics equations (SI): kinematics/projectile, "
                "dynamics, energy/momentum/collisions, rotation, gravitation/orbits, "
                "fluids, SHM, thermo, waves, optics, electricity/magnetism, AC circuits"),
    "quantum_astro": (quantum_astro_mod.quantum_astro,
                      "Quantum basics (photon, de Broglie, uncertainty, Bohr, blackbody, "
                      "photoelectric, Compton), relativity, astronomy (Kepler, magnitudes, "
                      "parallax, Hubble, Schwarzschild, Roche/Hill); CODATA constants"),
    "advanced_math": (advanced_mod.advanced_math,
                      "Numeric calculus (derivative/integral/root/extrema/limit/Taylor/"
                      "series/ODE RK4 on expressions), vectors, complex, geometry/trig, "
                      "eigenvalues, interpolation; approximations labelled with error"),
    "compsci": (compsci_mod.compsci,
                "Computer science: Big-O, bases/bits, Shannon entropy, hash collisions, "
                "Amdahl, Little's law, M/M/1, latency/bandwidth, RAID, CRC/Hamming, "
                "CIDR subnets, float epsilon/ULP, graphs, cache AMAT, availability"),
    "exact": (exact_mod.exact, "Exact arithmetic: Decimal/Fraction, bigint combinatorics/modular, primality/factorization, arbitrary-precision evaluation, radicals"),
    "chemistry": (chemistry_mod.chemistry, "Chemistry: formula/molar mass/composition, stoichiometry, molarity/dilution, pH, equilibrium, Nernst, decay"),
    "signal": (signal_opt_mod.signal, "Signal processing: DFT/FFT, windows, PSD, convolution/correlation, smoothing, peaks, FIR"),
    "optimization": (signal_opt_mod.optimization, "Optimization/fitting: Nelder-Mead, bounded/gradient, nonlinear least squares, linear programming"),
    "plot": (plotting_mod.plot, "Deterministic SVG line/scatter/bar/histogram/function plots with underlying data and spec"),
    "symbolic": (symbolic_mod.symbolic_math, "Optional SymPy symbolic math (simplify/factor/solve/diff/integrate/limit/series/apart/roots/summation/product/dsolve ODE/LaTeX); honest unavailable without extra, AST allowlist, isolated timeout"),
    "board_template": (board_mod.board_template,
                       "Board-stat SQL template + exact board-query command"),
    "board_stats": (board_mod.board_stats,
                    "Verbatim board counts/percents/deltas; sums must reconcile"),
    "unsupervised": (unsupervised_mod.unsupervised,
                     "Deterministic PCA and k-means clustering for numeric data; no RNG or external dependencies"),
    "timeseries_model": (timeseries_models_mod.timeseries_model,
                         "Deterministic autoregressive and seasonal decomposition/forecast models; input order is chronological"),
    "mixed_effects_regression": (mixed_effects_mod.mixed_effects_regression,
                                  "Random-intercept Gaussian linear mixed-effects regression by group; deterministic ML/REML fit and explicit diagnostics"),
    "format_number": (lambda value, digits=2, rounding="half_even",
                      thousands=False, percent=False: {
                          "result": core.fmt(core.num(value), digits, rounding,
                                             thousands, percent),
                          "formatted": core.fmt(core.num(value), digits,
                                                rounding, thousands, percent)},
                      "Deterministic number formatting"),
    "batch": (_batch, "Chained tool calls in one request: steps run "
              "server-side in order, arguments may reference earlier "
              "results as {\"$ref\": \"step_id.result\"} so intermediates "
              "never pass through the model; on_error stop|continue"),
}

# The direct registry preserves every legacy callable name for REST,
# MCP tools/call and batch. MCP discovery defaults to domain families with
# discriminated, operation-specific schemas; STATS_MCP_DISCOVERY_PROFILE=legacy
# exposes the direct names for clients that need the original surface.
LEGACY_TOOLS = dict(TOOLS)
TOOL_FAMILIES = {
    "math": ("evaluate", "arithmetic", "percent_ratio", "algebra",
             "advanced_math", "exact", "symbolic", "format_number"),
    "association_analysis": ("correlation", "regression", "logistic_regression",
                             "multivariate_logistic_regression", "count_regression",
                             "mixed_effects_regression", "compare"),
    "time_analysis": ("timeseries", "dates", "timeseries_model"),
    "physical_science": ("physics", "quantum_astro"),
    "measurement": ("units", "currency"),
    "signal_analysis": ("signal", "optimization"),
    "board_analysis": ("board_template", "board_stats"),
    "descriptive_statistics": ("describe", "distribution"),
    "inferential_statistics": ("hypothesis", "power_analysis",
                                "multiple_testing", "bayes", "meta_analysis",
                                "survival"),
    "evidence_metrics": ("diagnostic", "agreement", "uncertainty"),
}
for _family, _members in TOOL_FAMILIES.items():
    TOOL_METADATA[_family]["properties"]["tool"]["enum"] = list(_members)
TOOL_METADATA["board_analysis"]["annotations"]["openWorldHint"] = True

def _family_dispatch(allowed, tool, arguments=None, **flat_arguments):
    if not isinstance(tool, str) or tool not in allowed:
        raise core.StatsError(f"tool must be one of {list(allowed)}")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise core.StatsError("arguments must be a JSON object")
    if arguments and flat_arguments:
        raise core.StatsError("use either nested arguments or flat family "
                              "fields, not both")
    return _dispatch_direct(tool, {**arguments, **flat_arguments})

def _family_tool(members):
    def invoke(tool, arguments=None, **flat_arguments):
        """Select a direct tool and pass its fields at the same level."""
        return _family_dispatch(members, tool, arguments, **flat_arguments)
    return invoke

FAMILY_DESCRIPTIONS = {
    "math": ("Exact and approximate mathematics. Select `evaluate` for a safe "
             "expression, `arithmetic` for named numeric operations, `percent_ratio` "
             "for rates/percentages, `algebra` or `symbolic` for symbolic work, "
             "`advanced_math` for numerical calculus/vectors, `exact` for arbitrary "
             "precision, or `format_number` for presentation. Symbolic operations "
             "require the optional SymPy extra."),
    "association_analysis": ("Assess relationships between observations or model "
             "outcomes. Select `correlation` for pairwise association and its CIs, "
             "`compare` for differences/ratios and their CIs, `regression` for OLS, "
             "`logistic_regression` for one predictor, `multivariate_logistic_regression` "
             "for several predictors, `count_regression` for count outcomes, or "
             "`mixed_effects_regression` for grouped random-intercept outcomes."),
    "time_analysis": ("Analyze ordered time-series values or explicit calendar dates. "
             "Select `timeseries` for summaries/transforms/rolling/forecast basics, "
             "`timeseries_model` for deterministic AR or seasonal models, and `dates` "
             "for ISO date arithmetic. Dates and frequencies are caller-supplied; no "
             "hidden current time or resampling is used."),
    "physical_science": ("Deterministic physical-science calculations in SI units. "
             "Select `physics` for classical mechanics, fluids, thermodynamics, waves, "
             "optics, circuits and electromagnetism; use `quantum_astro` for quantum "
             "relations, relativity and astronomy."),
    "measurement": ("Convert physical units or perform caller-controlled currency "
             "calculations. Select `units` for conversion/dimensional analysis or "
             "`currency` for money math; exchange rates are supplied by the caller and "
             "are never fetched."),
    "signal_analysis": ("Analyze or fit signals and numeric functions. Select `signal` "
             "for transforms, spectra, convolution, smoothing and filtering, or "
             "`optimization` for deterministic fitting and constrained optimization."),
    "board_analysis": ("Prepare or calculate board metrics. Select `board_template` "
             "to generate a read-only SQL command, or `board_stats` to calculate "
             "reconciled counts, percentages and deltas from supplied rows/counts. "
             "Any configured board-query execution is read-only."),
    "descriptive_statistics": ("Summarize observed numeric data or evaluate a named "
             "probability distribution. Select `describe` for sample summaries, or "
             "`distribution` for PMF/PDF/CDF/quantiles and distribution moments."),
    "inferential_statistics": ("Use statistical inference methods. Select `hypothesis` "
             "for tests and effect sizes, `power_analysis` for power/sample size, "
             "`multiple_testing` to adjust p-values, `bayes` for posterior updates, "
             "`meta_analysis` to pool caller-supplied study estimates, or `survival` "
             "for Kaplan-Meier/log-rank/Cox analysis."),
    "evidence_metrics": ("Quantify measurement uncertainty, inter-method agreement, or "
             "diagnostic classification performance. Select `uncertainty` for propagated "
             "input uncertainty, `agreement` for Bland-Altman/ICC, or `diagnostic` for "
             "sensitivity/specificity and ROC/AUC."),
}
FAMILY_TOOLS = {name: (_family_tool(members), FAMILY_DESCRIPTIONS[name])
                for name, members in TOOL_FAMILIES.items()}
TOOLS = {**LEGACY_TOOLS, **FAMILY_TOOLS}

def canonical_tool_registry():
    grouped = {member for members in TOOL_FAMILIES.values() for member in members}
    return {**FAMILY_TOOLS,
            **{name: value for name, value in LEGACY_TOOLS.items()
               if name not in grouped}}

CANONICAL_TOOLS = canonical_tool_registry()

# One worked example per tool, embedded in tools/list descriptions so
# the calling model sees a valid call shape.  Every example is
# executed by test_examples.py -- an example that stops working
# fails CI, it does not silently rot.
EXAMPLES = {
    "evaluate": {"expression": "269/425*100", "digits": 1},
    "arithmetic": {"op": "add", "a": 2, "b": 3},
    "percent_ratio": {"op": "percent_of", "a": 25, "b": 200},
    "describe": {"values": [1, 2, 3, 4]},
    "distribution": {"name": "normal", "fn": "cdf", "x": 1.96},
    "correlation": {"x": [1, 2, 3, 4, 5], "y": [1, 2, 3, 5, 4],
                    "method": "spearman", "p_method": "permutation",
                    "ci_method": "bootstrap", "bootstrap_samples": 100},
    "regression": {"x": [1, 2, 3], "y": [2, 4, 6], "predict": 4,
                   "robust": True},
    "logistic_regression": {"x": [0, 1, 2, 3, 4, 5, 6],
                            "y": [0, 0, 1, 0, 1, 1, 1],
                            "ci_method": "profile"},
    "multivariate_logistic_regression": {
        "x": [[i, j] for i in range(5) for j in range(5)],
        "y": [int((i * 7 + j * 3) % 5 < 2)
              for i in range(5) for j in range(5)]},
    "uncertainty": {"expression": "x*y", "values": {"x": 2, "y": 3},
                    "uncertainties": {"x": 0.1, "y": 0.2}},
    "agreement": {"op": "bland_altman", "a": [1, 2, 3, 4],
                  "b": [1.1, 2.1, 2.9, 4.2]},
    "meta_analysis": {"estimates": [0.2, 0.5, 0.1],
                      "standard_errors": [0.1, 0.2, 0.15]},
    "diagnostic": {"tp": 90, "fp": 10, "fn": 20, "tn": 80},
    "count_regression": {
        "x": [[i] for i in range(10)],
        "y": [2, 2, 3, 3, 4, 5, 5, 6, 7, 8]},
    "hypothesis": {"test": "kruskal_wallis",
                   "groups": [[1, 2, 3], [6, 5, 4], [8, 9, 7]]},
    "power_analysis": {"test": "one_sample_mean", "n": 20,
                       "effect": 0.5, "sigma": 1},
    "survival": {"op": "kaplan_meier", "times": [1, 2, 3],
                 "events": [1, 0, 1]},
    "multiple_testing": {"p_values": [0.01, 0.04, 0.03], "method": "holm"},
    "timeseries": {"op": "deltas", "values": [100, 110, 121]},
    "bayes": {"op": "theorem", "prior": 0.01, "sensitivity": 0.99,
              "specificity": 0.95},
    "algebra": {"op": "factor", "p": "x^2-5x+6"},
    "dates": {"op": "business_days", "a": "2026-12-24",
              "b": "2026-12-31", "holidays": ["2026-12-25"]},
    "units": {"op": "quantity", "operation": "mul",
              "a": {"value": 2, "unit": "kg"},
              "b": {"value": 3, "unit": "m/s^2"}, "to_unit": "N"},
    "currency": {"op": "convert", "amount": 100, "rate": 0.92,
                 "from_code": "USD", "to_code": "EUR"},
    "compare": {"op": "diff", "a": 80, "b": 100, "digits": 1},
    "physics": {"op": "kinetic_energy", "mass": 2, "velocity": 3},
    "quantum_astro": {"op": "photon", "wavelength_m": 5e-07},
    "advanced_math": {"op": "derivative", "expression": "x^2", "x": 3},
    "compsci": {"op": "amdahl", "parallel_fraction": 0.9,
                "processors": 4},
    "exact": {"op": "factorial", "n": 20},
    "chemistry": {"op": "molar_mass", "formula": "H2O"},
    "signal": {"op": "dft", "values": [1, 0, 0, 0]},
    "optimization": {"op": "minimize", "expression": "(x-2)^2",
                     "x0": 0},
    "plot": {"spec": {"type": "line", "x": [1, 2, 3],
                      "y": [1, 4, 9]}},
    "symbolic": {"op": "dsolve", "expression": "y",
                 "ics": {"x0": 0, "y0": 1}},
    "board_template": {"template": "done_open"},
    "board_stats": {"counts": {"done": 269, "open": 156}, "total": 425},
    "unsupervised": {"op": "pca", "x": [[-1, -1], [0, 0], [1, 1]], "components": 1},
    "timeseries_model": {"op": "ar_forecast", "values": [1, 2, 3, 4, 5, 6], "order": 1, "steps": 2},
    "mixed_effects_regression": {"x": [[], [], [], [], [], []], "y": [1.8, 2.2, 2.0, 4.8, 5.2, 5.0], "groups": ["A", "A", "A", "B", "B", "B"]},
    "format_number": {"value": 1234.567, "digits": 2,
                      "thousands": True},
    "batch": {"steps": [
        {"id": "mean", "tool": "describe",
         "arguments": {"values": [1, 2, 3, 4]}},
        {"id": "pct", "tool": "percent_ratio",
         "arguments": {"op": "percent_of",
                       "a": {"$ref": "mean.mean"}, "b": 10}}]},
}

# Model-facing schemas come from explicit metadata, including parameters
# hidden behind **kwargs. Tool metadata is validated against the full callable
# registry at import time so new operations cannot silently ship undocumented.
_METADATA_ERRORS = validate_metadata(set(TOOLS))
if _METADATA_ERRORS:
    raise RuntimeError("invalid tool metadata: " + "; ".join(_METADATA_ERRORS))


def _required_for_operation(meta, operation, properties):
    """Return only safely inferable required fields from curated metadata.

    Alternative requirements (e.g. ``a and b or values``) are deliberately
    left as a prose constraint unless an explicit JSON Schema branch exists.
    This avoids telling clients that valid alternatives are invalid.
    """
    requirements = meta.get("op_requirements", {})
    for operation_group, requirement in requirements.items():
        if operation not in operation_group.split("/"):
            continue
        text = requirement.lower().split(";", 1)[0]
        if " or " in text or "operation-specific" in text or "optional" in text:
            return []
        words = [word.strip(" ,.;()") for word in text.replace(" and ", ",").split(",")]
        names = [word for word in words if word in properties]
        if names and len(names) == len(words):
            return names
    return []


def _add_operation_constraints(name, schema):
    """Represent documented operation-level requirements in JSON Schema."""
    properties = schema.get("properties", {})
    op = properties.get("op")
    operations = op.get("enum", []) if isinstance(op, dict) else []
    conditions = []
    for operation in operations:
        required = _required_for_operation(TOOL_METADATA[name], operation,
                                           properties)
        if required:
            conditions.append({
                "if": {"properties": {"op": {"const": operation}},
                       "required": ["op"]},
                "then": {"required": required},
            })
    if conditions:
        schema = dict(schema)
        schema["allOf"] = conditions
    if name == "regression":
        # The implementation accepts either simple/polynomial x or multiple
        # predictors X, always paired with y. Both are valid model forms.
        schema = dict(schema)
        schema["anyOf"] = [{"required": ["x", "y"]},
                           {"required": ["X", "y"]}]
    return schema


LEGACY_SCHEMAS = {
    name: _add_operation_constraints(
        name, build_schema(fn, TOOL_METADATA[name], name=name))
    for name, (fn, _) in LEGACY_TOOLS.items()
}


def _family_schema(family, members):
    branches = []
    root_properties = {
        "tool": {"type": "string", "enum": list(members),
                 "description": TOOL_METADATA[family]["properties"]["tool"]["description"]}
    }
    variants = {}
    for name in members:
        branch_schema = LEGACY_SCHEMAS[name]
        branch_properties = {
            "tool": {"type": "string", "const": name,
                     "description": TOOL_METADATA[name]["description"]},
            **branch_schema.get("properties", {}),
        }
        branch = {
            "type": "object",
            "properties": branch_properties,
            "required": ["tool", *branch_schema.get("required", [])],
            "additionalProperties": branch_schema.get("additionalProperties", False),
        }
        if name in CANONICAL_OPERATION_ENUMS:
            branch_properties["op"] = {**branch_properties["op"],
                                        "enum": CANONICAL_OPERATION_ENUMS[name]}
        if branch_schema.get("allOf"):
            branch["allOf"] = branch_schema["allOf"]
        if branch_schema.get("anyOf"):
            branch["anyOf"] = branch_schema["anyOf"]
        branches.append(branch)
        for prop_name, spec in branch_schema.get("properties", {}).items():
            variants.setdefault(prop_name, []).append(spec)
    open_branches = [branch for branch in branches if branch["additionalProperties"]]
    for prop_name, specs in variants.items():
        unique = []
        for spec in specs:
            if spec not in unique:
                unique.append(spec)
        # A permissive branch may legitimately use an otherwise-known key
        # in a different shape. Branches, not the summary, enforce this.
        if any(prop_name not in branch["properties"] for branch in open_branches):
            root_properties[prop_name] = {"description": "Operation-specific parameter; see the selected tool branch. " + " / ".join(sorted({spec.get("description", "") for spec in unique}))}
        elif len(unique) == 1:
            root_properties[prop_name] = unique[0]
        else:
            descriptions = sorted({spec.get("description", "") for spec in unique
                                   if spec.get("description")})
            root_properties[prop_name] = {
                "anyOf": unique,
                "description": "Operation-specific parameter. " +
                               " / ".join(descriptions),
            }
    schema = {
        "type": "object", "properties": root_properties,
        "required": ["tool"], "oneOf": branches,
        "additionalProperties": bool(open_branches),
        "description": TOOL_METADATA[family]["description"] + " " +
                       TOOL_METADATA[family]["usage"],
    }
    return schema


# Family output descriptions reflect the actual optional result fields of
# their constituent tools.  A shared field may have multiple valid shapes.
for _family, _members in TOOL_FAMILIES.items():
    _output_variants = {}
    for _member in _members:
        for _field, _spec in TOOL_METADATA[_member]["output_schema"]["properties"].items():
            _variants = _output_variants.setdefault(_field, [])
            if _spec not in _variants:
                _variants.append(_spec)
    TOOL_METADATA[_family]["output_schema"]["properties"] = {
        _field: _specs[0] if len(_specs) == 1 else {
            "anyOf": _specs,
            "description": "Selected operation's result field: " + _field.replace("_", " "),
        } for _field, _specs in _output_variants.items()
    }

SCHEMAS = {**LEGACY_SCHEMAS,
           **{name: _family_schema(name, members)
              for name, members in TOOL_FAMILIES.items()}}

_FAMILY_EXAMPLE_TOOLS = {
    "math": "evaluate", "association_analysis": "correlation",
    "time_analysis": "timeseries", "physical_science": "physics",
    "measurement": "units", "signal_analysis": "signal",
    "board_analysis": "board_stats", "descriptive_statistics": "describe",
    "inferential_statistics": "hypothesis", "evidence_metrics": "diagnostic",
}
DISCOVERY_EXAMPLES = {name: EXAMPLES[name] for name in CANONICAL_TOOLS
                      if name in EXAMPLES}
DISCOVERY_EXAMPLES.update({
    family: {"tool": tool, **EXAMPLES[tool]}
    for family, tool in _FAMILY_EXAMPLE_TOOLS.items()})
EXAMPLES.update(DISCOVERY_EXAMPLES)

class ConfigError(ValueError):
    """Invalid operator configuration; startup must fail cleanly."""


class BusyError(core.StatsError):
    status = 503


class ToolTimeoutError(core.StatsError):
    status = 504


@dataclass(frozen=True)
class Config:
    host: str = "127.0.0.1"
    port: int = 8080
    tokens: dict = field(default_factory=dict)
    allow_unauthenticated: bool = False
    concurrency: int = 8
    http_concurrency: int = 32
    timeout_sec: float = 35.0
    memory_mb: int = 512
    read_timeout_sec: float = 10.0
    discovery_profile: str = "canonical"


def _env_int(env, name, default, lo, hi):
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw, 10)
    except (TypeError, ValueError):
        raise ConfigError(f"invalid {name}={raw!r}: expected an integer "
                          f"between {lo} and {hi}") from None
    if not lo <= value <= hi:
        raise ConfigError(f"invalid {name}={raw!r}: expected an integer "
                          f"between {lo} and {hi}")
    return value


def _env_float(env, name, default, lo, hi):
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ConfigError(f"invalid {name}={raw!r}: expected a number "
                          f"between {lo:g} and {hi:g}") from None
    if not math.isfinite(value) or not lo <= value <= hi:
        raise ConfigError(f"invalid {name}={raw!r}: expected a number "
                          f"between {lo:g} and {hi:g}")
    return value


def _env_bool(env, name, default=False):
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    lowered = str(raw).strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"invalid {name}={raw!r}: expected 1/0, true/false, "
                      "yes/no, or on/off")


def _load_tokens(env):
    tokens = {}
    path = env.get("STATS_MCP_TOKENS_FILE")
    if path:
        try:
            with open(path) as fh:
                data = json.load(fh)
        except OSError as exc:
            raise ConfigError(f"cannot read STATS_MCP_TOKENS_FILE "
                              f"{path!r}: {exc.strerror or exc}") from None
        except json.JSONDecodeError as exc:
            raise ConfigError(f"invalid STATS_MCP_TOKENS_FILE {path!r}: "
                              f"not valid JSON ({exc.msg} at line "
                              f"{exc.lineno})") from None
        if not isinstance(data, dict) or not data:
            raise ConfigError("invalid STATS_MCP_TOKENS_FILE: expected a "
                              "non-empty JSON object {client: {\"token\": "
                              "\"...\"}}")
        for client, entry in data.items():
            token = entry.get("token") if isinstance(entry, dict) else entry
            if not isinstance(token, str) or not token:
                raise ConfigError(
                    f"invalid STATS_MCP_TOKENS_FILE: client {client!r} "
                    "has no non-empty string token")
            tokens[str(client)] = token
    single = env.get("STATS_MCP_TOKEN")
    if single is not None and single != "":
        if not isinstance(single, str) or not single.strip():
            raise ConfigError("invalid STATS_MCP_TOKEN: expected a "
                              "non-empty token")
        tokens["default"] = single
    return tokens


def _is_loopback(host):
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def load_config(env=None):
    """Parse and validate all operator configuration. Raises
    ConfigError with an actionable message; never guesses."""
    env = os.environ if env is None else env
    host = env.get("STATS_MCP_HOST") or "127.0.0.1"
    if not isinstance(host, str) or not host.strip() or " " in host:
        raise ConfigError(f"invalid STATS_MCP_HOST={host!r}: expected an "
                          "IP address or hostname")
    host = host.strip()
    config = Config(
        host=host,
        port=_env_int(env, "PORT", 8080, 1, 65535),
        tokens=_load_tokens(env),
        allow_unauthenticated=_env_bool(
            env, "STATS_MCP_ALLOW_UNAUTHENTICATED"),
        concurrency=_env_int(env, "STATS_MCP_CONCURRENCY", 8, 1, 64),
        http_concurrency=_env_int(
            env, "STATS_MCP_HTTP_CONCURRENCY", 32, 1, 256),
        timeout_sec=_env_float(env, "STATS_MCP_TIMEOUT_SEC", 35.0,
                               0.1, 600.0),
        memory_mb=_env_int(env, "STATS_MCP_MEMORY_MB", 512, 64, 8192),
        read_timeout_sec=_env_float(
            env, "STATS_MCP_READ_TIMEOUT_SEC", 10.0, 0.1, 120.0),
        discovery_profile=(env.get("STATS_MCP_DISCOVERY_PROFILE", "canonical")
                           .strip().lower()),
    )
    if config.discovery_profile not in ("canonical", "legacy"):
        raise ConfigError("invalid STATS_MCP_DISCOVERY_PROFILE: expected "
                          "canonical or legacy")
    return config


def validate_bind(config):
    if (not _is_loopback(config.host) and not config.tokens
            and not config.allow_unauthenticated):
        raise ConfigError(
            f"refusing to bind {config.host} without authentication: set "
            "STATS_MCP_TOKEN or STATS_MCP_TOKENS_FILE, bind 127.0.0.1, or "
            "explicitly set STATS_MCP_ALLOW_UNAUTHENTICATED=1 if a "
            "trusted proxy/network already restricts access")


_config = None
_config_lock = threading.Lock()
_semaphore = None
_semaphore_size = None


def get_config():
    global _config
    with _config_lock:
        if _config is None:
            _config = load_config()
        return _config


def _reset_config_cache():
    global _config, _semaphore, _semaphore_size
    with _config_lock:
        _config = None
        _semaphore = None
        _semaphore_size = None


def _tool_semaphore(size):
    global _semaphore, _semaphore_size
    with _config_lock:
        if _semaphore is None or _semaphore_size != size:
            _semaphore = threading.BoundedSemaphore(size)
            _semaphore_size = size
        return _semaphore


def _check_input(v, depth=0):
    if depth > 12:
        raise core.StatsError("input nesting too deep")
    if isinstance(v, str) and len(v) > 20000:
        raise core.StatsError("string too long")
    if isinstance(v, (list, tuple)):
        if len(v) > 10000:
            raise core.StatsError("array too large")
        for x in v:
            _check_input(x, depth + 1)
    elif isinstance(v, dict):
        if len(v) > 1000:
            raise core.StatsError("object too large")
        for k, x in v.items():
            _check_input(k, depth + 1)
            _check_input(x, depth + 1)
    elif isinstance(v, bool):
        pass
    elif isinstance(v, int) and abs(v).bit_length() > 20000:
        raise core.StatsError("integer too large")
    elif isinstance(v, float) and not math.isfinite(v):
        raise core.StatsError("non-finite number")


def _worker(name, args, memory_mb, q):
    try:
        if resource is not None and hasattr(resource, "RLIMIT_AS"):
            mb = memory_mb * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mb, mb))
            except (OSError, ValueError):
                # macOS and constrained containers may refuse to lower the
                # inherited hard limit. Time and input limits still apply.
                pass
        q.put((True, TOOLS[name][0](**(args or {}))))
    except BaseException as exc:  # report, never die silently
        q.put((False, type(exc).__name__, str(exc)[:500]))


def call_tool(name, args, config=None):
    """Run one tool in an isolated spawned worker process.

    Spawn (not fork) is portable and safe from the threaded HTTP
    server; the memory cap applies where the platform supports it.
    """
    if not isinstance(name, str) or name not in TOOLS:
        raise core.StatsError(f"unknown tool {name!r}; tools: "
                              f"{sorted(TOOLS)}")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise core.StatsError("tool arguments must be a JSON object")
    _check_input(args)
    config = config or get_config()
    semaphore = _tool_semaphore(config.concurrency)
    if not semaphore.acquire(timeout=config.timeout_sec):
        raise BusyError("server busy: concurrency limit")
    try:
        ctx = multiprocessing.get_context("spawn")
        q = ctx.Queue(1)
        proc = ctx.Process(target=_worker,
                           args=(name, args, config.memory_mb, q),
                           daemon=True)
        proc.start()
        try:
            outcome = q.get(timeout=config.timeout_sec)
        except queue_mod.Empty:
            proc.terminate()
            proc.join(1)
            if proc.is_alive():
                proc.kill()
                proc.join(1)
            raise ToolTimeoutError(
                f"tool timed out after {config.timeout_sec:g}s") from None
        proc.join(1)
        if proc.is_alive():
            proc.terminate()
            proc.join(1)
        if not outcome[0]:
            _, err_type, message = outcome
            if err_type in ("StatsError", "TypeError", "ValueError",
                            "KeyError"):
                raise core.StatsError(message)
            raise RuntimeError(f"{err_type}: {message}")
        result = outcome[1]
        if len(json.dumps(result, default=str)) > 2_000_000:
            raise core.StatsError("result too large")
        return result
    finally:
        semaphore.release()


def _rpc_error(mid, code, message, http_status=200):
    return http_status, {"jsonrpc": "2.0", "id": mid,
                         "error": {"code": code, "message": message}}


def handle_rpc(body, config=None):
    if not isinstance(body, dict):
        return _rpc_error(None, -32600,
                          "invalid request: body must be a JSON object",
                          400)
    method, mid, params = body.get("method"), body.get("id"), \
        body.get("params")
    if params is None:
        params = {}
    if not isinstance(method, str) or not method:
        return _rpc_error(mid, -32600,
                          "invalid request: method must be a string", 400)
    if not isinstance(params, dict):
        return _rpc_error(mid, -32602,
                          "invalid params: params must be an object", 400)
    if method.startswith("notifications/"):
        return 202, {}

    def ok(result):
        return 200, {"jsonrpc": "2.0", "id": mid, "result": result}

    if method == "initialize":
        return ok({"protocolVersion": params.get("protocolVersion",
                                                 "2025-03-26"),
                   "capabilities": {"tools": {}},
                   "serverInfo": {"name": "stats-mcp",
                                  "version": VERSION}})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        cfg = config or get_config()
        listed = (CANONICAL_TOOLS if cfg.discovery_profile == "canonical"
                  else LEGACY_TOOLS)
        tools = []
        for n, (_, _short_description) in sorted(listed.items()):
            meta = TOOL_METADATA[n]
            description = (meta["description"] + "\n\nUse: " +
                           meta["usage"] + "\n\nOutput: " +
                           meta["output"] +
                           (("\n\nAvoid: " + meta["avoid"])
                            if meta.get("avoid") else "") +
                           "\n\nExample: " +
                           json.dumps(DISCOVERY_EXAMPLES[n]
                                      if n in CANONICAL_TOOLS else EXAMPLES[n]))
            tools.append({"name": n, "description": description,
                          "inputSchema": SCHEMAS[n],
                          "outputSchema": meta["output_schema"],
                          "annotations": meta["annotations"]})
        return ok({"tools": tools})
    if method == "tools/call":
        name, arguments = params.get("name"), params.get("arguments")
        if not isinstance(name, str) or not name:
            return _rpc_error(mid, -32602,
                              "invalid params: name must be a string", 400)
        if arguments is not None and not isinstance(arguments, dict):
            return _rpc_error(mid, -32602,
                              "invalid params: arguments must be an "
                              "object", 400)
        try:
            result = call_tool(name, arguments, config=config)
            return ok({"content": [{"type": "text",
                                    "text": json.dumps(result)}],
                       "structuredContent": result, "isError": False})
        except (core.StatsError, BusyError, ToolTimeoutError) as exc:
            return ok({"content": [{"type": "text",
                                    "text": str(exc)[:500]}],
                       "isError": True})
        except Exception as exc:  # genuine server fault
            return _rpc_error(mid, -32603,
                              f"internal error: {type(exc).__name__}", 500)
    return _rpc_error(mid, -32601, f"method not found: {method}")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"stats-mcp/{VERSION}"

    @property
    def config(self):
        return self.server.config

    def setup(self):
        super().setup()
        self.connection.settimeout(self.config.read_timeout_sec)
        self._deadline = time.monotonic() + self.config.read_timeout_sec

    def handle(self):
        # Bound concurrent connections; excess gets an immediate 503
        # instead of unbounded work. Parse the request line and headers
        # first: on Windows, closing a socket with unread request bytes can
        # reset the connection and discard the overload response.
        if not self.server.http_semaphore.acquire(blocking=False):
            try:
                # Do not let slow headers create long-lived overload threads;
                # regular accepted requests retain the configured read timeout.
                self.connection.settimeout(min(self.config.read_timeout_sec,
                                               0.1))
                self.raw_requestline = self.rfile.readline(65537)
                if not self.raw_requestline:
                    return
                if not self.parse_request():
                    return
                self.reply(503, {"error": "server busy: too many connections"},
                           {"Retry-After": "1"})

                # The overload response closes this connection. Best-effort
                # drain a bounded, valid body after writing the response so
                # peers see the 503 rather than a platform-specific RST. This
                # is discard-only (no auth or body parsing) and has a short
                # total deadline, so slow/incomplete clients cannot hold an
                # overload thread for the normal request-read timeout.
                # Invalid, chunked, and oversized bodies are not consumed.
                raw_length = self.headers.get("Content-Length", "0")
                try:
                    length = int(raw_length, 10)
                except ValueError:
                    length = -1
                if (not self.headers.get("Transfer-Encoding") and
                        0 <= length <= 1_000_000):
                    remaining = length
                    drain_deadline = min(time.monotonic() + 0.05,
                                         self._deadline)
                    while remaining:
                        budget = drain_deadline - time.monotonic()
                        if budget <= 0:
                            break
                        self.connection.settimeout(budget)
                        chunk = self.rfile.read1(min(remaining, 65536))
                        if not chunk:
                            break
                        remaining -= len(chunk)
            except OSError:
                pass
            finally:
                self.close_connection = True
            return
        try:
            super().handle()
        finally:
            self.server.http_semaphore.release()

    def log_message(self, *args):
        pass

    def reply(self, code, obj, extra_headers=None):
        body = json.dumps(obj).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass
        self.close_connection = True

    def authed(self):
        tokens = self.config.tokens
        if not tokens:
            return True
        auth = self.headers.get("Authorization", "")
        return any(hmac.compare_digest(auth, "Bearer " + token)
                   for token in tokens.values())

    def do_GET(self):
        if urlparse(self.path).path == "/healthz":
            return self.reply(200, {"ok": True, "service": "stats-mcp",
                                    "version": VERSION,
                                    "tools": sorted(
                                        CANONICAL_TOOLS
                                        if self.config.discovery_profile == "canonical"
                                        else LEGACY_TOOLS),
                                    "auth": bool(self.config.tokens)})
        self.reply(404, {"error": "POST /mcp or /v1/tools/<name>"})

    def _read_json_body(self):
        """Return (body, error_reply) — exactly one is not None."""
        if self.headers.get("Transfer-Encoding"):
            return None, (400, {"error": "chunked transfer encoding "
                                         "not supported; send "
                                         "Content-Length"})
        content_type = self.headers.get("Content-Type")
        if content_type and "application/json" not in content_type.lower():
            return None, (415, {"error": "Content-Type must be "
                                         "application/json"})
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return None, (411, {"error": "Content-Length required"})
        try:
            length = int(raw_length, 10)
        except ValueError:
            return None, (400, {"error": "invalid Content-Length"})
        if length < 0:
            return None, (400, {"error": "invalid Content-Length"})
        if length > 1_000_000:
            return None, (413, {"error": "body too large"})
        chunks, remaining = [], length
        while remaining > 0:
            budget = self._deadline - time.monotonic()
            if budget <= 0:
                return None, (408, {"error": "request read timed out"})
            self.connection.settimeout(budget)
            try:
                chunk = self.rfile.read1(min(remaining, 65536))
            except (socket.timeout, TimeoutError):
                return None, (408, {"error": "request read timed out"})
            except (BrokenPipeError, ConnectionResetError):
                return None, (400, {"error": "connection closed while "
                                             "reading body"})
            if not chunk:
                return None, (400, {"error": "body shorter than "
                                             "Content-Length"})
            chunks.append(chunk)
            remaining -= len(chunk)
        try:
            body = json.loads(b"".join(chunks) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return None, (400, {"error": f"invalid JSON body: {exc}"})
        if not isinstance(body, dict):
            return None, (400, {"error": "body must be a JSON object"})
        return body, None

    def do_POST(self):
        path = urlparse(self.path).path
        is_tool = path.startswith("/v1/tools/")
        if not is_tool and path.rstrip("/") not in ("/mcp", ""):
            return self.reply(404, {"error": "not found"})
        if not self.authed():
            return self.reply(401, {"error": "bad or missing bearer "
                                             "token"},
                              {"WWW-Authenticate": "Bearer"})
        body, error = self._read_json_body()
        if error is not None:
            return self.reply(error[0], error[1])
        if is_tool:
            name = unquote(path[len("/v1/tools/"):])
            if not name or "/" in name:
                return self.reply(404, {"error": "not found"})
            if name not in TOOLS:
                return self.reply(404, {"error": f"unknown tool {name!r}"})
            try:
                return self.reply(200, call_tool(name, body,
                                                 config=self.config))
            except BusyError as exc:
                return self.reply(503, {"error": str(exc)},
                                  {"Retry-After": "1"})
            except ToolTimeoutError as exc:
                return self.reply(504, {"error": str(exc)})
            except core.StatsError as exc:
                return self.reply(400, {"error": str(exc)[:500]})
            except Exception as exc:  # genuine server fault
                return self.reply(500, {"error": f"internal error: "
                                                 f"{type(exc).__name__}"})
        code, obj = handle_rpc(body, config=self.config)
        return self.reply(code, obj)

    def _method_not_allowed(self):
        self.reply(405, {"error": "method not allowed"},
                   {"Allow": "GET, POST"})

    do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = \
        _method_not_allowed


class StatsHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128

    def __init__(self, address, config):
        self.config = config
        self.http_semaphore = threading.BoundedSemaphore(
            config.http_concurrency)
        super().__init__(address, Handler)


def make_server(config):
    validate_bind(config)
    return StatsHTTPServer((config.host, config.port), config)


def stdio(config):
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
        except json.JSONDecodeError as exc:
            _, obj = _rpc_error(None, -32700, f"parse error: {exc}")
            print(json.dumps(obj), flush=True)
            continue
        _, obj = handle_rpc(body, config=config)
        if obj:
            print(json.dumps(obj), flush=True)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv in (["-h"], ["--help"]):
        print("usage: server.py [--stdio]\n"
              "HTTP binds 127.0.0.1:8080 by default; see README "
              "Configuration.")
        return 0
    if argv not in ([], ["--stdio"]):
        print(f"error: unknown arguments: {' '.join(argv)} "
              "(expected --stdio or none)", file=sys.stderr)
        return 2
    try:
        config = load_config()
        if argv == ["--stdio"]:
            return stdio(config)
        server = make_server(config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: cannot bind {config.host}:{config.port}: "
              f"{exc.strerror or exc}", file=sys.stderr)
        return 2
    print(f"stats-mcp {config.host}:{config.port} "
          f"auth={bool(config.tokens)}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
