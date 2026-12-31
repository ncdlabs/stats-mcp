"""Authoritative, model-facing descriptors for the stats-mcp tool surface.

The registry remains in :mod:`server`; this module supplies the semantics
that Python signatures cannot express (notably dispatch operations and
``**kwargs`` inputs).  Descriptions state behavior rather than promising
unstated statistical guarantees.  ``build_schema`` is deliberately pure so
the same metadata can be tested before it is wired into a transport.
"""

from __future__ import annotations

import inspect
from copy import deepcopy
from typing import Any


def _p(description: str, typ: str = "number", *, enum=None, default=None,
       minimum=None, maximum=None, items=None, item_min=None, item_max=None,
       fmt=None, exclusiveMinimum=None) -> dict[str, Any]:
    """Create a compact JSON Schema property with a useful explanation."""
    result: dict[str, Any] = {"type": typ, "description": description}
    if enum is not None:
        result["enum"] = list(enum)
    if default is not None:
        result["default"] = default
    if minimum is not None:
        result["minimum"] = minimum
    if maximum is not None:
        result["maximum"] = maximum
    if exclusiveMinimum is not None:
        result["exclusiveMinimum"] = exclusiveMinimum
    if items is not None:
        result["items"] = items
    if item_min is not None:
        result.setdefault("items", {"type": "number"})["minimum"] = item_min
    if item_max is not None:
        result.setdefault("items", {"type": "number"})["maximum"] = item_max
    if fmt is not None:
        result["format"] = fmt
    return result


_DIGITS = _p("Decimal places in the formatted result; raw numeric fields are retained.", "integer", minimum=0, maximum=15)
_ROUNDING = _p("Decimal rounding rule used for formatted output.", "string", enum=("half_even", "half_up", "down", "up", "floor", "ceiling"), default="half_even")
_OP = lambda ops, why="Select the operation to run.": _p(why, "string", enum=ops)
_NUMS = {"type": "array", "items": {"type": "number"}, "minItems": 1}
_MATRIX = {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "minItems": 1}


def _meta(description, usage, output, properties, *, required=(),
          op_requirements=None, avoid=None, input_schema=None):
    return {"description": description, "usage": usage, "output": output,
            "properties": properties, "required": list(required),
            "op_requirements": op_requirements or {}, "avoid": avoid or "",
            # Results are JSON objects throughout this server. Operation
            # result keys vary, so intentionally do not claim a false closed
            # result shape; callers still receive a valid extensible schema.
            "output_schema": {
                "type": "object",
                "properties": {
                    "formatted": {"type": "string",
                                   "description": "Human-readable rendering when provided by the selected operation."},
                    "result": {"type": ["number", "integer", "string", "boolean", "array", "object", "null"],
                               "description": "Primary unformatted result when the operation uses a result field; shape varies by operation."},
                    "exact": {"type": ["string", "null"],
                              "description": "Exact rational/decimal representation when supplied by the operation."},
                    "svg": {"type": "string",
                            "description": "Generated SVG markup for plotting operations."},
                },
                "additionalProperties": True,
            },
            "annotations": {"readOnlyHint": True, "destructiveHint": False,
                            "idempotentHint": True,
                            "openWorldHint": False},
            **({"input_schema": input_schema} if input_schema else {})}


# Every name in server.TOOLS is listed here. Properties with operation-specific
# requirements are optional at the top level; op_requirements records which
# inputs each dispatch branch actually needs, without making invalid oneOf
# guesses about the implementation.
TOOL_METADATA: dict[str, dict[str, Any]] = {
    "evaluate": _meta("Evaluate a safe arithmetic expression with named variables; no Python eval is used.", "Use for one expression or a reusable formula. Prefer arithmetic for named operations and exact for arbitrary-precision work.", "Returns numeric result, formatted value, and an exact rational string when representable.", {
        "expression": _p("Expression using the evaluator's supported arithmetic, functions, constants, and variable names.", "string"),
        "variables": _p("Optional mapping from variable names used in expression to finite numeric values.", "object"),
        "angle": _p("Angle unit for trigonometric functions.", "string", enum=("rad", "deg"), default="rad"), "digits": _DIGITS, "rounding": _ROUNDING}, required=("expression",)),
    "arithmetic": _meta("Apply one named arithmetic, combinatorics, fraction, or integer operation.", "Use for a single basic or number-theory operation; use evaluate for formulas and exact for arbitrary-precision operations.", "Returns operation-specific value(s), with formatted output where applicable; invalid domains raise a StatsError.", {
        "op": _OP(("add", "subtract", "multiply", "divide", "power", "root", "log", "log_base", "gcd", "lcm", "comb", "perm", "is_prime", "prime_factors", "to_fraction", "from_fraction", "continued_fraction", "scientific")),
        "a": _p("First operand; meaning depends on op."), "b": _p("Second operand for binary operations; meaning depends on op."), "values": _p("List of operands for aggregate operations such as gcd/lcm.", "array", items={"type": "number"}), "digits": _DIGITS, "rounding": _ROUNDING}, op_requirements={"add/subtract/multiply/divide/power/root/log/log_base": "a and b", "gcd/lcm": "a and b or values", "comb/perm": "a and b", "prime_factors/is_prime": "a", "to_fraction/from_fraction/continued_fraction/scientific": "a"}),
    "percent_ratio": _meta("Compute percentage, ratio, proportion, rate, markup/margin, or weighted-average calculations.", "Use for business-style percentage and ratio questions; compare handles confidence intervals and statistical comparisons.", "Returns operation-specific numeric components and formatted text; undefined denominators or invalid weights are errors.", {
        "op": _OP(("percent_of", "percent_change", "percentage_points", "apply_percent", "percent_amount", "ratio_simplify", "ratio_value", "proportion_solve", "rate", "markup", "margin", "weighted_average")), "a": _p("First value, base, numerator, or known proportion term depending on op."), "b": _p("Second value, comparison/base, denominator, or known proportion term depending on op."), "values": _p("Values for weighted_average.", "array", items={"type": "number"}), "weights": _p("Nonnegative weights corresponding to values; weighted_average requires matching lengths.", "array", items={"type": "number"}), "digits": _DIGITS, "rounding": _ROUNDING}, op_requirements={"percent_of/percent_amount": "a and b", "percent_change/percentage_points": "a and b", "apply_percent": "a and b", "ratio_simplify/ratio_value": "a and b", "proportion_solve": "three of a,b and the supported proportion fields", "rate/markup/margin": "operation-specific operands", "weighted_average": "values and weights"}),
    "describe": _meta("Summarize a finite numeric sample with descriptive statistics and outlier flags.", "Use when the question is about one sample's distribution; use hypothesis for inferential group comparisons.", "Returns count, central tendency, quantiles, dispersion, shape, and applicable outlier/standardized-value summaries; small or degenerate samples may omit undefined statistics.", {"values": _p("Finite observations; missing or non-finite values are rejected.", "array", items={"type": "number"}, item_min=None), "digits": _DIGITS, "rounding": _ROUNDING}, required=("values",)),
    "distribution": _meta("Evaluate a supported probability distribution function, CDF, survival function, quantile, or moments.", "Use for a named standard distribution; use hypothesis or power_analysis for complete test-design workflows.", "Returns the requested probability/density/quantile or moment plus distribution parameters; invalid support/probabilities are errors.", {
        "name": _p("Distribution family.", "string", enum=("normal", "binomial", "poisson", "exponential", "uniform", "beta", "gamma", "chi_square", "t", "f")), "fn": _p("Requested operation.", "string", enum=("pdf", "pmf", "cdf", "sf", "quantile", "mean", "variance"), default="cdf"), "x": _p("Evaluation point for pdf/pmf/cdf/sf."), "p": _p("Probability in [0,1] for quantile."), "mu": _p("Normal mean.", default=0), "sigma": _p("Normal standard deviation; positive.", minimum=0), "n": _p("Trial count for binomial distribution.", "integer", minimum=0), "prob": _p("Success probability for binomial distribution.", minimum=0, maximum=1), "lam": _p("Rate/mean parameter for Poisson distribution; positive.", minimum=0), "a": _p("Lower bound/shape parameter, according to distribution."), "b": _p("Upper bound/second shape parameter, according to distribution."), "df": _p("First degrees of freedom or shape parameter; positive.", minimum=0), "df2": _p("Second degrees of freedom for F distribution; positive.", minimum=0), "scale": _p("Scale parameter for exponential/gamma distributions; positive.", minimum=0), "digits": _DIGITS, "rounding": _ROUNDING}, required=("name",)),
    "correlation": _meta("Measure association between paired numeric samples, with selectable p-value and confidence-interval methods.", "Use for association, not causal inference; regression models a response and predictors.", "Returns coefficient/covariance, sample size, inference method and p-value, and requested CI/resampling diagnostics.", {"x": _p("First paired sample.", "array", items={"type": "number"}), "y": _p("Second paired sample of equal length.", "array", items={"type": "number"}), "method": _p("Association statistic.", "string", enum=("pearson", "spearman", "kendall"), default="pearson"), "confidence": _p("Two-sided confidence level in (0,1).", minimum=0, maximum=1, default=0.95), "p_method": _p("P-value method; permutation is seeded and bounded.", "string", enum=("asymptotic", "permutation", "exact"), default="asymptotic"), "ci_method": _p("Confidence interval method.", "string", enum=("fisher", "percentile", "bootstrap", "bca"), default="fisher"), "bootstrap_samples": _p("Requested bootstrap resamples; computational work is capped.", "integer", minimum=1, default=1000), "permutations": _p("Requested permutation resamples; exact enumeration is used only within supported limits.", "integer", minimum=1, default=999), "seed": _p("Integer random seed for reproducible resampling.", "integer", default=0), "digits": _DIGITS, "rounding": _ROUNDING}, required=("x", "y")),
    "regression": _meta("Fit ordinary least-squares simple, polynomial, or multiple linear regression.", "Use for a continuous response; logistic_regression is for one binary predictor and multivariate_logistic_regression for multiple binary predictors.", "Returns coefficients, fit metrics, standard errors/tests and row diagnostics; optional predictions include uncertainty intervals when supported.", {"x": _p("Predictor values for simple/polynomial regression.", "array", items={"type": "number"}), "y": _p("Continuous response values.", "array", items={"type": "number"}), "X": _p("Rows of multiple predictors; mutually exclusive with x.", "array", items={"type": "array", "items": {"type": "number"}}), "degree": _p("Polynomial degree for x input.", "integer", minimum=1, default=1), "predict": _p("One predictor value (or supported row) at which to predict."), "robust": _p("Use HC3 heteroskedasticity-robust standard errors when true.", "boolean", default=False), "digits": _DIGITS, "rounding": _ROUNDING}, required=()),
    "logistic_regression": _meta("Fit a one-predictor binary logistic regression by line-searched Newton iteration.", "Use for a binary outcome and one predictor; use multivariate_logistic_regression for multiple predictors.", "Returns intercept/slope, odds ratios, Wald or profile-likelihood intervals, convergence and separation diagnostics, and optional prediction.", {"x": _p("Predictor observations.", "array", items={"type": "number"}), "y": _p("Binary outcome labels (0/1 or booleans as accepted by implementation).", "array", items={"type": "integer", "enum": [0, 1]}), "predict": _p("Optional predictor value(s) for fitted probability predictions."), "confidence": _p("Confidence level in (0,1).", minimum=0, maximum=1, default=0.95), "ci_method": _p("Coefficient and odds-ratio interval method.", "string", enum=("wald", "profile"), default="wald"), "digits": _DIGITS, "rounding": _ROUNDING}, required=("x", "y")),
    "multivariate_logistic_regression": _meta("Fit a binary logistic regression with multiple predictor columns.", "Use for a binary outcome with multiple features; for one predictor, logistic_regression offers profile-likelihood intervals too.", "Returns coefficient/odds-ratio estimates and Wald intervals, fit/convergence details, and optional predicted probabilities.", {"x": _p("Matrix of predictor rows; each row must have the same number of finite features.", "array", items={"type": "array", "items": {"type": "number"}}), "y": _p("Binary outcome labels aligned with x.", "array", items={"type": "integer", "enum": [0, 1]}), "predict": _p("Optional predictor row(s) for probability prediction.", "array", items={"type": "array", "items": {"type": "number"}}), "confidence": _p("Confidence level in (0,1).", minimum=0, maximum=1, default=0.95), "digits": _DIGITS, "rounding": _ROUNDING}, required=("x", "y")),
    "uncertainty": _meta("Propagate measurement uncertainty through a supported expression using first-order derivatives.", "Use when inputs have measurement uncertainties; this is not a Monte Carlo propagation or a general nonlinear uncertainty model.", "Returns expression value, propagated standard uncertainty and contributions/covariance details where supplied.", {"expression": _p("Expression in the supported safe evaluator language.", "string"), "values": _p("Mapping of expression variable names to nominal finite values.", "object"), "uncertainties": _p("Mapping of variable names to standard uncertainties.", "object"), "covariance": _p("Optional covariance matrix aligned with the named variables.", "array", items={"type": "array", "items": {"type": "number"}}), "digits": _DIGITS, "rounding": _ROUNDING}, required=("expression", "values", "uncertainties")),
    "agreement": _meta("Assess agreement with Bland–Altman limits or a one-way random single-measure ICC.", "Use for agreement/reliability, not correlation; choose the op that matches paired measurements versus ratings.", "Bland–Altman returns bias, limits and interval details; ICC returns ICC(1,1) and its uncertainty/diagnostic components.", {"op": _OP(("bland_altman", "icc")), "a": _p("First measurement method values for Bland–Altman." , "array", items={"type": "number"}), "b": _p("Second paired measurement method values for Bland–Altman.", "array", items={"type": "number"}), "ratings": _p("Rows of subjects by raters for ICC(1,1).", "array", items={"type": "array", "items": {"type": "number"}}), "confidence": _p("Confidence level in (0,1).", minimum=0, maximum=1, default=0.95), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",), op_requirements={"bland_altman": "a and b", "icc": "ratings"}),
    "meta_analysis": _meta("Pool independent study estimates and standard errors with fixed- or random-effects inverse-variance weighting.", "Use when each study contributes an estimate and its standard error; this implementation uses DerSimonian–Laird for random effects.", "Returns pooled estimate, standard error/CI, heterogeneity Q/I²/tau², and random-effects prediction interval when applicable.", {"estimates": _p("One effect estimate per study.", "array", items={"type": "number"}), "standard_errors": _p("Positive standard error for each estimate.", "array", items={"type": "number"}), "model": _p("Pooling model.", "string", enum=("fixed", "random"), default="random"), "confidence": _p("Confidence level in (0,1).", minimum=0, maximum=1, default=0.95), "digits": _DIGITS, "rounding": _ROUNDING}, required=("estimates", "standard_errors")),
    "diagnostic": _meta("Compute binary diagnostic-test metrics or an empirical ROC/AUC from scores.", "Use table for a supplied confusion matrix and roc for raw binary labels plus scores.", "Table mode returns sensitivity, specificity, predictive values and accuracy with Wilson intervals; ROC mode returns curve points and trapezoidal AUC.", {"op": _OP(("table", "roc"), "Select confusion-table metrics or empirical ROC analysis; defaults to table."), "tp": _p("True-positive count for table mode.", "integer", minimum=0), "fp": _p("False-positive count for table mode.", "integer", minimum=0), "fn": _p("False-negative count for table mode.", "integer", minimum=0), "tn": _p("True-negative count for table mode.", "integer", minimum=0), "labels": _p("Binary ground-truth labels for ROC mode.", "array", items={"type": "integer", "enum": [0, 1]}), "scores": _p("Continuous prediction scores aligned with labels for ROC mode.", "array", items={"type": "number"}), "confidence": _p("Confidence level for table metric intervals.", minimum=0, maximum=1, default=0.95), "digits": _DIGITS, "rounding": _ROUNDING}, op_requirements={"table": "tp, fp, fn and tn", "roc": "labels and scores"}),
    "count_regression": _meta("Fit a Poisson or NB2 log-link model for nonnegative count outcomes.", "Use for count response data; exposure supplies an offset, not another estimated predictor.", "Returns coefficient and incidence-rate-ratio estimates with Wald intervals, fit/convergence diagnostics; NB2 alpha is fixed to the supplied value.", {"x": _p("Predictor matrix (rows are observations; a one-column row is a univariate predictor).", "array", items={"type": "array", "items": {"type": "number"}}), "y": _p("Nonnegative integer count outcomes aligned with x.", "array", items={"type": "integer", "minimum": 0}), "family": _p("Count distribution family.", "string", enum=("poisson", "nb", "nb2"), default="poisson"), "exposure": _p("Optional positive exposure per observation, incorporated as a log offset.", "array", items={"type": "number", "exclusiveMinimum": 0}), "alpha": _p("Fixed NB2 overdispersion parameter; nonnegative.", minimum=0, default=0.0), "confidence": _p("Confidence level in (0,1).", minimum=0, maximum=1, default=0.95), "max_iter": _p("Maximum fitting iterations.", "integer", minimum=1, default=100), "digits": _DIGITS, "rounding": _ROUNDING}, required=("x", "y")),
    "hypothesis": _meta("Run a supported parametric or nonparametric test, with supported confidence intervals and post-hoc comparisons.", "Use for a pre-specified test; power_analysis is for prospective power/sample-size calculations.", "Returns test statistic, degrees of freedom when applicable, p-value, method, effect-size/CI fields supported by the selected test.", {"test": _p("Test name; supported choices are validated by the implementation.", "string", enum=("one_sample_t", "two_sample_t", "welch_t", "paired_t", "one_sample_z", "two_sample_z", "proportion_z", "chi_square_gof", "chi_square_independence", "anova", "kruskal_wallis", "friedman", "mann_whitney", "wilcoxon")), "x": _p("First sample or values, depending on test.", "array", items={"type": "number"}), "y": _p("Second sample or paired values, depending on test.", "array", items={"type": "number"}), "mu0": _p("Null/reference mean for applicable mean tests.", default=0), "p0": _p("Null/reference proportion for applicable proportion tests.", minimum=0, maximum=1), "successes": _p("Observed successes for one-proportion test.", "integer", minimum=0), "trials": _p("Trial count for one-proportion test.", "integer", minimum=1), "successes2": _p("Second group's successes for two-proportion test.", "integer", minimum=0), "trials2": _p("Second group's trial count.", "integer", minimum=1), "observed": _p("Observed category counts for chi-square goodness-of-fit.", "array", items={"type": "number"}), "expected": _p("Expected category counts/proportions matching observed.", "array", items={"type": "number"}), "table": _p("Contingency table for chi-square independence.", "array", items={"type": "array", "items": {"type": "number"}}), "groups": _p("List of groups/samples for ANOVA, Kruskal–Wallis or Friedman.", "array", items={"type": "array", "items": {"type": "number"}}), "confidence": _p("Confidence level in (0,1).", minimum=0, maximum=1, default=0.95), "alternative": _p("Alternative hypothesis direction.", "string", enum=("two-sided", "less", "greater"), default="two-sided"), "method": _p("Test-specific method selector (for example exact/auto where supported).", "string", default="auto"), "posthoc": _p("Pairwise adjustment for supported omnibus tests.", "string", enum=("holm", "bh", "none"), default="holm"), "digits": _DIGITS, "rounding": _ROUNDING}, required=("test",)),
    "power_analysis": _meta("Compute normal-approximation power or required sample size for supported mean/proportion designs.", "Use before collecting data; use hypothesis for analysis after observations are available.", "Returns power or required sample size and the design/effect assumptions used; results use normal approximations.", {"test": _p("Design/test family supported by the implementation.", "string", enum=("one_sample_mean", "two_sample_mean", "paired_mean", "one_proportion", "two_proportion")), "n": _p("Sample size for power calculation; omit when solving for required sample size.", "integer", minimum=2), "target_power": _p("Target power when solving for sample size.", minimum=0, maximum=1), "effect": _p("Standardized mean effect size where applicable."), "sigma": _p("Population standard deviation for mean tests; positive.", minimum=0), "p0": _p("Null proportion for proportion designs.", minimum=0, maximum=1), "p1": _p("First/alternative proportion for proportion design.", minimum=0, maximum=1), "p2": _p("Second-group proportion for two-proportion design.", minimum=0, maximum=1), "alpha": _p("Type-I error rate.", minimum=0, maximum=1, default=0.05), "alternative": _p("Alternative hypothesis direction.", "string", enum=("two-sided", "less", "greater"), default="two-sided"), "digits": _DIGITS, "rounding": _ROUNDING}, required=("test",)),
    "survival": _meta("Analyze time-to-event data with Kaplan–Meier, log-rank, or binary-group Cox operations.", "Use for censored event-time observations; times are nonnegative and events indicate observed events, not censoring.", "Kaplan–Meier returns step estimates and median/Greenwood intervals; tests return their statistic, p-value and supported hazard-ratio details.", {"op": _OP(("kaplan_meier", "logrank", "cox")), "times": _p("Nonnegative event or censoring times.", "array", items={"type": "number", "minimum": 0}), "events": _p("Event indicators aligned with times; 1=event, 0=censored.", "array", items={"type": "integer", "enum": [0, 1]}), "groups": _p("Optional binary group labels aligned with times for group-comparison operations.", "array", items={"type": "integer", "enum": [0, 1]}), "confidence": _p("Confidence level for supported intervals.", minimum=0, maximum=1, default=0.95), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op", "times", "events"), op_requirements={"kaplan_meier": "times and events", "logrank/cox": "times, events and groups"}),
    "multiple_testing": _meta("Adjust a family of p-values using Holm or Benjamini–Hochberg.", "Use to control family-wise error or false-discovery rate; it does not calculate the original tests.", "Returns each raw p-value with its adjusted value and rejection decision at alpha.", {"p_values": _p("Finite p-values in [0,1].", "array", items={"type": "number", "minimum": 0, "maximum": 1}), "method": _p("Adjustment procedure.", "string", enum=("holm", "bh", "benjamini-hochberg"), default="holm"), "alpha": _p("Decision threshold for adjusted results.", minimum=0, maximum=1, default=0.05), "digits": _DIGITS, "rounding": _ROUNDING}, required=("p_values",)),
    "timeseries": _meta("Compute descriptive transforms, rolling summaries, simple forecasts and index measures for an ordered series.", "Use for simple deterministic series operations; this is not a general forecasting/model-selection system.", "Returns operation-specific series/scalar results and method parameters; forecast values are labelled by operation, not prediction intervals.", {"op": _OP(("deltas", "percent_changes", "moving_average", "rolling_mean", "rolling_median", "rolling_sd", "ema", "cagr", "compound_projection", "linear_forecast", "moving_average_forecast", "autocorrelation", "rebase_index", "summary")), "values": _p("Finite observations in time order.", "array", items={"type": "number"}), "window": _p("Positive rolling/forecast window length where required.", "integer", minimum=1), "periods": _p("Number of future periods for projection/forecast operations.", "integer", minimum=1), "alpha": _p("EMA smoothing factor in (0,1), when used.", minimum=0, maximum=1), "lag": _p("Positive lag for autocorrelation.", "integer", minimum=1, default=1), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op", "values"), op_requirements={"deltas/percent_changes/summary": "values", "rolling_mean/rolling_median/rolling_sd/moving_average/ema": "values and applicable window/alpha", "cagr": "values and periods", "compound_projection/linear_forecast/moving_average_forecast": "values and forecast periods", "autocorrelation": "values (and optional lag)", "rebase_index": "values"}),
    "bayes": _meta("Run a finite set of Bayesian updating, conjugate Beta-binomial, Bayes-factor, or naive-Bayes calculations.", "Use theorem for a test with prior/sensitivity/specificity, posterior_odds for likelihood updates, beta_binomial for a Bernoulli rate, and naive_bayes for labeled feature data.", "Returns posterior/probability or odds, plus operation-specific evidence/prior/posterior fields and credible/predictive outputs where relevant.", {"op": _OP(("theorem", "posterior_odds", "beta_binomial", "bayes_factor", "naive_bayes")), "prior": _p("Prior probability for theorem or prior odds/probability for updating operations; interpretation is op-specific.", minimum=0), "sensitivity": _p("P(positive test | condition) for theorem; probability in [0,1].", minimum=0, maximum=1), "specificity": _p("P(negative test | no condition) for theorem; probability in [0,1].", minimum=0, maximum=1), "likelihood_true": _p("Likelihood under the hypothesis for posterior-odds/Bayes-factor operations.", minimum=0), "likelihood_false": _p("Likelihood under the alternative hypothesis.", minimum=0), "evidence": _p("Evidence/likelihood input required by the selected operation; see operation requirements."), "alpha_prior": _p("Positive Beta prior alpha shape.", minimum=0, default=1.0), "beta_prior": _p("Positive Beta prior beta shape.", minimum=0, default=1.0), "successes": _p("Observed successes for Beta-binomial update.", "integer", minimum=0), "trials": _p("Number of Bernoulli trials; successes cannot exceed trials.", "integer", minimum=0), "credible": _p("Credible-interval mass in (0,1).", minimum=0, maximum=1, default=0.95), "training": _p("Labeled training records for naive Bayes; format follows the implementation's categorical/Gaussian input contract.", "array"), "features": _p("Feature vector to classify with naive Bayes.", "array"), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",), op_requirements={"theorem": "prior, sensitivity and specificity", "posterior_odds": "prior plus likelihood_true and likelihood_false", "beta_binomial": "successes and trials; optional alpha_prior and beta_prior", "bayes_factor": "evidence and a defined likelihood input pair", "naive_bayes": "training and features"}),
    "algebra": _meta("Perform exact polynomial/rational, linear-algebra, composition and elementary calculus operations.", "Use for polynomial or matrix algebra; advanced_math is numeric and symbolic is optional SymPy-backed exact expression manipulation.", "Returns operation-specific exact/numeric results, matrix or polynomial strings, and formatted values where applicable.", {"op": _OP(("factor", "solve", "evaluate_poly", "derivative", "integral", "definite_integral_poly", "compose", "inverse_linear", "simplify_rational", "solve_system", "determinant", "inverse_matrix", "rank", "matrix_multiply", "function_value", "add", "subtract", "multiply")), "p": _p("Polynomial or expression input; accepted syntax is operation-specific.", "string"), "q": _p("Second polynomial/expression for binary polynomial operations.", "string"), "matrix": _p("Numeric matrix for matrix operations.", "array", items={"type": "array", "items": {"type": "number"}}), "vector": _p("Numeric vector for matrix operations.", "array", items={"type": "number"}), "x": _p("Evaluation point for evaluate_poly/function_value.", "number"), "expression": _p("Expression for derivative/integral operations where accepted.", "string"), "variable": _p("Variable name used in expression operations.", "string", default="x"), "a": _p("Lower bound or scalar operand depending on operation."), "b": _p("Upper bound or scalar operand depending on operation."), "n": _p("Approximation/subdivision count only for operations that accept it.", "integer", minimum=1), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",)),
    "dates": _meta("Operate on explicitly supplied ISO dates, datetimes and durations; no implicit current time or named time zones.", "Use for fixed-offset/date arithmetic; this does not model daylight-saving rules or timezone databases.", "Returns operation-specific date/datetime strings, counts or duration components; invalid ISO input and reversed/unsupported intervals are reported as errors.", {"op": _OP(("diff", "add", "business_days", "add_business_days", "age", "weekday", "duration", "parse")), "a": _p("Start/reference ISO date or datetime; required meaning depends on op.", "string"), "b": _p("End ISO date or datetime for diff/business_days.", "string"), "amount": _p("Numeric amount for duration or date addition, depending on op."), "value": _p("Duration amount for duration operation."), "unit": _p("Unit name for duration conversion.", "string"), "years": _p("Year offset for add operation.", "integer"), "months": _p("Month offset for add operation; month-end dates clamp to month end.", "integer"), "weeks": _p("Week offset for add operation.", "integer"), "days": _p("Day offset for add operation.", "integer"), "hours": _p("Hour offset for datetime add operation.", "integer"), "minutes": _p("Minute offset for datetime add operation.", "integer"), "seconds": _p("Second offset for datetime add operation.", "integer"), "holidays": _p("Explicit ISO dates to exclude from business-day counts.", "array", items={"type": "string", "format": "date"}), "format": _p("Explicit parsing format for parse operation, when supplied.", "string"), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",), op_requirements={"diff": "a and b", "business_days": "a and b", "add_business_days": "a and amount", "age/weekday": "a and optional reference date b", "add": "a plus one or more offsets", "duration": "duration input and unit", "parse": "a and optional format"}),
    "units": _meta("Convert units or check/compute dimensions and compound-unit quantities.", "Use convert for a scalar conversion; use quantity for arithmetic between quantities with unit checks.", "Returns converted values/dimensions or a dimensionally checked expression; unsupported units and incompatible dimensions are errors.", {"op": _OP(("list_units", "dimension", "dimensional_check", "quantity", "convert")), "value": _p("Scalar magnitude for convert; may be omitted for other operations."), "from_unit": _p("Source unit for conversion.", "string"), "to_unit": _p("Target unit for conversion or result quantity.", "string"), "category": _p("Optional unit category filter for list_units.", "string"), "unit": _p("Unit expression for dimension checks.", "string"), "lhs": _p("Left compound-unit expression for dimensional_check.", "string"), "rhs": _p("Right compound-unit expression for dimensional_check.", "string"), "operation": _p("Quantity operation.", "string", enum=("add", "sub", "mul", "div", "compare")), "a": _p("Left quantity object or value, depending on operation."), "b": _p("Right quantity object or value, depending on operation."), "exponent": _p("Numeric power for dimension/quantity exponent operations."), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",)),
    "currency": _meta("Perform deterministic currency arithmetic using caller-supplied rates; no exchange rate is fetched.", "Use convert only when you supply the rate and its provenance/date; other ops calculate formatting, split, loans and cash-flow metrics.", "Returns monetary values with ISO minor-unit handling, formatted strings and rate/source/date fields when supplied; IRR may report no solution or multiple-root ambiguity.", {"op": _OP(("convert", "format", "split", "compound", "loan", "npv", "irr")), "amount": _p("Amount for conversion/formatting/splitting."), "code": _p("ISO 4217 currency code for formatting.", "string"), "from_code": _p("Source ISO currency code.", "string"), "to_code": _p("Target ISO currency code.", "string"), "rate": _p("Caller-supplied conversion rate; its direction is from_code to to_code.", minimum=0), "as_of": _p("Optional date associated with the supplied rate.", "string", fmt="date"), "source": _p("Optional provenance label for the supplied rate.", "string"), "total": _p("Total bill amount for splitting."), "people": _p("Number of people sharing a bill.", "integer", minimum=1), "tip_percent": _p("Tip percentage for split operation.", minimum=0, default=0), "tax_percent": _p("Tax percentage for split operation.", minimum=0, default=0), "principal": _p("Loan principal."), "annual_rate_percent": _p("Annual interest rate in percent.", minimum=0), "years": _p("Loan term in years.", minimum=0), "compounds_per_year": _p("Compounding frequency per year.", "integer", minimum=1, default=12), "months": _p("Optional term in months where accepted.", "integer", minimum=1), "cashflows": _p("Ordered cash-flow sequence for NPV/IRR.", "array", items={"type": "number"}), "rate_percent": _p("Annual discount/growth rate in percent where applicable."), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",)),
    "compare": _meta("Compute differences, ratios, confidence intervals, contingency measures or regression comparisons.", "Use for two-value comparisons or compact inference; use correlation/regression for a full association/model workflow.", "Returns the selected contrast/interval/test fields; the result names the direction and method used.", {"op": _OP(("diff", "proportion_ci", "odds_ratio", "risk_ratio", "rate_ci", "correlation_ci", "mean_diff_ci", "theil_sen", "weighted_regression")), "a": _p("First scalar/sample/count, depending on operation."), "b": _p("Second scalar/sample/count, depending on operation."), "c": _p("Third contingency-table count when applicable.", minimum=0), "d": _p("Fourth contingency-table count when applicable.", minimum=0), "x": _p("First paired predictor/sample for regression or correlation CI.", "array", items={"type": "number"}), "y": _p("Second paired response/sample.", "array", items={"type": "number"}), "weights": _p("Positive observation weights for weighted regression.", "array", items={"type": "number", "exclusiveMinimum": 0}), "successes": _p("Success count for proportion interval.", "integer", minimum=0), "n": _p("Sample size for proportion interval.", "integer", minimum=1), "trials": _p("Trial count where operation uses two-proportion inputs.", "integer", minimum=1), "events": _p("Event count for rate interval.", "integer", minimum=0), "exposure": _p("Positive exposure for rate interval.", minimum=0), "r": _p("Correlation coefficient for Fisher-z interval; must be in [-1,1].", minimum=-1, maximum=1), "confidence": _p("Confidence level in (0,1).", minimum=0, maximum=1, default=0.95), "method": _p("Interval method where supported.", "string", enum=("wilson", "clopper_pearson", "exact", "normal")), "percents": _p("Include percentage-scaled differences when true.", "boolean", default=False), "per": _p("Rate scale denominator.", minimum=0, default=1.0), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",)),
    "physics": _meta("Solve a named classical/general physics equation using SI-unit input values.", "Use for deterministic equation calculations; all numeric inputs are SI unless the operation states otherwise.", "Returns solved quantity with equation/method and SI-unit result; missing, inconsistent, or physically invalid inputs fail rather than being silently inferred.", {"op": _p("Equation identifier from the supported physics operations.", "string"), "mass": _p("Mass in kilograms where required.", minimum=0), "velocity": _p("Velocity in metres per second where required."), "digits": _DIGITS, "rounding": _ROUNDING, "distance": _p("Distance in metres where required.", minimum=0), "time": _p("Time in seconds where required.", minimum=0), "acceleration": _p("Acceleration in metres per second squared where required."), "force": _p("Force in newtons where required."), "energy": _p("Energy in joules where required."), "power": _p("Power in watts where required."), "temperature": _p("Temperature in kelvin where required.", minimum=0), "pressure": _p("Pressure in pascals where required.", minimum=0), "volume": _p("Volume in cubic metres where required.", minimum=0), "frequency": _p("Frequency in hertz where required.", minimum=0)}, required=("op",)),
    "quantum_astro": _meta("Calculate a named quantum, relativity, or astronomy relation using SI inputs unless a field name specifies otherwise.", "Use the operation whose name matches the physical relation; constants are returned with their stated source/label and are not inferred from current data.", "Returns computed quantities and units plus operation-specific constants/assumptions; invalid physical domains are errors.", {"op": _p("Supported relation identifier (for example photon, kepler, parallax, or schwarzschild).", "string", enum=("photon", "de_broglie", "uncertainty", "bohr", "blackbody", "photoelectric", "compton", "relativity", "gamma", "velocity_addition", "relativistic_doppler", "kepler", "orbit", "vis_viva", "magnitude", "parallax", "hubble", "schwarzschild", "roche", "hill_sphere", "synodic", "angular_size", "stellar", "constants")), "wavelength_m": _p("Wavelength in metres for photon-related operations.", minimum=0), "delta_x_m": _p("Position uncertainty in metres for uncertainty relation.", minimum=0), "delta_t_s": _p("Time uncertainty in seconds where used.", minimum=0), "n_final": _p("Final principal quantum number for Bohr transition operations.", "integer", minimum=1), "radius_m": _p("Radius in metres where required.", minimum=0), "mass_kg": _p("Mass in kilograms where required.", minimum=0), "semi_major_axis_m": _p("Semi-major axis in metres for orbital operations.", minimum=0), "absolute_magnitude": _p("Absolute magnitude for distance-modulus operation."), "distance_pc": _p("Distance in parsecs where required.", minimum=0), "luminosity_w": _p("Luminosity in watts where required.", minimum=0), "distance_mpc": _p("Distance in megaparsecs for Hubble-law operation.", minimum=0), "velocity_km_s": _p("Velocity in kilometres per second for Hubble-law operation.", minimum=0), "frequency_hz": _p("Frequency in hertz for photon energy.", minimum=0), "energy_ev": _p("Energy in electronvolts for photon/wavelength conversion."), "proper_time_s": _p("Proper time in seconds for relativity.", minimum=0), "proper_length_m": _p("Proper length in metres for relativity.", minimum=0), "period_s": _p("Orbital/oscillation period in seconds where required.", minimum=0), "apparent_magnitude": _p("Apparent magnitude for distance modulus."), "distance_m": _p("Distance in metres where required.", minimum=0), "temperature_k": _p("Temperature in kelvin for blackbody relations.", minimum=0), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",)),
    "advanced_math": _meta("Run numerical calculus, vector/complex/geometry, linear algebra, interpolation and ODE operations.", "Use for numeric approximations with reported method/error; use algebra for exact polynomial/matrix work and symbolic for exact SymPy expressions.", "Returns numeric results and, where applicable, method, convergence, residual/error estimate and approximation status.", {"op": _p("Numeric operation identifier; operation-specific inputs are required.", "string"), "expression": _p("Safe expression string for calculus/root/ODE operations.", "string"), "x": _p("Evaluation point or x-coordinate as required."), "a": _p("Lower bound/bracket endpoint depending on operation."), "b": _p("Upper bound/bracket endpoint depending on operation."), "x0": _p("Initial guess for iterative root/fixed-point operations."), "x1": _p("Second initial guess for secant iteration."), "variable": _p("Variable name in an expression.", "string", default="x"), "u": _p("First vector/complex operand, depending on op."), "v": _p("Second vector/complex operand, depending on op."), "matrix": _p("Numeric matrix for linear-algebra operations.", "array", items={"type": "array", "items": {"type": "number"}}), "vector": _p("Vector or right-hand side for a linear-algebra operation.", "array", items={"type": "number"}), "xs": _p("Interpolation x-coordinates.", "array", items={"type": "number"}), "ys": _p("Interpolation y-coordinates aligned with xs.", "array", items={"type": "number"}), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",)),
    "compsci": _meta("Calculate computer-science quantities such as complexity, encoding, queueing, networking, reliability and storage checks.", "Use for a named deterministic CS calculation; not for security assessment of a real system.", "Returns the selected metric, units/assumptions, and operation-specific details; invalid capacities/probabilities are rejected.", {"op": _p("Named computer-science calculation to perform.", "string"), "n": _p("Input size or count, as required by operation.", minimum=0), "base": _p("Radix for base conversion.", "integer", minimum=2, maximum=36), "bits": _p("Bit width or bit count, depending on operation.", "integer", minimum=0), "bytes": _p("Byte count where required.", minimum=0), "parallel_fraction": _p("Parallelizable fraction for Amdahl/Gustafson calculations; [0,1].", minimum=0, maximum=1), "processors": _p("Processor count.", "integer", minimum=1), "arrival_rate": _p("Arrival rate for queueing calculations.", minimum=0), "service_rate": _p("Service rate for queueing calculations; must exceed arrival rate for stable M/M/1.", minimum=0), "latency": _p("Latency in seconds where required.", minimum=0), "bandwidth": _p("Bandwidth in bits/second or operation-defined units.", minimum=0), "data": _p("Input data, string/sequence shape depends on operation.", "string"), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",)),
    "exact": _meta("Perform exact Decimal/Fraction and integer operations, arbitrary-precision evaluation, and simplified radical calculations.", "Use when exactness or very large integer arithmetic matters; evaluate is usually simpler for routine numeric expressions.", "Returns exact integer/rational/decimal representations and formatted output; operations enforce configured size/resource limits.", {"op": _p("Exact operation identifier.", "string"), "a": _p("First exact integer/rational/decimal operand as accepted by the operation."), "b": _p("Second exact operand for binary operations."), "n": _p("Integer input for factorial, combinatorics, prime and modular operations.", "integer"), "values": _p("Sequence of exact operands for aggregate operations.", "array"), "expression": _p("Expression for arbitrary-precision evaluation.", "string"), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",)),
    "chemistry": _meta("Calculate formula composition, molar mass, stoichiometry, solution chemistry, equilibrium, Nernst, or radioactive decay.", "Use for formula-based chemistry calculations; formula syntax supports the parser's documented groups/hydrates/charges.", "Returns operation-specific quantities, units, parsed composition and assumptions; invalid formulae or chemical-domain values are errors.", {"op": _p("Chemistry operation identifier.", "string"), "formula": _p("Chemical formula to parse, where required.", "string"), "equation": _p("Balanced/reaction equation text where accepted by stoichiometry operations.", "string"), "moles": _p("Amount of substance in moles where required.", minimum=0), "mass_g": _p("Mass in grams where required.", minimum=0), "volume_l": _p("Volume in litres where required.", minimum=0), "concentration": _p("Concentration in mol/L where required.", minimum=0), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",)),
    "signal": _meta("Analyze or transform finite discrete signals with Fourier, spectral, convolution, smoothing, peak and FIR operations.", "Use for evenly sampled numeric sequences under the supplied sample-rate assumptions; this is not an audio-file decoder.", "Returns arrays/scalars/specifications for the selected deterministic signal operation; FFT/window and filter assumptions are included where applicable.", {"op": _p("Signal-processing operation identifier.", "string"), "values": _p("Finite sample sequence.", "array", items={"type": "number"}), "x": _p("First input sequence for binary signal operations.", "array", items={"type": "number"}), "y": _p("Second input sequence for binary signal operations.", "array", items={"type": "number"}), "sample_rate": _p("Positive sampling frequency in samples per second.", minimum=0), "window": _p("Window name or configuration for windowed operations.", "string"), "method": _p("Method selector accepted by the operation.", "string"), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",)),
    "optimization": _meta("Run deterministic scalar/vector optimization, nonlinear least squares or linear programming with convergence diagnostics.", "Use for optimization/fitting problems; inspect convergence and residuals rather than treating a returned candidate as proof of a global optimum.", "Returns candidate solution, objective/residuals, termination/convergence and iteration details appropriate to the selected algorithm.", {"op": _p("Optimization operation identifier.", "string"), "expression": _p("Objective or residual expression where accepted.", "string"), "x0": _p("Initial parameter vector/guess for iterative algorithms.", "array", items={"type": "number"}), "bounds": _p("Optional bounds in the operation's documented per-parameter form.", "array"), "A": _p("Constraint matrix for linear programming.", "array", items={"type": "array", "items": {"type": "number"}}), "b": _p("Constraint/right-hand-side vector.", "array", items={"type": "number"}), "c": _p("Objective coefficient vector for linear programming.", "array", items={"type": "number"}), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op",)),
    "plot": _meta("Create deterministic SVG plots from explicit data or a supported function specification.", "Use when a visual representation is requested; provide data/spec explicitly instead of expecting external data or browser rendering.", "Returns SVG markup, normalized plot specification and underlying plotted data; no external network or file write occurs.", {"spec": _p("Plot specification object (type, labels, series/options) as accepted by plot.", "object"), "data": _p("Explicit plot data when not embedded in spec.", "array"), "type": _p("Plot type when using keyword form.", "string", enum=("line", "scatter", "bar", "histogram", "function")), "title": _p("Optional plot title.", "string"), "x": _p("Explicit x coordinates or expression domain, based on plot type.", "array"), "y": _p("Explicit y values aligned with x for data plots.", "array"), "expression": _p("Safe expression for function plots.", "string"), "digits": _DIGITS, "rounding": _ROUNDING}, required=()),
    "symbolic": _meta("Use optional SymPy for allowlisted symbolic algebra, calculus, roots, sums/products, ODE solving and LaTeX.", "Requires the symbolic extra; use algebra for built-in polynomial/matrix operations and advanced_math for numeric approximations.", "Returns symbolic expression/solution or LaTeX; execution is isolated and time-bounded, and unavailable dependencies produce an explicit error.", {"op": _p("Symbolic operation identifier.", "string"), "expression": _p("Expression in the supported symbolic input language.", "string"), "equation": _p("Equation/expression to solve where required.", "string"), "ics": _p("Initial conditions mapping/sequence for supported differential-equation solving.", "object"), "variable": _p("Variable name.", "string", default="x"), "substitutions": _p("Mapping of variable names to replacement expressions/values.", "object"), "timeout": _p("Maximum operation time in seconds.", "number", minimum=0.1, maximum=120, default=30.0), "isolated": _p("Run in an isolated worker process.", "boolean", default=True)}, required=("op",)),
    "board_template": _meta("Produce a read-only SQL template and exact invocation for an operator-configured board query command.", "Use to prepare a query for an external read-only board-query tool; this tool does not itself execute SQL.", "Returns SQL text, command guidance and selected board/project identifiers; no board data is fetched.", {"template": _p("Named supported SQL template.", "string"), "board": _p("Optional board identifier.", "string"), "project": _p("Optional project identifier.", "string")}, required=("template",)),
    "board_stats": _meta("Reconcile and format board statistics from caller-provided counts/rows, optionally through an explicitly configured read-only query executable.", "Supply counts or rows for deterministic reporting; an external query runs only when BOARD_QUERY_BIN is configured.", "Returns stage counts, percentages and deltas; when total is supplied, stage sums must reconcile or the call errors rather than adjusting values.", {"counts": _p("Mapping of stage/status names to nonnegative integer counts.", "object"), "rows": _p("Rows from the board query, when supplied.", "array", items={"type": "object"}), "total": _p("Expected total; supplied counts must sum exactly to it.", "integer", minimum=0), "yesterday": _p("Prior-period counts used to calculate deltas.", "object"), "template": _p("Optional board query template identifier.", "string"), "board": _p("Optional board identifier, subject to operator allowlist.", "string"), "project": _p("Optional project identifier.", "string"), "digits": _DIGITS, "rounding": _ROUNDING}, required=()),
    "format_number": _meta("Format a finite number deterministically with decimal rounding and optional separators/percent sign.", "Use for presentation only; preserve raw numeric outputs for calculations.", "Returns the same formatted string in result and formatted fields.", {"value": _p("Finite numeric value to format."), "digits": _p("Digits after the decimal point.", "integer", minimum=0, maximum=15, default=2), "rounding": _ROUNDING, "thousands": _p("Use thousands separators.", "boolean", default=False), "percent": _p("Append percent formatting according to formatter semantics; input is not implicitly multiplied unless formatter does so.", "boolean", default=False)}, required=("value",)),
    "batch": _meta("Execute a short ordered chain of stats-mcp tools on the server, substituting earlier result fields through $ref.", "Use to keep intermediate calculations out of the model context; keep chains small and use stop on failure unless independent continuation is intended.", "Returns each step's result/status; failed-step dependents are skipped, and on_error=continue does not fabricate missing values.", {"steps": _p("Ordered steps; each item has id, tool and arguments. Arguments may contain {\"$ref\": \"step_id.result_path\"}.", "array", items={"type": "object", "properties": {"id": {"type": "string"}, "tool": {"type": "string"}, "arguments": {"type": "object"}}, "required": ["id", "tool", "arguments"]}), "on_error": _p("Stop at first failed step or continue independent steps.", "string", enum=("stop", "continue"), default="stop")}, required=("steps",)),
    # New tools scheduled by the catalog/inference branches. Their contracts
    # are described from the implementation notes supplied by that worker;
    # exact op-dependent requirements remain in input_schema metadata.
    "mixed_effects_regression": _meta("Fit a grouped linear mixed-effects regression with fixed effects and group-level random intercepts.", "Use when observations are clustered/repeated within groups; use regression_analysis for ordinary least squares without group structure.", "Returns fixed/random-effect estimates, variance components, convergence diagnostics and model-fit method information.", {"x": _p("Rows-by-feature predictor matrix; each row is an observation.", "array", items={"type": "array", "items": {"type": "number"}}), "y": _p("Continuous outcomes aligned with predictor rows.", "array", items={"type": "number"}), "groups": _p("Group label per observation; labels identify independent clusters.", "array", items={"type": ["string", "integer"]}), "method": _p("Likelihood estimation method.", "string", enum=("reml", "ml"), default="reml"), "max_iter": _p("Maximum scalar optimizer iterations; accepted range is 20..1000.", "integer", minimum=20, maximum=1000, default=200), "digits": _DIGITS, "rounding": _ROUNDING}, required=("x", "y", "groups")),
    "unsupervised": _meta("Run deterministic PCA or k-means clustering on a rows-by-features numeric matrix.", "Choose PCA to obtain sample-covariance eigenvalues, variance ratios, loadings and scores; choose k-means to partition observations. Standardization scales each column by its sample SD; initialization is deterministic, not random.", "PCA returns eigenvalues, variance ratios, loadings and observation scores; k-means returns zero-based labels, centers, counts, inertia and convergence diagnostics. Constant columns and invalid dimensions/cluster counts are errors.", {"op": _OP(("pca", "kmeans")), "x": _p("Rows-by-feature numeric input matrix; requires finite values and a nonempty rectangular shape.", "array", items={"type": "array", "items": {"type": "number"}}), "components": _p("Number of PCA components; integer from 1 through the number of features. Only valid for pca.", "integer", minimum=1), "k": _p("Number of clusters; integer from 1 through min(number of observations, 20). Only valid for kmeans.", "integer", minimum=1, maximum=20), "standardize": _p("Standardize each feature by its sample standard deviation before fitting.", "boolean", default=False), "max_iter": _p("Maximum k-means iterations, 1..1000; only valid for kmeans.", "integer", minimum=1, maximum=1000, default=300), "tolerance": _p("Positive k-means convergence tolerance; only valid for kmeans.", "number", exclusiveMinimum=0, default=1e-8), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op", "x"), op_requirements={"pca": "x; components optional; k is invalid", "kmeans": "x and k; components is invalid"}),
    "timeseries_model": _meta("Fit simple autoregressive forecasting or seasonal decomposition/forecasting to an ordered series.", "Use for built-in model-based forecasting/decomposition; use timeseries for deterministic transforms such as deltas, rolling statistics and index rebasing.", "AR returns fitted coefficients, forecasts and explicitly approximate innovation-only intervals; seasonal decomposition returns components, while seasonal forecast returns forecasts without prediction intervals.", {"op": _OP(("ar_forecast", "seasonal_decompose", "seasonal_forecast")), "values": _p("Finite observations in time order.", "array", items={"type": "number"}), "order": _p("Autoregressive model order; required for ar_forecast and validated against the series length/resource bound.", "integer", minimum=0), "period": _p("Seasonal period; required for seasonal_decompose and seasonal_forecast and must be feasible for the series length.", "integer", minimum=2), "steps": _p("Forecast horizon; 0 returns no future values and positive values are bounded by the implementation.", "integer", minimum=0, default=0), "digits": _DIGITS, "rounding": _ROUNDING}, required=("op", "values"), op_requirements={"ar_forecast": "values and order; steps defaults to 0", "seasonal_decompose": "values and period; steps must remain 0", "seasonal_forecast": "values and period; steps defaults to 0"}),
    "time_analysis": _meta("Canonical time-analysis entry point for series transforms, time-series models and survival analysis.", "Choose deterministic transforms with timeseries; choose timeseries_model for forecasts/decomposition; choose survival for censored event times; dates handles explicit calendar arithmetic.", "Returns the selected underlying tool result.", {"tool": _p("Registered time-analysis tool.", "string", enum=("timeseries", "dates", "survival", "timeseries_model")), "arguments": _p("Arguments for the selected tool.", "object")}, required=("tool",)),
    "physical_science": _meta("Canonical physical-science entry point for classical physics and quantum/astronomy calculations.", "Choose physics for mechanics, fluids, thermo, waves or EM; choose quantum_astro for quantum, relativity and astronomy. Chemistry and computer science are separate tools.", "Returns the selected underlying tool result.", {"tool": _p("Registered physical-science tool.", "string", enum=("physics", "quantum_astro")), "arguments": _p("Arguments for the selected tool.", "object")}, required=("tool",)),
    "measurement": _meta("Canonical measurement entry point for unit-aware measurement and caller-rated currency calculations.", "Choose units for dimensional conversion/arithmetic and currency for caller-supplied FX rates and monetary calculations; use evidence_metrics for uncertainty/agreement/diagnostics.", "Returns the selected underlying tool result.", {"tool": _p("Registered measurement tool.", "string", enum=("units", "currency")), "arguments": _p("Arguments for the selected tool.", "object")}, required=("tool",)),
    "signal_analysis": _meta("Canonical signal-analysis entry point for signal processing and numerical optimization.", "Choose signal for sequence transforms, spectra and filters; choose optimization for fitting/search algorithms. Plotting is available separately.", "Returns the selected underlying tool result.", {"tool": _p("Registered signal-analysis tool.", "string", enum=("signal", "optimization")), "arguments": _p("Arguments for the selected tool.", "object")}, required=("tool",)),
    "board_analysis": _meta("Canonical board-analysis entry point for read-only SQL template generation and reconciled board summaries.", "Use board_template to generate a command/query template and board_stats to format supplied counts or query results. Board reads occur only when explicitly configured by the operator.", "Returns the selected underlying tool result.", {"tool": _p("Registered board-analysis tool.", "string", enum=("board_template", "board_stats")), "arguments": _p("Arguments for the selected tool.", "object")}, required=("tool",)),
    "math": _meta("Canonical general mathematical entry point for arithmetic, algebra, exact/symbolic operations and number formatting.", "Use this for routine calculation or expression work. Choose a specialized family for regression/association, time analysis, physical science, measurement, signal analysis, or statistics.", "Returns the selected underlying tool result.", {"tool": _p("Registered general-math tool.", "string", enum=("evaluate", "arithmetic", "percent_ratio", "algebra", "advanced_math", "exact", "symbolic", "format_number")), "arguments": _p("Arguments for the selected tool.", "object")}, required=("tool",)),
    "association_analysis": _meta("Canonical association-analysis entry point for correlation, linear/logistic/count regression and comparison.", "Choose correlation for association coefficients, regression variants to model outcomes, or compare for compact contrasts and intervals. Mixed-effects regression accounts for grouped/repeated observations.", "Returns the selected underlying tool result.", {"tool": _p("Registered association-analysis tool.", "string", enum=("correlation", "regression", "logistic_regression", "multivariate_logistic_regression", "count_regression", "mixed_effects_regression", "compare")), "arguments": _p("Arguments for the selected tool.", "object")}, required=("tool",)),
    "descriptive_statistics": _meta("Canonical descriptive-statistics entry point for sample summaries and standard distribution calculations.", "Choose describe for an observed numeric sample; choose distribution for a named probability distribution function or moments.", "Returns the selected underlying tool result.", {"tool": _p("Registered descriptive-statistics tool.", "string", enum=("describe", "distribution")), "arguments": _p("Arguments for the selected tool.", "object")}, required=("tool",)),
    "inferential_statistics": _meta("Canonical inferential-statistics entry point for tests, prospective power, Bayesian calculations, multiplicity, survival and meta-analysis.", "Use hypothesis for observed-data tests, power_analysis for prospective design, multiple_testing for p-value adjustment, and meta_analysis for study-level effect estimates; choose bayes/survival for their distinct models.", "Returns the selected underlying tool result.", {"tool": _p("Registered inferential-statistics tool.", "string", enum=("hypothesis", "power_analysis", "multiple_testing", "bayes", "meta_analysis", "survival")), "arguments": _p("Arguments for the selected tool.", "object")}, required=("tool",)),
    "evidence_metrics": _meta("Canonical evidence-metrics entry point for measurement uncertainty, agreement/reliability and diagnostic performance.", "Choose uncertainty for first-order propagation, agreement for paired-method/reliability analysis, or diagnostic for confusion-table/ROC metrics.", "Returns the selected underlying tool result.", {"tool": _p("Registered evidence-metrics tool.", "string", enum=("diagnostic", "agreement", "uncertainty")), "arguments": _p("Arguments for the selected tool.", "object")}, required=("tool",)),
}

# The **kwargs-backed scientific tools cannot be described by inspect.signature.
# Their dispatchers already define finite operation tables; derive enums from
# those tables so the advertised op values cannot silently drift from code.
# The imports are local/stdlib-only and are already loaded by server.py.
def _install_operation_enum(tool_name: str, operations) -> None:
    prop = TOOL_METADATA[tool_name]["properties"].get("op")
    if prop is not None:
        prop["enum"] = sorted(operations)


try:
    import advanced as _advanced
    import chemistry as _chemistry
    import compsci as _compsci
    import exact as _exact
    import physics as _physics
    import physics_em as _physics_em
    import quantum_astro as _quantum_astro
    import signal_opt as _signal_opt
    import symbolic as _symbolic

    _install_operation_enum("advanced_math", _advanced._OPS)
    _install_operation_enum("chemistry", _chemistry._OPS)
    _install_operation_enum("compsci", _compsci._OPS)
    _install_operation_enum("exact", _exact._OPS)
    _install_operation_enum("physics", set(_physics._OPS) | set(_physics_em._HANDLERS))
    _install_operation_enum("quantum_astro", {
        "photon", "de_broglie", "uncertainty", "bohr", "blackbody",
        "photoelectric", "compton", "relativity", "gamma",
        "velocity_addition", "relativistic_doppler", "kepler", "orbit",
        "vis_viva", "magnitude", "parallax", "hubble", "schwarzschild",
        "roche", "hill_sphere", "synodic", "angular_size", "stellar",
        "constants"})
    _install_operation_enum("signal", _signal_opt._OPS)
    _install_operation_enum("optimization", {
        "nelder_mead", "minimize_bounded", "gradient_descent",
        "conjugate_gradient", "bfgs", "nonlinear_least_squares",
        "curve_fit", "linear_program", "lp", "simplex", "gradient",
        "hessian", "diagnostics"})
    _install_operation_enum("symbolic", _symbolic._OPS)
except (ImportError, AttributeError):  # pragma: no cover - packaging fallback
    # A missing implementation module is surfaced by the server itself. Keep
    # metadata importable for static documentation tooling in that case.
    pass

TOOL_METADATA["board_stats"]["annotations"]["openWorldHint"] = True
TOOL_METADATA["batch"]["annotations"]["openWorldHint"] = True
# Explicit disambiguation notes make neighboring tool purposes mutually clear
# to clients while preserving distinct, typed operations.
TOOL_METADATA["association_analysis"]["avoid"] = (
    "Not for calendar arithmetic or time-series forecasting/decomposition; use time_analysis.")
TOOL_METADATA["time_analysis"]["avoid"] = (
    "Not for cross-sectional association/regression; use association_analysis. "
    "Not for PCA or clustering; use unsupervised.")
TOOL_METADATA["math"]["avoid"] = (
    "Not for dates, durations or chronological series models; use time_analysis.")
TOOL_METADATA["batch"]["avoid"] = (
    "This tool only sequences server-side calls; it does not compute a statistical result. "
    "Use unsupervised for PCA or k-means on one numeric matrix.")
TOOL_METADATA["unsupervised"]["avoid"] = (
    "This is only PCA or k-means on numeric matrices, not general call sequencing; use batch for that.")
TOOL_METADATA["board_analysis"]["avoid"] = (
    "This is for board SQL templates and reconciled board counts, not chemical formulas or stoichiometry; use chemistry.")
TOOL_METADATA["chemistry"]["avoid"] = (
    "This is for chemistry formula/stoichiometry calculations, not board task analytics; use board_analysis.")
TOOL_METADATA["descriptive_statistics"]["avoid"] = (
    "Summarizes a numeric sample or standard distribution; it does not parse chemical formulas; use chemistry.")
TOOL_METADATA["evidence_metrics"]["avoid"] = (
    "This quantifies measurement uncertainty, agreement and diagnostic accuracy; use unsupervised only for PCA or clustering.")
TOOL_METADATA["inferential_statistics"]["avoid"] = (
    "Performs statistical calculations, not generic call orchestration; use batch only when chaining tool calls.")
TOOL_METADATA["measurement"]["avoid"] = (
    "Handles physical units and caller-supplied currency rates, not chemical composition; use chemistry for formula calculations.")
TOOL_METADATA["physical_science"]["avoid"] = (
    "Use chemistry for chemical formula/stoichiometry operations; this tool covers physics, quantum and astronomy.")
TOOL_METADATA["signal_analysis"]["avoid"] = (
    "Use chemistry for chemical formula/stoichiometry operations; this tool handles signal transforms and optimization.")


# Corrected operation contracts.  Dispatch tables are authoritative: do not
# advertise guessed aliases, or reject a supported value solely to make a
# schema appear more specific.  Variadic tools validate their own inputs.
def _prop(name, field, description, typ="number", **kwargs):
    TOOL_METADATA[name]["properties"][field] = _p(description, typ, **kwargs)


def _enum(name, field, values):
    TOOL_METADATA[name]["properties"][field]["enum"] = list(values)


_ROUNDING["enum"] = ["half_even", "half_up", "down", "up"]
_enum("arithmetic", "op", "add subtract multiply divide modulo floor_divide power root log_base gcd lcm comb perm hypot atan2 min max average difference sum product mean sqrt cbrt square cube reciprocal abs floor ceil trunc exp ln log10 log2 factorial gamma sin cos tan asin acos atan sinh cosh tanh degrees radians is_prime prime_factors to_fraction continued_fraction scientific".split())
_enum("hypothesis", "test", "t_one_sample mean_ci median_ci variance_ci sd_ci t_two_sample t_welch t_paired z_one_sample proportion_z proportion_ci chi_square_gof chi_square_independence kruskal_wallis friedman anova_oneway mann_whitney wilcoxon sample_size_mean sample_size_proportion".split())
_enum("algebra", "op", "add subtract multiply divide compose definite_integral_poly derivative determinant evaluate_poly expand factor function_value integral inverse_linear inverse_matrix matrix_multiply rank simplify simplify_rational solve solve_system".split())
_enum("multiple_testing", "method", ["holm", "bh", "benjamini-hochberg", "benjamini_hochberg"])
_enum("count_regression", "family", ["poisson", "negative_binomial"])
_enum("dates", "op", ["diff", "add", "business_days", "add_business_days", "age", "weekday", "duration", "parse", "format"])
_enum("compare", "method", ["wilson", "clopper_pearson", "welch", "pooled"])
_enum("correlation", "p_method", ["asymptotic", "permutation"])
_enum("timeseries", "op", "deltas percent_changes rolling_mean rolling_median rolling_sd ema cagr compound_projection linear_forecast moving_average_forecast autocorrelation rebase_index summary".split())
_enum("units", "operation", ["add", "sub", "mul", "div", "pow", "sqrt", "compare"])
for field in ("a", "b"):
    TOOL_METADATA["units"]["properties"][field] = {
        "type": "object", "description": "Quantity operand: finite value and dimensional unit expression.",
        "properties": {"value": _p("Numeric quantity magnitude."), "unit": _p("Physical unit expression, e.g. kg*m/s^2.", "string")},
        "required": ["value", "unit"], "additionalProperties": False}
_prop("regression", "predict", "Scalar predictor for simple/polynomial OLS, or a single numeric feature row for multiple OLS.", ["number", "array"], items={"type": "number"})
_prop("logistic_regression", "predict", "Single numeric predictor for probability prediction.")
_prop("multivariate_logistic_regression", "predict", "One numeric feature row matching the fitted predictor count.", "array", items={"type": "number"})
_prop("bayes", "evidence", "Ordered nonnegative likelihood ratios for posterior_odds.", "array", items={"type": "number", "minimum": 0})
_prop("bayes", "features", "Nonempty feature-name/value mapping for classification; numeric features use Gaussian likelihood, categorical strings use Laplace smoothing.", "object")
_prop("bayes", "training", "Labeled examples with label and features mapping; at least two rows for naive_bayes.", "array", items={"type": "object", "properties": {"label": {"description": "Class label."}, "features": {"type": "object"}}, "required": ["label", "features"]})
for field in ("amount", "rate", "total", "tip_percent", "tax_percent"):
    TOOL_METADATA["currency"]["properties"][field]["type"] = ["number", "string"]
    TOOL_METADATA["currency"]["properties"][field]["description"] += " Decimal strings are accepted for exact conversion/splitting."
_prop("plot", "spec", "Chart specification object or chart kind string (line, scatter, bar, histogram, function).", ["object", "string"])
_prop("plot", "kind", "Chart kind when supplying a flat chart specification.", "string", enum=["line", "scatter", "bar", "histogram", "function"])
_prop("plot", "series", "Series objects containing values, points or a function expression, depending on chart kind.", "array", items={"type": "object"})
_prop("plot", "values", "Numeric values for histogram or bar charts.", "array", items={"type": "number"})
_prop("plot", "categories", "Labels for categorical bars.", "array", items={"type": "string"})
_prop("plot", "bins", "Histogram bin count or explicit numeric bin boundaries.", ["integer", "array"], items={"type": "number"})
TOOL_METADATA["batch"]["properties"]["steps"]["items"]["required"] = ["tool", "arguments"]
TOOL_METADATA["batch"]["properties"]["steps"]["description"] += " Optional id defaults to the step's position-derived identifier."
TOOL_METADATA["time_analysis"]["description"] = "Canonical time-analysis entry point for chronological series transforms, time-series models and calendar arithmetic."
TOOL_METADATA["time_analysis"]["usage"] = "Choose timeseries for deterministic transforms, timeseries_model for forecasts/decomposition, or dates for calendar arithmetic; survival is in inferential_statistics."
TOOL_METADATA["time_analysis"]["properties"]["tool"]["enum"] = ["timeseries", "dates", "timeseries_model"]
TOOL_METADATA["mixed_effects_regression"]["usage"] = TOOL_METADATA["mixed_effects_regression"]["usage"].replace("regression_analysis", "regression")
TOOL_METADATA["regression"]["usage"] = "Use for continuous outcomes; logistic_regression models a binary outcome with one predictor, multivariate_logistic_regression with several predictors."
TOOL_METADATA["arithmetic"]["op_requirements"] = {"add/subtract/multiply/divide/power/root/log_base/modulo/floor_divide/comb/perm/hypot/atan2/average/difference": "a and b", "sqrt/cbrt/square/cube/reciprocal/abs/floor/ceil/trunc/exp/ln/log10/log2/factorial/gamma/sin/cos/tan/asin/acos/atan/sinh/cosh/tanh/degrees/radians/is_prime/prime_factors/to_fraction/continued_fraction/scientific": "a", "sum/product/mean": "values"}
TOOL_METADATA["unsupervised"]["op_requirements"] = {"kmeans": "x and k"}
TOOL_METADATA["timeseries_model"]["op_requirements"] = {"ar_forecast": "values and order", "seasonal_decompose/seasonal_forecast": "values and period"}
TOOL_METADATA["bayes"]["op_requirements"] = {"posterior_odds": "prior and evidence", "beta_binomial": "successes and trials", "bayes_factor": "likelihood_true and likelihood_false", "naive_bayes": "training and features"}

# Dispatched scientific operations accept different keys and shapes.  Describe
# common, verified parameters and keep unknown operation-specific keys open
# rather than falsely reject documented valid calls; the dispatcher validates
# each operation's exact domain and rejects unsupported arguments.
_VARIADIC = {"physics", "quantum_astro", "advanced_math", "compsci", "exact", "chemistry", "signal", "optimization", "plot", "symbolic"}
for _name in _VARIADIC:
    TOOL_METADATA[_name]["usage"] += " Operation-specific fields are validated by the dispatcher; see SPEC.md for the full parameter contract."

# Exact arithmetic accepts decimal, rational and integer text, including
# operation aliases normalized by its dispatcher.
for field in ("a", "b", "n"):
    TOOL_METADATA["exact"]["properties"][field]["type"] = ["number", "string"]
    TOOL_METADATA["exact"]["properties"][field]["description"] += " Exact numeric strings are supported."
_prop("exact", "values", "Exact operands supplied as JSON numbers or numeric/rational strings.", "array", items={"type": ["number", "string"]})
_prop("exact", "digits", "Requested decimal display precision, up to 2000 digits.", "integer", minimum=0, maximum=2000)
try:
    _enum("exact", "op", sorted(set(_exact._OPS) | set(_exact._ALIASES)))
    _enum("compsci", "op", sorted(set(_compsci._OPS) | set(_compsci._ALIASES)))
    _enum("optimization", "op", sorted(_signal_opt._OPS))
except NameError:  # pragma: no cover - import failure is reported by server
    pass
# Exact accepts hyphen/space/case aliases too; list canonical identifiers in
# descriptions but permit the dispatcher to normalize other spellings.
for _name in ("exact", "compsci"):
    _ops = TOOL_METADATA[_name]["properties"]["op"]
    _ops["description"] += " Supported identifiers: " + ", ".join(_ops["enum"]) + ". The dispatcher normalizes supported aliases."
    _ops.pop("enum")
for field in ("x", "u", "v"):
    TOOL_METADATA["advanced_math"]["properties"][field]["type"] = ["number", "array"]
    TOOL_METADATA["advanced_math"]["properties"][field]["description"] += " Numeric vector/array for operations that require one."
_prop("advanced_math", "z", "Complex operand as number, [real, imag], or object with real/imag.", ["number", "array", "object"])
_prop("advanced_math", "w", "Second vector or complex operand as appropriate for op.", ["number", "array", "object"])
_prop("advanced_math", "point", "Evaluation point; numeric or symbolic infinity where supported.", ["number", "string"])
_prop("advanced_math", "points", "Numeric coordinate rows for geometry/interpolation.", "array")
_prop("optimization", "x0", "Initial point; a scalar for one-variable optimization, or a numeric vector.", ["number", "array"])
# Actual LP coefficient names, rather than the non-existent generic A field.
TOOL_METADATA["optimization"]["properties"].pop("A", None)
for field in ("A_ub", "A_eq"):
    _prop("optimization", field, "Linear constraint coefficient rows (inequality or equality, respectively).", "array", items=_NUMS)
for field in ("b_ub", "b_eq"):
    _prop("optimization", field, "Linear constraint right-hand-side values.", "array", items={"type": "number"})
_prop("chemistry", "reactants", "Reactant species list; formula strings or objects with formula, coefficient and operation-specific amounts/concentrations.", "array", items={"type": ["string", "object"]})
_prop("chemistry", "products", "Product species list; formula strings or species objects depending on operation.", "array", items={"type": ["string", "object"]})
_prop("chemistry", "composition", "Mapping of element symbols to atom counts.", "object")
_prop("chemistry", "composition_percent", "Mapping of element symbols to mass percentages.", "object")
_prop("chemistry", "symbol", "Case-sensitive chemical element symbol.", "string")
_prop("chemistry", "name", "Element name or physical constant name, depending on operation.", "string")
_prop("chemistry", "atomic_number", "Atomic number of element to look up.", "integer", minimum=1, maximum=118)
_prop("chemistry", "query", "Search text for element lookup.", "string")
_prop("chemistry", "concentration_mol_per_l", "Molar concentration in mol/L.")
_prop("chemistry", "temperature_k", "Absolute temperature in kelvin.")
_prop("chemistry", "pressure_pa", "Pressure in pascals.")
_prop("chemistry", "molar_mass_g_per_mol", "Molar mass in grams per mole.")
_prop("chemistry", "particles", "Number of particles for amount conversion.")
_prop("symbolic", "equations", "List of equations for solving a system.", "array", items={"type": "string"})
_prop("symbolic", "variables", "Variable names for a system of equations.", "array", items={"type": "string"})
_prop("symbolic", "order", "Differentiation or series order.", "integer", minimum=0)
_prop("symbolic", "point", "Limit or expansion point as a number or supported symbolic expression.", ["number", "string"])

_prop("signal", "window", "Named spectral window, null for no window, or positive integer smoothing window size.", ["string", "integer", "null"])
for _field in ("values", "x", "y"):
    _prop("signal", _field, "Ordered signal samples; complex transforms also accept real/imag objects or pairs.", "array", items={"type": ["number", "array", "object"]})
# The public direct signal/optimization names historically accept the same
# dispatcher operations. Canonical selector schemas partition them below;
# retain the full set for direct legacy clients.
_SIGNAL_OPS = {"dft", "fft", "idft", "ifft", "window", "apply_window", "psd", "periodogram", "welch", "convolution", "convolve", "correlation", "autocorrelation", "smoothing", "smooth", "peaks", "find_peaks", "fir_bandpass", "fir_bandstop", "fir_design", "fir_highpass", "fir_lowpass", "fir_filter", "apply_fir", "frequency_response"}
try:
    _OPTIMIZATION_OPS = set(_signal_opt._OPS) - _SIGNAL_OPS
except NameError:  # pragma: no cover
    _OPTIMIZATION_OPS = set()
CANONICAL_OPERATION_ENUMS = {"signal": sorted(_SIGNAL_OPS), "optimization": sorted(_OPTIMIZATION_OPS)}

# Concrete operation-specific parameters for commonly used scientific calls.
# Unlisted parameters in the full operation reference remain dispatcher-validated.
for _name, _fields in {
    "advanced_math": {
        "derivative_expression": "Optional derivative expression for Newton root finding.",
        "method": "Numerical algorithm requested by the operation.",
        "y": "Dependent observations or polynomial-fit sample values.",
        "p": "First coordinate vector for distance/midpoint.", "q": "Second coordinate vector.",
        "vectors": "Input vector rows for Gram-Schmidt orthogonalization.",
    },
    "compsci": {"algorithm": "Algorithm or sorting method identifier.", "cidr": "IPv4 address and prefix length in CIDR notation.", "text": "Text for entropy or checksum calculations.", "f": "First complexity expression.", "g": "Second complexity expression.", "from_unit": "Source storage unit.", "to_unit": "Destination storage unit."},
    "exact": {"operation": "Arithmetic operator name in decimal/fraction arithmetic.", "variables": "Mapping of exact variable values for decimal evaluation."},
    "symbolic": {"side": "Limit direction as accepted by symbolic computation.", "dependent": "Dependent-variable name for an ODE.", "expr": "Alias for expression."},
}.items():
    for _field, _desc in _fields.items():
        _typ = ("array" if _field in ("p", "q", "vectors", "y") else "object" if _field == "variables" else "string")
        _prop(_name, _field, _desc, _typ)
for _name, _fields in {
    "advanced_math": "angle_a_deg angle_b_deg angle_c_deg angle_deg area c center d end exponent included_angle_deg max_terms n order r radius scalar side_c start steps value_at x_end y0",
    "chemistry": "acid_concentration_mol_per_l acid_moles acid_volume_l actual_mass_g actual_moles actual_product_mass_g anode_standard_potential_v base_concentration_mol_per_l base_moles base_volume_l c1 c2 cathode_standard_potential_v decay_constant delta_g_kj_per_mol delta_h_j_per_mol delta_n_gas delta_s_j_per_mol_k delta_t_k elapsed_time electrons final_temperature_k final_volume_l fraction_remaining h_concentration_mol_per_l h_moles half_life initial_amount initial_concentration initial_concentration_mol_per_l initial_temperature_k initial_volume_l k k1 ka kb kc kp molarity_mol_per_l oh_concentration_mol_per_l oh_moles ph pka pkb poh protons rate_constant reaction_quotient remaining_amount solvent_mass_kg specific_heat_j_per_g_k standard_potential_v temperature1_k temperature2_k theoretical_mass_g theoretical_moles time total_volume_l v1_l v2_l volume_m3",
    "compsci": "L W bandwidth_mbps data_bits disk_size disks edges frac_digits from_base hit_rate hit_time hits k latency_ms miss_penalty miss_rate misses nines parallel_percent percent prefix rtt_ms size_MB size_bytes states time_s to_base window_bytes",
    "physics": "s u v a t v0 speed angle_deg angle_rad g height0 y0 mass_kg velocity_m_s pressure_pa volume_m3 temperature_k specific_heat_j_per_kg_k delta_t_k",
    "quantum_astro": "angle_deg beta central_mass_kg n parallax_arcsec period1_s period2_s u_m_s v_m_s work_function_ev",
    "exact": "base exponent index k max_denominator modulus precision x",
}.items():
    for _field in _fields.split():
        _prop(_name, _field, _field.replace("_", " ") + "; numeric input for the selected operation.")
for _field in ("actual_product_formula", "amount_unit", "element", "empirical_formula"):
    _prop("chemistry", _field, _field.replace("_", " ") + " for the selected reaction or formula operation.", "string")
for _field in ("source", "target"):
    _prop("chemistry", _field, "Species object with formula, coefficient and known amount.", "object")
_prop("chemistry", "check_balance", "Verify reactant/product stoichiometric balance before calculating.", "boolean")
for _field in ("counts", "degrees", "probabilities"):
    _prop("compsci", _field, _field + " supplied to the selected entropy/graph calculation.", "array", items={"type": "number"})
for _field in ("a", "b", "value", "level", "precision"):
    _prop("compsci", _field, "Operation-specific numeric value or text (base conversion, precision or RAID level).", ["number", "string"])
_prop("compsci", "repetition", "Allow repetition for combinatorial counting.", "boolean")
for _field in ("groups", "moduli", "remainders"):
    _prop("exact", _field, "Exact integer operands, including decimal integer text, for the selected operation.", "array", items={"type": ["number", "string"]})
for _field in ("coefficient", "radicand", "value"):
    _prop("exact", _field, "Exact numeric operand as JSON number or decimal/rational text.", ["number", "string"])
_prop("symbolic", "rhs", "Right-hand-side expression or numeric value in an equation.", ["string", "number"])
_prop("symbolic", "timeout", "Maximum symbolic execution time in seconds; must be positive and at most 60.", "number", exclusiveMinimum=0, maximum=60, default=30.0)
_prop("timeseries_model", "order", "Autoregressive order, 1..12; must leave sufficient residual degrees of freedom.", "integer", minimum=1, maximum=12)
_prop("timeseries_model", "steps", "Forecast horizon, zero through 1000; decomposition uses zero.", "integer", minimum=0, maximum=1000, default=0)

# Only actual documented result fields are typed. Fields vary by operation;
# optional result properties deliberately do not promise undefined values.
def _output_fields(name, **fields):
    props = TOOL_METADATA[name]["output_schema"]["properties"]
    for field, typ in fields.items():
        props[field] = {"type": typ, "description": field.replace("_", " ") + " returned when applicable."}

for _name, _meta_item in TOOL_METADATA.items():
    _props = _meta_item["output_schema"]["properties"]
    if _name not in ("evaluate", "arithmetic", "algebra", "currency", "exact"):
        _props.pop("exact", None)
    if _name != "plot":
        _props.pop("svg", None)
_output_fields("exact", exact=["boolean", "string", "null"], op="string", method="string")
_output_fields("describe", n="integer", mean="number", median="number", variance_sample=["number", "null"], stddev_sample=["number", "null"])
_output_fields("regression", coefficients="array", r_squared="number", diagnostics="object", prediction="object", n="integer")
_output_fields("correlation", n="integer", p_value="number", ci=["array", "null"], method="string")
_output_fields("logistic_regression", converged="boolean", prediction_probability="number")
_output_fields("multivariate_logistic_regression", coefficients="array", converged="boolean", n="integer")
_output_fields("mixed_effects_regression", fixed_effects="array", variance_components="object", fitted_values="array", conditional_fitted_values="array", converged="boolean")
_output_fields("bayes", posterior="number", posterior_alpha="number", posterior_beta="number", credible_interval="array", posterior_odds="number", steps="array")
_output_fields("hypothesis", p_value="number", ci="array", significant_at_alpha="boolean", n="integer")
_output_fields("meta_analysis", ci="array", model="string")
_output_fields("unsupervised", eigenvalues="array", components="array", scores="array", labels="array", centers="array", counts="array", inertia="number", converged="boolean")
_output_fields("timeseries_model", model="object", diagnostics="object", method="string")
_output_fields("plot", data="object", spec="object")
_output_fields("board_stats", counts="object", total="integer")
_output_fields("board_template", sql="string")
_output_fields("batch", steps="array", total="integer")

def _fallback_property(name: str, param: inspect.Parameter) -> dict[str, Any]:
    """Conservative signature fallback, used only if metadata omitted a field."""
    if name in ("digits",):
        return dict(_DIGITS)
    if name == "rounding":
        return dict(_ROUNDING)
    annotation = param.annotation
    typ = "integer" if annotation is int else "boolean" if annotation is bool else "number"
    if annotation is str:
        typ = "string"
    elif annotation in (list, tuple):
        typ = "array"
    elif annotation is dict:
        typ = "object"
    default = param.default
    desc = f"{name.replace('_', ' ')} input accepted by this tool."
    prop: dict[str, Any] = {"type": typ, "description": desc}
    if default is not inspect.Parameter.empty and default is not None:
        prop["default"] = default
    return prop


def build_schema(fn, metadata: dict[str, Any], *, name: str | None = None) -> dict[str, Any]:
    """Build a complete tool input schema from metadata plus callable signature.

    Metadata properties take precedence.  Named callable parameters are added
    conservatively when omitted, while variadic parameters are never inferred.
    Operation-dependent fields are documented in metadata's
    ``op_requirements`` and intentionally remain optional in the flat schema.
    """
    properties = deepcopy(metadata.get("properties", {}))
    required = list(metadata.get("required", ()))
    sig = inspect.signature(fn)
    for param_name, param in sig.parameters.items():
        if param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
            continue
        if param_name not in properties:
            properties[param_name] = _fallback_property(param_name, param)
        if (param.default is inspect.Parameter.empty and param_name not in required):
            required.append(param_name)
    schema = {"type": "object", "properties": properties,
              "additionalProperties": (name in _VARIADIC or any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()))}
    if required:
        schema["required"] = required
    if metadata.get("input_schema"):
        # Optional escape hatch for a fully hand-authored schema.  Keep outer
        # description and required semantics from the canonical metadata.
        schema = dict(metadata["input_schema"])
        schema.setdefault("type", "object")
        schema.setdefault("properties", properties)
        if required:
            schema.setdefault("required", required)
    return schema


def validate_metadata(tool_names: set[str]) -> list[str]:
    """Return human-readable coverage/quality errors for the registered tools."""
    errors = []
    missing = tool_names - set(TOOL_METADATA)
    extra = set(TOOL_METADATA) - tool_names
    if missing:
        errors.append(f"missing metadata: {sorted(missing)}")
    if extra:
        errors.append(f"metadata without registered tools: {sorted(extra)}")
    for tool, meta in TOOL_METADATA.items():
        for field in ("description", "usage", "output", "properties", "required"):
            if field not in meta or (field != "required" and not meta.get(field)):
                errors.append(f"{tool}: missing {field}")
        for prop, spec in meta.get("properties", {}).items():
            if not isinstance(spec, dict) or not spec.get("type") or not spec.get("description"):
                errors.append(f"{tool}.{prop}: property needs type and description")
    return errors
