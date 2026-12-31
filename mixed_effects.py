"""Gaussian linear mixed models with one random intercept per group.

Dependency-free, deterministic profile-likelihood implementation. This is a
small-model tool, not a replacement for a general mixed-model package: it
supports independent Gaussian residuals and a single iid group random
intercept only.
"""
import math

import core


_MAX_ROWS = 10_000
_MAX_PREDICTORS = 10


def _cholesky(matrix):
    """Return lower Cholesky factor, rejecting singular/ill-conditioned input."""
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    scale = max((matrix[i][i] for i in range(n)), default=0.0)
    if not math.isfinite(scale) or scale <= 0:
        raise core.StatsError("mixed-effects fixed-effect design is singular")
    for i in range(n):
        for j in range(i + 1):
            value = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if not math.isfinite(value) or value <= scale * 1e-12:
                    raise core.StatsError("mixed-effects fixed-effect design is singular or ill-conditioned")
                lower[i][j] = math.sqrt(value)
            else:
                lower[i][j] = value / lower[j][j]
    return lower


def _solve_cholesky(lower, values):
    n = len(values)
    forward = [0.0] * n
    for i in range(n):
        forward[i] = (values[i] - sum(lower[i][j] * forward[j] for j in range(i))) / lower[i][i]
    answer = [0.0] * n
    for i in range(n - 1, -1, -1):
        answer[i] = (forward[i] - sum(lower[j][i] * answer[j] for j in range(i + 1, n))) / lower[i][i]
    return answer


def _all_finite(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite(item) for item in value)
    return True


def _profile(log_ratio, groups, design, outcomes, group_rows, method):
    """Profile objective and fitted quantities for log(tau2 / sigma2)."""
    ratio = math.exp(log_ratio)
    q = len(design[0])
    cross = [[0.0] * q for _ in range(q)]
    rhs = [0.0] * q
    yy = sum(value * value for value in outcomes)
    logdet = 0.0
    group_stats = []
    for indices in group_rows:
        n = len(indices)
        coeff = ratio / (1.0 + ratio * n)
        sx = [sum(design[i][j] for i in indices) for j in range(q)]
        sy = sum(outcomes[i] for i in indices)
        group_stats.append((n, sy, sx, coeff))
        logdet += math.log1p(ratio * n)
        yy -= coeff * sy * sy
        for j in range(q):
            rhs[j] += sum(design[i][j] * outcomes[i] for i in indices) - coeff * sx[j] * sy
            for k in range(q):
                cross[j][k] += sum(design[i][j] * design[i][k] for i in indices) - coeff * sx[j] * sx[k]
    factor = _cholesky(cross)
    beta = _solve_cholesky(factor, rhs)
    rss = yy - sum(beta[j] * rhs[j] for j in range(q))
    tolerance = max(1e-300, abs(yy) * 1e-13, math.ulp(abs(yy)) * len(outcomes) * 20)
    if rss < 0 and rss > -tolerance:
        rss = 0.0
    df = len(outcomes) - q if method == "reml" else len(outcomes)
    if not math.isfinite(rss) or rss <= tolerance or df <= 0:
        raise core.StatsError("mixed-effects fit has zero or non-finite residual variance")
    sigma2 = rss / df
    objective = logdet + (sum(2 * math.log(factor[i][i]) for i in range(q)) if method == "reml" else 0.0) + df * math.log(sigma2)
    return objective, ratio, sigma2, beta, factor, group_stats, logdet, rss


def _golden_minimize(function, left, right, max_iter):
    """Bounded deterministic golden-section minimizer."""
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = right - phi * (right - left)
    d = left + phi * (right - left)
    fc, fd = function(c), function(d)
    for iteration in range(1, max_iter + 1):
        if abs(right - left) <= 1e-9 * (1 + abs(left) + abs(right)):
            return (left + right) / 2.0, iteration, True
        if fc <= fd:
            right, d, fd = d, c, fc
            c = right - phi * (right - left)
            fc = function(c)
        else:
            left, c, fc = c, d, fd
            d = left + phi * (right - left)
            fd = function(d)
    return (left + right) / 2.0, max_iter, False


def mixed_effects_regression(x, y, groups, method="reml", max_iter=200,
                             digits=None, rounding="half_even"):
    """Fit a Gaussian random-intercept linear mixed-effects regression.

    ``x`` is an n-row list of predictor lists (use ``[[] for _ in y]`` for an
    intercept-only model); ``y`` and ``groups`` must have the same length.
    Fixed effects include an intercept. Variance components are estimated by
    ML or REML using deterministic one-dimensional profile likelihood. Group
    effects are empirical Bayes/BLUP conditional modes. Reported fixed-effect
    standard errors are model-based plug-in values, not small-sample adjusted
    inference; no p-values are returned.
    """
    if not isinstance(x, list) or not 4 <= len(x) <= _MAX_ROWS:
        raise core.StatsError(f"x must be a list with 4..{_MAX_ROWS} rows")
    if not isinstance(y, list) or len(y) != len(x):
        raise core.StatsError("y must be a list matching x")
    if not isinstance(groups, list) or len(groups) != len(x):
        raise core.StatsError("groups must be a list matching x")
    if method not in ("reml", "ml"):
        raise core.StatsError("method must be reml|ml")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or not 20 <= max_iter <= 1000:
        raise core.StatsError("max_iter must be an integer in 20..1000")
    if rounding not in core.ROUNDING:
        raise core.StatsError("invalid rounding mode")
    if digits is not None:
        core.fmt(0.0, digits, rounding)
    if any(not isinstance(row, list) for row in x):
        raise core.StatsError("each x row must be a predictor list")
    p = len(x[0])
    if not 0 <= p <= _MAX_PREDICTORS or any(len(row) != p for row in x):
        raise core.StatsError(f"x must have equal-length rows and 0..{_MAX_PREDICTORS} predictors")
    outcomes = core.nums(y, "y", 4)
    if any(abs(value) > 1e100 for value in outcomes):
        raise core.StatsError("y magnitude must not exceed 1e100")
    predictors = [[core.num(value, f"x[{i}][{j}]") for j, value in enumerate(row)]
                  for i, row in enumerate(x)]
    if any(abs(value) > 1e100 for row in predictors for value in row):
        raise core.StatsError("predictor magnitude must not exceed 1e100")
    if any(isinstance(label, bool) or not isinstance(label, (str, int)) for label in groups):
        raise core.StatsError("group labels must be strings or integers")
    ordered_groups, group_rows = [], {}
    for index, label in enumerate(groups):
        if label not in group_rows:
            ordered_groups.append(label)
            group_rows[label] = []
        group_rows[label].append(index)
    if len(ordered_groups) < 2:
        raise core.StatsError("at least two groups are required")
    if sum(len(indices) > 1 for indices in group_rows.values()) < 2:
        raise core.StatsError("at least two groups must have repeated observations to identify the random-intercept variance")
    if len(outcomes) <= p + 1:
        raise core.StatsError("mixed-effects regression needs more rows than fixed effects")

    means = [sum(row[j] for row in predictors) / len(predictors) for j in range(p)]
    scales = [math.sqrt(sum((row[j] - means[j]) ** 2 for row in predictors) / len(predictors))
              for j in range(p)]
    if any(scale == 0 for scale in scales):
        raise core.StatsError("each fixed-effect predictor must vary")
    design = [[1.0] + [(row[j] - means[j]) / scales[j] for j in range(p)] for row in predictors]
    y_mean = sum(outcomes) / len(outcomes)
    centered_y = [value - y_mean for value in outcomes]
    group_indices = [group_rows[label] for label in ordered_groups]

    # Search a deterministic log-ratio grid, then refine only the best
    # neighboring interval. Exact zero variance is separately considered.
    low, high = math.log(1e-12), math.log(1e12)
    grid_count = 97
    points = [low + (high - low) * i / (grid_count - 1) for i in range(grid_count)]
    cache = {}

    def evaluate(point):
        if point not in cache:
            cache[point] = _profile(point, groups, design, centered_y, group_indices, method)
        return cache[point][0]

    scores = [evaluate(point) for point in points]
    best_index = min(range(grid_count), key=lambda i: scores[i])
    left = points[max(0, best_index - 1)]
    right = points[min(grid_count - 1, best_index + 1)]
    if left == right:
        optimum = points[best_index]
        iterations, converged = 0, True
    else:
        optimum, iterations, converged = _golden_minimize(evaluate, left, right, max_iter)
    continuous = _profile(optimum, groups, design, centered_y, group_indices, method)
    zero = None
    # At tau^2=0, W=I and the same profile machinery has a finite limit.
    try:
        zero = _profile(-1000.0, groups, design, centered_y, group_indices, method)
    except core.StatsError:
        pass
    boundary = False
    if zero is not None and zero[0] <= continuous[0] + 1e-10:
        fit = zero
        ratio, sigma2, beta, factor, group_stats, logdet, rss = 0.0, zero[2], zero[3], zero[4], zero[5], 0.0, zero[7]
        boundary = True
    else:
        fit = continuous
        _, ratio, sigma2, beta, factor, group_stats, logdet, rss = fit
    tau2 = ratio * sigma2
    q = p + 1
    inverse = [_solve_cholesky(factor, [float(i == j) for i in range(q)]) for j in range(q)]
    covariance_scaled = [[sigma2 * inverse[j][i] for j in range(q)] for i in range(q)]
    transform = [[1.0] + [-means[j] / scales[j] for j in range(p)]]
    for j in range(p):
        transform.append([0.0] * (j + 1) + [1.0 / scales[j]] + [0.0] * (p - j - 1))
    coefficient_scaled = [y_mean + beta[0]] + beta[1:]
    coefficients = [sum(transform[i][j] * coefficient_scaled[j] for j in range(q)) for i in range(q)]
    covariance = [[sum(transform[i][a] * covariance_scaled[a][b] * transform[j][b]
                       for a in range(q) for b in range(q)) for j in range(q)] for i in range(q)]
    terms = []
    names = ["intercept"] + [f"x{i + 1}" for i in range(p)]
    for i, (name, estimate) in enumerate(zip(names, coefficients)):
        standard_error = math.sqrt(max(0.0, covariance[i][i]))
        terms.append({"term": name, "coefficient": estimate, "standard_error": standard_error})
    fitted = [y_mean + sum(a * b for a, b in zip(row, beta)) for row in design]
    random_effects = []
    effects_by_label = {}
    for label, (n, sy, sx, _) in zip(ordered_groups, group_stats):
        residual_sum = sy - sum(sx[j] * beta[j] for j in range(q))
        effect = (ratio / (1.0 + ratio * n)) * residual_sum if ratio else 0.0
        conditional_variance = tau2 * sigma2 / (sigma2 + n * tau2) if tau2 else 0.0
        effects_by_label[label] = effect
        random_effects.append({"group": label, "observations": n,
                               "random_intercept": effect,
                               "conditional_standard_error": math.sqrt(max(0.0, conditional_variance))})
    conditional_fitted = [value + effects_by_label[label] for value, label in zip(fitted, groups)]
    df = len(outcomes) - q if method == "reml" else len(outcomes)
    logdet_x = sum(2 * math.log(factor[i][i]) for i in range(q))
    if method == "ml":
        log_likelihood = -0.5 * (len(outcomes) * (math.log(2 * math.pi) + 1 + math.log(sigma2)) + logdet)
    else:
        log_likelihood = -0.5 * (df * (math.log(2 * math.pi) + 1 + math.log(sigma2)) + logdet + logdet_x)
    warnings = []
    if boundary:
        warnings.append("random-intercept variance estimated on the zero boundary")
    if best_index == grid_count - 1 and not boundary:
        warnings.append("variance ratio reached the search upper bound; random-effect variance may be weakly identified")
    if not converged:
        warnings.append("profile optimizer reached max_iter before interval tolerance")
    if len(ordered_groups) < 5:
        warnings.append("few groups: fixed-effect standard errors and variance estimates may be unreliable")
    result = {
        "model": "gaussian_random_intercept_linear_mixed_effects",
        "method": method.upper(), "n": len(outcomes), "groups": len(ordered_groups),
        "fixed_effects": terms,
        "variance_components": {"random_intercept": tau2, "residual": sigma2},
        "intraclass_correlation": tau2 / (tau2 + sigma2),
        "random_effects": random_effects, "fitted_values": fitted,
        "conditional_fitted_values": conditional_fitted,
        "fit_criterion": {"kind": "restricted_log_likelihood" if method == "reml" else "log_likelihood",
                          "value": log_likelihood},
        "residual_sum_squares_marginal": rss,
        "converged": converged or boundary, "iterations": iterations,
        "boundary_random_intercept": boundary, "warnings": warnings,
        "prediction_note": "fitted_values are population-level fixed-effect predictions; conditional_fitted_values add the estimated group BLUP.",
        "inference_note": ("Fixed-effect standard errors are model-based plug-in estimates; no small-sample correction or p-values are provided. "
                           "Variance-component uncertainty is not reported."),
        "assumptions": ["Gaussian outcomes", "independent homoscedastic residuals", "one iid Gaussian random intercept per group"],
    }
    if not _all_finite(result):
        raise core.StatsError("fit produced a non-finite result; rescale the inputs")
    result["formatted"] = (f"{method.upper()} random-intercept mixed model; " + "; ".join(
        f"{term['term']}={core.fmt(term['coefficient'], digits, rounding)} "
        f"(SE {core.fmt(term['standard_error'], digits, rounding)})" for term in terms) +
        f"; random-intercept variance={core.fmt(tau2, digits, rounding)}; "
        f"residual variance={core.fmt(sigma2, digits, rounding)}; ICC={core.fmt(result['intraclass_correlation'], digits, rounding)}")
    return result


