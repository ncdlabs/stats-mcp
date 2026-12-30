"""Poisson and NB2 log-link regression for count outcomes."""
import math

import core


def _solve(matrix, values):
    n = len(values)
    work = [list(row) + [values[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(work[row][col]))
        if abs(work[pivot][col]) < 1e-12:
            raise core.StatsError("count regression design is singular or ill-conditioned")
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [v / scale for v in work[col]]
        for row in range(n):
            if row == col:
                continue
            scale = work[row][col]
            work[row] = [v - scale * c for v, c in zip(work[row], work[col])]
    return [work[i][-1] for i in range(n)]


def _inverse(matrix):
    return [[_solve(matrix, [float(i == j) for i in range(len(matrix))])[r]
             for j in range(len(matrix))] for r in range(len(matrix))]


def count_regression(x, y, family="poisson", exposure=None, alpha=0.0,
                     confidence=0.95, max_iter=100, digits=None,
                     rounding="half_even"):
    """Fit Poisson or NB2 regression; rows are observations, columns predictors.

    NB2 uses caller-supplied fixed dispersion ``alpha`` (variance mu+alpha*mu^2).
    Predictors are internally standardized and coefficients are returned on
    their original scale. A log(exposure) offset is used when exposure is given.
    """
    if not isinstance(x, list) or len(x) < 5 or any(not isinstance(row, list) for row in x):
        raise core.StatsError("x must be a matrix with at least five rows")
    if len(x) > 10000:
        raise core.StatsError("x exceeds 10000 rows")
    p = len(x[0]) if x else 0
    if not 1 <= p <= 10 or any(len(row) != p for row in x):
        raise core.StatsError("x must have 1 to 10 predictors and equal-length rows")
    rows = [[core.num(v, "x") for v in row] for row in x]
    ys = [core.num(v, "y") for v in y] if isinstance(y, list) else []
    if len(ys) != len(rows) or any(v < 0 or int(v) != v for v in ys):
        raise core.StatsError("y must match x and contain non-negative integer counts")
    if family not in ("poisson", "negative_binomial"):
        raise core.StatsError("family must be poisson|negative_binomial")
    alpha = core.num(alpha, "alpha")
    if family == "negative_binomial" and alpha <= 0:
        raise core.StatsError("negative_binomial requires alpha > 0")
    if family == "poisson" and alpha != 0:
        raise core.StatsError("alpha is only used by negative_binomial")
    confidence = core.num(confidence, "confidence")
    if not 0 < confidence < 1:
        raise core.StatsError("confidence in (0,1)")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or not 1 <= max_iter <= 1000:
        raise core.StatsError("max_iter must be an integer in 1..1000")
    if exposure is None:
        exposures = [1.0] * len(rows)
    else:
        exposures = core.nums(exposure, "exposure", 1)
        if len(exposures) != len(rows) or any(v <= 0 for v in exposures):
            raise core.StatsError("exposure must match x and be > 0")
    means = [sum(row[j] for row in rows) / len(rows) for j in range(p)]
    scales = [math.sqrt(sum((row[j] - means[j]) ** 2 for row in rows) / len(rows))
              for j in range(p)]
    if any(s == 0 for s in scales):
        raise core.StatsError("each count predictor must vary")
    design = [[1.0] + [(row[j] - means[j]) / scales[j] for j in range(p)] for row in rows]
    q = p + 1
    if len(rows) <= q:
        raise core.StatsError("count regression needs more observations than predictors plus intercept")
    log_exp = [math.log(v) for v in exposures]
    beta = [math.log((sum(ys) + 0.5) / sum(exposures))] + [0.0] * p
    converged = False
    last_info = None
    for _ in range(max_iter):
        info = [[0.0] * q for _ in range(q)]
        rhs = [0.0] * q
        for row, yi, off in zip(design, ys, log_exp):
            eta = off + sum(a * b for a, b in zip(row, beta))
            if eta > 700 or eta < -700:
                raise core.StatsError("count fit diverged; check predictors and counts")
            mu = math.exp(eta)
            weight = mu if family == "poisson" else mu / (1 + alpha * mu)
            z_minus_offset = eta - off + (yi - mu) / mu
            for i in range(q):
                rhs[i] += weight * row[i] * z_minus_offset
                for j in range(q):
                    info[i][j] += weight * row[i] * row[j]
        updated = _solve(info, rhs)
        delta = max(abs(a - b) for a, b in zip(updated, beta))
        beta, last_info = updated, info
        if delta < 1e-9:
            converged = True
            break
    if not converged:
        raise core.StatsError("count regression did not converge")
    cov_scaled = _inverse(last_info)
    transform = [[1.0] + [-means[j] / scales[j] for j in range(p)]]
    for j in range(p):
        transform.append([0.0] * (j + 1) + [1 / scales[j]] + [0.0] * (p - j - 1))
    coefficients = [sum(transform[i][j] * beta[j] for j in range(q)) for i in range(q)]
    cov = [[sum(transform[i][a] * cov_scaled[a][b] * transform[j][b]
                for a in range(q) for b in range(q)) for j in range(q)] for i in range(q)]
    zcrit = core._ND.inv_cdf((1 + confidence) / 2)
    names = ["intercept"] + [f"x{i + 1}" for i in range(p)]
    terms, fitted, pearson = [], [], 0.0
    for i, (row, yi, off) in enumerate(zip(design, ys, log_exp)):
        mu = math.exp(off + sum(a * b for a, b in zip(row, beta)))
        fitted.append(mu)
        pearson += (yi - mu) ** 2 / (mu if family == "poisson" else mu + alpha * mu * mu)
    for i, (name, estimate) in enumerate(zip(names, coefficients)):
        se = math.sqrt(max(0.0, cov[i][i]))
        lo, hi = estimate - zcrit * se, estimate + zcrit * se
        terms.append({"term": name, "coefficient": estimate, "standard_error": se,
                      "incidence_rate_ratio": math.exp(estimate),
                      "irr_ci": [math.exp(lo), math.exp(hi)],
                      "z": estimate / se if se else None,
                      "p_value": 2 * (1 - core._ND.cdf(abs(estimate / se))) if se else None})
    dispersion = pearson / (len(ys) - q) if len(ys) > q else None
    return {"family": family, "alpha": alpha if family == "negative_binomial" else None,
            "n": len(ys), "terms": terms, "fitted_mean": fitted,
            "pearson_chi_square": pearson, "residual_df": len(ys) - q,
            "pearson_dispersion": dispersion, "confidence": confidence,
            "offset": "log(exposure)" if exposure is not None else None,
            "method": ("Poisson log-link IRLS" if family == "poisson" else
                       "NB2 log-link IRLS with fixed caller-supplied alpha"),
            "formatted": (f"{family} count regression; " + "; ".join(
                f"{term['term']} IRR {core.fmt(term['incidence_rate_ratio'], digits, rounding)} "
                f"[{core.fmt(term['irr_ci'][0], digits, rounding)}, "
                f"{core.fmt(term['irr_ci'][1], digits, rounding)}]" for term in terms))}
