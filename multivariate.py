"""Multivariable statistical models with dependency-free numerical methods."""
import math

import core


def _solve(a, b):
    m = [list(row) + [value] for row, value in zip(a, b)]
    n = len(b)
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(m[row][col]))
        if abs(m[pivot][col]) < 1e-13:
            raise core.StatsError("logistic design is singular; possible separation or collinearity")
        m[col], m[pivot] = m[pivot], m[col]
        scale = m[col][col]
        m[col] = [v / scale for v in m[col]]
        for row in range(n):
            if row == col:
                continue
            scale = m[row][col]
            m[row] = [v - scale * c for v, c in zip(m[row], m[col])]
    return [m[i][-1] for i in range(n)]


def _inverse(a):
    n = len(a)
    cols = [_solve(a, [1.0 if i == j else 0.0 for i in range(n)])
            for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def logistic_regression(x, y, predict=None, confidence=0.95, digits=None,
                        rounding="half_even"):
    """Fit binary logistic regression with multiple continuous predictors.

    Uses line-searched Newton maximum likelihood with Wald intervals. Input
    rows are observations and columns are features.
    """
    if not isinstance(x, list) or len(x) < 5 or any(not isinstance(row, list) for row in x):
        raise core.StatsError("x must be a matrix with at least five observation rows")
    p = len(x[0]) if x else 0
    if p < 2 or p > 20 or any(len(row) != p for row in x):
        raise core.StatsError("x must have 2 to 20 predictors and equal-length rows")
    if len(x) > 10000:
        raise core.StatsError("x exceeds 10000 rows")
    rows = [[core.num(v, "x") for v in row] for row in x]
    if not isinstance(y, list) or len(y) != len(rows):
        raise core.StatsError("y must match the number of x rows")
    outcomes = [core.num(v, "y") for v in y]
    if set(outcomes) != {0.0, 1.0}:
        raise core.StatsError("y must contain both 0 and 1")
    confidence = core.num(confidence, "confidence")
    if not 0 < confidence < 1:
        raise core.StatsError("confidence in (0,1)")
    means = [sum(row[j] for row in rows) / len(rows) for j in range(p)]
    scales = [math.sqrt(sum((row[j] - means[j]) ** 2 for row in rows) / len(rows))
              for j in range(p)]
    if any(s == 0 or not math.isfinite(s) for s in scales):
        raise core.StatsError("each logistic predictor must vary")
    design = [[1.0] + [(row[j] - means[j]) / scales[j] for j in range(p)]
              for row in rows]
    q = p + 1
    beta = [0.0] * q

    def likelihood(coefficients):
        total = 0.0
        for row, yi in zip(design, outcomes):
            eta = sum(a * b for a, b in zip(row, coefficients))
            total += yi * eta - max(eta, 0.0) - math.log1p(math.exp(-abs(eta)))
        return total

    converged = False
    for iteration in range(100):
        grad = [0.0] * q
        info = [[0.0] * q for _ in range(q)]
        for row, yi in zip(design, outcomes):
            prob = core._sigmoid(sum(a * b for a, b in zip(row, beta)))
            weight = prob * (1 - prob)
            for i in range(q):
                grad[i] += row[i] * (yi - prob)
                for j in range(q):
                    info[i][j] += weight * row[i] * row[j]
        step = _solve(info, grad)
        old = likelihood(beta)
        factor = 1.0
        while factor >= 2 ** -20:
            candidate = [b + factor * d for b, d in zip(beta, step)]
            if likelihood(candidate) >= old:
                beta = candidate
                break
            factor *= 0.5
        if factor < 2 ** -20:
            if max(abs(v) for v in step) < 1e-8:
                converged = True
                break
            raise core.StatsError("logistic fit failed to converge; possible separation")
        if max(abs(factor * v) for v in step) < 1e-9:
            converged = True
            break
    if not converged:
        raise core.StatsError("logistic fit did not converge; possible separation")
    info = [[0.0] * q for _ in range(q)]
    minimum_weight = 0.25
    for row in design:
        prob = core._sigmoid(sum(a * b for a, b in zip(row, beta)))
        weight = prob * (1 - prob)
        minimum_weight = min(minimum_weight, weight)
        for i in range(q):
            for j in range(q):
                info[i][j] += weight * row[i] * row[j]
    cov_scaled = _inverse(info)
    transform = [[1.0] + [-means[j] / scales[j] for j in range(p)]]
    for j in range(p):
        row = [0.0] * q
        row[j + 1] = 1 / scales[j]
        transform.append(row)
    coefficients = [sum(transform[i][j] * beta[j] for j in range(q))
                    for i in range(q)]
    cov = [[sum(transform[i][a] * cov_scaled[a][b] * transform[j][b]
                for a in range(q) for b in range(q))
            for j in range(q)] for i in range(q)]
    zcrit = core._ND.inv_cdf(1 - (1 - confidence) / 2)
    rows_out = []
    for i, estimate in enumerate(coefficients):
        se = math.sqrt(max(0.0, cov[i][i]))
        z = estimate / se
        pval = 2 * (1 - core._ND.cdf(abs(z)))
        try:
            odds_ratio = math.exp(estimate)
            ci = [math.exp(estimate - zcrit * se), math.exp(estimate + zcrit * se)]
        except OverflowError:
            raise core.StatsError("logistic odds ratio overflow") from None
        rows_out.append({"name": "intercept" if i == 0 else f"x{i}",
                         "coefficient": estimate, "standard_error": se,
                         "z": z, "p_value": pval,
                         "coefficient_ci": [estimate - zcrit * se,
                                            estimate + zcrit * se],
                         "odds_ratio": odds_ratio, "odds_ratio_ci": ci})
    out = {"coefficients": rows_out, "n": len(rows), "predictors": p,
           "confidence": confidence, "inference_method": "Wald normal approximation",
           "converged": True, "iterations": iteration + 1,
           "separation_warning": minimum_weight < 1e-8}
    if predict is not None:
        if not isinstance(predict, list) or len(predict) != p:
            raise core.StatsError("predict must contain one value per predictor")
        point = [core.num(v, "predict") for v in predict]
        out["prediction_probability"] = core._sigmoid(
            coefficients[0] + sum(coefficients[j + 1] * point[j] for j in range(p)))
    out["formatted"] = "logit = " + " + ".join(
        f"{core.fmt(row['coefficient'], digits, rounding)}*{row['name']}"
        for row in rows_out)
    return out
