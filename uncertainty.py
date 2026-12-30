"""First-order propagation of measurement uncertainty."""
import math

import core


def propagate(expression, values, uncertainties, covariance=None,
              digits=None, rounding="half_even"):
    """Propagate standard uncertainties through an expression by linearization.

    ``uncertainties`` contains standard uncertainties (not variances).
    Variables are ordered by ``values`` insertion order. If covariance is
    omitted inputs are treated as independent; otherwise it is a covariance
    matrix in squared input units.
    """
    if not isinstance(values, dict) or not values:
        raise core.StatsError("values must be a non-empty object")
    if not isinstance(uncertainties, dict) or set(values) != set(uncertainties):
        raise core.StatsError("uncertainties must contain exactly the value names")
    names = list(values)
    x = [core.num(values[name], f"values.{name}") for name in names]
    u = [core.num(uncertainties[name], f"uncertainties.{name}") for name in names]
    if any(value < 0 for value in u):
        raise core.StatsError("standard uncertainties must be non-negative")
    y = core.evaluate(expression, dict(zip(names, x)))
    result = y["result"]
    gradient = []
    for i, name in enumerate(names):
        # Scale the symmetric difference step to the value and its uncertainty.
        h = math.ulp(1.0) ** (1 / 3) * max(abs(x[i]), u[i], 1.0)
        plus, minus = x.copy(), x.copy()
        plus[i] += h
        minus[i] -= h
        fp = core.evaluate(expression, dict(zip(names, plus)))['result']
        fm = core.evaluate(expression, dict(zip(names, minus)))['result']
        gradient.append((fp - fm) / (2 * h))
    if covariance is None:
        variance = sum((g * sd) ** 2 for g, sd in zip(gradient, u))
        covariance_used = [[u[i] ** 2 if i == j else 0.0
                            for j in range(len(names))]
                           for i in range(len(names))]
        assumption = "independent inputs"
    else:
        if (not isinstance(covariance, list) or len(covariance) != len(names)
                or any(not isinstance(row, list) or len(row) != len(names)
                       for row in covariance)):
            raise core.StatsError("covariance must be a square matrix matching values")
        covariance_used = [[core.num(v, "covariance") for v in row]
                           for row in covariance]
        for i in range(len(names)):
            for j in range(len(names)):
                if not math.isclose(covariance_used[i][j], covariance_used[j][i],
                                    rel_tol=1e-10, abs_tol=1e-14):
                    raise core.StatsError("covariance matrix must be symmetric")
        for i, sd in enumerate(u):
            if not math.isclose(covariance_used[i][i], sd * sd,
                                rel_tol=1e-8, abs_tol=1e-14):
                raise core.StatsError("covariance diagonal must equal uncertainties squared")
        # Symmetry alone does not make a valid covariance matrix. Check
        # positive semidefiniteness with pivot-free LDL elimination.
        work = [row.copy() for row in covariance_used]
        for i in range(len(names)):
            pivot = work[i][i]
            tolerance = 1e-12 * max(1e-300,
                                    max(abs(v) for row in work for v in row))
            if pivot < -tolerance:
                raise core.StatsError("covariance matrix must be positive semidefinite")
            if pivot <= tolerance:
                if any(abs(work[i][j]) > tolerance for j in range(i + 1, len(names))):
                    raise core.StatsError("covariance matrix must be positive semidefinite")
                continue
            for row in range(i + 1, len(names)):
                for col in range(row, len(names)):
                    work[col][row] -= work[row][i] * work[col][i] / pivot
                    work[row][col] = work[col][row]
        variance = sum(gradient[i] * covariance_used[i][j] * gradient[j]
                       for i in range(len(names)) for j in range(len(names)))
        assumption = "supplied covariance matrix"
    if variance < -1e-12 or not math.isfinite(variance):
        raise core.StatsError("propagated variance is invalid; check covariance matrix")
    standard = math.sqrt(max(0.0, variance))
    formatted = (f"{core.fmt(result, digits, rounding)} +/- "
                 f"{core.fmt(standard, digits, rounding)} (standard uncertainty)")
    return {"result": result, "standard_uncertainty": standard,
            "variance": variance, "gradient": dict(zip(names, gradient)),
            "covariance": covariance_used, "assumption": assumption,
            "method": "first-order Taylor propagation with central finite differences",
            "formatted": formatted}
