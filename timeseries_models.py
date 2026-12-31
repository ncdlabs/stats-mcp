"""Deterministic, stdlib-only time-series models.

The estimators here deliberately expose their assumptions and diagnostics.
They are small-sample analytic tools, not automatic model selection and not
causal forecasts. Inputs are ordered, evenly spaced observations with no
missing values; callers must do any resampling or missing-data treatment.
"""
from __future__ import annotations

import math
import statistics
from typing import Sequence

import core

MAX_VALUES = 5_000
MAX_AR_ORDER = 12
MAX_STEPS = 1_000
_PIVOT_TOL = 1e-12


def _values(values: Sequence[float]) -> list[float]:
    if not isinstance(values, list) or not (2 <= len(values) <= MAX_VALUES):
        raise core.StatsError(f"values must be a list of 2..{MAX_VALUES} numbers")
    out = [core.num(v, f"values[{i}]") for i, v in enumerate(values)]
    # Bound arithmetic before forming normal equations, squared residuals, or
    # moving averages; finite inputs alone can still overflow those operations.
    if any(abs(v) > 1e150 for v in out):
        raise core.StatsError("absolute values must be <= 1e150 for stable model arithmetic")
    return out


def _validate_digits(digits: int | None) -> None:
    if digits is not None and (not isinstance(digits, int) or isinstance(digits, bool)
                               or not 0 <= digits <= 15):
        raise core.StatsError("digits must be an integer in 0..15")


def _int_arg(value, name: str, low: int, high: int) -> int:
    n = core.num(value, name)
    if int(n) != n or not low <= n <= high:
        raise core.StatsError(f"{name} must be an integer in {low}..{high}")
    return int(n)


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a small square system by deterministic scaled partial pivoting."""
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    scales = [max((abs(v) for v in row), default=0.0) for row in a]
    if any(scale == 0.0 for scale in scales):
        raise core.StatsError("AR fit is singular; reduce order or use more varied data")
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]) / scales[r])
        if abs(aug[pivot][col]) <= _PIVOT_TOL * scales[pivot]:
            raise core.StatsError("AR fit is singular or ill-conditioned; reduce order")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scales[col], scales[pivot] = scales[pivot], scales[col]
        divisor = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= divisor
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]
    result = [aug[i][n] for i in range(n)]
    if not all(math.isfinite(v) for v in result):
        raise core.StatsError("AR fit produced non-finite coefficients")
    return result


def _prediction_interval(innovation_variance: float, phi: list[float], steps: int):
    """Approximate 95% innovation-only intervals; excludes parameter error."""
    if steps == 0:
        return []
    psi = [1.0]
    intervals = []
    for horizon in range(1, steps + 1):
        k = horizon - 1
        if k:
            psi_k = sum(phi[j - 1] * psi[k - j]
                        for j in range(1, min(len(phi), k) + 1))
            if not math.isfinite(psi_k):
                raise core.StatsError("AR interval recursion diverged; model is not forecast-stable")
            psi.append(psi_k)
        variance = innovation_variance * sum(x * x for x in psi[:horizon])
        if not math.isfinite(variance):
            raise core.StatsError("AR interval variance diverged; model is not forecast-stable")
        half = 1.96 * math.sqrt(max(0.0, variance))
        intervals.append(half)
    return intervals


def fit_ar(values: Sequence[float], order: int, steps: int = 0,
           digits: int | None = None, rounding: str = "half_even") -> dict:
    """Fit `y[t] = intercept + sum(phi[j-1]*y[t-j]) + error[t]` by OLS.

    AIC is reported only as an in-sample diagnostic; no order search occurs.
    Forecast limits are approximate 95% normal innovation intervals and do
    not include coefficient-estimation uncertainty.
    """
    ys = _values(values)
    p = _int_arg(order, "order", 1, min(MAX_AR_ORDER, (len(ys) - 2) // 2))
    horizon = _int_arg(steps, "steps", 0, MAX_STEPS)
    nobs = len(ys) - p
    k = p + 1
    if nobs <= k:
        raise core.StatsError("AR fit needs more observations than coefficients")
    rows = [[1.0] + [ys[t - j] for j in range(1, p + 1)]
            for t in range(p, len(ys))]
    target = ys[p:]
    xtx = [[sum(row[i] * row[j] for row in rows) for j in range(k)]
           for i in range(k)]
    xty = [sum(row[i] * y for row, y in zip(rows, target)) for i in range(k)]
    coef = _solve(xtx, xty)
    intercept, phi = coef[0], coef[1:]
    residuals = [y - (intercept + sum(phi[j] * row[j + 1]
                                      for j in range(p)))
                 for row, y in zip(rows, target)]
    sse = sum(e * e for e in residuals)
    df = nobs - k
    variance = sse / df
    rmse = math.sqrt(sse / nobs)
    mae = statistics.fmean(abs(e) for e in residuals)
    mean_y = statistics.fmean(target)
    sst = sum((y - mean_y) ** 2 for y in target)
    r_squared = 1.0 - sse / sst if sst > 0 else None
    aic = nobs * math.log(sse / nobs) + 2 * k if sse > 0 else None

    forecasts = []
    history = ys[:]
    for _ in range(horizon):
        pred = intercept + sum(phi[j] * history[-(j + 1)]
                              for j in range(p))
        if not math.isfinite(pred):
            raise core.StatsError("AR recursion diverged to a non-finite forecast")
        forecasts.append(pred)
        history.append(pred)
    half_widths = _prediction_interval(variance, phi, horizon)
    intervals = [[pred - width, pred + width]
                 for pred, width in zip(forecasts, half_widths)]
    result = {
        "result": forecasts,
        "model": {"type": "autoregressive_ols", "order": p,
                  "intercept": intercept, "coefficients": phi,
                  "training_observations": nobs, "residual_df": df},
        "diagnostics": {"rmse": rmse, "mae": mae,
                        "residual_mean": statistics.fmean(residuals),
                        "innovation_variance": variance,
                        "r_squared": r_squared, "aic": aic},
        "prediction_interval_95_approx": intervals,
        "interval_note": ("Approximate normal innovation-only intervals; exclude "
                          "parameter uncertainty and assume stable AR dynamics."),
        "assumptions": ["ordered, evenly spaced observations",
                        "linear AR(p) conditional mean with constant coefficients",
                        "approximately stationary dynamics and zero-mean innovations",
                        "no missing values; no automatic transformations or order selection"],
    }
    _validate_digits(digits)
    if digits is not None:
        result["formatted"] = str([core.fmt(v, digits, rounding) for v in forecasts])
    else:
        result["formatted"] = str(forecasts)
    return result


def _trend(values: list[float], period: int) -> list[float | None]:
    n = len(values)
    trend: list[float | None] = [None] * n
    if period % 2:
        half = period // 2
        for center in range(half, n - half):
            trend[center] = statistics.fmean(values[center-half:center+half+1])
    else:
        half = period // 2
        # Centered 2x-period moving average: average adjacent p-point means.
        for center in range(half, n - half):
            left = statistics.fmean(values[center-half:center+half])
            right = statistics.fmean(values[center-half+1:center+half+1])
            trend[center] = (left + right) / 2
    return trend


def seasonal_decompose(values: Sequence[float], period: int,
                       digits: int | None = None,
                       rounding: str = "half_even") -> dict:
    """Classical additive decomposition using a centered p-period average."""
    ys = _values(values)
    p = _int_arg(period, "period", 2, min(1000, len(ys) // 3))
    trend = _trend(ys, p)
    detrended = [y - t if t is not None else None for y, t in zip(ys, trend)]
    buckets = [[] for _ in range(p)]
    for i, value in enumerate(detrended):
        if value is not None:
            buckets[i % p].append(value)
    if any(not bucket for bucket in buckets):
        raise core.StatsError("not enough centered observations to estimate every seasonal phase")
    seasonal = [statistics.fmean(bucket) for bucket in buckets]
    # Ensure an additive seasonal component has zero mean, placing any level
    # offset in the trend component instead.
    adjustment = statistics.fmean(seasonal)
    seasonal = [value - adjustment for value in seasonal]
    component = [seasonal[i % p] for i in range(len(ys))]
    residual = [y - t - s if t is not None else None
                for y, t, s in zip(ys, trend, component)]
    complete_resid = [v for v in residual if v is not None]
    result = {"result": {"trend": trend, "seasonal": component,
                         "seasonal_profile": seasonal, "residual": residual},
              "diagnostics": {"period": p,
                              "trend_points": sum(v is not None for v in trend),
                              "residual_rmse": math.sqrt(statistics.fmean(v*v for v in complete_resid)),
                              "residual_mean": statistics.fmean(complete_resid)},
              "method": "classical additive decomposition; centered period moving average",
              "assumptions": ["ordered, evenly spaced observations", "fixed known integer period",
                              "additive seasonality of constant amplitude",
                              "trend is locally smooth at the chosen period scale",
                              "at least three full periods; edge trend/residual values are null"]}
    _validate_digits(digits)
    if digits is not None:
        for key, values_out in list(result["result"].items()):
            result["result"][key + "_formatted"] = [
                None if v is None else core.fmt(v, digits, rounding)
                for v in values_out]
    return result


def seasonal_forecast(values: Sequence[float], period: int, steps: int,
                      digits: int | None = None,
                      rounding: str = "half_even") -> dict:
    """Forecast with a fitted linear trend plus repeating additive seasonality.

    Trend is estimated from the centered decomposition's non-edge points.
    No prediction interval is emitted: residual autocorrelation and parameter
    uncertainty are not modeled by this simple method.
    """
    decomposition = seasonal_decompose(values, period, digits=None)
    ys = _values(values)
    p = _int_arg(period, "period", 2, min(1000, len(ys) // 3))
    horizon = _int_arg(steps, "steps", 0, MAX_STEPS)
    _validate_digits(digits)
    trend = decomposition["result"]["trend"]
    points = [(i, v) for i, v in enumerate(trend) if v is not None]
    xbar = statistics.fmean(x for x, _ in points)
    ybar = statistics.fmean(y for _, y in points)
    denom = sum((x - xbar) ** 2 for x, _ in points)
    if denom == 0:
        raise core.StatsError("cannot estimate linear trend from decomposition")
    slope = sum((x - xbar) * (y - ybar) for x, y in points) / denom
    intercept = ybar - slope * xbar
    profile = decomposition["result"]["seasonal_profile"]
    forecasts = [intercept + slope * (len(ys) + step) +
                 profile[(len(ys) + step) % p] for step in range(horizon)]
    if not all(math.isfinite(v) for v in forecasts):
        raise core.StatsError("seasonal forecast produced non-finite values")
    result = {"result": forecasts,
              "model": {"type": "additive_seasonal_linear_trend", "period": p,
                        "trend_intercept": intercept, "trend_slope": slope,
                        "seasonal_profile": profile},
              "diagnostics": decomposition["diagnostics"],
              "prediction_interval_95_approx": None,
              "interval_note": "No interval: this method does not model residual autocorrelation or parameter uncertainty.",
              "assumptions": decomposition["assumptions"] +
                             ["linear trend continues over the requested horizon"]}
    result["formatted"] = (str([core.fmt(v, digits, rounding) for v in forecasts])
                           if digits is not None else str(forecasts))
    return result


def timeseries_model(op: str, values: Sequence[float], order: int | None = None,
                     period: int | None = None, steps: int = 0,
                     digits: int | None = None,
                     rounding: str = "half_even") -> dict:
    """Dispatch operations for a single canonical `time` MCP tool."""
    if op == "ar_forecast":
        if order is None:
            raise core.StatsError("order is required for ar_forecast")
        return fit_ar(values, order, steps, digits, rounding)
    if op == "seasonal_decompose":
        if period is None:
            raise core.StatsError("period is required for seasonal_decompose")
        if steps != 0:
            raise core.StatsError("steps is only valid for forecast operations")
        return seasonal_decompose(values, period, digits, rounding)
    if op == "seasonal_forecast":
        if period is None:
            raise core.StatsError("period is required for seasonal_forecast")
        return seasonal_forecast(values, period, steps, digits, rounding)
    raise core.StatsError("unknown time-series model op: " + str(op))
