"""Inverse-variance fixed and DerSimonian-Laird random-effects meta-analysis."""
import math
import statistics

import core


def meta_analysis(estimates, standard_errors, model="random", confidence=0.95,
                  digits=None, rounding="half_even"):
    """Pool independent study estimates with known standard errors.

    Random effects use the DerSimonian-Laird moment estimate of tau squared.
    Confidence and prediction intervals use normal critical values; no small-
    sample Hartung-Knapp adjustment is applied.
    """
    es = core.nums(estimates, "estimates", 2)
    ses = core.nums(standard_errors, "standard_errors", 2)
    if len(es) != len(ses):
        raise core.StatsError("estimates and standard_errors must have equal length")
    if any(se <= 0 for se in ses):
        raise core.StatsError("standard_errors must be > 0")
    if model not in ("fixed", "random"):
        raise core.StatsError("model must be fixed|random")
    confidence = core.num(confidence, "confidence")
    if not 0 < confidence < 1:
        raise core.StatsError("confidence in (0,1)")
    fixed_weights = [1 / (se * se) for se in ses]
    fixed_mean = sum(w * e for w, e in zip(fixed_weights, es)) / sum(fixed_weights)
    q = sum(w * (e - fixed_mean) ** 2 for w, e in zip(fixed_weights, es))
    df = len(es) - 1
    c = sum(fixed_weights) - sum(w * w for w in fixed_weights) / sum(fixed_weights)
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    weights = fixed_weights if model == "fixed" else [1 / (se * se + tau2) for se in ses]
    pooled = sum(w * e for w, e in zip(weights, es)) / sum(weights)
    se_pool = math.sqrt(1 / sum(weights))
    z = statistics.NormalDist().inv_cdf((1 + confidence) / 2)
    ci = [pooled - z * se_pool, pooled + z * se_pool]
    i2 = max(0.0, (q - df) / q) if q > 0 else 0.0
    prediction = ([pooled - z * math.sqrt(tau2 + se_pool ** 2),
                   pooled + z * math.sqrt(tau2 + se_pool ** 2)]
                  if model == "random" else None)
    return {"model": model, "k": len(es), "estimate": pooled,
            "standard_error": se_pool, "ci": ci, "confidence": confidence,
            "q": q, "q_df": df, "i_squared": i2, "tau_squared": tau2,
            "weights": weights, "prediction_interval": prediction,
            "method": ("inverse-variance fixed effect" if model == "fixed" else
                       "inverse-variance random effects; DerSimonian-Laird tau^2; normal intervals"),
            "formatted": (f"{model} pooled estimate {core.fmt(pooled, digits, rounding)} "
                          f"[{core.fmt(ci[0], digits, rounding)}, "
                          f"{core.fmt(ci[1], digits, rounding)}]; "
                          f"I^2={core.fmt(i2 * 100, digits, rounding)}%")}
