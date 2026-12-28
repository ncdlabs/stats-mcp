"""Measurement agreement summaries: Bland-Altman and ICC(1,1)."""
import math
import statistics

import core


def _confidence(value):
    value = core.num(value, "confidence")
    if not 0 < value < 1:
        raise core.StatsError("confidence in (0,1)")
    return value


def bland_altman(a, b, confidence=0.95, digits=None, rounding="half_even"):
    """Paired-method bias and 95%-style limits of agreement with CIs.

    CI for bias uses a t interval. CIs for the limits use the conventional
    normal approximation and are explicitly labelled as approximate.
    """
    a, b = core.pair(a, b, 3)
    confidence = _confidence(confidence)
    n = len(a)
    differences = [left - right for left, right in zip(a, b)]
    bias = statistics.fmean(differences)
    sd = statistics.stdev(differences)
    alpha = 1 - confidence
    tcrit = core.distribution("t", "quantile", p=1 - alpha / 2,
                              df=n - 1)["result"]
    zcrit = core._ND.inv_cdf(1 - alpha / 2)
    bias_se = sd / math.sqrt(n)
    loa_offset = zcrit * sd
    loa_se = sd * math.sqrt(1 / n + zcrit * zcrit / (2 * (n - 1)))
    lower, upper = bias - loa_offset, bias + loa_offset
    result = {"n": n, "bias": bias, "difference_sd": sd,
              "lower_limit": lower, "upper_limit": upper,
              "bias_ci": [bias - tcrit * bias_se, bias + tcrit * bias_se],
              "lower_limit_ci": [lower - tcrit * loa_se, lower + tcrit * loa_se],
              "upper_limit_ci": [upper - tcrit * loa_se, upper + tcrit * loa_se],
              "confidence": confidence,
              "method": "mean difference and mean +/- normal quantile * sample SD",
              "limit_ci_method": "normal approximation using t critical value",
              "formatted": (f"bias {core.fmt(bias, digits, rounding)}; limits of agreement "
                            f"[{core.fmt(lower, digits, rounding)}, "
                            f"{core.fmt(upper, digits, rounding)}]")}
    return result


def icc(ratings, confidence=0.95, digits=None, rounding="half_even"):
    """Balanced one-way random-effects, single-measure ICC(1,1).

    Rows are subjects and columns are replicate raters/measurements. The
    one-way model treats rater effects as part of residual error.
    """
    if not isinstance(ratings, list) or len(ratings) < 3 or any(
            not isinstance(row, list) for row in ratings):
        raise core.StatsError("ratings must be a matrix with at least three subjects")
    n = len(ratings)
    k = len(ratings[0])
    if k < 2 or any(len(row) != k for row in ratings):
        raise core.StatsError("ratings must have at least two measurements per subject")
    if n * k > 10000:
        raise core.StatsError("ratings exceeds 10000 values")
    matrix = [[core.num(v, "ratings") for v in row] for row in ratings]
    confidence = _confidence(confidence)
    subject_means = [statistics.fmean(row) for row in matrix]
    grand_mean = statistics.fmean(v for row in matrix for v in row)
    ms_between = k * sum((mean - grand_mean) ** 2 for mean in subject_means) / (n - 1)
    ss_within = sum((value - mean) ** 2
                    for row, mean in zip(matrix, subject_means) for value in row)
    ms_within = ss_within / (n * (k - 1))
    denominator = ms_between + (k - 1) * ms_within
    if denominator == 0:
        raise core.StatsError("ICC is undefined when all ratings are identical")
    estimate = (ms_between - ms_within) / denominator
    f_value = ms_between / ms_within if ms_within else math.inf
    if not math.isfinite(f_value):
        ci = [1.0, 1.0]
    else:
        alpha = 1 - confidence
        f_upper = core.distribution("f", "quantile", p=1 - alpha / 2,
                                    df=n - 1, df2=n * (k - 1))["result"]
        f_lower = core.distribution("f", "quantile", p=alpha / 2,
                                    df=n - 1, df2=n * (k - 1))["result"]
        f_lo, f_hi = f_value / f_upper, f_value / f_lower
        ci = [(f_lo - 1) / (f_lo + k - 1),
              (f_hi - 1) / (f_hi + k - 1)]
    return {"icc": estimate, "ci": ci, "confidence": confidence,
            "type": "ICC(1,1)", "model": "one-way random effects, single measurement",
            "n_subjects": n, "measurements_per_subject": k,
            "ms_between_subjects": ms_between, "ms_within_subjects": ms_within,
            "f": f_value, "df": [n - 1, n * (k - 1)],
            "formatted": (f"ICC(1,1) {core.fmt(estimate, digits, rounding)} "
                          f"[{core.fmt(ci[0], digits, rounding)}, "
                          f"{core.fmt(ci[1], digits, rounding)}]")}


def agreement(op, a=None, b=None, ratings=None, confidence=0.95,
              digits=None, rounding="half_even"):
    if op == "bland_altman":
        if a is None or b is None:
            raise core.StatsError("bland_altman needs a and b")
        return bland_altman(a, b, confidence, digits, rounding)
    if op == "icc":
        if ratings is None:
            raise core.StatsError("icc needs ratings")
        return icc(ratings, confidence, digits, rounding)
    raise core.StatsError("op must be bland_altman|icc")
