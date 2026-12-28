#!/usr/bin/env python3
"""Comparison / effect-size tool: diff, CIs, 2x2 tables, robust & weighted
regression. Stdlib only, deterministic, fail-loud (StatsError).

Conventions (same as core): every op returns JSON-serialisable data plus a
`formatted` string; rounding happens once, at formatting, via digits/rounding.
Approximations are labelled in the result (`method` / `note`), never silent:
  - odds_ratio / risk_ratio CI: log (Woolf) method; Haldane-Anscombe +0.5
    correction applied (and flagged) only when a cell is zero.
  - risk_difference CI: Wald (normal approximation).
  - correlation_ci: Fisher z transform.
Exact (no normal approximation):
  - proportion_ci method="clopper_pearson": beta quantiles by bisection on
    core.betainc. method="wilson" matches core.hypothesis proportion_ci.
  - Fisher exact two-sided p: hypergeometric, fixed margins, sum of table
    probabilities <= observed (log-probabilities via lgamma).
  - rate_ci: Garwood exact Poisson interval via gamma quantiles by
    bisection on core.gammainc (chi-square relationship).

Not duplicated from core: hypothesis already has t-tests (no mean-difference
CI -> mean_diff_ci adds it), Wilson proportion CI, OLS/polynomial/multiple
regression (theil_sen and weighted_regression are the extras here).
"""
import math
import statistics
from core import (StatsError, betainc, distribution, fmt, gammainc, num,
                      nums, pair)

OPS = ("diff", "proportion_ci", "odds_ratio", "risk_ratio", "rate_ci",
       "correlation_ci", "mean_diff_ci", "theil_sen", "weighted_regression")

_ND = statistics.NormalDist()
_MAX_TABLE = 10_000      # Fisher loop bound, matches core MAX_N scale
_MAX_THEIL_SEN = 1_000   # O(n^2) pairwise slopes


# ------------------------------------------------------------------ helpers
def _count(x, name):
    v = num(x, name)
    if v != int(v) or v < 0:
        raise StatsError(f"{name} must be a non-negative integer")
    return int(v)


def _confidence(confidence):
    conf = num(confidence, "confidence")
    if not 0 < conf < 1:
        raise StatsError("confidence in (0,1)")
    return conf


def _zcrit(conf):
    return _ND.inv_cdf(1 - (1 - conf) / 2)


def _bisect(cdf, p, lo, hi):
    for _ in range(200):
        mid = (lo + hi) / 2
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _beta_quantile(p, a, b):
    return _bisect(lambda x: betainc(a, b, x), p, 0.0, 1.0)


def _gamma_quantile(p, shape):
    """x with core.gammainc(shape, x) == p (unit scale)."""
    hi = max(1.0, shape)
    while gammainc(shape, hi) < p:
        hi *= 2
        if hi > 1e18:
            raise StatsError("gamma quantile bracket overflow")
    return _bisect(lambda x: gammainc(shape, x), p, 0.0, hi)


def _ci_text(label, lo, hi, conf, digits, rounding):
    return (f"{label}, {conf:.0%} CI [{fmt(lo, digits, rounding)}, "
            f"{fmt(hi, digits, rounding)}]")


# ---------------------------------------------------------------------- diff
def _diff(a, b, percents, digits, rounding):
    """b relative to baseline a (same direction as core percent_change)."""
    a, b = num(a, "a"), num(b, "b")
    if not isinstance(percents, bool):
        raise StatsError("percents must be a boolean")
    undefined = []
    difference = b - a
    if a != 0:
        relative = difference / abs(a) * 100
        ratio = b / a
        if not math.isfinite(ratio):
            ratio, relative = None, None
            undefined += ["relative_percent", "ratio", "fold_change",
                          "log2_fold_change"]
    else:
        relative = ratio = None
        undefined += ["relative_percent", "ratio", "fold_change",
                      "log2_fold_change"]
    denom = (abs(a) + abs(b)) / 2
    symmetric = abs(difference) / denom * 100 if denom else 0.0
    if ratio is not None and ratio > 0:
        log2_fold = math.log2(ratio)
    else:
        log2_fold = None
        if ratio is not None:
            undefined.append("log2_fold_change")
    out = {
        "a": a, "b": b,
        "difference": difference,                    # signed, b - a
        "absolute_difference": abs(difference),
        "relative_percent": relative,                # (b-a)/|a| * 100
        "symmetric_percent_difference": symmetric,   # |b-a| / mean(|a|,|b|)
        "ratio": ratio,                              # b / a
        "fold_change": ratio,                        # same, by definition
        "log2_fold_change": log2_fold,
        "percentage_points": difference if percents else None,
    }
    if undefined:
        out["undefined"] = undefined
        out["note"] = ("undefined (baseline a is 0 or ratio <= 0): "
                       + ", ".join(undefined))
    rel = (fmt(relative, digits, rounding, percent=True)
           if relative is not None else "undefined")
    out["formatted"] = (f"{fmt(a, digits, rounding)} -> "
                        f"{fmt(b, digits, rounding)}: "
                        f"diff {fmt(difference, digits, rounding)} ({rel})")
    if percents:
        out["formatted"] += f", {fmt(difference, digits, rounding)} pp"
    return out


# -------------------------------------------------------------- proportion CI
def _proportion_ci(successes, n, trials, conf, method, digits, rounding):
    if n is None:
        n = trials
    s = _count(successes, "successes")
    n = _count(n, "n")
    if n <= 0 or s > n:
        raise StatsError("0<=successes<=n, n>0")
    method = method or "wilson"
    if method not in ("wilson", "clopper_pearson"):
        raise StatsError("method must be wilson|clopper_pearson")
    phat = s / n
    alpha = 1 - conf
    if method == "wilson":
        z = _zcrit(conf)
        den = 1 + z * z / n
        centre = (phat + z * z / (2 * n)) / den
        half = z * math.sqrt(phat * (1 - phat) / n
                             + z * z / (4 * n * n)) / den
        lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    else:  # exact: invert the binomial test via beta quantiles
        lo = _beta_quantile(alpha / 2, s, n - s + 1) if s > 0 else 0.0
        hi = _beta_quantile(1 - alpha / 2, s + 1, n - s) if s < n else 1.0
    out = {"proportion": phat, "successes": s, "n": n, "ci": [lo, hi],
           "confidence": conf, "method": method}
    out["formatted"] = _ci_text(f"p={fmt(phat, digits, rounding)}",
                                lo, hi, conf, digits, rounding)
    return out


# ------------------------------------------------------------------ 2x2 table
def _table(a, b, c, d):
    """[[a, b], [c, d]]: rows = groups, columns = outcome yes/no."""
    a, b, c, d = (_count(a, "a"), _count(b, "b"),
                  _count(c, "c"), _count(d, "d"))
    if a + b == 0 or c + d == 0:
        raise StatsError("each group (row) must be non-empty")
    if a + c == 0 or b + d == 0:
        raise StatsError("each outcome (column) must occur at least once")
    if a + b + c + d > _MAX_TABLE:
        raise StatsError(f"table total must be <= {_MAX_TABLE}")
    return a, b, c, d


def _fisher_two_sided(a, b, c, d):
    """Exact two-sided p, fixed margins: sum of hypergeometric table
    probabilities <= the observed table's probability."""
    r1, r2, c1, total = a + b, c + d, a + c, a + b + c + d

    def log_p(k):  # k = top-left cell
        def log_c(n, m):
            return (math.lgamma(n + 1) - math.lgamma(m + 1)
                    - math.lgamma(n - m + 1))
        return log_c(r1, k) + log_c(r2, c1 - k) - log_c(total, c1)

    observed = log_p(a)
    p = sum(math.exp(log_p(k))
            for k in range(max(0, c1 - r2), min(r1, c1) + 1)
            if log_p(k) <= observed + 1e-9)
    return min(1.0, p)


def _corrected(a, b, c, d):
    """Haldane-Anscombe +0.5 when any cell is zero (estimate/CI only;
    Fisher p always uses the original table)."""
    if 0 in (a, b, c, d):
        return a + 0.5, b + 0.5, c + 0.5, d + 0.5, True
    return float(a), float(b), float(c), float(d), False


def _odds_ratio(a, b, c, d, conf, digits, rounding):
    a, b, c, d = _table(a, b, c, d)
    ca, cb, cc, cd, corrected = _corrected(a, b, c, d)
    odds_ratio = (ca * cd) / (cb * cc)
    se = math.sqrt(1 / ca + 1 / cb + 1 / cc + 1 / cd)  # log method (Woolf)
    margin = _zcrit(conf) * se
    lo = math.exp(math.log(odds_ratio) - margin)
    hi = math.exp(math.log(odds_ratio) + margin)
    out = {"odds_ratio": odds_ratio, "ci": [lo, hi], "confidence": conf,
           "log_odds_ratio": math.log(odds_ratio), "se_log": se,
           "proportion_group1": a / (a + b), "proportion_group2": c / (c + d),
           "table": [[a, b], [c, d]],
           "fisher_exact_p_two_sided": _fisher_two_sided(a, b, c, d),
           "method": "log (Woolf) CI; Fisher exact p",
           "continuity_correction": corrected}
    if corrected:
        out["note"] = ("zero cell: Haldane-Anscombe +0.5 applied to OR/CI; "
                       "Fisher p uses the original table")
    out["formatted"] = _ci_text(
        f"OR={fmt(odds_ratio, digits, rounding)}", lo, hi, conf,
        digits, rounding) + f", Fisher p={fmt(out['fisher_exact_p_two_sided'], digits, rounding)}"
    return out


def _risk_ratio(a, b, c, d, conf, digits, rounding):
    a, b, c, d = _table(a, b, c, d)
    ca, cb, cc, cd, corrected = _corrected(a, b, c, d)
    risk1, risk2 = ca / (ca + cb), cc / (cc + cd)
    risk_ratio = risk1 / risk2
    se = math.sqrt(1 / ca - 1 / (ca + cb) + 1 / cc - 1 / (cc + cd))
    margin = _zcrit(conf) * se
    lo = math.exp(math.log(risk_ratio) - margin)
    hi = math.exp(math.log(risk_ratio) + margin)
    p1, p2 = a / (a + b), c / (c + d)
    rd = p1 - p2
    rd_se = math.sqrt(p1 * (1 - p1) / (a + b) + p2 * (1 - p2) / (c + d))
    rd_margin = _zcrit(conf) * rd_se
    rd_ci = [rd - rd_margin, rd + rd_margin]
    nnt = math.ceil(1 / abs(rd)) if rd < 0 else None
    nnh = math.ceil(1 / rd) if rd > 0 else None
    nnt_ci = nnh_ci = None
    nnt_nnh_note = None
    if rd_ci[1] < 0:
        nnt_ci = [1 / abs(rd_ci[0]), 1 / abs(rd_ci[1])]
    elif rd_ci[0] > 0:
        nnh_ci = [1 / rd_ci[1], 1 / rd_ci[0]]
    elif rd_ci[0] <= 0 <= rd_ci[1]:
        nnt_nnh_note = ("risk-difference CI includes zero; NNT/NNH "
                        "intervals are unbounded and cross benefit/harm")
    out = {"risk_ratio": risk_ratio, "ci": [lo, hi], "confidence": conf,
           "log_risk_ratio": math.log(risk_ratio), "se_log": se,
           "risk_group1": p1, "risk_group2": p2,
           "risk_difference": rd,
           "risk_difference_ci": rd_ci,
           "nnt": nnt, "nnt_ci": nnt_ci,
           "nnh": nnh, "nnh_ci": nnh_ci,
           "table": [[a, b], [c, d]],
           "fisher_exact_p_two_sided": _fisher_two_sided(a, b, c, d),
           "method": "log-method RR CI; Wald risk-difference CI; Fisher exact p",
           "continuity_correction": corrected}
    if corrected:
        out["note"] = ("zero cell: Haldane-Anscombe +0.5 applied to RR/CI; "
                       "risks, risk difference and Fisher p use the "
                       "original table")
    if nnt_nnh_note:
        out["nnt_nnh_note"] = nnt_nnh_note
    out["formatted"] = _ci_text(
        f"RR={fmt(risk_ratio, digits, rounding)}", lo, hi, conf,
        digits, rounding) + f", Fisher p={fmt(out['fisher_exact_p_two_sided'], digits, rounding)}"
    if nnt is not None:
        out["formatted"] += f", NNT={nnt}"
        if nnt_ci is not None:
            out["formatted"] += (f" (CI [{fmt(nnt_ci[0], digits, rounding)}, "
                                 f"{fmt(nnt_ci[1], digits, rounding)}])")
    elif nnh is not None:
        out["formatted"] += f", NNH={nnh}"
        if nnh_ci is not None:
            out["formatted"] += (f" (CI [{fmt(nnh_ci[0], digits, rounding)}, "
                                 f"{fmt(nnh_ci[1], digits, rounding)}])")
    if nnt_nnh_note:
        out["formatted"] += "; NNT/NNH CI unbounded (risk difference includes zero)"
    return out


# -------------------------------------------------------------------- rate CI
def _rate_ci(events, exposure, per, conf, digits, rounding):
    k = _count(events, "events")
    exposure = num(exposure, "exposure")
    per = num(per, "per")
    if exposure <= 0:
        raise StatsError("exposure must be > 0")
    if per <= 0:
        raise StatsError("per must be > 0")
    alpha = 1 - conf
    # Garwood: count CI = [Gamma(alpha/2; k), Gamma(1-alpha/2; k+1)]
    # (= 0.5 * chi-square quantiles with 2k and 2(k+1) df).
    count_lo = _gamma_quantile(alpha / 2, k) if k > 0 else 0.0
    count_hi = _gamma_quantile(1 - alpha / 2, k + 1)
    scale = per / exposure
    rate, lo, hi = k * scale, count_lo * scale, count_hi * scale
    out = {"rate": rate, "ci": [lo, hi], "confidence": conf,
           "events": k, "exposure": exposure, "per": per,
           "count_ci": [count_lo, count_hi],
           "method": "Garwood exact Poisson (gamma/chi-square quantiles)"}
    out["formatted"] = _ci_text(f"rate={fmt(rate, digits, rounding)}",
                                lo, hi, conf, digits, rounding)
    return out


# ------------------------------------------------------------- correlation CI
def _correlation_ci(r, n, conf, digits, rounding):
    r = num(r, "r")
    n = _count(n, "n")
    if not -1 < r < 1:
        raise StatsError("r must be in (-1, 1); Fisher z undefined at |r|=1")
    if n <= 3:
        raise StatsError("n must be > 3 for Fisher z CI")
    z = math.atanh(r)
    se = 1 / math.sqrt(n - 3)
    margin = _zcrit(conf) * se
    lo, hi = math.tanh(z - margin), math.tanh(z + margin)
    out = {"r": r, "n": n, "ci": [lo, hi], "confidence": conf,
           "fisher_z": z, "se_z": se, "method": "Fisher z transform"}
    out["formatted"] = _ci_text(f"r={fmt(r, digits, rounding)}",
                                lo, hi, conf, digits, rounding)
    return out


# ------------------------------------------------------------ mean difference
def _mean_diff_ci(x, y, conf, method, digits, rounding):
    """CI for mean(x) - mean(y). core.hypothesis t_welch/t_two_sample give
    the test but no CI for the difference; this adds it (plus effect size)."""
    a, b = nums(x, "x", 2), nums(y, "y", 2)
    method = method or "welch"
    if method not in ("welch", "pooled"):
        raise StatsError("method must be welch|pooled")
    na, nb = len(a), len(b)
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    pooled_sd = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if method == "welch":
        se = math.sqrt(va / na + vb / nb)
        if se == 0:
            raise StatsError("zero variance in both groups")
        df = (va / na + vb / nb) ** 2 / (
            (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    else:
        if pooled_sd == 0:
            raise StatsError("zero variance in both groups")
        se = pooled_sd * math.sqrt(1 / na + 1 / nb)
        df = float(na + nb - 2)
    diff = ma - mb
    tcrit = distribution("t", "quantile", p=1 - (1 - conf) / 2,
                         df=df)["result"]
    lo, hi = diff - tcrit * se, diff + tcrit * se
    t = diff / se
    p = 2 * (1 - distribution("t", "cdf", abs(t), df=df)["result"])
    d = diff / pooled_sd if pooled_sd else None
    g = d * (1 - 3 / (4 * (na + nb) - 9)) if d is not None else None
    out = {"difference": diff, "ci": [lo, hi], "confidence": conf,
           "mean_x": ma, "mean_y": mb, "n_x": na, "n_y": nb,
           "se": se, "df": df, "t": t, "p_value": p,
           "cohens_d": d, "hedges_g": g, "method": method}
    out["formatted"] = _ci_text(
        f"mean diff={fmt(diff, digits, rounding)}", lo, hi, conf,
        digits, rounding)
    return out


# --------------------------------------------------------- regression extras
def _theil_sen(x, y, digits, rounding):
    x, y = pair(x, y, 2)
    n = len(x)
    if n > _MAX_THEIL_SEN:
        raise StatsError(f"theil_sen n must be <= {_MAX_THEIL_SEN} "
                         "(O(n^2) pairwise slopes)")
    slopes = [(y[j] - y[i]) / (x[j] - x[i])
              for i in range(n) for j in range(i + 1, n) if x[j] != x[i]]
    if not slopes:
        raise StatsError("theil_sen undefined: all x values equal")
    slope = statistics.median(slopes)
    intercept = statistics.median([yi - slope * xi for xi, yi in zip(x, y)])
    out = {"slope": slope, "intercept": intercept, "n": n,
           "n_pairs": len(slopes),
           "method": "Theil-Sen (median pairwise slope; median intercept)"}
    out["formatted"] = (f"y = {fmt(intercept, digits, rounding)} + "
                        f"{fmt(slope, digits, rounding)}x (Theil-Sen)")
    return out


def _weighted_regression(x, y, weights, digits, rounding):
    x, y = pair(x, y, 3)
    w = nums(weights, "weights", 3)
    if len(w) != len(x):
        raise StatsError("weights must have the same length as x and y")
    if any(wi < 0 for wi in w):
        raise StatsError("weights must be >= 0")
    if sum(1 for wi in w if wi > 0) < 3:
        raise StatsError("need at least 3 positive weights")
    sw = sum(w)
    mx = sum(wi * xi for wi, xi in zip(w, x)) / sw
    my = sum(wi * yi for wi, yi in zip(w, y)) / sw
    sxx = sum(wi * (xi - mx) ** 2 for wi, xi in zip(w, x))
    if sxx == 0:
        raise StatsError("weighted regression undefined: zero weighted "
                         "variance in x")
    slope = sum(wi * (xi - mx) * (yi - my)
                for wi, xi, yi in zip(w, x, y)) / sxx
    intercept = my - slope * mx
    fitted = [intercept + slope * xi for xi in x]
    residuals = [yi - fi for yi, fi in zip(y, fitted)]
    sse = sum(wi * ri * ri for wi, ri in zip(w, residuals))
    sst = sum(wi * (yi - my) ** 2 for wi, yi in zip(w, y))
    r2 = 1 - sse / sst if sst else 0.0
    out = {"slope": slope, "intercept": intercept,
           "weighted_r_squared": r2, "n": len(x), "sum_weights": sw,
           "weighted_mean_x": mx, "weighted_mean_y": my,
           "fitted": fitted, "residuals": residuals,
           "method": "weighted least squares (simple linear)"}
    out["formatted"] = (f"y = {fmt(intercept, digits, rounding)} + "
                        f"{fmt(slope, digits, rounding)}x, "
                        f"weighted R²={fmt(r2, digits, rounding)}")
    return out


# ------------------------------------------------------------------- dispatch
def compare(op, a=None, b=None, c=None, d=None, x=None, y=None, weights=None,
            successes=None, n=None, trials=None, events=None, exposure=None,
            r=None, confidence=0.95, method=None, percents=False, per=1.0,
            digits=None, rounding="half_even"):
    """One entry point, op in OPS. See module docstring for conventions.

    diff(a, b, percents=)                 b relative to baseline a
    proportion_ci(successes, n|trials, method=wilson|clopper_pearson)
    odds_ratio(a, b, c, d)                table [[a,b],[c,d]]
    risk_ratio(a, b, c, d)                table [[a,b],[c,d]]
    rate_ci(events, exposure, per=1)      exact Poisson rate CI
    correlation_ci(r, n)                  Fisher z CI
    mean_diff_ci(x, y, method=welch|pooled)
    theil_sen(x, y)                       robust slope/intercept
    weighted_regression(x, y, weights)    WLS slope/intercept + weighted R²
    All ops accept confidence= (where a CI is returned), digits=, rounding=.
    """
    conf = _confidence(confidence)
    if op == "diff":
        return _diff(a, b, percents, digits, rounding)
    if op == "proportion_ci":
        return _proportion_ci(successes, n, trials, conf, method,
                              digits, rounding)
    if op == "odds_ratio":
        return _odds_ratio(a, b, c, d, conf, digits, rounding)
    if op == "risk_ratio":
        return _risk_ratio(a, b, c, d, conf, digits, rounding)
    if op == "rate_ci":
        return _rate_ci(events, exposure, per, conf, digits, rounding)
    if op == "correlation_ci":
        return _correlation_ci(r, n, conf, digits, rounding)
    if op == "mean_diff_ci":
        return _mean_diff_ci(x, y, conf, method, digits, rounding)
    if op == "theil_sen":
        return _theil_sen(x, y, digits, rounding)
    if op == "weighted_regression":
        return _weighted_regression(x, y, weights, digits, rounding)
    raise StatsError(f"unknown compare op: {op} (must be one of {list(OPS)})")
