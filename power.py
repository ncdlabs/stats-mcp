"""Normal-approximation power and sample-size calculations.

Mean tests assume a known population SD (or SD of paired differences) and
equal allocation for two-sample tests. Proportion tests use the uncorrected
normal approximation. For a two-sample test, ``n`` is per group.
"""
import math
import statistics

from core import ROUNDING, StatsError, fmt, num

_ND = statistics.NormalDist()
_MAX_N = 10_000_000


def _probability(value, name):
    value = num(value, name)
    if not 0 < value < 1:
        raise StatsError(f"{name} must be in (0,1)")
    return value


def _power_mean(test, n, effect, sigma, alpha, alternative):
    groups = 2 if test == "two_sample_mean" else 1
    se = sigma * math.sqrt(groups / n)
    shift = effect / se
    zcrit = _ND.inv_cdf(1 - alpha / 2 if alternative == "two-sided"
                        else 1 - alpha)
    lower = _ND.cdf(-zcrit - shift)
    upper = 1 - _ND.cdf(zcrit - shift)
    if alternative == "greater":
        return upper
    if alternative == "less":
        return lower
    return lower + upper


def _power_one_proportion(n, p0, p1, alpha, alternative):
    se0 = math.sqrt(p0 * (1 - p0) / n)
    se1 = math.sqrt(p1 * (1 - p1) / n)
    zcrit = _ND.inv_cdf(1 - alpha / 2 if alternative == "two-sided"
                        else 1 - alpha)
    lower = _ND.cdf((-zcrit * se0 - (p1 - p0)) / se1)
    upper = 1 - _ND.cdf((zcrit * se0 - (p1 - p0)) / se1)
    if alternative == "greater":
        return upper
    if alternative == "less":
        return lower
    return lower + upper


def _power_two_proportion(n, p1, p2, alpha, alternative):
    pooled = (p1 + p2) / 2
    se0 = math.sqrt(2 * pooled * (1 - pooled) / n)
    se1 = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
    difference = p1 - p2
    zcrit = _ND.inv_cdf(1 - alpha / 2 if alternative == "two-sided"
                        else 1 - alpha)
    lower = _ND.cdf((-zcrit * se0 - difference) / se1)
    upper = 1 - _ND.cdf((zcrit * se0 - difference) / se1)
    if alternative == "greater":
        return upper
    if alternative == "less":
        return lower
    return lower + upper


def power_analysis(test, n=None, target_power=None, effect=None, sigma=None,
                   p0=None, p1=None, p2=None, alpha=0.05,
                   alternative="two-sided", digits=None,
                   rounding="half_even"):
    """Calculate approximate power for a supplied n or required n for power.

    Supported tests: ``one_sample_mean``, ``two_sample_mean``,
    ``paired_mean``, ``one_proportion``, and ``two_proportion``. For mean
    tests, ``effect`` is signed and ``sigma`` is the known population SD (or
    paired-difference SD). For one-proportion tests use ``p0`` and ``p1``;
    for two-proportion tests use ``p1`` and ``p2``. Exactly one of ``n`` and
    ``target_power`` is required. Two-sample n is per group.
    """
    tests = {"one_sample_mean", "two_sample_mean", "paired_mean",
             "one_proportion", "two_proportion"}
    if test not in tests:
        raise StatsError(f"test must be one of {sorted(tests)}")
    if rounding not in ROUNDING:
        raise StatsError(f"rounding must be one of {sorted(ROUNDING)}")
    if digits is not None:
        fmt(0.0, digits, rounding)
    if (n is None) == (target_power is None):
        raise StatsError("give exactly one of n or target_power")
    if alternative not in ("two-sided", "greater", "less"):
        raise StatsError("alternative must be two-sided|greater|less")
    alpha = _probability(alpha, "alpha")

    if test in ("one_sample_mean", "two_sample_mean", "paired_mean"):
        effect = num(effect, "effect")
        if effect == 0:
            raise StatsError("effect must be nonzero")
        sigma = num(sigma, "sigma")
        if sigma <= 0:
            raise StatsError("sigma must be > 0")

        def calculate(size):
            return _power_mean(test, size, effect, sigma, alpha, alternative)

    elif test == "one_proportion":
        p0, p1 = _probability(p0, "p0"), _probability(p1, "p1")
        if p0 == p1:
            raise StatsError("p0 and p1 must differ")

        def calculate(size):
            return _power_one_proportion(size, p0, p1, alpha, alternative)

    else:
        p1, p2 = _probability(p1, "p1"), _probability(p2, "p2")
        if p1 == p2:
            raise StatsError("p1 and p2 must differ")

        def calculate(size):
            return _power_two_proportion(size, p1, p2, alpha, alternative)

    if n is not None:
        n = num(n, "n")
        if n != int(n) or n < 1 or n > _MAX_N:
            raise StatsError(f"n must be an integer in 1..{_MAX_N}")
        value = calculate(int(n))
        result = {"power": value, "n": int(n), "test": test,
                  "alpha": alpha, "alternative": alternative,
                  "approximation": "normal",
                  "formatted": f"power={fmt(value, digits, rounding)} "
                               f"at n={int(n)}"}
        if test in ("two_sample_mean", "two_proportion"):
            result["n_per_group"] = int(n)
        return result

    target_power = _probability(target_power, "target_power")
    if target_power <= alpha:
        raise StatsError("target_power must be greater than alpha")
    lo, hi = 1, 1
    while calculate(hi) < target_power and hi < _MAX_N:
        hi = min(_MAX_N, hi * 2)
    if calculate(hi) < target_power:
        raise StatsError("required sample size exceeds supported limit")
    while lo < hi:
        mid = (lo + hi) // 2
        if calculate(mid) >= target_power:
            hi = mid
        else:
            lo = mid + 1
    result = {"required_n": lo, "target_power": target_power,
              "power_at_required_n": calculate(lo), "test": test,
              "alpha": alpha, "alternative": alternative,
              "approximation": "normal"}
    if test in ("two_sample_mean", "two_proportion"):
        result["required_n_per_group"] = lo
    result["formatted"] = (f"required n={lo}"
                           + (" per group" if "required_n_per_group" in result
                              else "")
                           + f" for power={fmt(target_power, digits, rounding)}")
    return result


__all__ = ["power_analysis"]
