"""Survival analysis: Kaplan-Meier, log-rank, and one-covariate Cox PH.

Tied event times use the standard risk set at that time. Cox regression uses
the Breslow approximation for ties; proportional hazards is an assumption.
"""
import math
import statistics

from core import StatsError, distribution, fmt, num

_MAX_N = 10_000
_ND = statistics.NormalDist()


def _inputs(times, events):
    if not isinstance(times, list) or not 1 <= len(times) <= _MAX_N:
        raise StatsError(f"times must be a list of 1..{_MAX_N} numbers")
    if not isinstance(events, list) or len(events) != len(times):
        raise StatsError("events must have the same length as times")
    ts = [num(value, f"times[{i}]") for i, value in enumerate(times)]
    if any(value < 0 for value in ts):
        raise StatsError("survival times must be >= 0")
    es = []
    for i, value in enumerate(events):
        if isinstance(value, bool):
            es.append(int(value))
        elif isinstance(value, (int, float)) and value in (0, 1):
            es.append(int(value))
        else:
            raise StatsError(f"events[{i}] must be 0 (censored) or 1 (event)")
    return ts, es


def _groups(groups, n):
    if not isinstance(groups, list) or len(groups) != n:
        raise StatsError("groups must have the same length as times")
    out = []
    for i, value in enumerate(groups):
        if isinstance(value, bool):
            value = int(value)
        if not isinstance(value, (int, float)) or value not in (0, 1):
            raise StatsError(f"groups[{i}] must be 0 or 1")
        out.append(int(value))
    if all(out) or not any(out):
        raise StatsError("groups must contain both 0 and 1")
    return out


def _time_counts(times, events, groups=None):
    counts = {}
    for i, (time, event) in enumerate(zip(times, events)):
        row = counts.setdefault(time, {"n": 0, "events": 0, "censored": 0,
                                       "n1": 0, "d1": 0})
        row["n"] += 1
        row["events"] += event
        row["censored"] += 1 - event
        if groups is not None and groups[i] == 1:
            row["n1"] += 1
            row["d1"] += event
    return counts


def _km(times, events, confidence):
    survival = 1.0
    greenwood = 0.0
    curve = []
    median = None
    at_risk = len(times)
    for time, row in sorted(_time_counts(times, events).items()):
        deaths, censored = row["events"], row["censored"]
        if deaths == 0:
            at_risk -= row["n"]
            continue
        survival *= 1 - deaths / at_risk
        if deaths < at_risk:
            greenwood += deaths / (at_risk * (at_risk - deaths))
            se = survival * math.sqrt(greenwood)
            loglog_se = math.sqrt(greenwood) / abs(math.log(survival))
            zcrit = _ND.inv_cdf(1 - (1 - confidence) / 2)
            loglog = math.log(-math.log(survival))
            ci = [math.exp(-math.exp(loglog + zcrit * loglog_se)),
                  math.exp(-math.exp(loglog - zcrit * loglog_se))]
        else:
            se = None
            ci = [0.0, 0.0]
        curve.append({"time": time, "at_risk": at_risk, "events": deaths,
                      "censored": censored, "survival": survival,
                      "standard_error": se, "ci": ci,
                      "confidence": confidence})
        if median is None and survival <= 0.5:
            median = time
        at_risk -= row["n"]
    return curve, median


def _logrank(times, events, groups):
    observed = expected = variance = 0.0
    rows = []
    counts = _time_counts(times, events, groups)
    n1, n0 = sum(groups), len(groups) - sum(groups)
    for time, row in sorted(counts.items()):
        d, d1 = row["events"], row["d1"]
        risk_n = n1 + n0
        if d:
            exp1 = d * n1 / risk_n
            var = (n1 * n0 * d * (risk_n - d)
                   / (risk_n ** 2 * (risk_n - 1))
                   if risk_n > 1 else 0.0)
        else:
            exp1 = var = 0.0
        observed += d1
        expected += exp1
        variance += var
        if d:
            rows.append({"time": time, "at_risk_group1": n1,
                         "at_risk_group0": n0, "events": d,
                         "observed_group1": d1, "expected_group1": exp1,
                         "variance": var})
        n1 -= row["n1"]
        n0 -= row["n"] - row["n1"]
    if variance <= 0:
        raise StatsError("log-rank variance is zero; groups are not comparable")
    z = (observed - expected) / math.sqrt(variance)
    chi2 = z * z
    p = 1 - distribution("chi_square", "cdf", chi2, df=1)["result"]
    return {"observed_group1": observed, "expected_group1": expected,
            "variance": variance, "z": z, "chi_square": chi2,
            "p_value": p, "df": 1, "method": "Mantel-Cox log-rank",
            "event_times": rows}


def _cox_binary(times, events, groups, confidence):
    counts = _time_counts(times, events, groups)
    if not any(row["events"] for row in counts.values()):
        raise StatsError("Cox regression needs at least one event")
    beta = 0.0
    information = 0.0
    for _ in range(100):
        score = 0.0
        information = 0.0
        n1, n0 = sum(groups), len(groups) - sum(groups)
        for _, row in sorted(counts.items()):
            d, d1 = row["events"], row["d1"]
            if d:
                if n1 == 0:
                    prob1 = 0.0
                elif n0 == 0:
                    prob1 = 1.0
                else:
                    log_odds = beta + math.log(n1 / n0)
                    prob1 = (1 / (1 + math.exp(-log_odds)) if log_odds >= 0
                             else math.exp(log_odds) / (1 + math.exp(log_odds)))
                score += d1 - d * prob1
                information += d * prob1 * (1 - prob1)
            n1 -= row["n1"]
            n0 -= row["n"] - row["n1"]
        if information <= 1e-14:
            raise StatsError("Cox estimate is not identifiable (separation)")
        step = score / information
        beta += step
        if not math.isfinite(beta) or abs(beta) > 50:
            raise StatsError("Cox estimate diverged (possible separation)")
        if abs(step) < 1e-10:
            break
    else:
        raise StatsError("Cox regression did not converge")
    se = 1 / math.sqrt(information)
    z = beta / se
    p = 2 * (1 - _ND.cdf(abs(z)))
    zcrit = _ND.inv_cdf(1 - (1 - confidence) / 2)
    hr = math.exp(beta)
    ci = [math.exp(beta - zcrit * se), math.exp(beta + zcrit * se)]
    return {"hazard_ratio_group1_vs_group0": hr,
            "log_hazard_ratio": beta, "standard_error": se,
            "ci": ci, "confidence": confidence, "z": z,
            "p_value": p, "method": "Cox proportional hazards, Breslow ties",
            "assumption": "proportional hazards"}


def survival(op, times, events, groups=None, confidence=0.95,
             digits=None, rounding="half_even"):
    """Run a survival analysis operation.

    ``events`` uses 1 for an observed event and 0 for right-censoring.
    ``groups`` is a binary 0/1 label for logrank and Cox operations.
    """
    if rounding not in ("half_even", "half_up", "down", "up"):
        raise StatsError("invalid rounding mode")
    if digits is not None:
        fmt(0.0, digits, rounding)
    ts, es = _inputs(times, events)
    conf = num(confidence, "confidence")
    if not 0 < conf < 1:
        raise StatsError("confidence must be in (0,1)")
    if op == "kaplan_meier":
        curve, median = _km(ts, es, conf)
        return {"curve": curve, "median_survival": median,
                "n": len(ts), "events": sum(es),
                "confidence": conf,
                "method": "Kaplan-Meier product-limit estimator; log-log Greenwood confidence intervals",
                "formatted": (f"Kaplan-Meier: n={len(ts)}, events={sum(es)}, "
                              + (f"median={fmt(median, digits, rounding)}"
                                 if median is not None else "median not reached"))}
    if op not in ("logrank", "cox"):
        raise StatsError("op must be kaplan_meier|logrank|cox")
    gs = _groups(groups, len(ts))
    if op == "logrank":
        result = _logrank(ts, es, gs)
        result["confidence"] = conf
        result["formatted"] = (f"log-rank chi-square={fmt(result['chi_square'], digits, rounding)}, "
                               f"p={fmt(result['p_value'], digits, rounding)}")
        return result
    result = _cox_binary(ts, es, gs, conf)
    result["formatted"] = (f"HR(group 1 vs 0)={fmt(result['hazard_ratio_group1_vs_group0'], digits, rounding)}, "
                           f"{conf:.0%} CI [{fmt(result['ci'][0], digits, rounding)}, "
                           f"{fmt(result['ci'][1], digits, rounding)}], "
                           f"p={fmt(result['p_value'], digits, rounding)}")
    return result


__all__ = ["survival"]
