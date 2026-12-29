"""Diagnostic test metrics from a 2x2 table and score-based ROC/AUC."""
import core


def _wilson(successes, total, confidence):
    z = core._ND.inv_cdf((1 + confidence) / 2)
    p = successes / total
    den = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / den
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _binary(values, name):
    if not isinstance(values, list) or not values:
        raise core.StatsError(f"{name} must be a non-empty list")
    out = []
    for i, value in enumerate(values):
        if isinstance(value, bool):
            value = int(value)
        if value not in (0, 1):
            raise core.StatsError(f"{name}[{i}] must be 0 or 1")
        out.append(int(value))
    return out


def diagnostic(op="table", tp=None, fp=None, fn=None, tn=None,
               labels=None, scores=None, threshold=0.5, confidence=0.95,
               digits=None, rounding="half_even"):
    """Compute test metrics or ROC curve/AUC (positive score means disease)."""
    confidence = core.num(confidence, "confidence")
    if not 0 < confidence < 1:
        raise core.StatsError("confidence in (0,1)")
    if op == "roc":
        ys = _binary(labels, "labels")
        if len(ys) > 10000:
            raise core.StatsError("labels exceeds 10000 observations")
        ss = core.nums(scores, "scores", 1)
        if len(ys) != len(ss) or set(ys) != {0, 1}:
            raise core.StatsError("labels and scores must match and labels must contain 0 and 1")
        thresholds = sorted(set(ss), reverse=True)
        positives, negatives = sum(ys), len(ys) - sum(ys)
        points = [{"threshold": None, "sensitivity": 0.0, "false_positive_rate": 0.0}]
        for cutoff in thresholds:
            pred = [score >= cutoff for score in ss]
            tpv = sum(p and y for p, y in zip(pred, ys))
            fpv = sum(p and not y for p, y in zip(pred, ys))
            points.append({"threshold": cutoff, "sensitivity": tpv / positives,
                           "false_positive_rate": fpv / negatives})
        auc = sum((points[i]["false_positive_rate"] - points[i - 1]["false_positive_rate"])
                  * (points[i]["sensitivity"] + points[i - 1]["sensitivity"]) / 2
                  for i in range(1, len(points)))
        return {"auc": auc, "points": points, "n": len(ys),
                "positives": positives, "negatives": negatives,
                "method": "empirical ROC; trapezoidal AUC; ties share threshold",
                "formatted": f"ROC AUC {core.fmt(auc, digits, rounding)} (n={len(ys)})"}
    if op != "table":
        raise core.StatsError("op must be table|roc")
    vals = [core.num(v, name) for v, name in zip((tp, fp, fn, tn), ("tp", "fp", "fn", "tn"))]
    if any(v < 0 or int(v) != v for v in vals):
        raise core.StatsError("tp, fp, fn, tn must be non-negative integers")
    tpv, fpv, fnv, tnv = map(int, vals)
    measures = {"sensitivity": (tpv, tpv + fnv), "specificity": (tnv, tnv + fpv),
                "ppv": (tpv, tpv + fpv), "npv": (tnv, tnv + fnv),
                "accuracy": (tpv + tnv, tpv + fpv + fnv + tnv)}
    if any(total == 0 for _, total in measures.values()):
        raise core.StatsError("each diagnostic metric needs a nonzero denominator")
    result = {name: success / total for name, (success, total) in measures.items()}
    result["confidence_intervals"] = {
        name: _wilson(success, total, confidence)
        for name, (success, total) in measures.items()}
    sensitivity, specificity = result["sensitivity"], result["specificity"]
    result.update({"tp": tpv, "fp": fpv, "fn": fnv, "tn": tnv,
                   "positive_likelihood_ratio": sensitivity / (1 - specificity)
                   if specificity < 1 else None,
                   "negative_likelihood_ratio": (1 - sensitivity) / specificity
                   if specificity > 0 else None,
                   "confidence": confidence,
                   "method": "2x2 diagnostic table; Wilson intervals for proportions",
                   "formatted": (f"sensitivity {core.fmt(sensitivity, digits, rounding)}; "
                                 f"specificity {core.fmt(specificity, digits, rounding)}; "
                                 f"PPV {core.fmt(result['ppv'], digits, rounding)}; "
                                 f"NPV {core.fmt(result['npv'], digits, rounding)}")})
    return result
