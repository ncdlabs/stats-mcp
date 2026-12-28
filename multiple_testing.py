"""Multiple-comparison p-value adjustments (Holm and Benjamini-Hochberg)."""
from core import StatsError, _adjust_pvalues, fmt, num

_MAX_PVALUES = 10_000


def multiple_testing(p_values, method="holm", alpha=0.05, digits=None,
                     rounding="half_even"):
    """Adjust a family of p-values and report rejections at ``alpha``.

    Holm controls family-wise error; Benjamini-Hochberg controls the false
    discovery rate under independence or suitable positive dependence.
    Adjusted values are returned in the input order.
    """
    if not isinstance(p_values, list) or not 1 <= len(p_values) <= _MAX_PVALUES:
        raise StatsError(f"p_values must be a list of 1..{_MAX_PVALUES} values")
    values = [num(value, f"p_values[{i}]") for i, value in enumerate(p_values)]
    if any(not 0 <= value <= 1 for value in values):
        raise StatsError("p_values must be in [0,1]")
    alpha = num(alpha, "alpha")
    if not 0 < alpha < 1:
        raise StatsError("alpha must be in (0,1)")
    if method in ("bh", "benjamini-hochberg", "benjamini_hochberg"):
        method = "benjamini_hochberg"
    elif method != "holm":
        raise StatsError("method must be holm|benjamini_hochberg")
    if rounding not in ("half_even", "half_up", "down", "up"):
        raise StatsError("invalid rounding mode")
    if digits is not None:
        fmt(0.0, digits, rounding)

    m = len(values)
    adjusted = _adjust_pvalues(values, method)
    rejected = [value <= alpha for value in adjusted]
    out = {"method": method, "n": m, "alpha": alpha,
           "p_values": values, "adjusted_p_values": adjusted,
           "reject": rejected,
           "method_note": ("Holm step-down family-wise error rate control"
                           if method == "holm" else
                           "Benjamini-Hochberg false discovery rate control; assumes independence or suitable positive dependence")}
    out["formatted"] = (f"{method}: " + ", ".join(
        fmt(value, digits, rounding) for value in adjusted))
    return out


__all__ = ["multiple_testing"]
