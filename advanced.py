#!/usr/bin/env python3
"""Advanced math: numeric calculus, vectors, complex, geometry, linear
algebra extras, numerical methods. Stdlib only, deterministic.

Conventions follow core.py / units.py / algebra.py: StatsError on any bad
input (fail loud, unknown ops/kwargs included), JSON-serialisable dicts
with a `formatted` string to copy verbatim, rounding once at formatting
via `digits`/`rounding`. Approximations carry `method`, `approximate`
and, where estimable, `error_estimate` -- never dressed up as exact.

Expressions are strings in `x` (ODE: `x`,`y`; series: `n`) evaluated by
core's AST-allowlist evaluator -- no eval/exec anywhere. The tree is
parsed once and run through core._eval when available (same allowlist,
just no re-parse per sample); otherwise core.evaluate is called per
sample. Polynomial derivative/integral and exact matrix det/inverse/rank
already live in algebra.py and are not duplicated here.

Entry point: advanced_math(op, digits=None, rounding="half_even", **kw)

Ops
  calculus : derivative (order=1|2, side=central|forward|backward),
             integral/definite_integral (adaptive Simpson),
             root_find/root_bisection/root_newton/root_secant,
             extrema, limit, taylor, series_sum, geometric_series,
             arithmetic_series, ode_rk4
  vectors  : vector_add/sub/scale/dot/cross/norm/angle/projection/unit,
             scalar_triple_product
  complex  : complex_add/sub/mul/div/power/roots/polar/from_polar/exp/
             log/sin/cos/tan/conjugate/modulus/argument
             (z,w as [re,im], {"real":..,"imag":..} or a real number)
  geometry : triangle_sss, triangle_sas (a,b,included_angle_deg),
             triangle_asa (angle_a_deg,angle_b_deg,side_c),
             triangle_aas, law_of_sines, law_of_cosines, circle,
             sector, polygon_area, distance, midpoint, angle_between,
             trig_values
  linalg   : eigenvalues (2x2 exact; symmetric Jacobi otherwise),
             matrix_power, least_squares (matrix+vector, or x+y+degree),
             rank_nullity, trace, frobenius_norm, gram_schmidt
  numeric  : interpolate_lagrange, interpolate_newton,
             differentiation_table, integration_table, fixed_point
Angles are degrees in geometry ops (fields say _deg; radians echoed too)
and radians inside expressions unless angle="deg".
"""
import ast
import cmath
import math

import core
from core import ROUNDING, StatsError, _out, fmt, num, nums

# ------------------------------------------------------------------ helpers
_ALLOWED = {
    "expression", "expr", "derivative_expression", "variable", "angle",
    "x", "y", "x0", "x1", "x_end", "y0", "guess", "initial", "a", "b", "c",
    "lo", "hi", "lower", "upper", "point", "center", "side", "order",
    "degree", "tol", "max_iter", "max_terms", "max_depth", "samples",
    "steps", "h", "n", "n_terms", "terms", "start", "end", "method",
    "include_points", "value_at", "u", "v", "w", "scalar", "z",
    "exponent", "power", "matrix", "vector", "xs", "ys", "points", "p", "q",
    "radius", "diameter", "circumference", "area", "angle_deg",
    "included_angle_deg", "angle_a_deg", "angle_b_deg", "angle_c_deg",
    "side_a", "side_b", "side_c", "ratio", "r", "difference", "d",
    "first_term", "vectors", "theta",
}


def _check_fmt(digits, rounding):
    if rounding not in ROUNDING:
        raise StatsError(f"rounding must be one of {sorted(ROUNDING)}")
    if digits is not None:
        fmt(0.0, digits, rounding)  # validates digits range


def _f(v, digits, rounding):
    return fmt(float(v), digits, rounding)


def _vec(v, name, lo=1, hi=100):
    if not isinstance(v, list) or not lo <= len(v) <= hi:
        raise StatsError(f"{name} must be a list of {lo}..{hi} numbers")
    return [num(t, f"{name}[{i}]") for i, t in enumerate(v)]


def _pair_vec(u, v):
    u, v = _vec(u, "u"), _vec(v, "v")
    if len(u) != len(v):
        raise StatsError("u and v must have equal length")
    return u, v


def _matrix(m, name="matrix", square=False):
    if not isinstance(m, list) or not 1 <= len(m) <= 20:
        raise StatsError(f"{name} must be a list of 1..20 rows")
    rows = [_vec(r, f"{name}[{i}]", 1, 20) for i, r in enumerate(m)]
    if any(len(r) != len(rows[0]) for r in rows):
        raise StatsError(f"{name} must be rectangular")
    if square and len(rows) != len(rows[0]):
        raise StatsError(f"{name} must be square")
    return rows


def _int(v, name, lo=None, hi=None):
    v = num(v, name)
    if v != int(v):
        raise StatsError(f"{name} must be an integer")
    v = int(v)
    if lo is not None and v < lo or hi is not None and v > hi:
        raise StatsError(f"{name} must be in {lo}..{hi}")
    return v


def _tol(kw, default=1e-12):
    t = num(kw.get("tol", default), "tol")
    if t <= 0:
        raise StatsError("tol must be positive")
    return t


def _vec_out(vec, digits, rounding, extra=None):
    out = {"result": list(vec)}
    if extra:
        out.update(extra)
    out["formatted"] = "[" + ", ".join(_f(t, digits, rounding)
                                       for t in vec) + "]"
    return out


def _mat_out(mat, digits, rounding, extra=None):
    out = {"result": [list(r) for r in mat]}
    if extra:
        out.update(extra)
    out["formatted"] = "; ".join(
        "[" + ", ".join(_f(t, digits, rounding) for t in r) + "]"
        for r in mat)
    return out


def _scalar_out(value, digits, rounding, extra=None):
    if not math.isfinite(value):
        raise StatsError("result is not finite")
    out = {"result": float(value)}
    if extra:
        out.update(extra)
    return _out(out, digits=digits, rounding=rounding)


def _expr(kw):
    e = kw.get("expression", kw.get("expr"))
    if not isinstance(e, str) or not e.strip() or len(e) > 2000:
        raise StatsError("expression must be a non-empty string <=2000 chars")
    return e


class _Fn:
    """Expression compiled once, sampled many times via core's evaluator."""

    def __init__(self, expression, angle="rad"):
        if angle not in ("rad", "deg"):
            raise StatsError("angle must be rad or deg")
        self.expression, self.angle, self.evals = expression, angle, 0
        self._tree = None
        if hasattr(core, "_eval"):
            try:
                self._tree = ast.parse(expression.replace("^", "**"),
                                       mode="eval")
            except SyntaxError as e:
                raise StatsError(str(e))

    def __call__(self, **variables):
        self.evals += 1
        try:
            if self._tree is not None:
                r = core._eval(self._tree, variables, self.angle)
            else:
                r = core.evaluate(self.expression, variables,
                                  angle=self.angle)["result"]
        except StatsError:
            raise
        except (ValueError, ZeroDivisionError, OverflowError) as e:
            raise StatsError(f"expression undefined at {variables}: {e}")
        if not math.isfinite(r):
            raise StatsError(f"expression not finite at {variables}")
        return float(r)


def _fn1(kw, var=None):
    var = var or kw.get("variable", "x")
    if not isinstance(var, str) or not var.isidentifier():
        raise StatsError("variable must be an identifier")
    fn = _Fn(_expr(kw), kw.get("angle", "rad"))
    return lambda t: fn(**{var: t}), fn


# ------------------------------------------------------------- calculus
def _richardson(approx, h0, tol, max_levels=12):
    """approx(h)->estimate with error O(h^p); p inferred per step from
    successive differences is fragile, so callers pass p via closure
    attribute. Returns (value, error_estimate, levels)."""
    p = approx.p
    table, prev, err = [], None, float("inf")
    h = h0
    for level in range(max_levels):
        row = [approx(h)]
        for j in range(1, level + 1):
            factor = 2.0 ** (p * j)
            row.append(row[j - 1] + (row[j - 1] - table[level - 1][j - 1])
                       / (factor - 1))
        table.append(row)
        if prev is not None:
            err = abs(row[-1] - prev)
            if err <= tol * max(1.0, abs(row[-1])):
                return row[-1], err, level + 1
        prev, h = row[-1], h / 2
    return prev, err, max_levels


def _derivative(kw, digits, rounding):
    f, fn = _fn1(kw)
    x = num(kw.get("x", kw.get("x0", kw.get("point"))), "x")
    order = _int(kw.get("order", 1), "order", 1, 2)
    side = kw.get("side", "central")
    if side not in ("central", "forward", "backward"):
        raise StatsError("side must be central, forward or backward")
    if order == 2 and side != "central":
        raise StatsError("second derivative needs side=central")
    tol = _tol(kw, 1e-11)
    h0 = num(kw["h"], "h") if "h" in kw else 0.1 * max(1.0, abs(x))
    if h0 <= 0:
        raise StatsError("h must be positive")
    fx = f(x) if side != "central" or order == 2 else None

    def approx(h):
        if order == 2:
            return (f(x + h) - 2 * fx + f(x - h)) / h ** 2
        if side == "central":
            return (f(x + h) - f(x - h)) / (2 * h)
        if side == "forward":
            return (f(x + h) - fx) / h
        return (fx - f(x - h)) / h
    approx.p = 2 if side == "central" else 1
    value, err, levels = _richardson(approx, h0, tol)
    return _scalar_out(value, digits, rounding, {
        "x": x, "order": order, "approximate": True,
        "method": f"Richardson-extrapolated {side} difference",
        "error_estimate": err, "evaluations": fn.evals,
        "converged": err <= max(tol, 1e-9) * max(1.0, abs(value))})


def _integral(kw, digits, rounding):
    f, fn = _fn1(kw)
    a = num(kw.get("a", kw.get("lo", kw.get("lower"))), "a")
    b = num(kw.get("b", kw.get("hi", kw.get("upper"))), "b")
    tol = _tol(kw, 1e-10)
    max_depth = _int(kw.get("max_depth", 20), "max_depth", 1, 30)
    if a == b:
        return _scalar_out(0.0, digits, rounding, {
            "a": a, "b": b, "approximate": True, "error_estimate": 0.0,
            "method": "adaptive Simpson", "evaluations": 0,
            "converged": True})
    sign = 1.0
    if b < a:
        a, b, sign = b, a, -1.0

    def simpson(fa, fm, fb, lo, hi):
        return (hi - lo) / 6 * (fa + 4 * fm + fb)

    state = {"err": 0.0, "converged": True}

    def rec(lo, hi, eps, whole, fa, fm, fb, depth):
        mid = (lo + hi) / 2
        lm, rm = (lo + mid) / 2, (mid + hi) / 2
        flm, frm = f(lm), f(rm)
        left = simpson(fa, flm, fm, lo, mid)
        right = simpson(fm, frm, fb, mid, hi)
        delta = left + right - whole
        if depth <= 0 or abs(delta) <= 15 * eps:
            state["err"] += abs(delta) / 15
            if abs(delta) > 15 * eps:
                state["converged"] = False
            return left + right + delta / 15
        return (rec(lo, mid, eps / 2, left, fa, flm, fm, depth - 1)
                + rec(mid, hi, eps / 2, right, fm, frm, fb, depth - 1))

    fa, fb, fm = f(a), f(b), f((a + b) / 2)
    value = sign * rec(a, b, tol, simpson(fa, fm, fb, a, b),
                       fa, fm, fb, max_depth)
    return _scalar_out(value, digits, rounding, {
        "a": a if sign > 0 else b, "b": b if sign > 0 else a,
        "approximate": True, "method": "adaptive Simpson",
        "error_estimate": state["err"], "evaluations": fn.evals,
        "converged": state["converged"]})


def _root_result(root, f, method, iters, err, digits, rounding, converged=True):
    return _scalar_out(root, digits, rounding, {
        "f_value": f(root), "method": method, "iterations": iters,
        "approximate": True, "error_estimate": err,
        "converged": converged})


def _bisection(f, a, b, tol, max_iter):
    fa, fb = f(a), f(b)
    if fa == 0:
        return a, 0, 0.0
    if fb == 0:
        return b, 0, 0.0
    if fa * fb > 0:
        raise StatsError("bisection needs f(a), f(b) of opposite sign "
                         f"(got {fa}, {fb})")
    for i in range(1, max_iter + 1):
        mid = (a + b) / 2
        fm = f(mid)
        if fm == 0 or (b - a) / 2 <= tol:
            return mid, i, (b - a) / 2
        if fa * fm < 0:
            b, fb = mid, fm
        else:
            a, fa = mid, fm
    return (a + b) / 2, max_iter, (b - a) / 2


def _newton(f, kw, x0, tol, max_iter):
    if kw.get("derivative_expression"):
        dfn = _Fn(kw["derivative_expression"], kw.get("angle", "rad"))
        var = kw.get("variable", "x")
        deriv = lambda t: dfn(**{var: t})  # noqa: E731
        label = "Newton (supplied derivative)"
    else:
        def deriv(t):
            h = 1e-6 * max(1.0, abs(t))
            return (f(t + h) - f(t - h)) / (2 * h)
        label = "Newton (numeric derivative)"
    x = x0
    for i in range(1, max_iter + 1):
        fx, d = f(x), deriv(x)
        if d == 0:
            raise StatsError(f"Newton derivative is zero at x={x}")
        step = fx / d
        x -= step
        if not math.isfinite(x) or abs(x) > 1e15:
            raise StatsError("Newton iteration diverged")
        if abs(step) <= tol * max(1.0, abs(x)):
            return x, i, abs(step), label
    return x, max_iter, abs(step), label


def _secant(f, x0, x1, tol, max_iter):
    f0, f1 = f(x0), f(x1)
    for i in range(1, max_iter + 1):
        if f1 == f0:
            raise StatsError("secant denominator zero (f(x0)==f(x1))")
        step = f1 * (x1 - x0) / (f1 - f0)
        x0, f0, x1 = x1, f1, x1 - step
        f1 = f(x1)
        if not math.isfinite(x1) or abs(x1) > 1e15:
            raise StatsError("secant iteration diverged")
        if abs(step) <= tol * max(1.0, abs(x1)):
            return x1, i, abs(step)
    return x1, max_iter, abs(step)


def _root(op, kw, digits, rounding):
    f, fn = _fn1(kw)
    tol = _tol(kw)
    max_iter = _int(kw.get("max_iter", 200), "max_iter", 1, 10000)
    method = {"root_bisection": "bisection", "root_newton": "newton",
              "root_secant": "secant"}.get(op, kw.get("method", "auto"))
    if method not in ("auto", "bisection", "newton", "secant"):
        raise StatsError("method must be auto, bisection, newton or secant")
    a = kw.get("a", kw.get("lo", kw.get("lower")))
    b = kw.get("b", kw.get("hi", kw.get("upper")))
    if method == "bisection" or (method == "auto" and a is not None
                                 and b is not None):
        root, iters, err = _bisection(f, num(a, "a"), num(b, "b"),
                                      tol, max_iter)
        return _root_result(root, f, "bisection", iters, err,
                            digits, rounding, err <= max(tol, 1e-10))
    if method == "secant":
        x0 = num(kw.get("x0", kw.get("guess")), "x0")
        x1 = num(kw.get("x1"), "x1")
        root, iters, err = _secant(f, x0, x1, tol, max_iter)
        return _root_result(root, f, "secant", iters, err, digits, rounding)
    x0 = num(kw.get("x0", kw.get("guess", kw.get("initial", kw.get("x")))),
             "x0")
    root, iters, err, label = _newton(f, kw, x0, tol, max_iter)
    return _root_result(root, f, label, iters, err, digits, rounding)


def _extrema(kw, digits, rounding):
    f, fn = _fn1(kw)
    a = num(kw.get("a", kw.get("lo", kw.get("lower"))), "a")
    b = num(kw.get("b", kw.get("hi", kw.get("upper"))), "b")
    if not a < b:
        raise StatsError("extrema needs a < b")
    samples = _int(kw.get("samples", 200), "samples", 4, 100000)
    xs = [a + (b - a) * i / samples for i in range(samples + 1)]
    ys = [f(t) for t in xs]

    def refine(lo, hi, want_min):
        gr = (math.sqrt(5) - 1) / 2
        c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
        fc, fd = f(c), f(d)
        for _ in range(200):
            if hi - lo <= 1e-13 * max(1.0, abs(lo)):
                break
            if (fc < fd) == want_min:
                hi, d, fd = d, c, fc
                c = hi - gr * (hi - lo)
                fc = f(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + gr * (hi - lo)
                fd = f(d)
        t = (lo + hi) / 2
        return t, f(t)

    found = []
    for i in range(1, samples):
        is_min = ys[i] <= ys[i - 1] and ys[i] <= ys[i + 1] and \
            (ys[i] < ys[i - 1] or ys[i] < ys[i + 1])
        is_max = ys[i] >= ys[i - 1] and ys[i] >= ys[i + 1] and \
            (ys[i] > ys[i - 1] or ys[i] > ys[i + 1])
        if is_min or is_max:
            t, v = refine(xs[i - 1], xs[i + 1], is_min)
            kind = "min" if is_min else "max"
            if found and abs(t - found[-1]["x"]) < 1e-9:
                continue
            found.append({"x": t, "value": v, "kind": kind})
    cand = [(xs[0], ys[0]), (xs[-1], ys[-1])] + \
        [(e["x"], e["value"]) for e in found]
    gmin = min(cand, key=lambda t: t[1])
    gmax = max(cand, key=lambda t: t[1])
    text = "; ".join(f"{e['kind']} {_f(e['value'], digits, rounding)} "
                     f"at x={_f(e['x'], digits, rounding)}"
                     for e in found) or "no interior extrema found"
    return {"result": found, "a": a, "b": b, "approximate": True,
            "method": f"scan {samples} intervals + golden-section refine",
            "global_min": {"x": gmin[0], "value": gmin[1]},
            "global_max": {"x": gmax[0], "value": gmax[1]},
            "evaluations": fn.evals, "formatted": text}


def _aitken(seq):
    if len(seq) < 3:
        return seq[-1]
    a, b, c = seq[-3], seq[-2], seq[-1]
    den = c - 2 * b + a
    if den == 0:
        return c
    return c - (c - b) ** 2 / den


def _limit(kw, digits, rounding):
    f, fn = _fn1(kw)
    point = kw.get("point", kw.get("x", kw.get("x0", 0)))
    side = kw.get("side", "both")
    if side not in ("both", "left", "right"):
        raise StatsError("side must be both, left or right")
    infinite = isinstance(point, str) and point.strip().lower() in (
        "inf", "+inf", "infinity", "+infinity", "-inf", "-infinity")
    if isinstance(point, str) and not infinite:
        raise StatsError("point must be a number, 'inf' or '-inf'")

    def probe(sign, base):
        seq = []
        for i in range(1, 9):
            t = base + sign * 10.0 ** (-i) if base is not None \
                else sign * 10.0 ** i
            try:
                seq.append(f(t))
            except StatsError:
                break
        return seq

    def analyse(seq):
        if len(seq) < 3:
            raise StatsError("expression undefined near the limit point")
        diverging = (abs(seq[-1]) > 1e6 and abs(seq[-1]) > 5 * abs(seq[-2])
                     and abs(seq[-2]) > 5 * abs(seq[-3]))
        est = seq[-1] if diverging else _aitken(seq)
        err = abs(est - seq[-1]) + abs(seq[-1] - seq[-2]) / 10
        return est, err, diverging

    if infinite:
        sign = -1 if point.strip().startswith("-") else 1
        est, err, div = analyse(probe(sign, None))
        sides = {"right" if sign > 0 else "left": est}
        label = "inf" if sign > 0 else "-inf"
    else:
        x0 = num(point, "point")
        sides, errs, divs = {}, {}, {}
        if side in ("both", "left"):
            sides["left"], errs["left"], divs["left"] = analyse(
                probe(-1, x0))
        if side in ("both", "right"):
            sides["right"], errs["right"], divs["right"] = analyse(
                probe(1, x0))
        label = _f(x0, digits, rounding)
        if any(divs.values()):
            div, est, err = True, None, None
            signs = {k: ("inf" if v > 0 else "-inf")
                     for k, v in sides.items()}
            return {"result": None, "exists": False, "approximate": True,
                    "method": "one-sided numeric probing h=1e-1..1e-8",
                    "one_sided": sides, "diverges_to": signs,
                    "formatted": f"limit as x->{label} does not exist "
                                 f"(diverges: {signs})"}
        if len(sides) == 2:
            gap = abs(sides["left"] - sides["right"])
            est = (sides["left"] + sides["right"]) / 2
            err = gap / 2 + max(errs.values())
            if gap > 1e-5 * max(1.0, abs(est)):
                return {"result": None, "exists": False,
                        "approximate": True,
                        "method": "one-sided numeric probing h=1e-1..1e-8",
                        "one_sided": sides,
                        "formatted": f"limit as x->{label} does not exist "
                                     f"(left {_f(sides['left'], digits, rounding)}, "
                                     f"right {_f(sides['right'], digits, rounding)})"}
        else:
            est = next(iter(sides.values()))
            err = next(iter(errs.values()))
        return _scalar_out(est, digits, rounding, {
            "exists": True, "approximate": True,
            "method": "one-sided numeric probing h=1e-1..1e-8 + Aitken",
            "error_estimate": err, "one_sided": sides,
            "evaluations": fn.evals})
    if div:
        return {"result": None, "exists": False, "approximate": True,
                "method": "numeric probing x=10^1..10^8",
                "one_sided": sides,
                "formatted": f"limit as x->{label} diverges"}
    return _scalar_out(est, digits, rounding, {
        "exists": True, "approximate": True,
        "method": "numeric probing x=10^1..10^8 + Aitken",
        "error_estimate": err, "one_sided": sides,
        "evaluations": fn.evals})


def _fd_weights(offsets, order):
    """Fornberg weights: derivative `order` at 0 from values at offsets
    (in units of h). Exact rational arithmetic, returned as floats."""
    from fractions import Fraction
    n = len(offsets)
    # Vandermonde solve: sum_j w_j * offset_j^k = order! if k==order
    A = [[Fraction(offsets[j]) ** k for j in range(n)] for k in range(n)]
    rhs = [Fraction(math.factorial(order)) if k == order else Fraction(0)
           for k in range(n)]
    for c in range(n):
        piv = next(i for i in range(c, n) if A[i][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        rhs[c], rhs[piv] = rhs[piv], rhs[c]
        for i in range(n):
            if i != c and A[i][c] != 0:
                factor = A[i][c] / A[c][c]
                A[i] = [v - factor * w for v, w in zip(A[i], A[c])]
                rhs[i] -= factor * rhs[c]
    return [float(rhs[i] / A[i][i]) for i in range(n)]


def _taylor(kw, digits, rounding):
    f, fn = _fn1(kw)
    center = num(kw.get("center", kw.get("x0", kw.get("point", 0))),
                 "center")
    order = _int(kw.get("order", kw.get("degree", 5)), "order", 0, 12)
    h = num(kw["h"], "h") if "h" in kw else 0.05
    if h <= 0:
        raise StatsError("h must be positive")
    half = order + 2
    offsets = list(range(-half, half + 1))
    vals = [f(center + o * h) for o in offsets]
    coeffs = []
    for m in range(order + 1):
        w = _fd_weights(offsets, m)
        deriv = sum(wi * vi for wi, vi in zip(w, vals)) / h ** m
        coeffs.append(deriv / math.factorial(m))
    terms = []
    for m, c in enumerate(coeffs):
        if c == 0:
            continue
        base = "" if m == 0 else ("(x-c)" if m == 1 else f"(x-c)^{m}")
        terms.append(f"{_f(c, digits, rounding)}{'*' if base else ''}{base}")
    out = {"result": coeffs, "coefficients": coeffs, "center": center,
           "order": order, "approximate": True,
           "method": f"finite-difference derivatives (stencil "
                     f"{2 * half + 1} pts, h={h}) / m!",
           "evaluations": fn.evals,
           "formatted": " + ".join(terms).replace("+ -", "- ") or "0"}
    if "value_at" in kw:
        xv = num(kw["value_at"], "value_at")
        approx = sum(c * (xv - center) ** m for m, c in enumerate(coeffs))
        actual = f(xv)
        out.update({"value_at": xv, "taylor_value": approx,
                    "actual_value": actual,
                    "error_estimate": abs(approx - actual)})
    return out


def _series(op, kw, digits, rounding):
    if op in ("geometric_series", "arithmetic_series"):
        a = num(kw.get("a", kw.get("first_term")), "a")
        n = kw.get("n", kw.get("n_terms", kw.get("terms")))
        n = None if n is None else _int(n, "n", 0, 10 ** 9)
        if op == "geometric_series":
            r = num(kw.get("r", kw.get("ratio")), "r")
            if n is None:
                if abs(r) >= 1:
                    return {"result": None, "converged": False,
                            "approximate": False, "method": "geometric",
                            "formatted": "diverges (|r| >= 1)"}
                return _scalar_out(a / (1 - r), digits, rounding, {
                    "converged": True, "approximate": False,
                    "method": "geometric infinite sum a/(1-r)"})
            total = a * n if r == 1 else a * (1 - r ** n) / (1 - r)
            last = a * r ** (n - 1) if n else None
        else:
            d = num(kw.get("d", kw.get("difference")), "d")
            if n is None:
                if d == 0:
                    return _scalar_out(a, digits, rounding, {
                        "converged": True, "approximate": False,
                        "method": "arithmetic (constant)"})
                return {"result": None, "converged": False,
                        "approximate": False, "method": "arithmetic",
                        "formatted": "diverges (arithmetic, d != 0)"}
            total = n / 2 * (2 * a + (n - 1) * d)
            last = a + (n - 1) * d if n else None
        return _scalar_out(total, digits, rounding, {
            "terms": n, "last_term": last, "approximate": False,
            "method": f"{op.split('_')[0]} finite sum formula"})
    # expression terms in n
    fn = _Fn(_expr(kw), kw.get("angle", "rad"))
    start = _int(kw.get("start", 1), "start", -10 ** 6, 10 ** 6)
    end = kw.get("end")
    n_terms = kw.get("n_terms", kw.get("terms", kw.get("n")))
    if end is not None or n_terms is not None:
        count = (_int(end, "end") - start + 1) if end is not None else \
            _int(n_terms, "n_terms", 0, 200000)
        if count < 0 or count > 200000:
            raise StatsError("term count must be 0..200000")
        total, last = 0.0, None
        for i in range(count):
            last = fn(n=start + i, k=start + i)
            total += last
        return _scalar_out(total, digits, rounding, {
            "terms": count, "last_term": last, "approximate": True,
            "method": "direct partial sum", "error_estimate": 0.0})
    tol = _tol(kw, 1e-10)
    max_terms = _int(kw.get("max_terms", 10000), "max_terms", 10, 200000)
    total, prev_term, prev_partial = 0.0, None, None
    estimate, err, converged, candidate_prev = None, None, False, None
    best, prev_extrap = None, None
    alternating = True
    stopped = None
    for i in range(max_terms):
        n = start + i
        try:
            term = fn(n=n, k=n)
        except StatsError as e:
            if i < 100:
                raise
            stopped = f"expression failed at n={n}: {e}"
            break
        prev_partial, total = total, total + term
        if prev_term is not None and term * prev_term > 0:
            alternating = False
        estimate = total
        # tail-corrected candidates, checked periodically
        if i >= 99 and i % 100 == 99 and prev_term:
            cand = None
            if alternating and abs(term) < abs(prev_term):
                cand = (total + prev_partial) / 2
            elif n > 1 and term and prev_term and \
                    (term > 0) == (prev_term > 0):
                ratio = term / prev_term
                if abs(ratio) < 0.9:
                    cand = total + term * ratio / (1 - ratio)
                else:  # p-series style tail via integral estimate
                    p = -math.log(abs(ratio)) / math.log(n / (n - 1)) \
                        if 0 < abs(ratio) < 1 else 0
                    if p > 1.05:
                        cand = total + term * n ** p * \
                            (n + 0.5) ** (1 - p) / (p - 1)
            if cand is not None:
                estimate = cand
                if candidate_prev is not None:
                    prev_n, prev_cand = candidate_prev
                    if alternating:
                        # averaged partials err ~ C/n^2: Richardson it;
                        # error from successive extrapolated estimates
                        estimate = cand + (cand - prev_cand) / \
                            ((n / prev_n) ** 2 - 1)
                        err = abs(estimate - prev_extrap) \
                            if prev_extrap is not None else \
                            abs(estimate - cand)
                        prev_extrap = estimate
                    else:
                        err = abs(cand - prev_cand)
                    if err <= tol * max(1.0, abs(estimate)):
                        converged = True
                        prev_term = term
                        break
                candidate_prev = (n, cand)
                best = estimate
        if prev_term is not None and abs(term) <= tol * 0.01 and \
                abs(term) < abs(prev_term):
            ratio = term / prev_term if prev_term else 0.0
            if abs(ratio) < 0.99:
                estimate = total + term * ratio / (1 - ratio) \
                    if ratio else total
                converged, err = True, abs(term)
                prev_term = term
                break
        if term == 0.0 and i > 0:
            converged, err = True, 0.0
            prev_term = term
            break
        prev_term = term
    if not converged and best is not None:
        estimate = best
    if err is None:
        err = abs(prev_term) if prev_term is not None else None
    return _scalar_out(estimate, digits, rounding, {
        "partial_sum": total, "terms": i if stopped else i + 1, "last_term": prev_term,
        "converged": converged, "approximate": True,
        "method": "partial sum + tail correction (alternating average / "
                  "geometric / p-series integral) when applicable",
        "error_estimate": err, "evaluations": fn.evals,
        **({"stopped": stopped} if stopped else {})})


def _ode_rk4(kw, digits, rounding):
    fn = _Fn(_expr(kw), kw.get("angle", "rad"))
    x0 = num(kw.get("x0", kw.get("x", 0)), "x0")
    y0 = num(kw.get("y0", kw.get("y")), "y0")
    x_end = num(kw.get("x_end", kw.get("b", kw.get("end"))), "x_end")
    if x_end == x0:
        raise StatsError("x_end must differ from x0")
    if "steps" in kw or "n" in kw:
        steps = _int(kw.get("steps", kw.get("n")), "steps", 1, 100000)
    elif "h" in kw:
        h = num(kw["h"], "h")
        if h == 0 or (x_end - x0) / h < 0:
            raise StatsError("h must step from x0 toward x_end")
        steps = max(1, round(abs(x_end - x0) / abs(h)))
    else:
        steps = 100

    def run(nsteps, collect=False):
        h = (x_end - x0) / nsteps
        x, y, pts = x0, y0, [[x0, y0]]
        for i in range(nsteps):
            k1 = fn(x=x, y=y)
            k2 = fn(x=x + h / 2, y=y + h * k1 / 2)
            k3 = fn(x=x + h / 2, y=y + h * k2 / 2)
            k4 = fn(x=x + h, y=y + h * k3)
            y += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            x = x0 + (i + 1) * h
            if not math.isfinite(y):
                raise StatsError("ODE solution blew up (not finite)")
            if collect:
                pts.append([x, y])
        return y, pts

    coarse, pts = run(steps, bool(kw.get("include_points")))
    fine, _ = run(2 * steps)
    err = abs(fine - coarse) / 15
    value = fine + (fine - coarse) / 15  # Richardson extrapolation
    out = _scalar_out(value, digits, rounding, {
        "x0": x0, "y0": y0, "x_end": x_end, "steps": steps,
        "rk4_value": coarse, "approximate": True,
        "method": "classic RK4, step-doubling Richardson extrapolation",
        "error_estimate": err, "evaluations": fn.evals})
    if kw.get("include_points"):
        out["points"] = pts
    return out


def _fixed_point(kw, digits, rounding):
    f, fn = _fn1(kw)
    x = num(kw.get("x0", kw.get("guess", kw.get("x"))), "x0")
    tol = _tol(kw)
    max_iter = _int(kw.get("max_iter", 1000), "max_iter", 1, 100000)
    for i in range(1, max_iter + 1):
        nxt = f(x)
        if abs(nxt - x) <= tol * max(1.0, abs(nxt)):
            return _scalar_out(nxt, digits, rounding, {
                "iterations": i, "approximate": True,
                "method": "fixed-point iteration",
                "error_estimate": abs(nxt - x), "converged": True})
        x = nxt
        if abs(x) > 1e15:
            raise StatsError("fixed-point iteration diverged")
    return _scalar_out(x, digits, rounding, {
        "iterations": max_iter, "approximate": True,
        "method": "fixed-point iteration", "converged": False,
        "error_estimate": abs(f(x) - x)})


# --------------------------------------------------------------- vectors
def _dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def _norm(u):
    return math.sqrt(_dot(u, u))


def _vectors(op, kw, digits, rounding):
    if op == "vector_scale":
        u = _vec(kw.get("u", kw.get("vector")), "u")
        s = num(kw.get("scalar", kw.get("c", kw.get("a"))), "scalar")
        return _vec_out([s * t for t in u], digits, rounding)
    if op in ("vector_norm", "vector_unit"):
        u = _vec(kw.get("u", kw.get("vector")), "u")
        n = _norm(u)
        if op == "vector_norm":
            return _scalar_out(n, digits, rounding)
        if n == 0:
            raise StatsError("zero vector has no unit vector")
        return _vec_out([t / n for t in u], digits, rounding,
                        {"norm": n})
    u, v = _pair_vec(kw.get("u"), kw.get("v"))
    if op == "vector_add":
        return _vec_out([a + b for a, b in zip(u, v)], digits, rounding)
    if op == "vector_sub":
        return _vec_out([a - b for a, b in zip(u, v)], digits, rounding)
    if op == "vector_dot":
        return _scalar_out(_dot(u, v), digits, rounding)
    if op == "vector_cross":
        if len(u) != 3:
            raise StatsError("cross product needs 3D vectors")
        return _vec_out([u[1] * v[2] - u[2] * v[1],
                         u[2] * v[0] - u[0] * v[2],
                         u[0] * v[1] - u[1] * v[0]], digits, rounding)
    if op == "scalar_triple_product":
        w = _vec(kw.get("w"), "w")
        if len(u) != 3 or len(w) != 3:
            raise StatsError("scalar triple product needs 3D vectors")
        cross = [v[1] * w[2] - v[2] * w[1], v[2] * w[0] - v[0] * w[2],
                 v[0] * w[1] - v[1] * w[0]]
        return _scalar_out(_dot(u, cross), digits, rounding)
    nu, nv = _norm(u), _norm(v)
    if nu == 0 or nv == 0:
        raise StatsError("angle/projection undefined for zero vector")
    if op == "vector_angle":
        cosang = max(-1.0, min(1.0, _dot(u, v) / (nu * nv)))
        rad = math.acos(cosang)
        return _scalar_out(math.degrees(rad), digits, rounding, {
            "result_deg": math.degrees(rad), "result_rad": rad,
            "unit": "degrees"})
    if op == "vector_projection":
        coeff = _dot(u, v) / _dot(v, v)
        proj = [coeff * t for t in v]
        return _vec_out(proj, digits, rounding, {
            "scalar_projection": _dot(u, v) / nv, "coefficient": coeff,
            "rejection": [a - b for a, b in zip(u, proj)]})
    raise StatsError(f"unknown vector op: {op}")


# --------------------------------------------------------------- complex
def _complex_in(v, name):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return complex(num(v, name), 0)
    if isinstance(v, list) and len(v) == 2:
        return complex(num(v[0], f"{name}[0]"), num(v[1], f"{name}[1]"))
    if isinstance(v, dict) and "real" in v:
        return complex(num(v["real"], f"{name}.real"),
                       num(v.get("imag", 0), f"{name}.imag"))
    raise StatsError(f"{name} must be [real, imag], "
                     '{"real":..,"imag":..} or a real number')


def _complex_out(z, digits, rounding, extra=None):
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise StatsError("complex result is not finite")
    sign = "+" if z.imag >= 0 else "-"
    out = {"result": {"real": z.real, "imag": z.imag},
           "modulus": abs(z), "argument_rad": cmath.phase(z),
           "argument_deg": math.degrees(cmath.phase(z)),
           "formatted": f"{_f(z.real, digits, rounding)} {sign} "
                        f"{_f(abs(z.imag), digits, rounding)}i"}
    if extra:
        out.update(extra)
    return out


def _complex(op, kw, digits, rounding):
    if op == "complex_from_polar":
        r = num(kw.get("r", kw.get("radius")), "r")
        if r < 0:
            raise StatsError("r must be >= 0")
        if "angle_deg" in kw:
            theta = math.radians(num(kw["angle_deg"], "angle_deg"))
        else:
            theta = num(kw.get("angle", kw.get("theta", kw.get("b"))),
                        "angle")
        return _complex_out(cmath.rect(r, theta), digits, rounding)
    z = _complex_in(kw.get("z", kw.get("a")), "z")
    if op == "complex_polar":
        return {"result": {"r": abs(z), "theta_rad": cmath.phase(z),
                           "theta_deg": math.degrees(cmath.phase(z))},
                "formatted": f"r={_f(abs(z), digits, rounding)}, "
                             f"theta={_f(math.degrees(cmath.phase(z)), digits, rounding)} deg"}
    if op == "complex_modulus":
        return _scalar_out(abs(z), digits, rounding)
    if op == "complex_argument":
        return _scalar_out(math.degrees(cmath.phase(z)), digits, rounding,
                           {"result_rad": cmath.phase(z),
                            "unit": "degrees"})
    if op == "complex_conjugate":
        return _complex_out(z.conjugate(), digits, rounding)
    if op == "complex_roots":
        n = _int(kw.get("n", kw.get("degree")), "n", 1, 1000)
        if z == 0:
            roots = [0j] * n
        else:
            base = z ** (1 / n)
            roots = [base * cmath.exp(2j * math.pi * k / n)
                     for k in range(n)]
        return {"result": [{"real": r.real, "imag": r.imag} for r in roots],
                "n": n,
                "formatted": "; ".join(
                    _complex_out(r, digits, rounding)["formatted"]
                    for r in roots)}
    if op == "complex_power":
        exp = kw.get("exponent", kw.get("power", kw.get("n")))
        if isinstance(exp, (list, dict)):
            w = _complex_in(exp, "exponent")
            if z == 0:
                raise StatsError("0 to a complex power is undefined")
            return _complex_out(z ** w, digits, rounding)
        e = num(exp, "exponent")
        if z == 0 and e <= 0:
            raise StatsError("0 to a non-positive power is undefined")
        return _complex_out(z ** e, digits, rounding)
    unary = {"complex_exp": cmath.exp, "complex_log": cmath.log,
             "complex_sin": cmath.sin, "complex_cos": cmath.cos,
             "complex_tan": cmath.tan, "complex_sinh": cmath.sinh,
             "complex_cosh": cmath.cosh, "complex_tanh": cmath.tanh,
             "complex_sqrt": cmath.sqrt}
    if op in unary:
        try:
            return _complex_out(unary[op](z), digits, rounding,
                                {"branch": "principal"}
                                if op in ("complex_log", "complex_sqrt")
                                else None)
        except (ValueError, OverflowError, ZeroDivisionError) as e:
            raise StatsError(str(e))
    w = _complex_in(kw.get("w", kw.get("b")), "w")
    if op == "complex_add":
        return _complex_out(z + w, digits, rounding)
    if op == "complex_sub":
        return _complex_out(z - w, digits, rounding)
    if op == "complex_mul":
        return _complex_out(z * w, digits, rounding)
    if op == "complex_div":
        if w == 0:
            raise StatsError("division by zero complex number")
        return _complex_out(z / w, digits, rounding)
    raise StatsError(f"unknown complex op: {op}")


# -------------------------------------------------------------- geometry
def _positive(v, name):
    v = num(v, name)
    if v <= 0:
        raise StatsError(f"{name} must be positive")
    return v


def _triangle_out(a, b, c, digits, rounding, method):
    # angles opposite sides a, b, c
    def ang(opp, s1, s2):
        return math.degrees(math.acos(max(-1.0, min(1.0,
                                (s1 ** 2 + s2 ** 2 - opp ** 2)
                                / (2 * s1 * s2)))))
    A, B, C = ang(a, b, c), ang(b, a, c), ang(c, a, b)
    s = (a + b + c) / 2
    area = math.sqrt(max(0.0, s * (s - a) * (s - b) * (s - c)))
    sides = sorted((a, b, c))
    kind = ("right" if abs(sides[0] ** 2 + sides[1] ** 2 - sides[2] ** 2)
            <= 1e-9 * sides[2] ** 2 else
            "obtuse" if sides[0] ** 2 + sides[1] ** 2 < sides[2] ** 2
            else "acute")
    eq = len({round(t, 12) for t in (a, b, c)})
    shape = {1: "equilateral", 2: "isosceles", 3: "scalene"}[eq]
    return {"result": {"side_a": a, "side_b": b, "side_c": c,
                       "angle_a_deg": A, "angle_b_deg": B,
                       "angle_c_deg": C, "area": area,
                       "perimeter": a + b + c},
            "angle_a_rad": math.radians(A), "angle_b_rad": math.radians(B),
            "angle_c_rad": math.radians(C), "type": f"{shape}, {kind}",
            "method": method,
            "formatted": f"a={_f(a, digits, rounding)}, "
                         f"b={_f(b, digits, rounding)}, "
                         f"c={_f(c, digits, rounding)}; "
                         f"A={_f(A, digits, rounding)} deg, "
                         f"B={_f(B, digits, rounding)} deg, "
                         f"C={_f(C, digits, rounding)} deg; "
                         f"area={_f(area, digits, rounding)}"}


def _geometry(op, kw, digits, rounding):
    if op == "triangle_sss":
        a = _positive(kw.get("a", kw.get("side_a")), "a")
        b = _positive(kw.get("b", kw.get("side_b")), "b")
        c = _positive(kw.get("c", kw.get("side_c")), "c")
        if a + b <= c or a + c <= b or b + c <= a:
            raise StatsError("sides violate the triangle inequality")
        return _triangle_out(a, b, c, digits, rounding,
                             "SSS, law of cosines + Heron")
    if op == "triangle_sas":
        a = _positive(kw.get("a", kw.get("side_a")), "a")
        b = _positive(kw.get("b", kw.get("side_b")), "b")
        C = num(kw.get("included_angle_deg",
                       kw.get("angle_c_deg", kw.get("angle_deg"))),
                "included_angle_deg")
        if not 0 < C < 180:
            raise StatsError("included_angle_deg must be in (0, 180)")
        c = math.sqrt(a ** 2 + b ** 2
                      - 2 * a * b * math.cos(math.radians(C)))
        return _triangle_out(a, b, c, digits, rounding,
                             "SAS, law of cosines")
    if op in ("triangle_asa", "triangle_aas"):
        A = num(kw.get("angle_a_deg"), "angle_a_deg")
        B = num(kw.get("angle_b_deg"), "angle_b_deg")
        if not (0 < A < 180 and 0 < B < 180 and A + B < 180):
            raise StatsError("angles must be positive and sum < 180")
        C = 180 - A - B
        if op == "triangle_asa":
            c = _positive(kw.get("side_c", kw.get("c")), "side_c")
            scale = c / math.sin(math.radians(C))
        else:
            a = _positive(kw.get("side_a", kw.get("a")), "side_a")
            scale = a / math.sin(math.radians(A))
        a = scale * math.sin(math.radians(A))
        b = scale * math.sin(math.radians(B))
        c = scale * math.sin(math.radians(C))
        return _triangle_out(a, b, c, digits, rounding,
                             "ASA/AAS, law of sines")
    if op == "law_of_cosines":
        a = _positive(kw.get("a", kw.get("side_a")), "a")
        b = _positive(kw.get("b", kw.get("side_b")), "b")
        if "c" in kw or "side_c" in kw:
            c = _positive(kw.get("c", kw.get("side_c")), "c")
            cos_c = (a ** 2 + b ** 2 - c ** 2) / (2 * a * b)
            if not -1 <= cos_c <= 1:
                raise StatsError("sides violate the triangle inequality")
            ang = math.degrees(math.acos(cos_c))
            return _scalar_out(ang, digits, rounding,
                               {"result_deg": ang,
                                "result_rad": math.radians(ang),
                                "unit": "degrees (angle opposite c)"})
        C = num(kw.get("angle_c_deg",
                       kw.get("included_angle_deg", kw.get("angle_deg"))),
                "angle_c_deg")
        if not 0 < C < 180:
            raise StatsError("angle_c_deg must be in (0, 180)")
        c = math.sqrt(a ** 2 + b ** 2
                      - 2 * a * b * math.cos(math.radians(C)))
        return _scalar_out(c, digits, rounding, {"side_c": c})
    if op == "law_of_sines":
        # given side a opposite angle A, find b opposite angle B
        a = _positive(kw.get("a", kw.get("side_a")), "a")
        A = num(kw.get("angle_a_deg"), "angle_a_deg")
        B = num(kw.get("angle_b_deg"), "angle_b_deg")
        if not (0 < A < 180 and 0 < B < 180):
            raise StatsError("angles must be in (0, 180)")
        b = a * math.sin(math.radians(B)) / math.sin(math.radians(A))
        return _scalar_out(b, digits, rounding, {
            "side_b": b, "circumdiameter": a / math.sin(math.radians(A))})
    if op == "circle":
        given = [k for k in ("radius", "diameter", "circumference", "area")
                 if k in kw]
        if len(given) != 1:
            raise StatsError("circle needs exactly one of radius, "
                             "diameter, circumference, area")
        v = _positive(kw[given[0]], given[0])
        r = {"radius": v, "diameter": v / 2,
             "circumference": v / (2 * math.pi),
             "area": math.sqrt(v / math.pi)}[given[0]]
        res = {"radius": r, "diameter": 2 * r,
               "circumference": 2 * math.pi * r, "area": math.pi * r ** 2}
        return {"result": res,
                "formatted": ", ".join(f"{k}={_f(t, digits, rounding)}"
                                       for k, t in res.items())}
    if op == "sector":
        r = _positive(kw.get("radius", kw.get("r")), "radius")
        deg = num(kw.get("angle_deg", kw.get("angle")), "angle_deg")
        if not 0 < deg <= 360:
            raise StatsError("angle_deg must be in (0, 360]")
        rad = math.radians(deg)
        res = {"arc_length": r * rad, "area": 0.5 * r ** 2 * rad,
               "chord_length": 2 * r * math.sin(rad / 2),
               "perimeter": 2 * r + r * rad}
        return {"result": res, "radius": r, "angle_deg": deg,
                "formatted": ", ".join(f"{k}={_f(t, digits, rounding)}"
                                       for k, t in res.items())}
    if op == "polygon_area":
        pts = kw.get("points")
        if not isinstance(pts, list) or not 3 <= len(pts) <= 10000:
            raise StatsError("points must be a list of 3..10000 [x, y]")
        pts = [_vec(p, f"points[{i}]", 2, 2) for i, p in enumerate(pts)]
        signed = 0.0
        perim = 0.0
        cx = cy = 0.0
        for i in range(len(pts)):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            cross = x1 * y2 - x2 * y1
            signed += cross
            cx += (x1 + x2) * cross
            cy += (y1 + y2) * cross
            perim += math.hypot(x2 - x1, y2 - y1)
        signed /= 2
        out = {"result": abs(signed), "signed_area": signed,
               "perimeter": perim, "vertices": len(pts),
               "orientation": "ccw" if signed > 0 else
               "cw" if signed < 0 else "degenerate",
               "method": "shoelace",
               "formatted": _f(abs(signed), digits, rounding)}
        if signed != 0:
            out["centroid"] = [cx / (6 * signed), cy / (6 * signed)]
        return out
    if op in ("distance", "midpoint"):
        p = _vec(kw.get("p", kw.get("a")), "p", 1, 100)
        q = _vec(kw.get("q", kw.get("b")), "q", 1, 100)
        if len(p) != len(q):
            raise StatsError("p and q must have equal dimension")
        if op == "midpoint":
            return _vec_out([(a + b) / 2 for a, b in zip(p, q)],
                            digits, rounding)
        return _scalar_out(math.sqrt(sum((a - b) ** 2
                                         for a, b in zip(p, q))),
                           digits, rounding, {"dimension": len(p)})
    if op == "angle_between":
        if "points" in kw:
            pts = kw["points"]
            if not isinstance(pts, list) or len(pts) != 3:
                raise StatsError("points must be [a, vertex, c]")
            a, vertex, c = (_vec(pts[0], "points[0]"),
                            _vec(pts[1], "points[1]"),
                            _vec(pts[2], "points[2]"))
            if not len(a) == len(vertex) == len(c):
                raise StatsError("points must share a dimension")
            u = [t - s for t, s in zip(a, vertex)]
            v = [t - s for t, s in zip(c, vertex)]
        else:
            u, v = _pair_vec(kw.get("u"), kw.get("v"))
        return _vectors("vector_angle", {"u": u, "v": v}, digits, rounding)
    if op == "trig_values":
        if "angle_deg" in kw:
            deg = num(kw["angle_deg"], "angle_deg")
            rad = math.radians(deg)
        else:
            rad = num(kw.get("angle", kw.get("x")), "angle")
            deg = math.degrees(rad)
        res = {"sin": math.sin(rad), "cos": math.cos(rad),
               "tan": math.tan(rad) if abs(math.cos(rad)) > 1e-15 else None,
               "sec": 1 / math.cos(rad) if abs(math.cos(rad)) > 1e-15
               else None,
               "csc": 1 / math.sin(rad) if abs(math.sin(rad)) > 1e-15
               else None,
               "cot": 1 / math.tan(rad) if abs(math.sin(rad)) > 1e-15
               else None}
        return {"result": res, "angle_deg": deg, "angle_rad": rad,
                "formatted": ", ".join(
                    f"{k}={_f(t, digits, rounding) if t is not None else 'undefined'}"
                    for k, t in res.items())}
    raise StatsError(f"unknown geometry op: {op}")


# ---------------------------------------------------------- linear algebra
def _mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B)))
             for j in range(len(B[0]))] for i in range(len(A))]


def _solve_float(A, b, name="system"):
    """Gaussian elimination, partial pivoting. A square, b vector."""
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    scale = max((abs(t) for row in A for t in row), default=0) or 1.0
    for c in range(n):
        piv = max(range(c, n), key=lambda i: abs(M[i][c]))
        if abs(M[piv][c]) <= 1e-12 * scale:
            raise StatsError(f"{name} is singular / rank deficient")
        M[c], M[piv] = M[piv], M[c]
        for i in range(c + 1, n):
            factor = M[i][c] / M[c][c]
            M[i] = [v - factor * w for v, w in zip(M[i], M[c])]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j]
                               for j in range(i + 1, n))) / M[i][i]
    return x


def _inverse_float(A):
    n = len(A)
    cols = [_solve_float(A, [1.0 if i == j else 0.0 for i in range(n)],
                         "matrix") for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def _eigen_2x2(A, digits, rounding):
    (a, b), (c, d) = A
    tr, det = a + d, a * d - b * c
    disc = tr * tr / 4 - det
    if disc < 0:
        root = complex(tr / 2, math.sqrt(-disc))
        vals = [root, root.conjugate()]
        vecs = []
        for lam in vals:
            cand1 = [complex(b), lam - a]
            cand2 = [lam - d, complex(c)]
            v = cand1 if sum(abs(t) ** 2 for t in cand1) >= \
                sum(abs(t) ** 2 for t in cand2) else cand2
            n = math.sqrt(sum(abs(t) ** 2 for t in v)) or 1.0
            vecs.append([{"real": (t / n).real, "imag": (t / n).imag}
                         for t in v])
        return {"result": [{"real": v.real, "imag": v.imag} for v in vals],
                "eigenvectors": vecs, "trace": tr, "determinant": det,
                "method": "2x2 characteristic quadratic (exact formula)",
                "formatted": ", ".join(
                    _complex_out(v, digits, rounding)["formatted"]
                    for v in vals)}
    s = math.sqrt(disc)
    vals = [tr / 2 + s, tr / 2 - s]
    vecs, defective = [], False
    for lam in vals:
        cand1, cand2 = [b, lam - a], [lam - d, c]
        v = cand1 if _norm(cand1) >= _norm(cand2) else cand2
        if _norm(v) == 0:
            defective = not (b == 0 and c == 0 and a == d)
            v = [1.0, 0.0] if lam == a else [0.0, 1.0]
            if b == 0 and c == 0 and a == d:
                v = [1.0, 0.0] if not vecs else [0.0, 1.0]
        n = _norm(v)
        v = [t / n for t in v]
        if max(v, key=abs) < 0:
            v = [-t for t in v]
        vecs.append(v)
    out = {"result": vals, "eigenvalues": vals, "eigenvectors": vecs,
           "trace": tr, "determinant": det,
           "method": "2x2 characteristic quadratic (exact formula)",
           "formatted": ", ".join(_f(v, digits, rounding) for v in vals)}
    if defective:
        out["defective"] = True
        out["note"] = "repeated eigenvalue with one eigenvector direction"
    return out


def _eigen_symmetric(A, digits, rounding):
    n = len(A)
    M = [row[:] for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(100):
        off = math.sqrt(sum(M[i][j] ** 2 for i in range(n)
                            for j in range(n) if i != j))
        if off <= 1e-13 * max(1.0, max(abs(M[i][i]) for i in range(n))):
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(M[p][q]) < 1e-300:
                    continue
                theta = (M[q][q] - M[p][p]) / (2 * M[p][q])
                t = (1 if theta >= 0 else -1) / \
                    (abs(theta) + math.sqrt(theta ** 2 + 1))
                cs = 1 / math.sqrt(t ** 2 + 1)
                sn = t * cs
                for k in range(n):
                    mkp, mkq = M[k][p], M[k][q]
                    M[k][p] = cs * mkp - sn * mkq
                    M[k][q] = sn * mkp + cs * mkq
                for k in range(n):
                    mpk, mqk = M[p][k], M[q][k]
                    M[p][k] = cs * mpk - sn * mqk
                    M[q][k] = sn * mpk + cs * mqk
                for k in range(n):
                    vkp, vkq = V[k][p], V[k][q]
                    V[k][p] = cs * vkp - sn * vkq
                    V[k][q] = sn * vkp + cs * vkq
    order = sorted(range(n), key=lambda i: -M[i][i])
    vals = [M[i][i] for i in order]
    vecs = []
    for i in order:
        v = [V[k][i] for k in range(n)]
        if max(v, key=abs) < 0:
            v = [-t for t in v]
        vecs.append(v)
    return {"result": vals, "eigenvalues": vals, "eigenvectors": vecs,
            "approximate": True,
            "method": "cyclic Jacobi rotations (symmetric matrix)",
            "formatted": ", ".join(_f(v, digits, rounding) for v in vals)}


def _linalg(op, kw, digits, rounding):
    if op == "gram_schmidt":
        vecs_in = kw.get("vectors")
        if not isinstance(vecs_in, list) or not 1 <= len(vecs_in) <= 20:
            raise StatsError("vectors must be a list of 1..20 vectors")
        basis = []
        for i, raw in enumerate(vecs_in):
            v = _vec(raw, f"vectors[{i}]")
            if basis and len(v) != len(basis[0]):
                raise StatsError("vectors must share a dimension")
            for q in basis:
                coeff = _dot(v, q)
                v = [t - coeff * s for t, s in zip(v, q)]
            n = _norm(v)
            if n <= 1e-12:
                raise StatsError(f"vectors[{i}] is linearly dependent on "
                                 "the previous vectors")
            basis.append([t / n for t in v])
        return _mat_out(basis, digits, rounding,
                        {"method": "Gram-Schmidt (orthonormal basis, "
                                   "one vector per row)"})
    if op == "least_squares":
        if "matrix" in kw:
            A = _matrix(kw["matrix"])
            b = _vec(kw.get("vector", kw.get("b")), "vector")
            if len(b) != len(A):
                raise StatsError("vector length must match matrix rows")
            if len(A) < len(A[0]):
                raise StatsError("least_squares needs at least as many "
                                 "rows as columns")
        elif "x" in kw and "y" in kw:
            xs, ys = nums(kw["x"], "x", 1), nums(kw["y"], "y", 1)
            if len(xs) != len(ys):
                raise StatsError("x and y must have equal length")
            degree = _int(kw.get("degree", 1), "degree", 0, 10)
            if len(xs) <= degree:
                raise StatsError("need more points than degree")
            A = [[t ** k for k in range(degree + 1)] for t in xs]
            b = ys
        else:
            raise StatsError("least_squares needs matrix+vector or x+y")
        At = list(zip(*A))
        normal = [[_dot(list(At[i]), list(At[j]))
                   for j in range(len(At))] for i in range(len(At))]
        rhs = [_dot(list(row), b) for row in At]
        sol = _solve_float(normal, rhs, "normal equations")
        fitted = [sum(A[i][j] * sol[j] for j in range(len(sol)))
                  for i in range(len(A))]
        residuals = [b[i] - fitted[i] for i in range(len(b))]
        ss_res = sum(r ** 2 for r in residuals)
        mean_b = sum(b) / len(b)
        ss_tot = sum((t - mean_b) ** 2 for t in b)
        return _vec_out(sol, digits, rounding, {
            "approximate": True,
            "method": "normal equations (A^T A x = A^T b)",
            "residuals": residuals, "residual_norm": math.sqrt(ss_res),
            "r_squared": 1 - ss_res / ss_tot if ss_tot else None})
    A = _matrix(kw.get("matrix"), square=op in (
        "eigenvalues", "matrix_power", "trace"))
    if op == "trace":
        return _scalar_out(sum(A[i][i] for i in range(len(A))),
                           digits, rounding)
    if op == "frobenius_norm":
        return _scalar_out(math.sqrt(sum(t ** 2 for r in A for t in r)),
                           digits, rounding)
    if op == "eigenvalues":
        if len(A) == 1:
            return {"result": [A[0][0]], "eigenvalues": [A[0][0]],
                    "eigenvectors": [[1.0]], "method": "1x1",
                    "formatted": _f(A[0][0], digits, rounding)}
        if len(A) == 2:
            return _eigen_2x2(A, digits, rounding)
        scale = max(1.0, max(abs(t) for r in A for t in r))
        if any(abs(A[i][j] - A[j][i]) > 1e-9 * scale
               for i in range(len(A)) for j in range(len(A))):
            raise StatsError("eigenvalues: non-symmetric matrices above "
                             "2x2 are not supported (symmetric Jacobi "
                             "only); matrix is not symmetric")
        return _eigen_symmetric(A, digits, rounding)
    if op == "matrix_power":
        e = _int(kw.get("exponent", kw.get("power", kw.get("n"))),
                 "exponent", -100, 1000)
        n = len(A)
        base = _inverse_float(A) if e < 0 else [r[:] for r in A]
        result = [[1.0 if i == j else 0.0 for j in range(n)]
                  for i in range(n)]
        k = abs(e)
        while k:
            if k & 1:
                result = _mat_mul(result, base)
            k >>= 1
            if k:
                base = _mat_mul(base, base)
        if any(not math.isfinite(t) for r in result for t in r):
            raise StatsError("matrix power overflowed (not finite)")
        return _mat_out(result, digits, rounding, {"exponent": e})
    if op == "rank_nullity":
        M = [r[:] for r in A]
        rows, cols = len(M), len(M[0])
        scale = max((abs(t) for r in M for t in r), default=0)
        tol = num(kw["tol"], "tol") if "tol" in kw else \
            1e-10 * max(rows, cols) * (scale or 1.0)
        pivots, r = [], 0
        for c in range(cols):
            if r >= rows:
                break
            piv = max(range(r, rows), key=lambda i: abs(M[i][c]))
            if abs(M[piv][c]) <= tol:
                continue
            M[r], M[piv] = M[piv], M[r]
            for i in range(rows):
                if i != r and M[i][c] != 0:
                    factor = M[i][c] / M[r][c]
                    M[i] = [v - factor * w for v, w in zip(M[i], M[r])]
            pivots.append(c)
            r += 1
        rank = len(pivots)
        return {"result": rank, "rank": rank, "nullity": cols - rank,
                "pivot_columns": pivots,
                "free_columns": [c for c in range(cols) if c not in pivots],
                "approximate": True,
                "method": f"Gaussian elimination, pivot tol={tol:g}",
                "formatted": f"rank={rank}, nullity={cols - rank}"}
    raise StatsError(f"unknown linear algebra op: {op}")


# ------------------------------------------------------- numerical tables
def _xy_table(kw):
    xs = nums(kw.get("xs", kw.get("x")), "xs", 2)
    ys = nums(kw.get("ys", kw.get("y")), "ys", 2)
    if len(xs) != len(ys):
        raise StatsError("xs and ys must have equal length")
    if len(set(xs)) != len(xs):
        raise StatsError("xs must be distinct")
    return xs, ys


def _numeric(op, kw, digits, rounding):
    xs, ys = _xy_table(kw)
    if op in ("interpolate_lagrange", "interpolate_newton"):
        x = num(kw.get("x", kw.get("point")), "x") \
            if not isinstance(kw.get("x"), list) else \
            num(kw.get("point"), "point")
        if op == "interpolate_lagrange":
            weights = []
            for i in range(len(xs)):
                den = 1.0
                for j in range(len(xs)):
                    if j != i:
                        den *= xs[i] - xs[j]
                weights.append(1 / den)
            if x in xs:
                value = ys[xs.index(x)]
            else:
                num_sum = sum(w / (x - xi) * yi
                              for w, xi, yi in zip(weights, xs, ys))
                den_sum = sum(w / (x - xi) for w, xi in zip(weights, xs))
                value = num_sum / den_sum
            return _scalar_out(value, digits, rounding, {
                "x": x, "approximate": True,
                "method": "barycentric Lagrange interpolation",
                "weights": weights})
        coeffs = ys[:]
        for j in range(1, len(xs)):
            for i in range(len(xs) - 1, j - 1, -1):
                coeffs[i] = (coeffs[i] - coeffs[i - 1]) / (xs[i] - xs[i - j])
        value = coeffs[-1]
        for i in range(len(xs) - 2, -1, -1):
            value = value * (x - xs[i]) + coeffs[i]
        return _scalar_out(value, digits, rounding, {
            "x": x, "approximate": True,
            "method": "Newton divided differences",
            "coefficients": coeffs})
    if op == "differentiation_table":
        if any(xs[i + 1] <= xs[i] for i in range(len(xs) - 1)):
            raise StatsError("xs must be strictly increasing")
        derivs = []
        n = len(xs)
        for i in range(n):
            if n == 2:
                derivs.append((ys[1] - ys[0]) / (xs[1] - xs[0]))
            elif i == 0:
                idx = (0, 1, 2)
                derivs.append(_lagrange_deriv(xs, ys, idx, xs[i]))
            elif i == n - 1:
                idx = (n - 3, n - 2, n - 1)
                derivs.append(_lagrange_deriv(xs, ys, idx, xs[i]))
            else:
                idx = (i - 1, i, i + 1)
                derivs.append(_lagrange_deriv(xs, ys, idx, xs[i]))
        return {"result": derivs, "xs": xs, "approximate": True,
                "method": "3-point Lagrange derivative (central interior, "
                          "one-sided ends)",
                "formatted": "[" + ", ".join(
                    _f(t, digits, rounding) for t in derivs) + "]"}
    if op == "integration_table":
        if any(xs[i + 1] <= xs[i] for i in range(len(xs) - 1)):
            raise StatsError("xs must be strictly increasing")
        method = kw.get("method", "auto")
        if method not in ("auto", "trapezoid", "simpson"):
            raise StatsError("method must be auto, trapezoid or simpson")
        hs = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
        uniform = max(hs) - min(hs) <= 1e-9 * max(1.0, max(hs))
        trap = sum(hs[i] * (ys[i] + ys[i + 1]) / 2
                   for i in range(len(hs)))
        if method == "trapezoid" or (method == "auto" and not
                                     (uniform and len(hs) % 2 == 0)):
            return _scalar_out(trap, digits, rounding, {
                "approximate": True, "method": "trapezoidal rule"})
        if not uniform or len(hs) % 2:
            raise StatsError("Simpson needs uniform spacing and an even "
                             "number of intervals")
        h = hs[0]
        total = ys[0] + ys[-1] + sum(
            (4 if i % 2 else 2) * ys[i] for i in range(1, len(ys) - 1))
        return _scalar_out(total * h / 3, digits, rounding, {
            "approximate": True, "method": "Simpson rule",
            "trapezoid_value": trap})
    raise StatsError(f"unknown numerical op: {op}")


def _lagrange_deriv(xs, ys, idx, x):
    total = 0.0
    for i in idx:
        # derivative of Lagrange basis l_i at x
        others = [j for j in idx if j != i]
        den = math.prod(xs[i] - xs[j] for j in others)
        # l_i'(x) = sum over k in others prod_{j != i,k} (x - xs[j]) / den
        d = sum(math.prod(x - xs[j] for j in others if j != k)
                for k in others) / den
        total += ys[i] * d
    return total


# ---------------------------------------------------------------- dispatch
_OPS = (
    "derivative", "second_derivative", "integral", "definite_integral",
    "root_find", "root_bisection", "root_newton", "root_secant",
    "extrema", "limit", "taylor", "series_sum", "geometric_series",
    "arithmetic_series", "ode_rk4", "fixed_point",
    "vector_add", "vector_sub", "vector_scale", "vector_dot",
    "vector_cross", "vector_norm", "vector_angle", "vector_projection",
    "vector_unit", "scalar_triple_product",
    "complex_add", "complex_sub", "complex_mul", "complex_div",
    "complex_power", "complex_roots", "complex_polar",
    "complex_from_polar", "complex_exp", "complex_log", "complex_sin",
    "complex_cos", "complex_tan", "complex_sinh", "complex_cosh",
    "complex_tanh", "complex_sqrt", "complex_conjugate",
    "complex_modulus", "complex_argument",
    "triangle_sss", "triangle_sas", "triangle_asa", "triangle_aas",
    "law_of_sines", "law_of_cosines", "circle", "sector",
    "polygon_area", "distance", "midpoint", "angle_between",
    "trig_values",
    "eigenvalues", "matrix_power", "least_squares", "rank_nullity",
    "trace", "frobenius_norm", "gram_schmidt",
    "interpolate_lagrange", "interpolate_newton",
    "differentiation_table", "integration_table",
)


def advanced_math(op, digits=None, rounding="half_even", **kw):
    """Advanced math dispatcher. See module docstring for ops/params."""
    _check_fmt(digits, rounding)
    if op not in _OPS:
        raise StatsError(f"unknown advanced_math op: {op!r}; "
                         f"ops: {sorted(_OPS)}")
    unknown = set(kw) - _ALLOWED
    if unknown:
        raise StatsError(f"unknown parameter(s) for {op}: "
                         f"{sorted(unknown)}")
    if op == "derivative" or op == "second_derivative":
        if op == "second_derivative":
            kw.setdefault("order", 2)
        return _derivative(kw, digits, rounding)
    if op in ("integral", "definite_integral"):
        return _integral(kw, digits, rounding)
    if op.startswith("root_"):
        return _root(op, kw, digits, rounding)
    if op == "extrema":
        return _extrema(kw, digits, rounding)
    if op == "limit":
        return _limit(kw, digits, rounding)
    if op == "taylor":
        return _taylor(kw, digits, rounding)
    if op in ("series_sum", "geometric_series", "arithmetic_series"):
        return _series(op, kw, digits, rounding)
    if op == "ode_rk4":
        return _ode_rk4(kw, digits, rounding)
    if op == "fixed_point":
        return _fixed_point(kw, digits, rounding)
    if op.startswith("vector_") or op == "scalar_triple_product":
        return _vectors(op, kw, digits, rounding)
    if op.startswith("complex_"):
        return _complex(op, kw, digits, rounding)
    if op in ("triangle_sss", "triangle_sas", "triangle_asa",
              "triangle_aas", "law_of_sines", "law_of_cosines", "circle",
              "sector", "polygon_area", "distance", "midpoint",
              "angle_between", "trig_values"):
        return _geometry(op, kw, digits, rounding)
    if op in ("eigenvalues", "matrix_power", "least_squares",
              "rank_nullity", "trace", "frobenius_norm", "gram_schmidt"):
        return _linalg(op, kw, digits, rounding)
    return _numeric(op, kw, digits, rounding)
