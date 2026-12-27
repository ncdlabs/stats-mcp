#!/usr/bin/env python3
"""Signal processing and optimization. Stdlib only, deterministic.

Conventions follow core.py/advanced.py: StatsError on bad input (unknown
ops/kwargs included), JSON-serialisable dicts with a `formatted` string,
rounding once at formatting via digits/rounding. Approximations and
iterative solvers carry method/converged/iterations/evaluations
diagnostics -- never dressed up as exact.

Entry point: signal_opt(op, digits=None, rounding="half_even", **kw)
Aliases: signal(...) and optimization(...) dispatch to the same ops.

Signal ops
  dft, fft, idft, ifft      values (numbers, [re,im] or {real,imag});
                             sample_rate=1, shift=False, n_fft=None
                             (zero-pad/truncate), window=None
  window                     name, n/size/length, periodic=True, beta
                             (kaiser), sigma (gaussian), alpha (tukey)
  apply_window               values, name/window, periodic, beta, ...
  psd / periodogram          values, sample_rate, window="hann",
                             detrend="constant"|"linear"|"none",
                             scaling="density"|"spectrum"
  welch                      as psd plus segment_length, overlap
                             (fraction 0..0.95 or overlap_samples)
  convolution / convolve     x/a/values, y/b/kernel, mode=full|same|valid,
                             method=auto|direct|fft
  correlation                x, y, mode, normalize=none|biased|unbiased|
                             coeff. r[k] = sum_n x[n+k]*conj(y[n]);
                             lags run -(len(y)-1)..len(x)-1 (full).
  autocorrelation            values/x, mode, normalize (default coeff)
  smoothing / smooth         values, method=moving_average|gaussian|
                             exponential|median|savitzky_golay,
                             window, sigma, alpha, polyorder, deriv,
                             edge=reflect|nearest|zero|shrink, mode
  peaks / find_peaks         values, height, distance, prominence,
                             threshold, plateau handling; returns
                             indices/values/prominences/widths
  fir_lowpass/highpass/bandpass/bandstop, fir_design
                             num_taps, cutoff (Hz with sample_rate, or
                             normalized 0..1 of Nyquist when no
                             sample_rate... see _fir), window="hamming"
  fir_filter / apply_fir     values, taps/coefficients, mode=same|full
  frequency_response         taps, frequencies (Hz) or normalized_
                             frequencies, sample_rate

Optimization ops (objective = expression string; variables x0..x{n-1},
plus x when 1-D, or names given by variables=[...]; a/b/c/d also map
positionally when they are the only free names)
  nelder_mead                expression, initial/x0, bounds, step,
                             tol, max_iter, maximize
  minimize / maximize        method=nelder_mead|bfgs|gradient_descent|
                             conjugate_gradient|bounded
  minimize_bounded           1-D golden-section (bounds required);
                             multi-D falls back to bounded Nelder-Mead
  gradient_descent           BB step + Armijo backtracking, projected
                             onto bounds; gradient_expression(s) optional
  conjugate_gradient         Polak-Ribiere+, projected, restarts
  bfgs                       projected BFGS, Armijo on projection arc
  nonlinear_least_squares / curve_fit
                             expression=model in x + params (p0.. or
                             parameter_names), x, y, initial params,
                             weights/sigma, bounds; or
                             residual_expressions=[...] in the params.
                             Levenberg-Marquardt; covariance/std errors
                             and Jacobian conditioning in diagnostics.
  linear_program / lp / simplex
                             c/objective, A_ub, b_ub, A_eq, b_eq,
                             bounds ([lo,hi], None = open; default
                             [0,None]), sense=minimize|maximize, or
                             constraints=[{coefficients,sense,rhs}].
                             Two-phase revised simplex, Bland's rule.
  gradient, hessian, diagnostics
                             expression at point/x0: value, gradient,
                             Hessian, Hessian eigenvalues, stationarity
                             / curvature classification, bound activity.

Expressions are evaluated through core's AST allowlist (_FUNCS/_BINOPS/
_CONSTS) with extra caps (factorial/gamma/comb/perm/pow magnitude,
node count, length) -- no eval/exec anywhere. Sizes, dimensions,
iterations and evaluations are capped; exceeding a cap is an error,
not a silent truncation.
"""
import ast
import cmath
import math

import core
from core import ROUNDING, StatsError, fmt, num, nums

MAX_SIGNAL_N = 8192
MAX_DFT_N = 2048
MAX_FFT_N = 16384
MAX_DIM = 32
MAX_POINTS = 2000
MAX_LP_VARS = 64
MAX_LP_CONSTRAINTS = 64
MAX_ITER = 10_000
MAX_EVALUATIONS = 100_000
_TOL = 1e-12

_ALLOWED = {
    "values", "x", "y", "a", "b", "kernel", "taps", "coefficients",
    "sample_rate", "fs", "shift", "n_fft", "window", "name", "n", "size",
    "length", "periodic", "beta", "sigma", "alpha", "detrend", "scaling",
    "segment_length", "nperseg", "overlap", "overlap_samples", "mode",
    "method", "normalize", "edge", "polyorder", "deriv", "height",
    "distance", "prominence", "threshold", "num_taps", "cutoff",
    "cutoff_low", "cutoff_high", "pass_zero", "frequencies",
    "normalized_frequencies", "expression", "expr", "initial", "x0",
    "point", "variables", "bounds", "step", "steps", "tol", "max_iter",
    "max_evaluations", "maximize", "sense", "gradient_expression",
    "gradient_expressions", "parameter_names", "params", "weights",
    "residual_expressions", "c", "objective", "A_ub", "b_ub", "A_eq",
    "b_eq", "constraints", "learning_rate", "angle",
}


def _check_fmt(digits, rounding):
    if rounding not in ROUNDING:
        raise StatsError(f"rounding must be one of {sorted(ROUNDING)}")
    if digits is not None:
        fmt(0.0, digits, rounding)


def _f(v, digits, rounding):
    return fmt(float(v), digits, rounding)


def _int(v, name, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not math.isfinite(v) or float(v) != int(v):
        raise StatsError(f"{name} must be an integer")
    v = int(v)
    if lo is not None and v < lo:
        raise StatsError(f"{name} must be >= {lo}")
    if hi is not None and v > hi:
        raise StatsError(f"{name} must be <= {hi}")
    return v


def _get(kw, *names, default=None, required=False):
    for n in names:
        if n in kw and kw[n] is not None:
            return kw[n]
    if required:
        raise StatsError(f"missing required parameter: {names[0]}")
    return default


def _signal(v, name="values", min_n=1, real=False):
    """List of numbers / [re,im] / {real,imag} -> list[complex]."""
    if not isinstance(v, list) or not min_n <= len(v) <= MAX_SIGNAL_N:
        raise StatsError(
            f"{name} must be a list of {min_n}..{MAX_SIGNAL_N} numbers")
    out = []
    for i, item in enumerate(v):
        if isinstance(item, dict):
            if set(item) - {"real", "imag", "magnitude", "phase"} \
                    or "real" not in item:
                raise StatsError(f"{name}[{i}] must be a number, [re, im] "
                                 "or {real, imag}")
            z = complex(num(item["real"], f"{name}[{i}].real"),
                        num(item.get("imag", 0.0), f"{name}[{i}].imag"))
        elif isinstance(item, list):
            if len(item) != 2:
                raise StatsError(f"{name}[{i}] pair must be [real, imag]")
            z = complex(num(item[0], f"{name}[{i}][0]"),
                        num(item[1], f"{name}[{i}][1]"))
        else:
            z = complex(num(item, f"{name}[{i}]"), 0.0)
        if real and z.imag != 0.0:
            raise StatsError(f"{name} must be real-valued")
        out.append(z)
    return out


def _real(v, name="values", min_n=1):
    return [z.real for z in _signal(v, name, min_n, real=True)]


def _vec(v, name, lo=1, hi=MAX_DIM):
    if not isinstance(v, list) or not lo <= len(v) <= hi:
        raise StatsError(f"{name} must be a list of {lo}..{hi} numbers")
    return [num(x, f"{name}[{i}]") for i, x in enumerate(v)]


def _matrix(v, name, hi_rows=MAX_LP_CONSTRAINTS, hi_cols=MAX_LP_VARS):
    if not isinstance(v, list) or len(v) > hi_rows:
        raise StatsError(f"{name} must be a list of <= {hi_rows} rows")
    rows, width = [], None
    for i, row in enumerate(v):
        r = _vec(row, f"{name}[{i}]", 1, hi_cols)
        if width is None:
            width = len(r)
        elif len(r) != width:
            raise StatsError(f"{name} rows must all have equal length")
        rows.append(r)
    return rows


def _complex_out(zs):
    return [{"real": z.real, "imag": z.imag, "magnitude": abs(z),
             "phase": cmath.phase(z)} for z in zs]


def _maybe_real(zs):
    scale = max([1.0] + [abs(z) for z in zs])
    if all(abs(z.imag) <= 1e-10 * scale for z in zs):
        return [z.real for z in zs]
    return _complex_out(zs)


# ------------------------------------------------------------ linear algebra
def _solve(A, b):
    """Gaussian elimination with partial pivoting. None if singular."""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col] / M[col][col]
                for cc in range(col, n + 1):
                    M[r][cc] -= f * M[col][cc]
    return [M[i][n] / M[i][i] for i in range(n)]


def _inverse(A):
    n = len(A)
    cols = []
    for j in range(n):
        e = [1.0 if i == j else 0.0 for i in range(n)]
        col = _solve(A, e)
        if col is None:
            return None
        cols.append(col)
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def _sym_eigenvalues(A):
    """Jacobi rotations for a symmetric matrix; sorted descending."""
    n = len(A)
    a = [list(row) for row in A]
    for _ in range(100 * n * n + 100):
        p, q, mx = 0, min(1, n - 1), 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(a[i][j]) > mx:
                    p, q, mx = i, j, abs(a[i][j])
        if mx < 1e-14:
            break
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        theta = 0.5 * math.atan2(2 * apq, app - aqq) \
            if app != aqq else math.pi / 4
        c, s = math.cos(theta), math.sin(theta)
        for k in range(n):
            akp, akq = a[k][p], a[k][q]
            a[k][p] = c * akp - s * akq
            a[k][q] = s * akp + c * akq
        for k in range(n):
            apk, aqk = a[p][k], a[q][k]
            a[p][k] = c * apk - s * aqk
            a[q][k] = s * apk + c * aqk
    return sorted((a[i][i] for i in range(n)), reverse=True)


# ------------------------------------------------------- safe expressions
class _Expr:
    """core AST-allowlist expression, parsed once, magnitude-capped."""

    def __init__(self, expression, names):
        if not isinstance(expression, str) or not expression.strip() \
                or len(expression) > 2000:
            raise StatsError("expression must be a non-empty string "
                             "<=2000 chars")
        self.expression = expression
        self.names = list(names)
        try:
            self.tree = ast.parse(expression.replace("^", "**"),
                                  mode="eval")
        except SyntaxError as e:
            raise StatsError(f"bad expression: {e}")
        nodes = list(ast.walk(self.tree))
        if len(nodes) > 1000:
            raise StatsError("expression too large (node cap 1000)")
        allowed = set(self.names) | set(core._CONSTS)
        for node in nodes:
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) \
                        or node.func.id not in core._FUNCS \
                        or node.keywords:
                    raise StatsError("disallowed function call in "
                                     "expression")
            elif isinstance(node, ast.Name):
                if node.id not in allowed and node.id not in core._FUNCS:
                    raise StatsError(f"unknown name: {node.id}")
            elif isinstance(node, (ast.Expression, ast.Load,
                                   ast.BinOp, ast.UnaryOp, ast.Constant)):
                if isinstance(node, ast.Constant) and (
                        isinstance(node.value, bool)
                        or not isinstance(node.value, (int, float))):
                    raise StatsError("only numeric constants allowed")
            elif isinstance(node, (ast.Add, ast.Sub, ast.Mult, ast.Div,
                                   ast.FloorDiv, ast.Mod, ast.Pow,
                                   ast.UAdd, ast.USub)):
                pass
            else:
                raise StatsError("disallowed expression element: "
                                 f"{type(node).__name__}")
        self.used = {n.id for n in nodes if isinstance(n, ast.Name)}

    def __call__(self, env):
        try:
            r = self._eval(self.tree.body, env)
        except StatsError:
            raise
        except (ValueError, ZeroDivisionError, OverflowError) as e:
            raise StatsError(str(e) or "expression evaluation failed")
        if not math.isfinite(r):
            raise StatsError("expression result is not finite")
        return r

    def _eval(self, node, env):
        if isinstance(node, ast.Constant):
            return num(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return num(env[node.id], node.id)
            if node.id in core._CONSTS:
                return core._CONSTS[node.id]
            raise StatsError(f"unknown name: {node.id}")
        if isinstance(node, ast.UnaryOp):
            v = self._eval(node.operand, env)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp):
            a = self._eval(node.left, env)
            b = self._eval(node.right, env)
            if isinstance(node.op, ast.Pow):
                if abs(b) > 1000:
                    raise StatsError("exponent too large")
                if a != 0 and b * math.log10(abs(a)) > 308:
                    raise StatsError("power result too large")
            r = core._BINOPS[type(node.op)](a, b)
            if not math.isfinite(r):
                raise StatsError("expression result is not finite")
            return float(r)
        if isinstance(node, ast.Call):
            name = node.func.id
            args = [self._eval(arg, env) for arg in node.args]
            if name == "factorial" and not 0 <= args[0] <= 1000:
                raise StatsError("factorial argument capped at 1000")
            if name == "gamma" and abs(args[0]) > 170:
                raise StatsError("gamma argument capped at 170")
            if name in ("comb", "perm") and not 0 <= args[0] <= 10000:
                raise StatsError(f"{name} n capped at 10000")
            r = float(core._FUNCS[name](*args))
            if not math.isfinite(r):
                raise StatsError("expression result is not finite")
            return r
        raise StatsError(f"disallowed expression element: "
                         f"{type(node).__name__}")


def _var_names(kw, dim, expression, default_prefix="x"):
    names = kw.get("variables")
    if names is not None:
        if not isinstance(names, list) or len(names) != dim or \
                not all(isinstance(s, str) and s.isidentifier()
                        for s in names) or len(set(names)) != dim:
            raise StatsError("variables must be dim unique identifier "
                             "names")
        return list(names)
    names = [f"{default_prefix}{i}" for i in range(dim)]
    if dim == 1:
        names = ["x"]
    # a/b/c/d positional aliases when they are the only free names used
    probe = _Expr(expression, names + ["a", "b", "c", "d"][:dim]
                  + [f"x{i}" for i in range(dim)])
    used = probe.used - set(core._CONSTS) - set(core._FUNCS)
    aliases = ["a", "b", "c", "d"][:dim]
    if used and used <= set(aliases):
        return aliases
    if dim == 1 and used == {"x0"}:
        return ["x0"]
    return names


class _Objective:
    def __init__(self, kw, dim=None, sign=1.0):
        expression = _get(kw, "expression", "expr", required=True)
        initial = _get(kw, "initial", "x0", "point")
        if initial is None:
            if dim is None:
                raise StatsError("missing required parameter: initial")
            initial = [0.0] * dim
        if isinstance(initial, (int, float)) and not isinstance(
                initial, bool):
            initial = [initial]
        self.x0 = _vec(initial, "initial", 1, MAX_DIM)
        self.dim = len(self.x0)
        if dim is not None and self.dim != dim:
            raise StatsError("initial dimension mismatch")
        self.names = _var_names(kw, self.dim, expression)
        self.expr = _Expr(expression, self.names)
        self.sign = sign
        self.evaluations = 0
        self.failures = 0
        self.max_evaluations = _int(
            kw.get("max_evaluations", 20_000), "max_evaluations",
            1, MAX_EVALUATIONS)
        self.bounds = _bounds(kw.get("bounds"), self.dim)
        self.x0 = _clip(self.x0, self.bounds)
        grad_exprs = kw.get("gradient_expressions")
        if grad_exprs is None and kw.get("gradient_expression"):
            grad_exprs = [kw["gradient_expression"]] \
                if self.dim == 1 else None
            if grad_exprs is None:
                raise StatsError("use gradient_expressions (one per "
                                 "variable) for multi-D")
        self.grad_exprs = None
        if grad_exprs is not None:
            if not isinstance(grad_exprs, list) \
                    or len(grad_exprs) != self.dim:
                raise StatsError("gradient_expressions must have one "
                                 "expression per variable")
            self.grad_exprs = [_Expr(g, self.names) for g in grad_exprs]

    def env(self, x):
        return dict(zip(self.names, x))

    def __call__(self, x):
        if self.evaluations >= self.max_evaluations:
            raise StatsError("evaluation cap exceeded "
                             f"({self.max_evaluations})")
        self.evaluations += 1
        try:
            return self.sign * self.expr(self.env(x))
        except StatsError:
            self.failures += 1
            return math.inf

    def gradient(self, x, f0=None):
        if self.grad_exprs is not None:
            self.evaluations += 1
            try:
                return [self.sign * g(self.env(x))
                        for g in self.grad_exprs]
            except StatsError:
                self.failures += 1
                raise
        g = []
        for i in range(self.dim):
            h = 6e-6 * max(1.0, abs(x[i]))  # ~eps^(1/3)
            lo, hi = self.bounds[i]
            xp, xm = list(x), list(x)
            xp[i] = min(x[i] + h, hi) if hi is not None else x[i] + h
            xm[i] = max(x[i] - h, lo) if lo is not None else x[i] - h
            if xp[i] > x[i] and xm[i] < x[i]:
                g.append((self(xp) - self(xm)) / (xp[i] - xm[i]))
            elif xp[i] > x[i]:
                base = f0 if f0 is not None else self(x)
                g.append((self(xp) - base) / (xp[i] - x[i]))
            elif xm[i] < x[i]:
                base = f0 if f0 is not None else self(x)
                g.append((base - self(xm)) / (x[i] - xm[i]))
            else:
                g.append(0.0)
        return g


def _bounds(bounds, dim, default=(None, None)):
    if bounds is None:
        return [default] * dim
    if isinstance(bounds, list) and len(bounds) == 2 and all(
            b is None or (isinstance(b, (int, float))
                          and not isinstance(b, bool)) for b in bounds):
        pairs = [bounds] * dim  # single pair, broadcast
    elif isinstance(bounds, list) and len(bounds) == dim:
        pairs = bounds
    else:
        raise StatsError("bounds must be [lo, hi] or one [lo, hi] pair "
                         "per variable")
    out = []
    for i, p in enumerate(pairs):
        if not isinstance(p, list) or len(p) != 2:
            raise StatsError(f"bounds[{i}] must be [lo, hi]")
        lo = None if p[0] is None else num(p[0], f"bounds[{i}][0]")
        hi = None if p[1] is None else num(p[1], f"bounds[{i}][1]")
        if lo is not None and hi is not None and lo > hi:
            raise StatsError(f"bounds[{i}] lo must be <= hi")
        out.append((lo, hi))
    return out


def _clip(x, bounds):
    return [min(max(v, lo) if lo is not None else v, hi)
            if hi is not None else (max(v, lo) if lo is not None else v)
            for v, (lo, hi) in zip(x, bounds)]


def _tol_iter(kw):
    tol = num(kw.get("tol", 1e-10), "tol")
    if not 0 < tol < 1:
        raise StatsError("tol must be in (0, 1)")
    return tol, _int(kw.get("max_iter", 1000), "max_iter", 1, MAX_ITER)


# ------------------------------------------------------------------- windows
def _bessel_i0(x):
    total, term, k = 1.0, 1.0, 0
    while term > 1e-15 * total and k < 100:
        k += 1
        term *= (x / 2) ** 2 / (k * k)
        total += term
    return total


_WINDOWS = ("rectangular", "boxcar", "hann", "hanning", "hamming",
            "blackman", "bartlett", "triangular", "kaiser", "gaussian",
            "flattop", "nuttall", "blackman_harris", "tukey")


def _window(name, n, kw):
    if not isinstance(name, str) or name.lower() not in _WINDOWS:
        raise StatsError(f"window must be one of {sorted(set(_WINDOWS))}")
    name = name.lower()
    periodic = kw.get("periodic", True)
    if not isinstance(periodic, bool):
        raise StatsError("periodic must be a boolean")
    if n == 1:
        return [1.0]
    denom = n if periodic else n - 1
    phase = [2 * math.pi * i / denom for i in range(n)]

    def cos_sum(coeffs):
        return [sum(c * math.cos(k * p) for k, c in enumerate(coeffs))
                for p in phase]

    if name in ("rectangular", "boxcar"):
        return [1.0] * n
    if name in ("hann", "hanning"):
        return cos_sum([0.5, -0.5])
    if name == "hamming":
        return cos_sum([0.54, -0.46])
    if name == "blackman":
        return cos_sum([0.42, -0.5, 0.08])
    if name == "nuttall":
        return cos_sum([0.355768, -0.487396, 0.144232, -0.012604])
    if name == "blackman_harris":
        return cos_sum([0.35875, -0.48829, 0.14128, -0.01168])
    if name == "flattop":
        return cos_sum([0.21557895, -0.41663158, 0.277263158,
                        -0.083578947, 0.006947368])
    if name in ("bartlett", "triangular"):
        # bartlett hits zero at endpoints; triangular does not (scipy)
        if name == "bartlett":
            return [1 - abs(2 * i / denom - 1) for i in range(n)]
        return [1 - abs((2 * i - (n - 1)) / (n + 1)) for i in range(n)]
    if name == "kaiser":
        beta = num(kw.get("beta", 8.6), "beta")
        if beta < 0:
            raise StatsError("beta must be >= 0")
        return [_bessel_i0(beta * math.sqrt(max(
            0.0, 1 - (2 * i / denom - 1) ** 2))) / _bessel_i0(beta)
            for i in range(n)]
    if name == "gaussian":
        sigma = num(kw.get("sigma", 0.4), "sigma")
        if sigma <= 0:
            raise StatsError("sigma must be > 0")
        return [math.exp(-0.5 * ((i - denom / 2) / (sigma * denom / 2))
                         ** 2) for i in range(n)]
    # tukey
    alpha = num(kw.get("alpha", 0.5), "alpha")
    if not 0 <= alpha <= 1:
        raise StatsError("alpha must be in [0, 1]")
    if alpha == 0:
        return [1.0] * n
    out = []
    for i in range(n):
        t = i / denom
        if t < alpha / 2:
            out.append(0.5 * (1 - math.cos(2 * math.pi * t / alpha)))
        elif t > 1 - alpha / 2:
            out.append(0.5 * (1 - math.cos(
                2 * math.pi * (1 - t) / alpha)))
        else:
            out.append(1.0)
    return out


def _window_op(kw, digits, rounding):
    n = _int(_get(kw, "n", "size", "length", required=True), "n",
             1, MAX_SIGNAL_N)
    name = _get(kw, "name", "window", default="hann")
    w = _window(name, n, kw)
    return {"result": w, "window": name, "n": n,
            "periodic": kw.get("periodic", True),
            "sum": sum(w), "coherent_gain": sum(w) / n,
            "enbw_bins": n * sum(v * v for v in w) / sum(w) ** 2
            if sum(w) else None,
            "formatted": f"{name} window n={n}: "
                         + ", ".join(_f(v, digits, rounding)
                                     for v in w[:8])
                         + ("..." if n > 8 else "")}


def _apply_window(kw, digits, rounding):
    xs = _signal(_get(kw, "values", "x", required=True))
    name = _get(kw, "name", "window", default="hann")
    w = _window(name, len(xs), kw)
    out = [z * wi for z, wi in zip(xs, w)]
    return {"result": _maybe_real(out), "window": name, "n": len(xs),
            "formatted": f"{name}-windowed signal, n={len(xs)}"}


# ------------------------------------------------------------------ DFT/FFT
def _fft_radix2(a, inverse=False):
    n = len(a)
    a = list(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = 2 * math.pi / length * (1 if inverse else -1)
        wlen = complex(math.cos(ang), math.sin(ang))
        for i in range(0, n, length):
            w = 1 + 0j
            for k in range(length // 2):
                u, v = a[i + k], a[i + k + length // 2] * w
                a[i + k] = u + v
                a[i + k + length // 2] = u - v
                w *= wlen
        length *= 2
    if inverse:
        a = [z / n for z in a]
    return a


def _fft(a, inverse=False):
    """Any length: radix-2, else Bluestein chirp-z via radix-2."""
    n = len(a)
    if n == 1:
        return list(a)
    if n & (n - 1) == 0:
        return _fft_radix2(a, inverse)
    if inverse:
        return [z.conjugate() / n
                for z in _fft([z.conjugate() for z in a])]
    m = 1
    while m < 2 * n - 1:
        m *= 2
    chirp = [cmath.exp(-1j * math.pi * (k * k % (2 * n)) / n)
             for k in range(n)]
    fa = _fft_radix2([a[k] * chirp[k] for k in range(n)]
                     + [0j] * (m - n))
    fb = _fft_radix2([chirp[0].conjugate()]
                     + [chirp[k].conjugate() for k in range(1, n)]
                     + [0j] * (m - 2 * n + 1)
                     + [chirp[k].conjugate()
                        for k in range(n - 1, 0, -1)])
    conv = _fft_radix2([x * y for x, y in zip(fa, fb)], inverse=True)
    return [chirp[k] * conv[k] for k in range(n)]


def _dft(a, inverse=False):
    n = len(a)
    sign = 1 if inverse else -1
    out = []
    for k in range(n):
        s = sum(a[t] * cmath.exp(sign * 2j * math.pi * k * t / n)
                for t in range(n))
        out.append(s / n if inverse else s)
    return out


def _transform(op, kw, digits, rounding):
    xs = _signal(_get(kw, "values", "x", required=True))
    fs = num(_get(kw, "sample_rate", "fs", default=1.0), "sample_rate")
    if fs <= 0:
        raise StatsError("sample_rate must be > 0")
    inverse = op in ("idft", "ifft")
    if kw.get("window") and not inverse:
        w = _window(kw["window"], len(xs), kw)
        xs = [z * wi for z, wi in zip(xs, w)]
    n_fft = kw.get("n_fft")
    if n_fft is not None:
        n_fft = _int(n_fft, "n_fft", 1, MAX_FFT_N)
        xs = (xs + [0j] * n_fft)[:n_fft]
    n = len(xs)
    if op in ("dft", "idft"):
        if n > MAX_DFT_N:
            raise StatsError(f"dft capped at n<={MAX_DFT_N}; use fft")
        out, method = _dft(xs, inverse), "direct DFT O(n^2)"
    else:
        if n > MAX_FFT_N:
            raise StatsError(f"fft capped at n<={MAX_FFT_N}")
        out = _fft(xs, inverse)
        method = ("radix-2 FFT" if n & (n - 1) == 0
                  else "Bluestein chirp-z FFT")
    freqs = [(k if 2 * k < n else k - n) * fs / n for k in range(n)]
    if kw.get("shift"):
        half = (n + 1) // 2
        out = out[half:] + out[:half] if n % 2 == 0 else \
            out[(n // 2) + 1:] + out[:(n // 2) + 1]
        freqs = sorted(freqs)
    result = _maybe_real(out) if inverse else _complex_out(out)
    peak = max(range(n), key=lambda k: abs(out[k])) if not inverse \
        else None
    res = {"result": result, "n": n, "method": method,
           "frequencies": freqs, "sample_rate": fs,
           "formatted": f"{op} n={n} ({method})"}
    if peak is not None:
        res["peak"] = {"index": peak, "frequency": freqs[peak],
                       "magnitude": abs(out[peak])}
        res["formatted"] += (f"; peak {_f(abs(out[peak]), digits, rounding)}"
                             f" at {_f(freqs[peak], digits, rounding)} Hz")
    return res


# ----------------------------------------------------------------------- PSD
def _detrend(xs, mode):
    n = len(xs)
    if mode in (None, "none", False):
        return xs
    if mode == "constant":
        m = sum(xs) / n
        return [v - m for v in xs]
    if mode == "linear":
        mx, my = (n - 1) / 2, sum(xs) / n
        den = sum((i - mx) ** 2 for i in range(n))
        slope = sum((i - mx) * (xs[i] - my) for i in range(n)) / den \
            if den else 0.0
        return [xs[i] - (my + slope * (i - mx)) for i in range(n)]
    raise StatsError("detrend must be constant, linear or none")


def _periodogram(xs, fs, window_name, kw, detrend, scaling):
    n = len(xs)
    xs = _detrend(xs, detrend)
    w = _window(window_name, n, kw) if window_name else [1.0] * n
    spec = _fft([complex(v * wi, 0) for v, wi in zip(xs, w)])
    if scaling == "density":
        scale = fs * sum(wi * wi for wi in w)
    elif scaling == "spectrum":
        scale = sum(w) ** 2
    else:
        raise StatsError("scaling must be density or spectrum")
    half = n // 2 + 1
    psd = []
    for k in range(half):
        v = abs(spec[k]) ** 2 / scale
        if 0 < k < n / 2:
            v *= 2
        psd.append(v)
    return [k * fs / n for k in range(half)], psd


def _psd(op, kw, digits, rounding):
    xs = _real(_get(kw, "values", "x", required=True), min_n=2)
    fs = num(_get(kw, "sample_rate", "fs", default=1.0), "sample_rate")
    if fs <= 0:
        raise StatsError("sample_rate must be > 0")
    window_name = kw.get("window", "hann")
    detrend = kw.get("detrend", "constant")
    scaling = kw.get("scaling", "density")
    if op in ("psd", "periodogram"):
        freqs, psd = _periodogram(xs, fs, window_name, kw, detrend,
                                  scaling)
        segments = 1
    else:  # welch
        seg = _int(_get(kw, "segment_length", "nperseg",
                        default=min(256, len(xs))), "segment_length",
                   2, MAX_SIGNAL_N)
        if seg > len(xs):
            raise StatsError("segment_length must be <= len(values)")
        if kw.get("overlap_samples") is not None:
            overlap = _int(kw["overlap_samples"], "overlap_samples",
                           0, seg - 1)
        else:
            frac = num(kw.get("overlap", 0.5), "overlap")
            if not 0 <= frac <= 0.95:
                raise StatsError("overlap fraction must be in [0, 0.95] "
                                 "(or use overlap_samples)")
            overlap = int(round(frac * seg))
        step = seg - overlap
        starts = list(range(0, len(xs) - seg + 1, step))
        freqs, acc = None, None
        for s in starts:
            freqs, p = _periodogram(xs[s:s + seg], fs, window_name, kw,
                                    detrend, scaling)
            acc = p if acc is None else [a + b for a, b in zip(acc, p)]
        psd = [v / len(starts) for v in acc]
        segments = len(starts)
    peak = max(range(len(psd)), key=lambda k: psd[k])
    df = freqs[1] - freqs[0] if len(freqs) > 1 else fs
    total = sum(psd) * df if scaling == "density" else sum(psd)
    return {"result": psd, "frequencies": freqs, "psd": psd,
            "sample_rate": fs, "window": window_name,
            "detrend": detrend, "scaling": scaling,
            "segments": segments, "frequency_resolution": df,
            "total_power": total,
            "peak": {"index": peak, "frequency": freqs[peak],
                     "psd": psd[peak]},
            "method": "periodogram" if segments == 1
            else f"Welch average of {segments} segments",
            "formatted": f"{op} peak {_f(psd[peak], digits, rounding)}"
                         f" at {_f(freqs[peak], digits, rounding)} Hz; "
                         f"total power {_f(total, digits, rounding)}"}


# ------------------------------------------------------- convolution/corr.
def _convolve_full(a, b, method="auto"):
    if method not in ("auto", "direct", "fft"):
        raise StatsError("method must be auto, direct or fft")
    use_fft = method == "fft" or (
        method == "auto" and len(a) * len(b) > 65_536)
    if use_fft:
        size = 1
        while size < len(a) + len(b) - 1:
            size *= 2
        if size > 2 * MAX_FFT_N:
            raise StatsError("convolution size cap exceeded")
        fa = _fft_radix2(a + [0j] * (size - len(a)))
        fb = _fft_radix2(b + [0j] * (size - len(b)))
        return _fft_radix2([x * y for x, y in zip(fa, fb)],
                           inverse=True)[:len(a) + len(b) - 1], "fft"
    out = [0j] * (len(a) + len(b) - 1)
    for i, av in enumerate(a):
        if av:
            for j, bv in enumerate(b):
                out[i + j] += av * bv
    return out, "direct"


def _mode_slice(full, la, lb, mode):
    if mode == "full":
        return full
    if mode == "same":
        start = (lb - 1) // 2
        return full[start:start + la]
    if mode == "valid":
        if la < lb:
            raise StatsError("valid mode requires len(x) >= len(y)")
        return full[lb - 1:la]
    raise StatsError("mode must be full, same or valid")


def _convolution(kw, digits, rounding):
    a = _signal(_get(kw, "x", "a", "values", required=True), "x")
    b = _signal(_get(kw, "y", "b", "kernel", required=True), "y")
    mode = kw.get("mode", "full")
    full, method = _convolve_full(a, b, kw.get("method", "auto"))
    out = _mode_slice(full, len(a), len(b), mode)
    return {"result": _maybe_real(out), "mode": mode, "method": method,
            "n": len(out),
            "formatted": f"convolution ({mode}, {method}) n={len(out)}: "
                         + ", ".join(_f(z.real, digits, rounding)
                                     for z in out[:8])
                         + ("..." if len(out) > 8 else "")}


def _correlation(op, kw, digits, rounding):
    x = _signal(_get(kw, "x", "values", required=True), "x")
    y = x if op == "autocorrelation" else _signal(
        _get(kw, "y", required=True), "y")
    mode = kw.get("mode", "full")
    normalize = kw.get("normalize",
                       "coeff" if op == "autocorrelation" else "none")
    if normalize not in ("none", "biased", "unbiased", "coeff"):
        raise StatsError("normalize must be none, biased, unbiased "
                         "or coeff")
    # r[k] = sum_n x[n+k] conj(y[n])  ==  convolution(x, conj(reversed y))
    full, method = _convolve_full(
        x, [z.conjugate() for z in reversed(y)],
        kw.get("method", "auto"))
    lags = list(range(-(len(y) - 1), len(x)))
    if mode == "same":
        start = (len(y) - 1) // 2
        full, lags = full[start:start + len(x)], \
            lags[start:start + len(x)]
    elif mode == "valid":
        if len(x) < len(y):
            raise StatsError("valid mode requires len(x) >= len(y)")
        full = full[len(y) - 1:len(x)]
        lags = lags[len(y) - 1:len(x)]
    elif mode != "full":
        raise StatsError("mode must be full, same or valid")
    if normalize == "biased":
        full = [z / len(x) for z in full]
    elif normalize == "unbiased":
        full = [z / max(1, min(len(x), len(y)) - abs(k))
                if abs(k) < min(len(x), len(y)) else z
                for z, k in zip(full, lags)]
    elif normalize == "coeff":
        den = math.sqrt(sum(abs(z) ** 2 for z in x)
                        * sum(abs(z) ** 2 for z in y))
        if den == 0:
            raise StatsError("cannot normalize zero-energy signal")
        full = [z / den for z in full]
    peak = max(range(len(full)), key=lambda i: abs(full[i]))
    return {"result": _maybe_real(full), "lags": lags, "mode": mode,
            "normalize": normalize, "method": method,
            "definition": "r[k] = sum_n x[n+k]*conj(y[n])",
            "peak": {"lag": lags[peak],
                     "value": _maybe_real([full[peak]])[0]},
            "formatted": f"{op} ({mode}, normalize={normalize}) peak "
                         f"at lag {lags[peak]}"}


# ------------------------------------------------------------ smoothing/peaks
def _pad(xs, left, right, edge):
    if edge == "zero":
        return [0.0] * left + xs + [0.0] * right
    if edge == "nearest":
        return [xs[0]] * left + xs + [xs[-1]] * right
    if edge == "reflect":
        if len(xs) == 1:
            return [xs[0]] * (left + 1 + right)
        period = 2 * (len(xs) - 1)

        def at(i):
            i %= period
            return xs[i if i < len(xs) else period - i]
        return [at(i) for i in range(-left, len(xs) + right)]
    raise StatsError("edge must be reflect, nearest, zero or shrink")


def _savgol_coeffs(window, polyorder, deriv, offset):
    """Coeffs estimating deriv-th derivative at position `offset`
    (0-based inside window) from a least-squares polynomial fit."""
    m = window // 2
    ts = [i - m for i in range(window)]
    A = [[t ** p for p in range(polyorder + 1)] for t in ts]
    ata = [[sum(A[r][i] * A[r][j] for r in range(window))
            for j in range(polyorder + 1)]
           for i in range(polyorder + 1)]
    inv = _inverse(ata)
    if inv is None:
        raise StatsError("savitzky_golay design is singular")
    # value/deriv of fitted poly at t0 = offset-m
    t0 = offset - m
    g = []
    for p in range(polyorder + 1):
        if p < deriv:
            g.append(0.0)
        else:
            coef = math.factorial(p) / math.factorial(p - deriv)
            g.append(coef * t0 ** (p - deriv))
    # coeffs = g^T (A^T A)^-1 A^T
    tmp = [sum(g[i] * inv[i][j] for i in range(polyorder + 1))
           for j in range(polyorder + 1)]
    return [sum(tmp[j] * A[r][j] for j in range(polyorder + 1))
            for r in range(window)]


def _smoothing(kw, digits, rounding):
    xs = _real(_get(kw, "values", "x", required=True))
    method = kw.get("method", "moving_average")
    edge = kw.get("edge", "reflect")
    mode = kw.get("mode", "same")
    if mode not in ("same", "valid"):
        raise StatsError("mode must be same or valid")
    n = len(xs)
    if method == "exponential":
        alpha = num(kw.get("alpha", 0.3), "alpha")
        if not 0 < alpha <= 1:
            raise StatsError("alpha must be in (0, 1]")
        out, s = [], xs[0]
        for v in xs:
            s = alpha * v + (1 - alpha) * s if out else v
            out.append(s)
        return {"result": out, "method": method, "alpha": alpha,
                "formatted": f"exponential smoothing alpha={alpha}"}
    if method == "gaussian":
        sigma = num(kw.get("sigma", 1.0), "sigma")
        if sigma <= 0:
            raise StatsError("sigma must be > 0")
        window = kw.get("window")
        radius = _int(window, "window", 1, MAX_SIGNAL_N) // 2 \
            if window else max(1, math.ceil(4 * sigma))
        kernel = [math.exp(-0.5 * (i / sigma) ** 2)
                  for i in range(-radius, radius + 1)]
    elif method in ("moving_average", "median", "savitzky_golay"):
        window = _int(kw.get("window", 5), "window", 1, MAX_SIGNAL_N)
        if window > n and mode == "valid":
            raise StatsError("window must be <= len(values) for valid")
        if method == "savitzky_golay":
            if window % 2 == 0:
                raise StatsError("savitzky_golay window must be odd")
            if window > n:
                raise StatsError("savitzky_golay window must be "
                                 "<= len(values)")
            poly = _int(kw.get("polyorder", 2), "polyorder", 0, 10)
            deriv = _int(kw.get("deriv", 0), "deriv", 0, 10)
            if poly >= window:
                raise StatsError("polyorder must be < window")
            if deriv > poly:
                raise StatsError("deriv must be <= polyorder")
            m = window // 2
            out = []
            cache = {}
            for i in range(n):
                start = min(max(0, i - m), n - window)
                offset = i - start
                if offset not in cache:
                    cache[offset] = _savgol_coeffs(window, poly, deriv,
                                                   offset)
                out.append(sum(c * xs[start + j]
                               for j, c in enumerate(cache[offset])))
            if mode == "valid":
                out = out[m:n - m] if n > 2 * m else []
            return {"result": out, "method": method, "window": window,
                    "polyorder": poly, "deriv": deriv,
                    "formatted": f"savitzky_golay window={window} "
                                 f"polyorder={poly} deriv={deriv}"}
        kernel = [1.0] * window
        radius = window // 2
        if method == "median":
            left = window // 2
            right = window - 1 - left
            if mode == "valid":
                spans = [(i, i + window) for i in range(n - window + 1)]
                src = xs
            elif edge == "shrink":
                spans = [(max(0, i - left), min(n, i + right + 1))
                         for i in range(n)]
                src = xs
            else:
                src = _pad(xs, left, right, edge)
                spans = [(i, i + window) for i in range(n)]
            out = []
            for lo, hi in spans:
                s = sorted(src[lo:hi])
                mid = len(s) // 2
                out.append(s[mid] if len(s) % 2
                           else 0.5 * (s[mid - 1] + s[mid]))
            return {"result": out, "method": method, "window": window,
                    "formatted": f"median filter window={window}"}
    else:
        raise StatsError("method must be moving_average, gaussian, "
                         "exponential, median or savitzky_golay")
    total = sum(kernel)
    kernel = [k / total for k in kernel]
    window = len(kernel)
    left, right = window // 2, window - 1 - window // 2
    if mode == "valid":
        if window > n:
            raise StatsError("window must be <= len(values) for valid")
        out = [sum(kernel[j] * xs[i + j] for j in range(window))
               for i in range(n - window + 1)]
    elif edge == "shrink":
        out = []
        for i in range(n):
            lo, hi = max(0, i - left), min(n, i + right + 1)
            w = kernel[lo - (i - left):window - ((i + right + 1) - hi)]
            out.append(sum(a * b for a, b in zip(w, xs[lo:hi]))
                       / sum(w))
    else:
        padded = _pad(xs, left, right, edge)
        out = [sum(kernel[j] * padded[i + j] for j in range(window))
               for i in range(n)]
    return {"result": out, "method": method, "window": window,
            "edge": edge, "mode": mode,
            "formatted": f"{method} smoothing window={window}"}


def _peaks(kw, digits, rounding):
    xs = _real(_get(kw, "values", "x", required=True), min_n=1)
    n = len(xs)
    height = kw.get("height")
    if height is not None:
        height = num(height, "height")
    threshold = kw.get("threshold")
    if threshold is not None:
        threshold = num(threshold, "threshold")
        if threshold < 0:
            raise StatsError("threshold must be >= 0")
    min_prom = kw.get("prominence")
    if min_prom is not None:
        min_prom = num(min_prom, "prominence")
        if min_prom < 0:
            raise StatsError("prominence must be >= 0")
    distance = kw.get("distance")
    if distance is not None:
        distance = _int(distance, "distance", 1, MAX_SIGNAL_N)
    # candidate local maxima, plateau -> middle index
    cands = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        left_ok = i == 0 or xs[i - 1] < xs[i]
        right_ok = j == n - 1 or xs[j + 1] < xs[i]
        interior = 0 < i and j < n - 1
        if interior and left_ok and right_ok:
            cands.append(((i + j) // 2, i, j))
        i = j + 1

    def prominence(idx, lo_edge, hi_edge):
        peak = xs[idx]
        left_min, k = peak, lo_edge - 1
        while k >= 0 and xs[k] <= peak:
            left_min = min(left_min, xs[k])
            k -= 1
        right_min, k = peak, hi_edge + 1
        while k < n and xs[k] <= peak:
            right_min = min(right_min, xs[k])
            k += 1
        base = max(left_min, right_min)
        return peak - base, base

    peaks = []
    for idx, lo_e, hi_e in cands:
        prom, base = prominence(idx, lo_e, hi_e)
        if height is not None and xs[idx] < height:
            continue
        if min_prom is not None and prom < min_prom:
            continue
        if threshold is not None:
            drops = [xs[idx] - xs[lo_e - 1], xs[idx] - xs[hi_e + 1]]
            if min(drops) < threshold:
                continue
        # width at half prominence (linear interpolation)
        level = xs[idx] - 0.5 * prom
        li = idx
        while li > 0 and xs[li] > level:
            li -= 1
        ri = idx
        while ri < n - 1 and xs[ri] > level:
            ri += 1

        def interp(a, b):
            if xs[a] == xs[b]:
                return float(b)
            return a + (level - xs[a]) / (xs[b] - xs[a]) * (b - a)
        left_x = interp(li, li + 1) if xs[li] <= level < xs[idx] \
            else float(idx)
        right_x = interp(ri, ri - 1) if xs[ri] <= level < xs[idx] \
            else float(idx)
        peaks.append({"index": idx, "value": xs[idx],
                      "prominence": prom, "base": base,
                      "width": max(0.0, right_x - left_x),
                      "left_base_index": lo_e, "right_base_index": hi_e})
    if distance is not None and peaks:
        kept = []
        for p in sorted(peaks, key=lambda p: -p["value"]):
            if all(abs(p["index"] - q["index"]) >= distance
                   for q in kept):
                kept.append(p)
        peaks = sorted(kept, key=lambda p: p["index"])
    return {"result": [p["index"] for p in peaks], "peaks": peaks,
            "indices": [p["index"] for p in peaks],
            "values": [p["value"] for p in peaks],
            "prominences": [p["prominence"] for p in peaks],
            "widths": [p["width"] for p in peaks], "count": len(peaks),
            "formatted": f"{len(peaks)} peak(s) at indices "
                         f"{[p['index'] for p in peaks]}"}


# ----------------------------------------------------------------------- FIR
def _fir(op, kw, digits, rounding):
    kind = op.replace("fir_", "") if op != "fir_design" \
        else kw.get("name", "lowpass")
    if kind not in ("lowpass", "highpass", "bandpass", "bandstop"):
        raise StatsError("fir kind must be lowpass, highpass, "
                         "bandpass or bandstop")
    num_taps = _int(kw.get("num_taps", 31), "num_taps", 1, 4097)
    fs = kw.get("sample_rate", kw.get("fs"))
    fs = num(fs, "sample_rate") if fs is not None else None
    if fs is not None and fs <= 0:
        raise StatsError("sample_rate must be > 0")
    cutoff = _get(kw, "cutoff", required=True)
    if isinstance(cutoff, list):
        if len(cutoff) != 2:
            raise StatsError("cutoff list must be [low, high]")
        cuts = [num(c, "cutoff") for c in cutoff]
    else:
        cuts = [num(cutoff, "cutoff")]
    if kind in ("bandpass", "bandstop") and len(cuts) != 2:
        raise StatsError(f"{kind} cutoff must be [low, high]")
    if kind in ("lowpass", "highpass") and len(cuts) != 1:
        raise StatsError(f"{kind} cutoff must be a single number")
    # normalized to Nyquist: with sample_rate cutoff is Hz, else 0..1
    norm = [c / (fs / 2) if fs else c for c in cuts]
    if any(not 0 < c < 1 for c in norm) or \
            (len(norm) == 2 and norm[0] >= norm[1]):
        raise StatsError("cutoff must be in (0, Nyquist)"
                         + (" and low < high" if len(norm) == 2 else "")
                         + ("; without sample_rate, normalized 0..1"
                            if not fs else ""))
    if kind in ("highpass", "bandstop") and num_taps % 2 == 0:
        raise StatsError(f"{kind} with even num_taps has zero gain at "
                         "Nyquist; use odd num_taps")

    def lowpass_taps(fc):
        # fc normalized to Nyquist; ideal sinc, DC gain 1 before window
        m = (num_taps - 1) / 2
        return [fc if i == m else
                math.sin(math.pi * fc * (i - m)) / (math.pi * (i - m))
                for i in range(num_taps)]

    if kind == "lowpass":
        taps = lowpass_taps(norm[0])
    elif kind == "highpass":
        lp = lowpass_taps(norm[0])
        taps = [(1.0 if i == (num_taps - 1) / 2 else 0.0) - v
                for i, v in enumerate(lp)]
    elif kind == "bandpass":
        lo, hi = lowpass_taps(norm[0]), lowpass_taps(norm[1])
        taps = [h - l for l, h in zip(lo, hi)]
    else:
        lo, hi = lowpass_taps(norm[0]), lowpass_taps(norm[1])
        taps = [(1.0 if i == (num_taps - 1) / 2 else 0.0) - (h - l)
                for i, (l, h) in enumerate(zip(lo, hi))]
    w = _window(kw.get("window", "hamming"), num_taps,
                {**kw, "periodic": False})
    taps = [t * wi for t, wi in zip(taps, w)]

    def gain_at(f_norm):
        return abs(sum(t * cmath.exp(-1j * math.pi * f_norm * i)
                       for i, t in enumerate(taps)))
    # normalize passband gain to 1 at reference frequency
    ref = {"lowpass": 0.0, "highpass": 1.0,
           "bandpass": sum(norm) / 2, "bandstop": 0.0}[kind]
    g = gain_at(ref)
    if g > 0:
        taps = [t / g for t in taps]
    return {"result": taps, "taps": taps, "kind": kind,
            "num_taps": num_taps, "cutoff": cutoff,
            "normalized_cutoff": norm, "sample_rate": fs,
            "window": kw.get("window", "hamming"),
            "dc_gain": sum(taps), "nyquist_gain": gain_at(1.0),
            "method": "windowed-sinc FIR, passband gain normalized",
            "formatted": f"FIR {kind} {num_taps} taps cutoff={cutoff}"
                         + (f" Hz @ fs={fs}" if fs else " (normalized)")}


def _fir_filter(kw, digits, rounding):
    xs = _signal(_get(kw, "values", "x", required=True), "values")
    taps = _signal(_get(kw, "taps", "coefficients", "kernel",
                        required=True), "taps")
    mode = kw.get("mode", "same")
    full, method = _convolve_full(xs, taps, kw.get("method", "auto"))
    out = _mode_slice(full, len(xs), len(taps), mode)
    return {"result": _maybe_real(out), "mode": mode, "method": method,
            "formatted": f"FIR filtered signal ({mode}) n={len(out)}"}


def _freq_response(kw, digits, rounding):
    taps = _signal(_get(kw, "taps", "coefficients", required=True),
                   "taps")
    fs = kw.get("sample_rate", kw.get("fs"))
    fs = num(fs, "sample_rate") if fs is not None else None
    if kw.get("normalized_frequencies") is not None:
        nf = _vec(kw["normalized_frequencies"],
                  "normalized_frequencies", 1, MAX_SIGNAL_N)
        freqs = [f * fs / 2 if fs else f for f in nf]
    elif kw.get("frequencies") is not None:
        freqs = _vec(kw["frequencies"], "frequencies", 1, MAX_SIGNAL_N)
        if not fs:
            raise StatsError("frequencies in Hz require sample_rate; "
                             "or use normalized_frequencies (0..1 of "
                             "Nyquist)")
        nf = [f / (fs / 2) for f in freqs]
    else:
        count = _int(kw.get("n", 33), "n", 2, MAX_SIGNAL_N)
        nf = [i / (count - 1) for i in range(count)]
        freqs = [f * fs / 2 if fs else f for f in nf]
    if any(not 0 <= f <= 1 for f in nf):
        raise StatsError("frequencies must be within [0, Nyquist]")
    resp = [sum(t * cmath.exp(-1j * math.pi * f * i)
                for i, t in enumerate(taps)) for f in nf]
    mags = [abs(r) for r in resp]
    return {"result": mags, "frequencies": freqs,
            "normalized_frequencies": nf, "magnitude": mags,
            "magnitude_db": [20 * math.log10(m) if m > 0 else None
                             for m in mags],
            "phase": [cmath.phase(r) for r in resp],
            "response": _complex_out(resp),
            "formatted": "frequency response at "
                         f"{len(freqs)} frequencies; DC gain "
                         f"{_f(mags[0], digits, rounding)}"}


# -------------------------------------------------------------- optimization
def _opt_result(obj, x, fx, method, iterations, converged, message,
                digits, rounding, extra=None):
    sign = obj.sign
    value = sign * fx
    grad = None
    try:
        grad = [sign * g for g in obj.gradient(x, fx)]
    except StatsError:
        pass
    # projected gradient norm (stationarity under bounds)
    pg = None
    if grad is not None:
        pg = math.sqrt(sum(
            (x[i] - _clip([x[i] - sign * grad[i]], [obj.bounds[i]])[0])
            ** 2 for i in range(obj.dim)))
    active = [i for i, (lo, hi) in enumerate(obj.bounds)
              if (lo is not None and abs(x[i] - lo) < 1e-9)
              or (hi is not None and abs(x[i] - hi) < 1e-9)]
    res = {"result": x, "x": x, "value": value, "fun": value,
           "variables": obj.names, "method": method,
           "converged": converged, "message": message,
           "iterations": iterations, "evaluations": obj.evaluations,
           "failed_evaluations": obj.failures,
           "gradient": grad,
           "gradient_norm": math.sqrt(sum(g * g for g in grad))
           if grad is not None else None,
           "projected_gradient_norm": pg,
           "active_bounds": active, "bounds": [list(b) for b in
                                               obj.bounds],
           "diagnostics": {
               "converged": converged, "iterations": iterations,
               "evaluations": obj.evaluations,
               "failed_evaluations": obj.failures,
               "projected_gradient_norm": pg,
               "active_bounds": active, "message": message},
           "formatted": f"{method}: f({', '.join(_f(v, digits, rounding) for v in x)})"
                        f" = {_f(value, digits, rounding)}"
                        f" ({'converged' if converged else 'not converged'},"
                        f" {iterations} iterations,"
                        f" {obj.evaluations} evaluations)"}
    if extra:
        res.update(extra)
        res["diagnostics"].update(extra)
    return res


def _nelder_mead(obj, kw, digits, rounding):
    tol, max_iter = _tol_iter(kw)
    x0, n = obj.x0, obj.dim
    step = kw.get("step", kw.get("steps"))
    if step is None:
        steps = [0.05 * max(1.0, abs(v)) for v in x0]
    elif isinstance(step, list):
        steps = _vec(step, "step", n, n)
    else:
        steps = [num(step, "step")] * n
    if any(s == 0 for s in steps):
        raise StatsError("step must be nonzero")
    simplex = [list(x0)]
    for i in range(n):
        p = list(x0)
        p[i] += steps[i]
        p = _clip(p, obj.bounds)
        if p[i] == x0[i]:  # clipped at bound: step inward
            p[i] = x0[i] - steps[i]
            p = _clip(p, obj.bounds)
        if p[i] == x0[i]:
            raise StatsError("initial point pinned by equal bounds; "
                             "fix that variable instead")
        simplex.append(p)
    vals = [obj(p) for p in simplex]
    if not math.isfinite(vals[0]):
        raise StatsError("objective is not finite at initial point")
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        size = max(math.dist(simplex[0], simplex[i])
                   for i in range(1, n + 1))
        spread = max(abs(v - vals[0]) for v in vals[1:]
                     if math.isfinite(v)) if any(
                         math.isfinite(v) for v in vals[1:]) else math.inf
        if size < tol and spread < tol * max(1.0, abs(vals[0])):
            converged = True
            break
        centroid = [sum(simplex[i][j] for i in range(n)) / n
                    for j in range(n)]
        worst = simplex[-1]

        def point(coef):
            return _clip([centroid[j] + coef * (centroid[j] - worst[j])
                          for j in range(n)], obj.bounds)
        xr, fr = point(alpha), None
        fr = obj(xr)
        if fr < vals[0]:
            xe = point(gamma)
            fe = obj(xe)
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = point(rho if fr < vals[-1] else -rho)
            fc = obj(xc)
            if fc < min(fr, vals[-1]):
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = _clip(
                        [simplex[0][j] + sigma
                         * (simplex[i][j] - simplex[0][j])
                         for j in range(n)], obj.bounds)
                    vals[i] = obj(simplex[i])
    else:
        it = max_iter
    best = min(range(n + 1), key=lambda i: vals[i])
    return _opt_result(obj, simplex[best], vals[best], "Nelder-Mead",
                       it, converged,
                       "simplex size and value spread below tol"
                       if converged else "max_iter reached",
                       digits, rounding,
                       {"simplex_size": max(
                           math.dist(simplex[best], p) for p in simplex)})


def _line_search(obj, x, fx, d, g):
    """Armijo backtracking along projection arc. Returns (x, f, t)."""
    t = 1.0
    for _ in range(60):
        xn = _clip([x[i] + t * d[i] for i in range(obj.dim)],
                   obj.bounds)
        step = [xn[i] - x[i] for i in range(obj.dim)]
        if all(s == 0 for s in step):
            return x, fx, 0.0
        fn = obj(xn)
        if math.isfinite(fn) and fn <= fx + 1e-4 * sum(
                g[i] * step[i] for i in range(obj.dim)):
            return xn, fn, t
        t *= 0.5
    return x, fx, 0.0


def _gradient_method(obj, kw, digits, rounding, method):
    tol, max_iter = _tol_iter(kw)
    x, fx = list(obj.x0), obj(obj.x0)
    if not math.isfinite(fx):
        raise StatsError("objective is not finite at initial point")
    g = obj.gradient(x, fx)
    n = obj.dim
    hinv = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    d_prev, g_prev, step_prev = None, None, None
    converged, it, message = False, 0, "max_iter reached"
    for it in range(1, max_iter + 1):
        # projected-gradient stationarity
        proj = _clip([x[i] - g[i] for i in range(n)], obj.bounds)
        pg = math.dist(x, proj)
        if pg < tol:
            converged, message = True, \
                "projected gradient norm below tol"
            break
        if method == "bfgs":
            d = [-sum(hinv[i][j] * g[j] for j in range(n))
                 for i in range(n)]
        elif method == "conjugate_gradient" and d_prev is not None:
            beta = max(0.0, sum(g[i] * (g[i] - g_prev[i])
                                for i in range(n))
                       / max(1e-300, sum(v * v for v in g_prev)))
            if it % (n + 1) == 0:
                beta = 0.0
            d = [-g[i] + beta * d_prev[i] for i in range(n)]
        elif method == "gradient_descent" and step_prev is not None \
                and g_prev is not None:
            # Barzilai-Borwein step from previous move
            s = step_prev
            yv = [g[i] - g_prev[i] for i in range(n)]
            sy = sum(s[i] * yv[i] for i in range(n))
            alpha = sum(v * v for v in s) / sy if sy > 1e-16 else 1.0
            alpha = min(max(alpha, 1e-8), 1e8)
            d = [-alpha * g[i] for i in range(n)]
        else:
            lr = num(kw.get("learning_rate", 1.0), "learning_rate")
            if lr <= 0:
                raise StatsError("learning_rate must be > 0")
            d = [-lr * g[i] for i in range(n)]
        if sum(d[i] * g[i] for i in range(n)) >= 0:
            d = [-g[i] for i in range(n)]
            hinv = [[1.0 if i == j else 0.0 for j in range(n)]
                    for i in range(n)]
        xn, fn, t = _line_search(obj, x, fx, d, g)
        if t == 0.0:
            message = "line search failed to improve"
            break
        gn = obj.gradient(xn, fn)
        s = [xn[i] - x[i] for i in range(n)]
        yv = [gn[i] - g[i] for i in range(n)]
        if method == "bfgs":
            sy = sum(s[i] * yv[i] for i in range(n))
            if sy > 1e-12:
                hy = [sum(hinv[i][j] * yv[j] for j in range(n))
                      for i in range(n)]
                yhy = sum(yv[i] * hy[i] for i in range(n))
                for i in range(n):
                    for j in range(n):
                        hinv[i][j] += ((sy + yhy) * s[i] * s[j]
                                       / (sy * sy)
                                       - (hy[i] * s[j] + s[i] * hy[j])
                                       / sy)
        d_prev, g_prev, step_prev = d, g, s
        if math.dist(x, xn) < tol and abs(fx - fn) < tol:
            x, fx, g = xn, fn, gn
            converged, message = True, "step and value change below tol"
            break
        x, fx, g = xn, fn, gn
    names = {"bfgs": "projected BFGS",
             "gradient_descent": "gradient descent (BB + Armijo)",
             "conjugate_gradient": "conjugate gradient (PR+)"}
    return _opt_result(obj, x, fx, names[method], it, converged,
                       message, digits, rounding)


def _bounded_1d(obj, kw, digits, rounding):
    tol, max_iter = _tol_iter(kw)
    lo, hi = obj.bounds[0]
    if lo is None or hi is None:
        raise StatsError("minimize_bounded requires finite bounds")
    if lo == hi:
        return _opt_result(obj, [lo], obj([lo]),
                           "bounded (degenerate interval)", 0, True,
                           "lo == hi", digits, rounding)
    invphi = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - invphi * (b - a), a + invphi * (b - a)
    fc, fd = obj([c]), obj([d])
    it = 0
    while b - a > tol * max(1.0, abs(a), abs(b)) and it < max_iter:
        it += 1
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - invphi * (b - a)
            fc = obj([c])
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = obj([d])
    x = [(a + b) / 2]
    return _opt_result(obj, x, obj(x), "bounded golden-section", it,
                       b - a <= tol * max(1.0, abs(a), abs(b)),
                       "interval width below tol", digits, rounding,
                       {"interval": [a, b]})


def _minimize(op, kw, digits, rounding):
    maximize = bool(kw.get("maximize", False)) or op == "maximize"
    if kw.get("sense") is not None:
        if kw["sense"] not in ("minimize", "maximize"):
            raise StatsError("sense must be minimize or maximize")
        maximize = kw["sense"] == "maximize"
    obj = _Objective(kw, sign=-1.0 if maximize else 1.0)
    method = kw.get("method")
    if op == "nelder_mead":
        method = method or "nelder_mead"
    elif op == "minimize_bounded":
        method = method or "bounded"
    elif op in ("gradient_descent", "conjugate_gradient", "bfgs"):
        method = method or op
    else:
        method = method or "bfgs"
    if method == "nelder_mead":
        return _nelder_mead(obj, kw, digits, rounding)
    if method == "bounded":
        if obj.dim == 1:
            return _bounded_1d(obj, kw, digits, rounding)
        return _nelder_mead(obj, kw, digits, rounding)
    if method in ("bfgs", "gradient_descent", "conjugate_gradient"):
        return _gradient_method(obj, kw, digits, rounding, method)
    raise StatsError("method must be nelder_mead, bfgs, "
                     "gradient_descent, conjugate_gradient or bounded")


def _nls(kw, digits, rounding):
    tol, max_iter = _tol_iter(kw)
    initial = _get(kw, "initial", "x0", "params", required=True)
    if isinstance(initial, (int, float)) \
            and not isinstance(initial, bool):
        initial = [initial]
    p = _vec(initial, "initial", 1, MAX_DIM)
    dim = len(p)
    names = kw.get("parameter_names")
    if names is not None:
        if not isinstance(names, list) or len(names) != dim or \
                not all(isinstance(s, str) and s.isidentifier()
                        for s in names) or len(set(names)) != dim:
            raise StatsError("parameter_names must be dim unique "
                             "identifiers")
    residual_exprs = kw.get("residual_expressions")
    evaluations = [0]
    max_eval = _int(kw.get("max_evaluations", 20_000),
                    "max_evaluations", 1, MAX_EVALUATIONS)
    if residual_exprs is not None:
        if not isinstance(residual_exprs, list) \
                or not 1 <= len(residual_exprs) <= MAX_POINTS:
            raise StatsError("residual_expressions must be a list of "
                             f"1..{MAX_POINTS} expressions")
        names = names or [f"p{i}" for i in range(dim)]
        exprs = [_Expr(e, names) for e in residual_exprs]
        xs = ys = None
        weights = [1.0] * len(exprs)
        if kw.get("weights") is not None:
            weights = _vec(kw["weights"], "weights", len(exprs),
                           len(exprs))
        m = len(exprs)

        def residuals(params):
            evaluations[0] += 1
            if evaluations[0] > max_eval:
                raise StatsError("evaluation cap exceeded")
            env = dict(zip(names, params))
            return [w * e(env) for w, e in zip(weights, exprs)]
    else:
        expression = _get(kw, "expression", "expr", required=True)
        xs = _vec(_get(kw, "x", required=True), "x", 1, MAX_POINTS)
        ys = _vec(_get(kw, "y", required=True), "y", 1, MAX_POINTS)
        if len(xs) != len(ys):
            raise StatsError("x and y must have equal length")
        if names is None:
            probe_names = [f"p{i}" for i in range(dim)] + \
                ["a", "b", "c", "d"][:dim]
            probe = _Expr(expression, ["x"] + probe_names)
            used = probe.used - {"x"} - set(core._CONSTS) \
                - set(core._FUNCS)
            names = ["a", "b", "c", "d"][:dim] \
                if used and used <= set(["a", "b", "c", "d"][:dim]) \
                else [f"p{i}" for i in range(dim)]
        model = _Expr(expression, ["x"] + names)
        m = len(xs)
        if kw.get("sigma") is not None:
            sig = kw["sigma"]
            sig = [num(sig, "sigma")] * m if isinstance(
                sig, (int, float)) else _vec(sig, "sigma", m, m)
            if any(s <= 0 for s in sig):
                raise StatsError("sigma must be > 0")
            weights = [1.0 / s for s in sig]
        elif kw.get("weights") is not None:
            weights = _vec(kw["weights"], "weights", m, m)
        else:
            weights = [1.0] * m

        def residuals(params):
            evaluations[0] += 1
            if evaluations[0] > max_eval:
                raise StatsError("evaluation cap exceeded")
            env = dict(zip(names, params))
            out = []
            for xi, yi, w in zip(xs, ys, weights):
                env["x"] = xi
                out.append(w * (model(env) - yi))
            return out
    bounds = _bounds(kw.get("bounds"), dim)
    p = _clip(p, bounds)
    try:
        r = residuals(p)
    except StatsError as e:
        raise StatsError(f"model not evaluable at initial params: {e}")
    cost = sum(v * v for v in r)
    lam, converged, message, it = 1e-3, False, "max_iter reached", 0
    jac = None
    for it in range(1, max_iter + 1):
        jac = []
        for j in range(dim):
            h = 6e-6 * max(1.0, abs(p[j]))
            pp, pm = list(p), list(p)
            pp[j] = min(p[j] + h, bounds[j][1]) \
                if bounds[j][1] is not None else p[j] + h
            pm[j] = max(p[j] - h, bounds[j][0]) \
                if bounds[j][0] is not None else p[j] - h
            if pp[j] == pm[j]:
                jac.append([0.0] * m)
                continue
            try:
                rp = residuals(pp) if pp[j] > p[j] else r
                rm = residuals(pm) if pm[j] < p[j] else r
            except StatsError:
                jac.append([0.0] * m)
                continue
            jac.append([(rp[i] - rm[i]) / (pp[j] - pm[j])
                        for i in range(m)])
        jtj = [[sum(jac[a][i] * jac[b][i] for i in range(m))
                for b in range(dim)] for a in range(dim)]
        jtr = [sum(jac[a][i] * r[i] for i in range(m))
               for a in range(dim)]
        if max(abs(v) for v in jtr) < tol * max(1.0, cost):
            converged, message = True, "gradient J^T r below tol"
            break
        accepted = False
        for _ in range(50):
            damped = [[jtj[a][b] + (lam * max(jtj[a][a], 1e-12)
                                     if a == b else 0.0)
                       for b in range(dim)] for a in range(dim)]
            delta = _solve(damped, [-v for v in jtr])
            if delta is None:
                lam *= 10
                continue
            trial = _clip([p[i] + delta[i] for i in range(dim)],
                          bounds)
            if trial == p:
                break
            try:
                rt = residuals(trial)
                ct = sum(v * v for v in rt)
            except StatsError:
                ct = math.inf
            if math.isfinite(ct) and ct < cost:
                rel = (cost - ct) / max(cost, 1e-300)
                p, r, cost = trial, rt, ct
                lam = max(lam / 10, 1e-12)
                accepted = True
                if rel < tol:
                    converged, message = True, \
                        "relative cost reduction below tol"
                break
            lam *= 10
            if lam > 1e13:
                break
        if converged:
            break
        if not accepted:
            message = "no improving step found (damping exhausted)"
            break
    # diagnostics at solution
    dof = m - dim
    rmse = math.sqrt(cost / m)
    cov = std_err = cond = None
    if jac is not None:
        jtj = [[sum(jac[a][i] * jac[b][i] for i in range(m))
                for b in range(dim)] for a in range(dim)]
        eig = _sym_eigenvalues(jtj)
        if eig and eig[-1] > 0:
            cond = math.sqrt(eig[0] / eig[-1])
        inv = _inverse(jtj)
        if inv is not None and dof > 0:
            s2 = cost / dof
            cov = [[inv[a][b] * s2 for b in range(dim)]
                   for a in range(dim)]
            std_err = [math.sqrt(cov[i][i]) if cov[i][i] >= 0
                       else None for i in range(dim)]
    res = {"result": p, "params": p, "parameter_names": names,
           "method": "Levenberg-Marquardt", "converged": converged,
           "message": message, "iterations": it,
           "evaluations": evaluations[0], "residuals": r,
           "sum_squared_residuals": cost, "rmse": rmse,
           "degrees_of_freedom": dof, "covariance": cov,
           "parameter_std_errors": std_err,
           "jacobian_condition_number": cond,
           "diagnostics": {"converged": converged, "iterations": it,
                           "evaluations": evaluations[0],
                           "rmse": rmse, "degrees_of_freedom": dof,
                           "jacobian_condition_number": cond,
                           "message": message},
           "formatted": "curve fit "
                        + ", ".join(f"{n}={_f(v, digits, rounding)}"
                                    for n, v in zip(names, p))
                        + f"; rmse={_f(rmse, digits, rounding)}"}
    if ys is not None:
        mean_y = sum(ys) / m
        ss_tot = sum((v - mean_y) ** 2 for v in ys)
        # unweighted SSR for R^2
        ss_res = sum((r[i] / weights[i]) ** 2 if weights[i] else 0.0
                     for i in range(m))
        res["r_squared"] = 1 - ss_res / ss_tot if ss_tot > 0 else None
        res["predicted"] = [ys[i] + (r[i] / weights[i]
                                     if weights[i] else 0.0)
                            for i in range(m)]
    return res


def _diagnostics(op, kw, digits, rounding):
    obj = _Objective(kw)
    x = obj.x0
    fx = obj(x)
    if not math.isfinite(fx):
        raise StatsError("objective is not finite at point")
    g = obj.gradient(x, fx)
    res = {"result": fx, "value": fx, "x": x, "variables": obj.names,
           "gradient": g,
           "gradient_norm": math.sqrt(sum(v * v for v in g)),
           "evaluations": obj.evaluations,
           "formatted": f"f={_f(fx, digits, rounding)}, gradient="
                        + ", ".join(_f(v, digits, rounding) for v in g)}
    if op in ("hessian", "diagnostics"):
        n = obj.dim
        hess = [[0.0] * n for _ in range(n)]
        steps = [1e-4 * max(1.0, abs(v)) for v in x]
        for i in range(n):
            for j in range(i, n):
                def at(di, dj):
                    p = list(x)
                    p[i] += di
                    p[j] += dj
                    return obj(p)
                if i == j:
                    v = (at(steps[i], 0) - 2 * fx
                         + at(-steps[i], 0)) / steps[i] ** 2
                else:
                    v = (at(steps[i], steps[j]) - at(steps[i], -steps[j])
                         - at(-steps[i], steps[j])
                         + at(-steps[i], -steps[j])) \
                        / (4 * steps[i] * steps[j])
                hess[i][j] = hess[j][i] = v
        eig = _sym_eigenvalues(hess)
        if all(v > 1e-9 for v in eig):
            curvature = "positive_definite (local minimum if stationary)"
        elif all(v < -1e-9 for v in eig):
            curvature = "negative_definite (local maximum if stationary)"
        elif any(v > 1e-9 for v in eig) and any(v < -1e-9 for v in eig):
            curvature = "indefinite (saddle if stationary)"
        else:
            curvature = "semidefinite/degenerate"
        res.update({"hessian": hess, "hessian_eigenvalues": eig,
                    "curvature": curvature,
                    "stationary": res["gradient_norm"] < 1e-6,
                    "condition_number": (max(abs(v) for v in eig)
                                         / min(abs(v) for v in eig)
                                         if eig and min(
                                             abs(v) for v in eig) > 0
                                         else None)})
        res["formatted"] += f"; curvature {curvature}"
    res["diagnostics"] = {k: res[k] for k in
                          ("gradient_norm", "evaluations")
                          if k in res}
    if "curvature" in res:
        res["diagnostics"].update(
            {"curvature": res["curvature"],
             "stationary": res["stationary"],
             "hessian_eigenvalues": res["hessian_eigenvalues"]})
    return res


# ------------------------------------------------------------------------ LP
def _lp(kw, digits, rounding):
    sense = kw.get("sense", "maximize" if kw.get("maximize")
                   else "minimize")
    if sense not in ("minimize", "maximize"):
        raise StatsError("sense must be minimize or maximize")
    c = _vec(_get(kw, "c", "objective", required=True), "c", 1,
             MAX_LP_VARS)
    n = len(c)
    rows = []  # (coeffs, sense, rhs) sense in <=, >=, =
    for A_name, b_name, s in (("A_ub", "b_ub", "<="),
                              ("A_eq", "b_eq", "=")):
        if kw.get(A_name) is not None:
            A = _matrix(kw[A_name], A_name)
            if any(len(r) != n for r in A):
                raise StatsError(f"{A_name} rows must have {n} entries")
            b = _vec(_get(kw, b_name, required=True), b_name,
                     len(A), len(A))
            rows += [(A[i], s, b[i]) for i in range(len(A))]
    if kw.get("constraints") is not None:
        cons = kw["constraints"]
        if not isinstance(cons, list) \
                or len(cons) > MAX_LP_CONSTRAINTS:
            raise StatsError("constraints must be a list of "
                             f"<= {MAX_LP_CONSTRAINTS} objects")
        for i, con in enumerate(cons):
            if not isinstance(con, dict) or set(con) - {
                    "coefficients", "sense", "rhs"}:
                raise StatsError(f"constraints[{i}] must be "
                                 "{coefficients, sense, rhs}")
            coef = _vec(con.get("coefficients"),
                        f"constraints[{i}].coefficients", n, n)
            s = con.get("sense", "<=")
            s = {"<=": "<=", ">=": ">=", "=": "=", "==": "=",
                 "le": "<=", "ge": ">=", "eq": "="}.get(s)
            if s is None:
                raise StatsError(f"constraints[{i}].sense must be "
                                 "<=, >= or =")
            rows.append((coef, s, num(con.get("rhs"),
                                      f"constraints[{i}].rhs")))
    if len(rows) > MAX_LP_CONSTRAINTS:
        raise StatsError(f"too many constraints (cap "
                         f"{MAX_LP_CONSTRAINTS})")
    bounds = _bounds(kw.get("bounds"), n, default=(0.0, None))
    # substitute x_j: offset + sum coef * z_k, z >= 0
    offset = [0.0] * n
    mapping = []  # per original var: [(z_index, coef)]
    extra_rows = []
    nz = 0
    for j, (lo, hi) in enumerate(bounds):
        if lo is not None and hi is not None and lo == hi:
            offset[j] = lo
            mapping.append([])
        elif lo is not None:
            offset[j] = lo
            mapping.append([(nz, 1.0)])
            nz += 1
            if hi is not None:
                row = [0.0] * (nz)  # padded later
                extra_rows.append((nz - 1, hi - lo))
        elif hi is not None:
            offset[j] = hi
            mapping.append([(nz, -1.0)])
            nz += 1
        else:
            mapping.append([(nz, 1.0), (nz + 1, -1.0)])
            nz += 2
    if nz > 2 * MAX_LP_VARS:
        raise StatsError("LP size cap exceeded after bound substitution")

    def expand(coef):
        out = [0.0] * nz
        const = 0.0
        for j, cj in enumerate(coef):
            const += cj * offset[j]
            for zi, k in mapping[j]:
                out[zi] += cj * k
        return out, const
    sign = 1.0 if sense == "minimize" else -1.0
    cz, c_const = expand([sign * v for v in c])
    std_rows = []
    for coef, s, rhs in rows:
        a, const = expand(coef)
        std_rows.append([a, s, rhs - const])
    for zi, cap in extra_rows:
        a = [0.0] * nz
        a[zi] = 1.0
        std_rows.append([a, "<=", cap])
    # standard form: A z = b, b >= 0, slack/surplus/artificial columns
    A, b, basis, artificial = [], [], [], set()
    ncol = nz
    slack_col = []
    for a, s, rhs in std_rows:
        if rhs < 0:
            a, rhs = [-v for v in a], -rhs
            s = {"<=": ">=", ">=": "<=", "=": "="}[s]
        A.append(list(a))
        b.append(rhs)
        slack_col.append((s, ncol))
        ncol += 1 if s in ("<=", ">=") else 0
        if s in (">=", "="):
            artificial.add(ncol)
            basis.append(ncol)
            ncol += 1
        else:
            basis.append(slack_col[-1][1])
    m = len(A)
    for i, (s, sc) in enumerate(slack_col):
        A[i] += [0.0] * (ncol - len(A[i]))
        if s == "<=":
            A[i][sc] = 1.0
        elif s == ">=":
            A[i][sc] = -1.0
            A[i][basis[i]] = 1.0  # artificial
        else:
            A[i][basis[i]] = 1.0  # artificial
    iterations = [0]

    def simplex(cost, allowed):
        """Revised simplex, Bland. Returns status string."""
        nonlocal basis, A, b
        while True:
            iterations[0] += 1
            if iterations[0] > MAX_ITER:
                raise StatsError("simplex iteration cap exceeded")
            if not basis:
                # no constraints: optimal iff no negative reduced cost
                entering = next((j for j in range(ncol)
                                 if j in allowed and cost[j] < -1e-9),
                                None)
                return "unbounded" if entering is not None else "optimal"
            B = [[A[i][basis[j]] for j in range(len(basis))]
                 for i in range(len(basis))]
            Binv = _inverse(B)
            if Binv is None:
                raise StatsError("singular basis in simplex")
            xb = [sum(Binv[i][k] * b[k] for k in range(len(b)))
                  for i in range(len(b))]
            cb = [cost[basis[j]] for j in range(len(basis))]
            y = [sum(cb[k] * Binv[k][i] for k in range(len(basis)))
                 for i in range(len(b))]
            entering = None
            for j in range(ncol):  # Bland: smallest index
                if j in basis or j not in allowed:
                    continue
                rc = cost[j] - sum(y[i] * A[i][j]
                                   for i in range(len(b)))
                if rc < -1e-9:
                    entering = j
                    break
            if entering is None:
                return "optimal"
            d = [sum(Binv[i][k] * A[k][entering]
                     for k in range(len(b))) for i in range(len(b))]
            if all(v <= 1e-11 for v in d):
                return "unbounded"
            leave, best = None, None
            for i in range(len(b)):
                if d[i] > 1e-11:
                    ratio = max(xb[i], 0.0) / d[i]
                    key = (ratio, basis[i])  # Bland tie-break
                    if best is None or key < best:
                        best, leave = key, i
            basis[leave] = entering

    status = "optimal"
    if artificial:
        phase1 = [1.0 if j in artificial else 0.0 for j in range(ncol)]
        status = simplex(phase1, set(range(ncol)))
        # phase-1 objective value
        z = _basic_solution(A, b, basis, ncol)
        if sum(z[j] for j in artificial) > 1e-7:
            return _lp_result(kw, sense, "infeasible", None, None,
                              iterations[0], digits, rounding, rows)
        # drive artificials out of the basis / drop redundant rows
        i = 0
        while i < len(basis):
            if basis[i] in artificial:
                B = [[A[r][basis[j]] for j in range(len(basis))]
                     for r in range(len(basis))]
                Binv = _inverse(B)
                row = [sum(Binv[i][k] * A[k][j]
                           for k in range(len(basis)))
                       for j in range(ncol)]
                pivot = next((j for j in range(ncol)
                              if j not in artificial
                              and j not in basis and abs(row[j]) > 1e-9),
                             None)
                if pivot is None:  # redundant constraint
                    del A[i], b[i], basis[i]
                    continue
                basis[i] = pivot
            i += 1
    cost = cz + [0.0] * (ncol - nz)
    status = simplex(cost, set(range(ncol)) - artificial)
    if status == "unbounded":
        return _lp_result(kw, sense, "unbounded", None, None,
                          iterations[0], digits, rounding, rows)
    z = _basic_solution(A, b, basis, ncol)
    x = [offset[j] + sum(k * z[zi] for zi, k in mapping[j])
         for j in range(n)]
    x = [0.0 if abs(v) < 1e-12 else v for v in x]
    value = sum(c[j] * x[j] for j in range(n))
    return _lp_result(kw, sense, "optimal", x, value, iterations[0],
                      digits, rounding, rows, bounds)


def _basic_solution(A, b, basis, ncol):
    z = [0.0] * ncol
    if not basis:
        return z
    B = [[A[i][basis[j]] for j in range(len(basis))]
         for i in range(len(basis))]
    xb = _solve(B, b)
    if xb is None:
        raise StatsError("singular basis in simplex")
    for j, v in zip(basis, xb):
        z[j] = v
    return z


def _lp_result(kw, sense, status, x, value, iterations, digits,
               rounding, rows, bounds=None):
    res = {"result": x, "x": x, "value": value, "objective": value,
           "status": status, "sense": sense,
           "method": "two-phase revised simplex (Bland)",
           "converged": status == "optimal",
           "iterations": iterations,
           "diagnostics": {"status": status, "iterations": iterations},
           "formatted": f"LP {status}"}
    if x is not None:
        slacks, active = [], []
        for i, (coef, s, rhs) in enumerate(rows):
            lhs = sum(a * v for a, v in zip(coef, x))
            slack = rhs - lhs if s == "<=" else lhs - rhs \
                if s == ">=" else lhs - rhs
            slacks.append(slack)
            if abs(slack) < 1e-7:
                active.append(i)
        res.update({"slacks": slacks, "active_constraints": active})
        res["diagnostics"].update({"slacks": slacks,
                                   "active_constraints": active})
        if bounds:
            res["active_bounds"] = [
                j for j, (lo, hi) in enumerate(bounds)
                if (lo is not None and abs(x[j] - lo) < 1e-9)
                or (hi is not None and abs(x[j] - hi) < 1e-9)]
        res["formatted"] = (
            f"LP optimal: x=({', '.join(_f(v, digits, rounding) for v in x)})"
            f" objective={_f(value, digits, rounding)}"
            f" ({iterations} simplex iterations)")
    return res


# ---------------------------------------------------------------- dispatcher
_OPS = {
    "dft", "fft", "idft", "ifft", "window", "apply_window", "psd",
    "periodogram", "welch", "convolution", "convolve", "correlation",
    "autocorrelation", "smoothing", "smooth", "peaks", "find_peaks",
    "fir_lowpass", "fir_highpass", "fir_bandpass", "fir_bandstop",
    "fir_design", "fir_filter", "apply_fir", "frequency_response",
    "nelder_mead", "minimize", "maximize", "minimize_bounded",
    "gradient_descent", "conjugate_gradient", "bfgs",
    "nonlinear_least_squares", "curve_fit", "linear_program", "lp",
    "simplex", "gradient", "hessian", "diagnostics",
}


def signal_opt(op, digits=None, rounding="half_even", **kw):
    """Signal/optimization dispatcher. See module docstring."""
    _check_fmt(digits, rounding)
    if op not in _OPS:
        raise StatsError(f"unknown signal_opt op: {op!r}; "
                         f"ops: {sorted(_OPS)}")
    unknown = set(kw) - _ALLOWED
    if unknown:
        raise StatsError(f"unknown parameter(s) for {op}: "
                         f"{sorted(unknown)}")
    if op in ("dft", "fft", "idft", "ifft"):
        return _transform(op, kw, digits, rounding)
    if op == "window":
        return _window_op(kw, digits, rounding)
    if op == "apply_window":
        return _apply_window(kw, digits, rounding)
    if op in ("psd", "periodogram", "welch"):
        return _psd(op, kw, digits, rounding)
    if op in ("convolution", "convolve"):
        return _convolution(kw, digits, rounding)
    if op in ("correlation", "autocorrelation"):
        return _correlation(op, kw, digits, rounding)
    if op in ("smoothing", "smooth"):
        return _smoothing(kw, digits, rounding)
    if op in ("peaks", "find_peaks"):
        return _peaks(kw, digits, rounding)
    if op.startswith("fir_") and op not in ("fir_filter",):
        return _fir(op, kw, digits, rounding)
    if op in ("fir_filter", "apply_fir"):
        return _fir_filter(kw, digits, rounding)
    if op == "frequency_response":
        return _freq_response(kw, digits, rounding)
    if op in ("nonlinear_least_squares", "curve_fit"):
        return _nls(kw, digits, rounding)
    if op in ("linear_program", "lp", "simplex"):
        return _lp(kw, digits, rounding)
    if op in ("gradient", "hessian", "diagnostics"):
        return _diagnostics(op, kw, digits, rounding)
    return _minimize(op, kw, digits, rounding)


def signal(op, digits=None, rounding="half_even", **kw):
    return signal_opt(op, digits, rounding, **kw)


def optimization(op, digits=None, rounding="half_even", **kw):
    return signal_opt(op, digits, rounding, **kw)
