#!/usr/bin/env python3
"""Deterministic math/statistics core. Stdlib only, no unseeded RNG/clock/network.

Every public function returns JSON-serialisable data plus, where useful,
a `formatted` string agents copy verbatim. Rounding happens once, at
formatting, only when the caller asks.
"""
import ast
import itertools
import math
import random
import statistics
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP, ROUND_UP
from fractions import Fraction

MAX_N = 10_000
ROUNDING = {"half_even": ROUND_HALF_EVEN, "half_up": ROUND_HALF_UP,
            "down": ROUND_DOWN, "up": ROUND_UP}


class StatsError(ValueError):
    pass


def num(x, name="value"):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise StatsError(f"{name} must be a number")
    if not math.isfinite(x):
        raise StatsError(f"{name} must be finite")
    return float(x)


def nums(xs, name="values", min_n=1):
    if not isinstance(xs, list) or not (min_n <= len(xs) <= MAX_N):
        raise StatsError(f"{name} must be a list of {min_n}..{MAX_N} numbers")
    return [num(x, f"{name}[{i}]") for i, x in enumerate(xs)]


def pair(a, b, min_n=2):
    a, b = nums(a, "x", min_n), nums(b, "y", min_n)
    if len(a) != len(b):
        raise StatsError("x and y must have equal length")
    return a, b


def fmt(x, digits=None, rounding="half_even", thousands=False, percent=False):
    if digits is None:
        s = repr(float(x))
    else:
        if not isinstance(digits, int) or not 0 <= digits <= 15:
            raise StatsError("digits must be an integer 0..15")
        if rounding not in ROUNDING:
            raise StatsError(f"rounding must be one of {sorted(ROUNDING)}")
        q = Decimal(1).scaleb(-digits)
        d = Decimal(repr(float(x))).quantize(q, rounding=ROUNDING[rounding])
        s = f"{d:,.{digits}f}" if thousands else f"{d:.{digits}f}"
    if thousands and digits is None:
        s = f"{float(x):,}"
    return s + "%" if percent else s


def _out(result, formatted=None, digits=None, rounding="half_even"):
    if isinstance(result, (int, float)):
        result = {"result": result}
    if formatted is None and "result" in result:
        formatted = fmt(result["result"], digits, rounding)
    if formatted is not None:
        result["formatted"] = formatted
    return result


# ---------------------------------------------------------------- evaluate
_FUNCS = {
    "sqrt": math.sqrt, "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x),
    "exp": math.exp, "ln": math.log, "log10": math.log10, "log2": math.log2,
    "abs": abs, "floor": math.floor, "ceil": math.ceil,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "factorial": lambda x: math.factorial(_int(x, "factorial")),
    "gamma": math.gamma, "erf": math.erf,
    "gcd": lambda a, b: math.gcd(_int(a), _int(b)),
    "lcm": lambda a, b: math.lcm(_int(a), _int(b)),
    "min": min, "max": max, "round": lambda x, d=0: round(x, _int(d)),
    "log": lambda x, b=10: math.log(x, b),
    "atan2": math.atan2, "hypot": math.hypot, "pow": math.pow,
    "comb": lambda n, k: math.comb(_int(n), _int(k)),
    "perm": lambda n, k: math.perm(_int(n), _int(k)),
}
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
           ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
           ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
           ast.Pow: lambda a, b: a ** b}


def _int(x, name="value"):
    if float(x) != int(x):
        raise StatsError(f"{name} must be an integer")
    return int(x)


def _eval(node, variables, angle):
    if isinstance(node, ast.Expression):
        return _eval(node.body, variables, angle)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return num(node.value)
    if isinstance(node, ast.Name):
        if node.id in variables:
            return num(variables[node.id], node.id)
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise StatsError(f"unknown name: {node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand, variables, angle)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        a = _eval(node.left, variables, angle)
        b = _eval(node.right, variables, angle)
        if isinstance(node.op, ast.Pow) and abs(b) > 1000:
            raise StatsError("exponent too large")
        return _BINOPS[type(node.op)](a, b)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS and not node.keywords:
        args = [_eval(a, variables, angle) for a in node.args]
        name = node.func.id
        if angle == "deg" and name in ("sin", "cos", "tan"):
            args = [math.radians(args[0])]
        r = _FUNCS[name](*args)
        if angle == "deg" and name in ("asin", "acos", "atan", "atan2"):
            r = math.degrees(r)
        return float(r)
    raise StatsError(f"disallowed expression element: {type(node).__name__}")


def evaluate(expression, variables=None, angle="rad", digits=None,
             rounding="half_even"):
    if not isinstance(expression, str) or not expression.strip() \
            or len(expression) > 2000:
        raise StatsError("expression must be a non-empty string <=2000 chars")
    if angle not in ("rad", "deg"):
        raise StatsError("angle must be rad or deg")
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
        r = _eval(tree, variables or {}, angle)
    except StatsError:
        raise
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as e:
        raise StatsError(str(e))
    if not math.isfinite(r):
        raise StatsError("result is not finite")
    exact = None
    try:  # exact rational when the expression is pure rational arithmetic
        exact = str(_eval_exact(tree, variables or {}))
    except (StatsError, ArithmeticError, ValueError, TypeError):
        pass
    out = {"result": r, "expression": expression}
    if exact is not None:
        out["exact"] = exact
    return _out(out, digits=digits, rounding=rounding)


def _eval_exact(node, variables):
    if isinstance(node, ast.Expression):
        return _eval_exact(node.body, variables)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Fraction(str(node.value))
    if isinstance(node, ast.Name) and node.id in variables:
        return Fraction(str(variables[node.id]))
    if isinstance(node, ast.UnaryOp):
        v = _eval_exact(node.operand, variables)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS \
            and not isinstance(node.op, ast.FloorDiv):
        a, b = _eval_exact(node.left, variables), _eval_exact(node.right, variables)
        if isinstance(node.op, ast.Pow):
            if b.denominator != 1 or abs(b) > 1000:
                raise StatsError("not exact")
            return a ** int(b)
        return _BINOPS[type(node.op)](a, b)
    raise StatsError("not exact")


# ---------------------------------------------------------------- arithmetic
def _is_prime(n):
    n = _int(n, "n")
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    r = int(n ** 0.5)
    return all(n % d for d in range(3, r + 1, 2))


def _factors(n):
    n = abs(_int(n, "n"))
    if n == 0:
        raise StatsError("0 has infinitely many factors")
    out, d = {}, 2
    while d * d <= n:
        while n % d == 0:
            out[d] = out.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def arithmetic(op, a=None, b=None, values=None, digits=None, rounding="half_even"):
    """Named arithmetic, basic to advanced. See SPEC.md."""
    if values is not None:
        vs = nums(values)
        ops = {"sum": sum(vs), "product": math.prod(vs),
               "mean": statistics.fmean(vs), "min": min(vs), "max": max(vs),
               "gcd": math.gcd(*[_int(v) for v in vs]),
               "lcm": math.lcm(*[_int(v) for v in vs])}
        if op not in ops:
            raise StatsError(f"values op must be one of {sorted(ops)}")
        return _out(ops[op], digits=digits, rounding=rounding)
    a = num(a, "a")
    unary = {
        "sqrt": lambda: math.sqrt(a), "cbrt": lambda: math.copysign(abs(a) ** (1 / 3), a),
        "square": lambda: a * a, "cube": lambda: a ** 3,
        "reciprocal": lambda: 1 / a, "abs": lambda: abs(a),
        "floor": lambda: float(math.floor(a)), "ceil": lambda: float(math.ceil(a)),
        "trunc": lambda: float(math.trunc(a)), "exp": lambda: math.exp(a),
        "ln": lambda: math.log(a), "log10": lambda: math.log10(a),
        "log2": lambda: math.log2(a),
        "factorial": lambda: float(math.factorial(_int(a, "a"))),
        "gamma": lambda: math.gamma(a),
        "sin": lambda: math.sin(a), "cos": lambda: math.cos(a),
        "tan": lambda: math.tan(a), "asin": lambda: math.asin(a),
        "acos": lambda: math.acos(a), "atan": lambda: math.atan(a),
        "sinh": lambda: math.sinh(a), "cosh": lambda: math.cosh(a),
        "tanh": lambda: math.tanh(a),
        "degrees": lambda: math.degrees(a), "radians": lambda: math.radians(a),
        "is_prime": lambda: _is_prime(a),
    }
    if op in unary:
        try:
            r = unary[op]()
        except (ValueError, ZeroDivisionError, OverflowError) as e:
            raise StatsError(str(e))
        if isinstance(r, bool):
            return {"result": r, "formatted": str(r).lower()}
        return _out(float(r), digits=digits, rounding=rounding)
    if op == "prime_factors":
        f = _factors(a)
        return {"result": {str(k): v for k, v in f.items()},
                "formatted": " * ".join(f"{k}^{v}" if v > 1 else str(k)
                                         for k, v in f.items()) or "1"}
    if op == "to_fraction":
        fr = Fraction(a).limit_denominator(10 ** 9)
        return {"result": str(fr), "numerator": fr.numerator,
                "denominator": fr.denominator, "formatted": str(fr)}
    if op == "continued_fraction":
        x, terms = a, []
        for _ in range(20):
            i = math.floor(x)
            terms.append(i)
            if abs(x - i) < 1e-12:
                break
            x = 1 / (x - i)
        return {"result": terms, "formatted": str(terms)}
    if op == "scientific":
        return {"result": a, "formatted": f"{a:.{digits if digits is not None else 6}e}"}
    b = num(b, "b")
    binary = {
        "add": a + b, "subtract": a - b, "multiply": a * b,
        "divide": None, "modulo": None, "floor_divide": None,
        "power": a ** b if abs(b) <= 1000 else None,
        "root": a ** (1 / b) if b != 0 else None,
        "log_base": math.log(a, b) if a > 0 and b > 0 and b != 1 else None,
        "gcd": float(math.gcd(_int(a), _int(b))),
        "lcm": float(math.lcm(_int(a), _int(b))),
        "comb": float(math.comb(_int(a), _int(b))),
        "perm": float(math.perm(_int(a), _int(b))),
        "hypot": math.hypot(a, b), "atan2": math.atan2(a, b),
        "min": min(a, b), "max": max(a, b),
        "average": (a + b) / 2, "difference": abs(a - b),
    }
    if op in ("divide", "modulo", "floor_divide"):
        if b == 0:
            raise StatsError("division by zero")
        binary[op] = {"divide": a / b, "modulo": a % b,
                      "floor_divide": a // b}[op]
    if op not in binary or binary[op] is None:
        raise StatsError(f"unknown or undefined arithmetic op: {op}")
    r = binary[op]
    if isinstance(r, complex) or not math.isfinite(r):
        raise StatsError("result is not a finite real number")
    out = {"result": float(r)}
    if op in ("add", "subtract", "multiply", "divide", "power"):
        try:
            fa, fb = Fraction(str(a)), Fraction(str(b))
            exact = {"add": fa + fb, "subtract": fa - fb, "multiply": fa * fb,
                     "divide": fa / fb,
                     "power": fa ** _int(b) if abs(b) <= 1000 else None}[op]
            if exact is not None:
                out["exact"] = str(exact)
        except (StatsError, ArithmeticError, ValueError, TypeError):
            pass
    return _out(out, digits=digits, rounding=rounding)


# ---------------------------------------------------------------- percent/ratio
def percent_ratio(op, a=None, b=None, values=None, weights=None,
                  digits=2, rounding="half_even"):
    if op == "weighted_average":
        vs, ws = nums(values), nums(weights, "weights")
        if len(vs) != len(ws) or sum(ws) == 0:
            raise StatsError("values/weights equal length, weights sum != 0")
        r = sum(v * w for v, w in zip(vs, ws)) / sum(ws)
        return _out(r, digits=digits, rounding=rounding)
    a, b = num(a, "a"), num(b, "b")
    if op == "percent_of":  # a is what percent of b
        if b == 0:
            raise StatsError("division by zero")
        r = a / b * 100
        return _out({"result": r}, fmt(r, digits, rounding, percent=True))
    if op == "percent_change":  # from a to b
        if a == 0:
            raise StatsError("percent change from 0 is undefined")
        r = (b - a) / abs(a) * 100
        return _out({"result": r, "delta": b - a},
                    fmt(r, digits, rounding, percent=True))
    if op == "percentage_points":
        return _out({"result": b - a}, fmt(b - a, digits, rounding) + " pp")
    if op == "apply_percent":  # a increased/decreased by b percent
        r = a * (1 + b / 100)
        return _out(r, digits=digits, rounding=rounding)
    if op == "percent_amount":  # b percent of a
        return _out(a * b / 100, digits=digits, rounding=rounding)
    if op == "ratio_simplify":
        fa, fb = Fraction(str(a)), Fraction(str(b))
        if fb == 0:
            raise StatsError("division by zero")
        r = fa / fb
        return {"result": [r.numerator, r.denominator],
                "formatted": f"{r.numerator}:{r.denominator}"}
    if op == "ratio_value":
        if b == 0:
            raise StatsError("division by zero")
        return _out(a / b, digits=digits, rounding=rounding)
    if op == "proportion_solve":  # a/b = x/values[0]  -> x ; values=[d]
        d = num((values or [None])[0], "values[0]")
        if b == 0:
            raise StatsError("division by zero")
        return _out(a * d / b, digits=digits, rounding=rounding)
    if op == "rate":  # a per b units -> per 1
        if b == 0:
            raise StatsError("division by zero")
        return _out(a / b, digits=digits, rounding=rounding)
    if op == "markup":  # cost a, price b
        if a == 0:
            raise StatsError("division by zero")
        r = (b - a) / a * 100
        return _out({"result": r}, fmt(r, digits, rounding, percent=True))
    if op == "margin":  # cost a, price b
        if b == 0:
            raise StatsError("division by zero")
        r = (b - a) / b * 100
        return _out({"result": r}, fmt(r, digits, rounding, percent=True))
    raise StatsError(f"unknown percent_ratio op: {op}")


# ---------------------------------------------------------------- describe
def _quantile(sorted_vs, q):
    # linear interpolation, same method as statistics.quantiles exclusive? use
    # the common type-7 definition, documented in README.
    n = len(sorted_vs)
    if n == 1:
        return sorted_vs[0]
    pos = q * (n - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return sorted_vs[int(pos)]
    return sorted_vs[lo] + (sorted_vs[hi] - sorted_vs[lo]) * (pos - lo)


def describe(values, digits=None, rounding="half_even"):
    vs = nums(values)
    s = sorted(vs)
    n = len(vs)
    mean = statistics.fmean(vs)
    var_pop = statistics.pvariance(vs)
    var_s = statistics.variance(vs) if n > 1 else None
    q1, med, q3 = _quantile(s, .25), _quantile(s, .5), _quantile(s, .75)
    iqr = q3 - q1
    modes = statistics.multimode(vs)
    m2 = sum((v - mean) ** 2 for v in vs) / n
    skew = (sum((v - mean) ** 3 for v in vs) / n / m2 ** 1.5) if m2 else 0.0
    kurt = (sum((v - mean) ** 4 for v in vs) / n / m2 ** 2 - 3) if m2 else 0.0
    trim = sorted(vs)[int(n * .1): n - int(n * .1)] if n >= 10 else vs
    out = {
        "n": n, "sum": sum(vs), "mean": mean, "median": med,
        "mode": modes, "min": s[0], "max": s[-1], "range": s[-1] - s[0],
        "q1": q1, "q3": q3, "iqr": iqr,
        "p10": _quantile(s, .10), "p90": _quantile(s, .90),
        "p95": _quantile(s, .95), "p99": _quantile(s, .99),
        "variance_population": var_pop, "sd_population": math.sqrt(var_pop),
        "variance_sample": var_s,
        "sd_sample": math.sqrt(var_s) if var_s is not None else None,
        "mad": statistics.median([abs(v - med) for v in vs]),
        "skewness": skew, "kurtosis_excess": kurt,
        "trimmed_mean_10pct": statistics.fmean(trim),
        "sem": (math.sqrt(var_s / n) if var_s is not None else None),
        "cv_percent": (math.sqrt(var_pop) / mean * 100 if mean else None),
        "geometric_mean": (statistics.geometric_mean(vs)
                           if all(v > 0 for v in vs) else None),
        "harmonic_mean": (statistics.harmonic_mean(vs)
                          if all(v > 0 for v in vs) else None),
        "outliers_iqr": [v for v in vs if v < q1 - 1.5 * iqr or v > q3 + 1.5 * iqr],
        "z_scores": ([(v - mean) / math.sqrt(var_pop) for v in vs]
                     if var_pop else [0.0] * n),
    }
    out["formatted"] = (
        f"n={n}, mean={fmt(mean, digits, rounding)}, "
        f"median={fmt(med, digits, rounding)}, "
        f"sd={fmt(out['sd_sample'] if out['sd_sample'] is not None else 0, digits, rounding)}, "
        f"min={fmt(s[0], digits, rounding)}, max={fmt(s[-1], digits, rounding)}")
    return out


# ---------------------------------------------------------------- special fns
def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)),
                   -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1 + aa / (c if abs(c) > 1e-300 else 1e-300)
            h *= d * c
        if abs(d * c - 1) < 3e-14:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a,b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1 - bt * _betacf(b, a, 1 - x) / b


def gammainc(a, x):
    """Regularized lower incomplete gamma P(a,x)."""
    if x <= 0:
        return 0.0
    if x < a + 1:
        term, total, n = 1 / a, 1 / a, 1
        while n < 1000:
            term *= x / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
            n += 1
        return total * math.exp(-x + a * math.log(x) - math.lgamma(a))
    # continued fraction for Q, return 1-Q
    b, c, d = x + 1 - a, 1e300, 1 / (x + 1 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = b + an / (c if abs(c) > 1e-300 else 1e-300)
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return 1 - math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def _bisect_quantile(cdf, p, lo, hi):
    if not 0 < p < 1:
        raise StatsError("p must be in (0,1)")
    for _ in range(200):
        mid = (lo + hi) / 2
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


_ND = statistics.NormalDist()


def _beta_pdf(x, a, b):
    if x < 0 or x > 1:
        return 0.0
    if x == 0:
        if a < 1:
            raise StatsError("beta pdf is infinite at x=0 for a < 1")
        return b if a == 1 else 0.0
    if x == 1:
        if b < 1:
            raise StatsError("beta pdf is infinite at x=1 for b < 1")
        return a if b == 1 else 0.0
    return math.exp((a - 1) * math.log(x) + (b - 1) * math.log1p(-x)
                    - (math.lgamma(a) + math.lgamma(b)
                       - math.lgamma(a + b)))


def _gamma_pdf(x, shape, scale):
    if x < 0:
        return 0.0
    if x == 0:
        if shape < 1:
            raise StatsError("gamma pdf is infinite at x=0 for a < 1")
        return 1 / scale if shape == 1 else 0.0
    return (x ** (shape - 1) * math.exp(-x / scale)
            / (math.gamma(shape) * scale ** shape))


def _f_pdf(x, df1, df2):
    if x < 0:
        return 0.0
    if x == 0:
        if df1 < 2:
            raise StatsError("F pdf is infinite at x=0 for df < 2")
        return 1.0 if df1 == 2 else 0.0
    return math.exp(math.lgamma((df1 + df2) / 2)
                    - math.lgamma(df1 / 2) - math.lgamma(df2 / 2)
                    + df1 / 2 * math.log(df1 / df2)
                    + (df1 / 2 - 1) * math.log(x)
                    - (df1 + df2) / 2 * math.log1p(df1 * x / df2))


def distribution(name, fn="cdf", x=None, p=None, mu=0.0, sigma=1.0, n=None,
                 prob=None, lam=None, a=None, b=None, df=None, df2=None,
                 scale=1.0, digits=None, rounding="half_even"):
    """pdf/pmf, cdf, sf, quantile, mean, variance for named distributions."""
    if fn not in ("pdf", "pmf", "cdf", "sf", "quantile", "mean", "variance"):
        raise StatsError("fn must be pdf|pmf|cdf|sf|quantile|mean|variance")
    pdf = cdf = None
    mean = var = None
    qlo, qhi = -1e7, 1e7
    if name == "normal":
        mu, sigma = num(mu, "mu"), num(sigma, "sigma")
        if sigma <= 0:
            raise StatsError("sigma must be > 0")
        nd = statistics.NormalDist(mu, sigma)
        pdf, cdf, mean, var = nd.pdf, nd.cdf, mu, sigma ** 2
        quantile = lambda p: nd.inv_cdf(p)  # noqa: E731
    elif name == "binomial":
        n, prob = _int(num(n, "n"), "n"), num(prob, "prob")
        if n < 0 or not 0 <= prob <= 1:
            raise StatsError("n>=0, prob in [0,1]")
        pdf = lambda k: math.comb(n, _int(k)) * prob ** k * (1 - prob) ** (n - k) \
            if 0 <= k <= n else 0.0  # noqa: E731
        cdf = lambda k: sum(pdf(i) for i in range(0, int(math.floor(k)) + 1)) \
            if k >= 0 else 0.0  # noqa: E731
        mean, var = n * prob, n * prob * (1 - prob)
        quantile = lambda p: next(i for i in range(n + 1) if cdf(i) >= p)  # noqa: E731
    elif name == "poisson":
        lam = num(lam, "lam")
        if lam < 0:
            raise StatsError("lam must be >= 0")
        pdf = lambda k: math.exp(-lam) * lam ** _int(k) / math.factorial(_int(k)) \
            if k >= 0 else 0.0  # noqa: E731
        cdf = lambda k: 1 - gammainc(int(math.floor(k)) + 1, lam) if k >= 0 else 0.0  # noqa: E731
        mean = var = lam
        quantile = lambda p: _bisect_quantile(cdf, p, -1, max(100, lam * 10 + 100))  # noqa: E731
    elif name == "exponential":
        lam = num(lam, "lam")
        if lam <= 0:
            raise StatsError("lam must be > 0")
        pdf = lambda v: lam * math.exp(-lam * v) if v >= 0 else 0.0  # noqa: E731
        cdf = lambda v: 1 - math.exp(-lam * v) if v >= 0 else 0.0  # noqa: E731
        mean, var = 1 / lam, 1 / lam ** 2
        quantile = lambda p: -math.log1p(-p) / lam if 0 < p < 1 else (_ for _ in ()).throw(StatsError("p in (0,1)"))  # noqa: E731
    elif name == "uniform":
        a, b = num(a, "a"), num(b, "b")
        if b <= a:
            raise StatsError("b must be > a")
        pdf = lambda v: 1 / (b - a) if a <= v <= b else 0.0  # noqa: E731
        cdf = lambda v: min(1, max(0, (v - a) / (b - a)))  # noqa: E731
        mean, var = (a + b) / 2, (b - a) ** 2 / 12
        quantile = lambda p: a + p * (b - a)  # noqa: E731
    elif name == "beta":
        a, b = num(a, "a"), num(b, "b")
        if a <= 0 or b <= 0:
            raise StatsError("a,b > 0")
        pdf = lambda v: _beta_pdf(v, a, b)  # noqa: E731
        cdf = lambda v: betainc(a, b, v)  # noqa: E731
        mean, var = a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))
        quantile = lambda p: _bisect_quantile(cdf, p, 0, 1)  # noqa: E731
    elif name == "gamma":
        a, scale = num(a, "a"), num(scale, "scale")
        if a <= 0 or scale <= 0:
            raise StatsError("a,scale > 0")
        pdf = lambda v: _gamma_pdf(v, a, scale)  # noqa: E731
        cdf = lambda v: gammainc(a, v / scale) if v > 0 else 0.0  # noqa: E731
        mean, var = a * scale, a * scale ** 2
        quantile = lambda p: _bisect_quantile(cdf, p, 0, max(100, mean + 50 * math.sqrt(var)))  # noqa: E731
    elif name == "chi_square":
        df = num(df, "df")
        if df <= 0:
            raise StatsError("df > 0")
        return distribution("gamma", fn, x, p, a=df / 2, scale=2,
                            digits=digits, rounding=rounding) | {"name": name}
    elif name == "t":
        df = num(df, "df")
        if df <= 0:
            raise StatsError("df > 0")
        pdf = lambda v: math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)
                                 - 0.5 * math.log(df * math.pi)
                                 - (df + 1) / 2 * math.log1p(v * v / df))  # noqa: E731
        cdf = lambda v: (1 - 0.5 * betainc(df / 2, 0.5, df / (df + v * v))
                         if v > 0 else 0.5 * betainc(df / 2, 0.5, df / (df + v * v)))  # noqa: E731
        mean = 0.0 if df > 1 else None
        var = df / (df - 2) if df > 2 else None
        quantile = lambda p: _bisect_quantile(cdf, p, -1e6, 1e6)  # noqa: E731
    elif name == "f":
        df, df2 = num(df, "df"), num(df2, "df2")
        if df <= 0 or df2 <= 0:
            raise StatsError("df,df2 > 0")
        pdf = lambda v: _f_pdf(v, df, df2)  # noqa: E731
        cdf = lambda v: betainc(df / 2, df2 / 2, df * v / (df * v + df2)) if v > 0 else 0.0  # noqa: E731
        mean = df2 / (df2 - 2) if df2 > 2 else None
        var = (2 * df2 ** 2 * (df + df2 - 2)
               / (df * (df2 - 2) ** 2 * (df2 - 4))) if df2 > 4 else None
        quantile = lambda p: _bisect_quantile(cdf, p, 0, 1e7)  # noqa: E731
    else:
        raise StatsError(f"unknown distribution: {name}")
    if fn == "mean":
        if mean is None:
            raise StatsError("mean undefined for these parameters")
        return _out(mean, digits=digits, rounding=rounding)
    if fn == "variance":
        if var is None:
            raise StatsError("variance undefined for these parameters")
        return _out(var, digits=digits, rounding=rounding)
    if fn == "quantile":
        r = quantile(num(p, "p"))
        return _out(float(r), digits=digits, rounding=rounding)
    xv = num(x, "x")
    r = pdf(xv) if fn in ("pdf", "pmf") else cdf(xv) if fn == "cdf" else 1 - cdf(xv)
    return _out(float(r), digits=digits, rounding=rounding)


# ---------------------------------------------------------------- correlation
def _ranks(vs):
    order = sorted(range(len(vs)), key=lambda i: vs[i])
    ranks = [0.0] * len(vs)
    i = 0
    while i < len(vs):
        j = i
        while j + 1 < len(vs) and vs[order[j + 1]] == vs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pearson(x, y):
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        raise StatsError("correlation undefined: zero variance")
    return sxy / math.sqrt(sxx * syy), sxy, sxx, syy


def _kendall_tau_b(x, y):
    n = len(x)
    conc = disc = ties_x = ties_y = 0
    tie_sizes_x, tie_sizes_y = {}, {}
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0:
                ties_x += 1
            if dy == 0:
                ties_y += 1
            if dx != 0 and dy != 0:
                if (dx > 0) == (dy > 0):
                    conc += 1
                else:
                    disc += 1
    for values, sizes in ((x, tie_sizes_x), (y, tie_sizes_y)):
        for value in values:
            sizes[value] = sizes.get(value, 0) + 1
    denom = math.sqrt(((n * (n - 1) / 2 - ties_x)
                       * (n * (n - 1) / 2 - ties_y)))
    if denom == 0:
        raise StatsError("kendall undefined")
    tau = (conc - disc) / denom

    def tie_sums(sizes):
        counts = [count for count in sizes.values() if count > 1]
        return (sum(t * (t - 1) * (2 * t + 5) for t in counts),
                sum(t * (t - 1) for t in counts),
                sum(t * (t - 1) * (t - 2) for t in counts))

    tx, tx2, tx3 = tie_sums(tie_sizes_x)
    ty, ty2, ty3 = tie_sums(tie_sizes_y)
    var_s = (n * (n - 1) * (2 * n + 5) - tx - ty) / 18
    var_s += tx2 * ty2 / (2 * n * (n - 1))
    if n > 2:
        var_s += tx3 * ty3 / (9 * n * (n - 1) * (n - 2))
    return tau, {"concordant": conc, "discordant": disc,
                 "ties_x": ties_x, "ties_y": ties_y,
                 "s_statistic": conc - disc, "s_variance": var_s}


def _rank_correlation(method, x, y):
    if method == "spearman":
        return _pearson(_ranks(x), _ranks(y))[0]
    if method == "kendall":
        return _kendall_tau_b(x, y)[0]
    raise StatsError("rank inference requires spearman|kendall")


def _rank_correlation_from_ranks(method, ranked_x, ranked_y):
    if method == "spearman":
        return _pearson(ranked_x, ranked_y)[0]
    return _kendall_tau_b(ranked_x, ranked_y)[0]


def _inference_seed(seed):
    value = num(seed, "seed")
    if value != int(value) or not 0 <= value <= 2 ** 32 - 1:
        raise StatsError("seed must be an integer in [0, 2^32-1]")
    return int(value)


def _permutation_correlation(method, x, y, observed, permutations, seed):
    count = num(permutations, "permutations")
    if count != int(count) or not 1 <= count <= 20_000:
        raise StatsError("permutations must be an integer in [1,20000]")
    count = int(count)
    seed = _inference_seed(seed)
    n = len(x)
    exact = n <= 8
    total = math.factorial(n) if exact else count
    work = (n * (n - 1) // 2 if method == "kendall" else n) * total
    if work > 5_000_000:
        raise StatsError("permutation work limit exceeded; reduce permutations")
    extreme = 0
    if method == "spearman":
        ranked_x, ranked_y = _ranks(x), _ranks(y)
        candidate = list(ranked_y)
        def statistic(values):
            return _rank_correlation_from_ranks(method, ranked_x, values)
    else:
        candidate = list(y)
        def statistic(values):
            return _rank_correlation(method, x, values)
    if exact:
        candidates = itertools.permutations(candidate)
        for candidate in candidates:
            value = statistic(candidate)
            extreme += abs(value) >= abs(observed) - 1e-12
        return (extreme / total, "exact two-sided permutation",
                {"resamples": total, "seed": None,
                 "work_units": work, "work_limit": 5_000_000})
    rng = random.Random(seed)
    for _ in range(count):
        rng.shuffle(candidate)
        value = statistic(candidate)
        extreme += abs(value) >= abs(observed) - 1e-12
    return ((extreme + 1) / (count + 1),
            "Monte Carlo two-sided permutation (plus-one correction)",
            {"resamples": count, "seed": seed,
             "work_units": work, "work_limit": 5_000_000})


def _percentile(sorted_values, probability):
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def _bootstrap_rank_ci(method, x, y, confidence, samples, seed, ci_method):
    count = num(samples, "bootstrap_samples")
    if count != int(count) or not 100 <= count <= 20_000:
        raise StatsError("bootstrap_samples must be an integer in [100,20000]")
    count = int(count)
    seed = _inference_seed(seed)
    n = len(x)
    per_sample_work = n * (n - 1) // 2 if method == "kendall" else n
    jackknife_work = ((n * (n - 1) // 2 if method == "kendall" else n) * n
                      if ci_method == "bca" else 0)
    work = per_sample_work * count + jackknife_work
    if work > 5_000_000:
        raise StatsError("bootstrap work limit exceeded; reduce bootstrap_samples")
    rng = random.Random(seed)
    values = []
    # Process bounded batches so callers can raise the work cap without
    # retaining generated samples or index matrices in memory.
    for batch_start in range(0, count, 256):
        for _ in range(min(256, count - batch_start)):
            indices = [rng.randrange(n) for _ in range(n)]
            try:
                values.append(_rank_correlation(
                    method, [x[i] for i in indices], [y[i] for i in indices]))
            except StatsError:  # a resample can have a constant rank vector
                continue
    if len(values) < max(100, int(count * 0.8)):
        raise StatsError("too few valid bootstrap correlation resamples")
    values.sort()
    tail = (1 - confidence) / 2
    if ci_method == "percentile":
        bounds = [_percentile(values, tail), _percentile(values, 1 - tail)]
    else:
        # Efron BCa: bias correction from the bootstrap distribution and
        # acceleration from leave-one-out jackknife estimates.
        observed = _rank_correlation(method, x, y)
        less = sum(value < observed for value in values)
        equal = sum(value == observed for value in values)
        prop = (less + 0.5 * equal) / len(values)
        prop = min(1 - 0.5 / len(values), max(0.5 / len(values), prop))
        z0 = _ND.inv_cdf(prop)
        jackknife = []
        for omitted in range(n):
            jx = x[:omitted] + x[omitted + 1:]
            jy = y[:omitted] + y[omitted + 1:]
            try:
                jackknife.append(_rank_correlation(method, jx, jy))
            except StatsError as exc:
                raise StatsError("BCa interval undefined for degenerate jackknife sample") from exc
        mean_jack = statistics.fmean(jackknife)
        diffs = [mean_jack - value for value in jackknife]
        denom = 6 * sum(value * value for value in diffs) ** 1.5
        acceleration = sum(value ** 3 for value in diffs) / denom if denom else 0.0
        bounds = []
        for probability in (tail, 1 - tail):
            z_alpha = _ND.inv_cdf(probability)
            denom = 1 - acceleration * (z0 + z_alpha)
            adjusted_z = z0 + (z0 + z_alpha) / denom if denom else math.copysign(1e6, z0 + z_alpha)
            adjusted_probability = _ND.cdf(adjusted_z)
            bounds.append(_percentile(values, adjusted_probability))
    return bounds, len(values)


def _adjust_pvalues(values, method):
    """Return Holm or BH adjusted p-values, preserving input order."""
    if method in ("bh", "benjamini-hochberg"):
        method = "benjamini_hochberg"
    if method not in ("holm", "benjamini_hochberg"):
        raise StatsError("adjustment must be holm|benjamini_hochberg")
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    n = len(values)
    sorted_adjusted = [0.0] * n
    if method == "holm":
        carry = 0.0
        for i, (_, p) in enumerate(ordered):
            carry = max(carry, (n - i) * p)
            sorted_adjusted[i] = min(1.0, carry)
    else:
        carry = 1.0
        for i in range(n - 1, -1, -1):
            carry = min(carry, ordered[i][1] * n / (i + 1))
            sorted_adjusted[i] = min(1.0, carry)
    adjusted = [0.0] * n
    for (original, _), value in zip(ordered, sorted_adjusted):
        adjusted[original] = value
    return adjusted


def correlation(x, y, method="pearson", digits=None, rounding="half_even",
                confidence=0.95, p_method="asymptotic", ci_method="fisher",
                bootstrap_samples=1000, permutations=999, seed=0):
    """Pearson, Spearman or Kendall correlation.

    Rank methods accept asymptotic or permutation p-values and Fisher-z,
    paired percentile-bootstrap or BCa-bootstrap intervals. Permutations are exact through
    eight pairs, then seeded Monte Carlo; work limits are enforced.
    """
    x, y = pair(x, y)
    n = len(x)
    conf = num(confidence, "confidence")
    if not 0 < conf < 1:
        raise StatsError("confidence in (0,1)")
    if method in ("spearman", "kendall"):
        if p_method not in ("asymptotic", "permutation"):
            raise StatsError("p_method must be asymptotic|permutation")
        if ci_method not in ("fisher", "bootstrap", "percentile", "bca"):
            raise StatsError("ci_method must be fisher|percentile|bca")
        if ci_method in ("bootstrap", "percentile", "bca") and n <= 3:
            raise StatsError("bootstrap correlation CI needs at least 4 pairs")
    if method == "pearson":
        r, sxy, _, _ = _pearson(x, y)
        extra = {"covariance_sample": sxy / (n - 1) if n > 1 else None,
                 "covariance_population": sxy / n}
    elif method == "spearman":
        r, _, _, _ = _pearson(_ranks(x), _ranks(y))
        extra = {}
        if n > 2:
            if p_method == "permutation":
                p, p_note, p_meta = _permutation_correlation(
                    method, x, y, r, permutations, seed)
                extra.update({"p_value": p, "p_method": p_note,
                              "permutation_resamples": p_meta["resamples"],
                              "permutation_seed": p_meta["seed"],
                              "permutation_work_units": p_meta["work_units"],
                              "permutation_work_limit": p_meta["work_limit"]})
            else:
                t = (None if abs(r) == 1 else
                     r * math.sqrt((n - 2) / (1 - r * r)))
                p = (0.0 if t is None else
                     2 * (1 - distribution("t", "cdf", abs(t), df=n - 2)["result"]))
                extra.update({"t": t, "p_value": p,
                              "p_method": "two-sided t approximation on ranked data"})
    elif method == "kendall":
        r, extra = _kendall_tau_b(x, y)
        if n > 2:
            if p_method == "permutation":
                p, p_note, p_meta = _permutation_correlation(
                    method, x, y, r, permutations, seed)
                extra.update({"p_value": p, "p_method": p_note,
                              "permutation_resamples": p_meta["resamples"],
                              "permutation_seed": p_meta["seed"],
                              "permutation_work_units": p_meta["work_units"],
                              "permutation_work_limit": p_meta["work_limit"]})
            else:
                variance = extra["s_variance"]
                p = (2 * (1 - _ND.cdf(abs(extra["s_statistic"]
                                          / math.sqrt(variance))))
                     if variance > 0 else
                     (0.0 if extra["s_statistic"] != 0 else 1.0))
                extra.update({"p_value": p,
                              "p_method": "two-sided normal approximation with tie-corrected Kendall S variance"})
    else:
        raise StatsError("method must be pearson|spearman|kendall")
    out = {"result": r, "method": method, "n": n, "r_squared": r * r, **extra}
    if method == "pearson" and n > 2 and abs(r) < 1:
        t = r * math.sqrt((n - 2) / (1 - r * r))
        out["t"] = t
        out["p_value"] = 2 * (1 - distribution("t", "cdf", abs(t), df=n - 2)["result"])
    if method in ("spearman", "kendall") and n > 3:
        out["confidence"] = conf
        if ci_method in ("bootstrap", "percentile", "bca"):
            selected_ci_method = "percentile" if ci_method == "bootstrap" else ci_method
            ci, used = _bootstrap_rank_ci(
                method, x, y, conf, bootstrap_samples, seed,
                selected_ci_method)
            out["ci"] = ci
            out["ci_method"] = f"paired {selected_ci_method} bootstrap"
            out["bootstrap_samples"] = used
            out["bootstrap_samples_requested"] = bootstrap_samples
            out["bootstrap_samples_invalid"] = bootstrap_samples - used
            per_sample_work = (n * (n - 1) // 2
                               if method == "kendall" else n)
            jackknife_work = (per_sample_work * n
                              if selected_ci_method == "bca" else 0)
            out["bootstrap_work_units"] = (
                per_sample_work * bootstrap_samples + jackknife_work)
            out["bootstrap_work_limit"] = 5_000_000
        elif abs(r) == 1:
            out["ci"] = None
            out["ci_method"] = "Fisher z approximation undefined at |r|=1"
        else:
            zcrit = _ND.inv_cdf(1 - (1 - conf) / 2)
            zr = math.atanh(r)
            se_z = 1 / math.sqrt(n - 3)
            out["ci"] = [math.tanh(zr - zcrit * se_z),
                         math.tanh(zr + zcrit * se_z)]
            out["ci_method"] = "Fisher z approximation for rank correlation"
    return _out(out, digits=digits, rounding=rounding)


# ---------------------------------------------------------------- linear algebra helpers (float)
def _solve_float(A, b):
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            raise StatsError("singular matrix")
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[r][col]:
                f = M[r][col] / M[col][col]
                M[r] = [v - f * w for v, w in zip(M[r], M[col])]
    return [M[i][n] / M[i][i] for i in range(n)]


def _invert_float(A):
    n = len(A)
    cols = []
    for i in range(n):
        e = [1.0 if j == i else 0.0 for j in range(n)]
        cols.append(_solve_float(A, e))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def _design_condition_number(xtx):
    """Infinity-norm condition estimate after unit-scaling design columns."""
    norms = [math.sqrt(max(0.0, xtx[i][i])) for i in range(len(xtx))]
    if any(value == 0 for value in norms):
        return None
    scaled = [[xtx[i][j] / (norms[i] * norms[j])
               for j in range(len(xtx))] for i in range(len(xtx))]
    try:
        inverse = _invert_float(scaled)
    except StatsError:
        return None
    norm = max(sum(abs(value) for value in row) for row in scaled)
    inverse_norm = max(sum(abs(value) for value in row) for row in inverse)
    result = math.sqrt(norm * inverse_norm)
    return result if math.isfinite(result) else None


def regression(x=None, y=None, X=None, degree=1, predict=None,
               digits=None, rounding="half_even", robust=False):
    """OLS: simple, polynomial or multiple; optional HC3 robust inference."""
    y = nums(y, "y", 3)
    if X is not None:
        if not isinstance(X, list) or len(X) != len(y):
            raise StatsError("X must have one row per y")
        rows = [nums(r, "X row") for r in X]
        if not rows or not rows[0]:
            raise StatsError("X must contain at least one predictor")
        k = len(rows[0])
        if any(len(r) != k for r in rows):
            raise StatsError("X rows must have equal length")
        design = [[1.0] + r for r in rows]
    else:
        x = nums(x, "x", 3)
        if len(x) != len(y):
            raise StatsError("x and y equal length")
        degree = _int(num(degree, "degree"), "degree")
        if not 1 <= degree <= 10:
            raise StatsError("degree 1..10")
        try:
            design = [[v ** d for d in range(degree + 1)] for v in x]
        except OverflowError as exc:
            raise StatsError("polynomial design overflow; rescale x or lower degree") from exc
    if any(not math.isfinite(value) for row in design for value in row):
        raise StatsError("design matrix contains non-finite values; rescale predictors")
    n, k = len(y), len(design[0])
    if n <= k:
        raise StatsError("need more observations than parameters")
    if not isinstance(robust, bool):
        raise StatsError("robust must be a boolean")
    column_scales = [max(abs(design[r][j]) for r in range(n)) for j in range(k)]
    if any(scale == 0 for scale in column_scales):
        raise StatsError("design matrix has a constant-zero column")
    fit_design = [[design[r][j] / column_scales[j] for j in range(k)]
                  for r in range(n)]
    XtX = [[sum(fit_design[r][i] * fit_design[r][j] for r in range(n))
            for j in range(k)] for i in range(k)]
    Xty = [sum(fit_design[r][i] * y[r] for r in range(n)) for i in range(k)]
    if any(not math.isfinite(value) for row in XtX for value in row) or any(
            not math.isfinite(value) for value in Xty):
        raise StatsError("regression design overflow; rescale inputs")
    scaled_beta = _solve_float(XtX, Xty)
    beta = [scaled_beta[j] / column_scales[j] for j in range(k)]
    fitted = [sum(scaled_beta[j] * fit_design[r][j] for j in range(k))
              for r in range(n)]
    resid = [y[r] - fitted[r] for r in range(n)]
    if any(not math.isfinite(value) for value in beta + fitted + resid):
        raise StatsError("regression result overflow; rescale inputs")
    sse = sum(r * r for r in resid)
    sst = sum((v - statistics.fmean(y)) ** 2 for v in y)
    if not math.isfinite(sse) or not math.isfinite(sst):
        raise StatsError("regression sum-of-squares overflow; rescale inputs")
    r2 = 1 - sse / sst if sst else 0.0
    dof = n - k
    s2 = sse / dof
    inv = _invert_float(XtX)
    condition_number = _design_condition_number(XtX)
    se = [math.sqrt(max(s2 * inv[i][i], 0)) / column_scales[i]
          for i in range(k)]
    tvals = [beta[i] / se[i] if se[i] else None for i in range(k)]
    pvals = [2 * (1 - distribution("t", "cdf", abs(t), df=dof)["result"])
             if t is not None else None for t in tvals]
    out = {"coefficients": beta, "std_errors": se, "t_values": tvals,
           "p_values": pvals, "r_squared": r2,
           "adj_r_squared": 1 - (1 - r2) * (n - 1) / dof,
           "residual_std_error": math.sqrt(s2), "n": n, "df": dof,
           "fitted": fitted, "residuals": resid}
    leverage = [sum(fit_design[r][i] * inv[i][j] * fit_design[r][j]
                    for i in range(k) for j in range(k)) for r in range(n)]
    studentized = []
    cooks = []
    for error, hat in zip(resid, leverage):
        remaining = max(0.0, 1 - hat)
        studentized.append(error / math.sqrt(s2 * remaining)
                           if s2 > 0 and remaining > 1e-12 else None)
        cooks.append(error * error * hat / (k * s2 * remaining ** 2)
                     if s2 > 0 and remaining > 1e-12 else
                     (0.0 if error == 0 else None))
    out.update({"condition_number": condition_number,
                "condition_warning": (condition_number is None
                                      or condition_number > 1e8),
                "diagnostics": {"leverage": leverage,
                                "studentized_residuals": studentized,
                                "cooks_distance": cooks}})
    if robust:
        meat = [[0.0] * k for _ in range(k)]
        for row, error in zip(fit_design, resid):
            row_leverage = sum(row[i] * inv[i][j] * row[j]
                              for i in range(k) for j in range(k))
            if 1 - row_leverage <= 1e-10:
                raise StatsError("HC3 covariance undefined at leverage 1")
            weight = (error / (1 - row_leverage)) ** 2
            for i in range(k):
                for j in range(k):
                    meat[i][j] += weight * row[i] * row[j]
        temp = [[sum(inv[i][m] * meat[m][j] for m in range(k))
                 for j in range(k)] for i in range(k)]
        cov = [[sum(temp[i][m] * inv[m][j] for m in range(k))
                for j in range(k)] for i in range(k)]
        robust_se = [math.sqrt(max(0.0, cov[i][i])) / column_scales[i]
                     for i in range(k)]
        robust_t = [beta[i] / robust_se[i] if robust_se[i] else None
                    for i in range(k)]
        robust_p = [_t_p(value, dof, "two-sided")
                    if value is not None else None for value in robust_t]
        out.update({"robust_std_errors": robust_se,
                    "robust_t_values": robust_t,
                    "robust_p_values": robust_p,
                    "robust_method": "HC3 sandwich covariance; t reference with residual df"})
    if predict is not None:
        if X is not None:
            raw_prow = [1.0] + nums(predict, "predict")
        else:
            pv = num(predict, "predict")
            raw_prow = [pv ** d for d in range(k)]
        if len(raw_prow) != k:
            raise StatsError("predict has wrong dimension")
        prow = [raw_prow[j] / column_scales[j] for j in range(k)]
        yhat = sum(scaled_beta[j] * prow[j] for j in range(k))
        lev = sum(prow[i] * inv[i][j] * prow[j]
                  for i in range(k) for j in range(k))
        tcrit = distribution("t", "quantile", p=0.975, df=dof)["result"]
        out["prediction"] = {
            "y_hat": yhat,
            "ci_mean_95": [yhat - tcrit * math.sqrt(s2 * lev),
                           yhat + tcrit * math.sqrt(s2 * lev)],
            "pi_95": [yhat - tcrit * math.sqrt(s2 * (1 + lev)),
                      yhat + tcrit * math.sqrt(s2 * (1 + lev))]}
    out["formatted"] = (f"R²={fmt(r2, digits, rounding)}, "
                        f"coefficients={[fmt(c, digits, rounding) for c in beta]}")
    return out


def _sigmoid(value):
    if value >= 0:
        e = math.exp(-value) if value < 746 else 0.0
        return 1 / (1 + e)
    e = math.exp(value) if value > -746 else 0.0
    return e / (1 + e)


def _logistic_loglik(x, y, intercept, slope):
    return -sum(max(eta, 0.0) - yi * eta + math.log1p(math.exp(-abs(eta)))
                for xi, yi in zip(x, y)
                for eta in (intercept + slope * xi,))


def _profile_other(x, y, fixed_value, fixed_parameter):
    free = 0.0
    for _ in range(40):
        score = information = 0.0
        for xi, yi in zip(x, y):
            eta = (fixed_value + free * xi if fixed_parameter == "intercept"
                   else free + fixed_value * xi)
            p = _sigmoid(eta)
            derivative = xi if fixed_parameter == "intercept" else 1.0
            score += (yi - p) * derivative
            information += p * (1 - p) * derivative * derivative
        if abs(score) < 1e-10:
            return free
        if information < 1e-14:
            raise StatsError("profile likelihood is separated at this coefficient")
        free += max(-20.0, min(20.0, score / information))
    raise StatsError("profile nuisance coefficient did not converge")


def _profile_coefficient_interval(x, y, estimate, loglik_hat, confidence,
                                  parameter):
    cutoff = distribution("chi_square", "quantile", p=confidence, df=1)["result"]

    def lr(value):
        nuisance = _profile_other(x, y, value, parameter)
        intercept, slope = ((value, nuisance) if parameter == "intercept"
                            else (nuisance, value))
        return 2 * (loglik_hat - _logistic_loglik(x, y, intercept, slope))

    def endpoint(direction):
        step = 0.25
        inside, outside = estimate, estimate + direction * step
        for _ in range(48):
            try:
                reached = lr(outside) >= cutoff
            except StatsError:
                reached = True
            if reached:
                break
            step *= 2
            outside = estimate + direction * step
        else:
            return None
        lo, hi = sorted((inside, outside))
        for _ in range(52):
            mid = (lo + hi) / 2
            try:
                reached = lr(mid) >= cutoff
            except StatsError:
                reached = True
            if (direction < 0 and reached) or (direction > 0 and not reached):
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    return [endpoint(-1), endpoint(1)]


def logistic_regression(x, y, predict=None, digits=None, rounding="half_even",
                        confidence=0.95, ci_method="wald"):
    """Fit one-feature logistic regression with Wald or profile coefficient CIs."""
    x, y = pair(x, y, 4)
    confidence = num(confidence, "confidence")
    if not 0 < confidence < 1:
        raise StatsError("confidence in (0,1)")
    if set(y) - {0.0, 1.0}:
        raise StatsError("y must be 0/1")
    if len(set(y)) != 2:
        raise StatsError("logistic regression requires both outcome classes")
    if ci_method not in ("wald", "profile"):
        raise StatsError("ci_method must be wald|profile")
    mean_x = statistics.fmean(x)
    scale_x = math.sqrt(statistics.fmean((v - mean_x) ** 2 for v in x))
    if not math.isfinite(scale_x) or scale_x == 0:
        raise StatsError("logistic predictor must vary within finite numeric range")
    sx = [(v - mean_x) / scale_x for v in x]
    b0 = b1 = 0.0
    converged = False
    iterations = 0
    for iteration in range(100):
        iterations = iteration + 1
        g0 = g1 = h00 = h01 = h11 = 0.0
        for xi, yi in zip(sx, y):
            p = _sigmoid(b0 + b1 * xi)
            g0 += yi - p
            g1 += (yi - p) * xi
            w = p * (1 - p)
            h00 += w
            h01 += w * xi
            h11 += w * xi * xi
        det = h00 * h11 - h01 * h01
        if det <= 1e-14:
            raise StatsError("logistic regression singular; possible separation")
        d0, d1 = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        old_ll = _logistic_loglik(sx, y, b0, b1)
        step = 1.0
        while step >= 2 ** -20:
            nb0, nb1 = b0 + step * d0, b1 + step * d1
            if _logistic_loglik(sx, y, nb0, nb1) >= old_ll:
                b0, b1 = nb0, nb1
                break
            step /= 2
        if step < 2 ** -20:
            if abs(d0) + abs(d1) < 1e-8:
                converged = True
                break
            raise StatsError("logistic fit failed to converge; possible separation")
        if abs(step * d0) + abs(step * d1) < 1e-10:
            converged = True
            break
    if not converged:
        raise StatsError("logistic fit did not converge; possible separation")
    h00 = h01 = h11 = 0.0
    min_weight = 1.0
    for xi in sx:
        p = _sigmoid(b0 + b1 * xi)
        weight = p * (1 - p)
        min_weight = min(min_weight, weight)
        h00 += weight
        h01 += weight * xi
        h11 += weight * xi * xi
    det = h00 * h11 - h01 * h01
    if det <= 1e-14:
        raise StatsError("logistic covariance singular; possible separation")
    slope, intercept = b1 / scale_x, b0 - b1 * mean_x / scale_x
    se_slope = math.sqrt(h00 / det) / scale_x
    se_intercept = math.sqrt(max(0.0, (h11 + 2 * mean_x * h01 / scale_x
                                       + mean_x ** 2 * h00 / scale_x ** 2) / det))
    z0, z1 = intercept / se_intercept, slope / se_slope
    p0, p1 = 2 * (1 - _ND.cdf(abs(z0))), 2 * (1 - _ND.cdf(abs(z1)))
    zcrit = _ND.inv_cdf(1 - (1 - confidence) / 2)
    ci0 = [intercept - zcrit * se_intercept,
           intercept + zcrit * se_intercept]
    ci1 = [slope - zcrit * se_slope, slope + zcrit * se_slope]
    loglik = _logistic_loglik(x, y, intercept, slope)
    if ci_method == "profile":
        ci0 = _profile_coefficient_interval(x, y, intercept, loglik,
                                            confidence, "intercept")
        ci1 = _profile_coefficient_interval(x, y, slope, loglik,
                                            confidence, "slope")
    try:
        odds_ratio = math.exp(slope)
        odds_ratio_ci = [None if bound is None else math.exp(bound) for bound in ci1]
    except OverflowError:
        raise StatsError("logistic odds ratio overflow") from None
    out = {"intercept": intercept, "slope": slope,
           "odds_ratio_per_unit": odds_ratio,
           "standard_errors": {"intercept": se_intercept, "slope": se_slope},
           "z_values": {"intercept": z0, "slope": z1},
           "p_values": {"intercept": p0, "slope": p1},
           "coefficient_ci": {"intercept": ci0, "slope": ci1},
           "odds_ratio_ci": odds_ratio_ci,
           "confidence": confidence,
           "inference_method": ("profile likelihood coefficient intervals"
                                if ci_method == "profile" else "Wald normal approximation"),
           "converged": converged, "iterations": iterations,
           "separation_warning": abs(b1) > 15 or min_weight < 1e-8}
    if predict is not None:
        pv = num(predict, "predict")
        out["prediction_probability"] = _sigmoid(intercept + slope * pv)
    out["formatted"] = (f"logit = {fmt(intercept, digits, rounding)} + "
                        f"{fmt(slope, digits, rounding)}x")
    return out


# ---------------------------------------------------------------- hypothesis
def _t_p(t, df, alternative):
    cdf = distribution("t", "cdf", t, df=df)["result"]
    return {"two-sided": 2 * min(cdf, 1 - cdf), "less": cdf,
            "greater": 1 - cdf}[alternative]


def _check_alt(alternative):
    if alternative not in ("two-sided", "less", "greater"):
        raise StatsError("alternative must be two-sided|less|greater")


def _group_posthoc_adjust(method):
    if method in ("bh", "benjamini-hochberg"):
        return "benjamini_hochberg"
    if method not in ("holm", "benjamini_hochberg"):
        raise StatsError("posthoc must be holm|benjamini_hochberg")
    return method


def _posthoc_rows(raw, adjustment, alpha):
    adjusted = _adjust_pvalues([row["p_value"] for row in raw], adjustment)
    for row, value in zip(raw, adjusted):
        row["adjusted_p_value"] = value
        row["significant"] = value < alpha
    return raw


def _kruskal_posthoc(groups, adjustment, alpha):
    pooled = [value for group in groups for value in group]
    ranks = _ranks(pooled)
    means, offset = [], 0
    for group in groups:
        means.append(statistics.fmean(ranks[offset:offset + len(group)]))
        offset += len(group)
    n = len(pooled)
    tie_sum = 0
    counts = {}
    for value in pooled:
        counts[value] = counts.get(value, 0) + 1
    tie_sum = sum(size ** 3 - size for size in counts.values() if size > 1)
    rank_variance = (n * (n + 1) / 12
                     - tie_sum / (12 * (n - 1)))
    raw = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            se = math.sqrt(rank_variance *
                           (1 / len(groups[i]) + 1 / len(groups[j])))
            z = (means[i] - means[j]) / se
            p = 2 * (1 - _ND.cdf(abs(z)))
            raw.append({"group1": i, "group2": j,
                        "mean_rank_difference": means[i] - means[j],
                        "z": z, "p_value": p,
                        "method": "Dunn normal approximation with tie correction"})
    return _posthoc_rows(raw, adjustment, alpha)


def _friedman_pair(a, b):
    diffs = [left - right for left, right in zip(a, b) if left != right]
    n = len(diffs)
    if n == 0:
        return {"n_nonzero": 0, "w_positive": 0.0, "p_value": 1.0,
                "method": "all paired differences zero"}
    ranks = _ranks([abs(value) for value in diffs])
    w_positive = sum(rank for rank, value in zip(ranks, diffs) if value > 0)
    if (1 << n) <= _MAX_EXACT_PERMUTATIONS:
        p = _wilcoxon_exact(ranks, w_positive)
        method = "exact Wilcoxon sign permutation"
    else:
        total_rank = sum(ranks)
        variance = sum(rank * rank for rank in ranks) / 4
        z = (w_positive - total_rank / 2) / math.sqrt(variance)
        p = 2 * (1 - _ND.cdf(abs(z)))
        method = "normal approximation with tied-rank variance"
    return {"n_nonzero": n, "w_positive": w_positive, "p_value": p,
            "method": method}


def _friedman_posthoc(groups, adjustment, alpha):
    raw = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            result = _friedman_pair(groups[i], groups[j])
            raw.append({"group1": i, "group2": j, **result})
    return _posthoc_rows(raw, adjustment, alpha)


_MAX_EXACT_PERMUTATIONS = 100_000


def _mann_whitney_exact(ranks, n1, observed_u):
    n = len(ranks)
    total = math.comb(n, n1)
    if total > _MAX_EXACT_PERMUTATIONS:
        raise StatsError("exact Mann-Whitney exceeds permutation limit")
    n2 = n - n1
    centre = n1 * n2 / 2
    distance = abs(observed_u - centre)
    extreme = 0
    for chosen in itertools.combinations(range(n), n1):
        rank_sum = sum(ranks[i] for i in chosen)
        u = rank_sum - n1 * (n1 + 1) / 2
        if abs(u - centre) >= distance - 1e-12:
            extreme += 1
    return extreme / total


def _wilcoxon_exact(ranks, observed_positive):
    doubled = [round(rank * 2) for rank in ranks]
    total_rank = sum(doubled)
    observed = round(observed_positive * 2)
    distance = abs(observed - total_rank / 2)
    extreme = 0
    count = 1 << len(doubled)
    for mask in range(count):
        rank_sum = sum(rank for i, rank in enumerate(doubled)
                       if mask & (1 << i))
        if abs(rank_sum - total_rank / 2) >= distance - 1e-12:
            extreme += 1
    return extreme / count


def _median_ci(values, confidence):
    ordered = sorted(values)
    n = len(ordered)
    alpha_half = (1 - confidence) / 2

    # P(Binomial(n, .5) <= k-1) is the lower noncoverage tail for
    # [X_(k), X_(n-k+1)]. Find the largest k meeting the requested level.
    lo, hi, best = 1, n // 2, 0
    while lo <= hi:
        k = (lo + hi) // 2
        tail = betainc(n - k + 1, k, 0.5)
        if tail <= alpha_half:
            best = k
            lo = k + 1
        else:
            hi = k - 1
    if best == 0:
        return {"ci": [None, None], "lower_rank": None,
                "upper_rank": None, "achieved_confidence": None,
                "finite": False,
                "note": "sample too small for a finite interval at this confidence"}
    tail = betainc(n - best + 1, best, 0.5)
    return {"ci": [ordered[best - 1], ordered[n - best]],
            "lower_rank": best, "upper_rank": n - best + 1,
            "achieved_confidence": 1 - 2 * tail, "finite": True,
            "method": "exact distribution-free order-statistic interval"}


def hypothesis(test, x=None, y=None, mu0=0.0, p0=None, successes=None,
               trials=None, successes2=None, trials2=None, observed=None,
               expected=None, table=None, groups=None, confidence=0.95,
               alternative="two-sided", method="auto", digits=None,
               rounding="half_even", posthoc="holm"):
    """Run parametric, rank-based and nonparametric tests.

    Kruskal-Wallis compares independent groups with Dunn post-hoc contrasts;
    Friedman compares paired groups with pairwise Wilcoxon contrasts. Those
    post-hoc p-values are adjusted using Holm or Benjamini-Hochberg.
    """
    _check_alt(alternative)
    conf = num(confidence, "confidence")
    if not 0 < conf < 1:
        raise StatsError("confidence in (0,1)")
    alpha = 1 - conf
    zcrit = _ND.inv_cdf(1 - alpha / 2)

    def done(stat_name, stat, p, extra=None):
        out = {"test": test, stat_name: stat, "p_value": p,
               "significant_at_alpha": p < alpha, "alpha": alpha, **(extra or {})}
        out["formatted"] = (f"{stat_name}={fmt(stat, digits, rounding)}, "
                            f"p={fmt(p, digits, rounding)}")
        return out

    if test in ("t_one_sample", "mean_ci"):
        vs = nums(x, "x", 2)
        n, mean, sd = len(vs), statistics.fmean(vs), statistics.stdev(vs)
        if sd == 0:
            raise StatsError("zero variance")
        se = sd / math.sqrt(n)
        tcrit = distribution("t", "quantile", p=1 - alpha / 2, df=n - 1)["result"]
        ci = [mean - tcrit * se, mean + tcrit * se]
        if test == "mean_ci":
            return {"mean": mean, "ci": ci, "confidence": conf, "n": n,
                    "formatted": f"mean={fmt(mean, digits, rounding)}, "
                                 f"{conf:.0%} CI [{fmt(ci[0], digits, rounding)}, "
                                 f"{fmt(ci[1], digits, rounding)}]"}
        t = (mean - num(mu0, "mu0")) / se
        return done("t", t, _t_p(t, n - 1, alternative),
                    {"df": n - 1, "mean": mean, "ci": ci,
                     "cohens_d": (mean - mu0) / sd})
    if test == "median_ci":
        vs = nums(x, "x", 1)
        interval = _median_ci(vs, conf)
        median = statistics.median(vs)
        return {"median": median, **interval, "confidence": conf,
                "n": len(vs),
                "formatted": (
                    f"median={fmt(median, digits, rounding)}, "
                    + (f"{conf:.0%} CI [{fmt(interval['ci'][0], digits, rounding)}, "
                       f"{fmt(interval['ci'][1], digits, rounding)}]"
                       if interval["finite"] else
                       f"{conf:.0%} CI unbounded (sample too small)"))}
    if test in ("variance_ci", "sd_ci"):
        vs = nums(x, "x", 2)
        sample_variance = statistics.variance(vs)
        df = len(vs) - 1
        qlo = distribution("chi_square", "quantile", p=alpha / 2,
                           df=df)["result"]
        qhi = distribution("chi_square", "quantile", p=1 - alpha / 2,
                           df=df)["result"]
        variance_ci = [df * sample_variance / qhi,
                       df * sample_variance / qlo]
        sd_ci = [math.sqrt(variance_ci[0]), math.sqrt(variance_ci[1])]
        result = {"variance": sample_variance,
                  "sd": math.sqrt(sample_variance),
                  "variance_ci": variance_ci, "sd_ci": sd_ci,
                  "confidence": conf, "df": df,
                  "method": "chi-square; assumes normally distributed data",
                  "n": len(vs)}
        chosen = sd_ci if test == "sd_ci" else variance_ci
        label = "sd" if test == "sd_ci" else "variance"
        result["formatted"] = (
            f"{label}={fmt(math.sqrt(sample_variance) if test == 'sd_ci' else sample_variance, digits, rounding)}, "
            f"{conf:.0%} CI [{fmt(chosen[0], digits, rounding)}, "
            f"{fmt(chosen[1], digits, rounding)}]")
        return result
    if test in ("t_two_sample", "t_welch", "t_paired"):
        if test == "t_paired":
            a, b = pair(x, y)
            d = [i - j for i, j in zip(a, b)]
            return hypothesis("t_one_sample", x=d, mu0=mu0, confidence=conf,
                              alternative=alternative, digits=digits,
                              rounding=rounding) | {"test": test}
        a, b = nums(x, "x", 2), nums(y, "y", 2)
        na, nb = len(a), len(b)
        ma, mb = statistics.fmean(a), statistics.fmean(b)
        va, vb = statistics.variance(a), statistics.variance(b)
        if test == "t_welch":
            se = math.sqrt(va / na + vb / nb)
            df = (va / na + vb / nb) ** 2 / (
                (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
            pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
        else:
            pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
            se = pooled * math.sqrt(1 / na + 1 / nb)
            df = na + nb - 2
        if se == 0:
            raise StatsError("zero variance")
        t = (ma - mb) / se
        d = (ma - mb) / pooled if pooled else None
        g = d * (1 - 3 / (4 * (na + nb) - 9)) if d is not None else None
        return done("t", t, _t_p(t, df, alternative),
                    {"df": df, "mean_x": ma, "mean_y": mb, "difference": ma - mb,
                     "cohens_d": d, "hedges_g": g})
    if test == "z_one_sample":
        vs = nums(x, "x", 2)
        sigma = num(p0, "p0 (population sigma)")
        if sigma <= 0:
            raise StatsError("sigma > 0")
        z = (statistics.fmean(vs) - num(mu0, "mu0")) / (sigma / math.sqrt(len(vs)))
        cdf = _ND.cdf(z)
        p = {"two-sided": 2 * min(cdf, 1 - cdf), "less": cdf,
             "greater": 1 - cdf}[alternative]
        return done("z", z, p, {"mean": statistics.fmean(vs)})
    if test in ("proportion_z", "proportion_ci"):
        s, n = _int(num(successes, "successes")), _int(num(trials, "trials"))
        if n <= 0 or not 0 <= s <= n:
            raise StatsError("0<=successes<=trials, trials>0")
        phat = s / n
        # Wilson interval
        den = 1 + zcrit ** 2 / n
        centre = (phat + zcrit ** 2 / (2 * n)) / den
        half = zcrit * math.sqrt(phat * (1 - phat) / n
                                 + zcrit ** 2 / (4 * n * n)) / den
        ci = [max(0, centre - half), min(1, centre + half)]
        if test == "proportion_ci":
            return {"proportion": phat, "ci_wilson": ci, "confidence": conf,
                    "formatted": f"p={fmt(phat, digits, rounding)}, "
                                 f"{conf:.0%} CI [{fmt(ci[0], digits, rounding)}, "
                                 f"{fmt(ci[1], digits, rounding)}]"}
        if successes2 is not None:
            s2, n2 = _int(num(successes2)), _int(num(trials2))
            p2 = s2 / n2
            pool = (s + s2) / (n + n2)
            se = math.sqrt(pool * (1 - pool) * (1 / n + 1 / n2))
            if se == 0:
                raise StatsError("zero variance")
            z = (phat - p2) / se
            extra = {"proportion": phat, "proportion2": p2, "difference": phat - p2}
        else:
            p0v = num(p0, "p0")
            if not 0 < p0v < 1:
                raise StatsError("p0 in (0,1)")
            z = (phat - p0v) / math.sqrt(p0v * (1 - p0v) / n)
            extra = {"proportion": phat, "ci_wilson": ci}
        cdf = _ND.cdf(z)
        p = {"two-sided": 2 * min(cdf, 1 - cdf), "less": cdf,
             "greater": 1 - cdf}[alternative]
        return done("z", z, p, extra)
    if test == "chi_square_gof":
        obs = nums(observed, "observed", 2)
        exp = nums(expected, "expected", 2)
        if len(obs) != len(exp) or any(e <= 0 for e in exp):
            raise StatsError("observed/expected equal length, expected>0")
        chi2 = sum((o - e) ** 2 / e for o, e in zip(obs, exp))
        df = len(obs) - 1
        p = 1 - distribution("chi_square", "cdf", chi2, df=df)["result"]
        return done("chi_square", chi2, p, {"df": df})
    if test == "chi_square_independence":
        if not isinstance(table, list) or len(table) < 2:
            raise StatsError("table must be >=2 rows")
        rows = [nums(r, "table row", 2) for r in table]
        cols = len(rows[0])
        if any(len(r) != cols for r in rows) or any(v < 0 for r in rows for v in r):
            raise StatsError("table rectangular, non-negative")
        rt = [sum(r) for r in rows]
        ct = [sum(rows[i][j] for i in range(len(rows))) for j in range(cols)]
        total = sum(rt)
        if total == 0 or 0 in rt or 0 in ct:
            raise StatsError("table margins must be positive")
        chi2 = sum((rows[i][j] - rt[i] * ct[j] / total) ** 2
                   / (rt[i] * ct[j] / total)
                   for i in range(len(rows)) for j in range(cols))
        df = (len(rows) - 1) * (cols - 1)
        p = 1 - distribution("chi_square", "cdf", chi2, df=df)["result"]
        cramers = math.sqrt(chi2 / (total * min(len(rows) - 1, cols - 1)))
        return done("chi_square", chi2, p, {"df": df, "cramers_v": cramers})
    if test == "kruskal_wallis":
        if not isinstance(groups, list) or len(groups) < 3:
            raise StatsError("Kruskal-Wallis requires at least 3 groups")
        gs = [nums(group, f"groups[{i}]", 1)
              for i, group in enumerate(groups)]
        adjustment = _group_posthoc_adjust(posthoc)
        pooled = [value for group in gs for value in group]
        ranks = _ranks(pooled)
        n = len(pooled)
        rank_sums, offset = [], 0
        for group in gs:
            rank_sums.append(sum(ranks[offset:offset + len(group)]))
            offset += len(group)
        h = (12 / (n * (n + 1))
             * sum(rank_sum ** 2 / len(group)
                   for rank_sum, group in zip(rank_sums, gs))
             - 3 * (n + 1))
        counts = {}
        for value in pooled:
            counts[value] = counts.get(value, 0) + 1
        tie_sum = sum(size ** 3 - size for size in counts.values()
                      if size > 1)
        tie_correction = 1 - tie_sum / (n ** 3 - n)
        if tie_correction <= 0:
            raise StatsError("Kruskal-Wallis undefined when all observations tie")
        h = max(0.0, h / tie_correction)
        df = len(gs) - 1
        p = distribution("chi_square", "sf", h, df=df)["result"]
        comparisons = _kruskal_posthoc(gs, adjustment, alpha)
        return done("H", h, p, {
            "df": df, "group_sizes": [len(group) for group in gs],
            "tie_correction": tie_correction,
            "epsilon_squared": (max(0.0, (h - len(gs) + 1)
                                    / (n - len(gs)))
                                if n > len(gs) else None),
            "posthoc_adjustment": adjustment, "posthoc": comparisons,
            "method": "Kruskal-Wallis rank-sum test with tie correction"})
    if test == "friedman":
        if not isinstance(groups, list) or len(groups) < 3:
            raise StatsError("Friedman requires at least 3 paired groups")
        gs = [nums(group, f"groups[{i}]", 2)
              for i, group in enumerate(groups)]
        if len({len(group) for group in gs}) != 1:
            raise StatsError("Friedman groups must have equal lengths")
        adjustment = _group_posthoc_adjust(posthoc)
        k, n = len(gs), len(gs[0])
        rank_sums = [0.0] * k
        tie_sum = 0
        for subject in range(n):
            ranks = _ranks([group[subject] for group in gs])
            for treatment, rank in enumerate(ranks):
                rank_sums[treatment] += rank
            counts = {}
            for group in gs:
                value = group[subject]
                counts[value] = counts.get(value, 0) + 1
            tie_sum += sum(size ** 3 - size for size in counts.values()
                           if size > 1)
        tie_correction = 1 - tie_sum / (n * k * (k ** 2 - 1))
        if tie_correction <= 0:
            raise StatsError("Friedman statistic undefined when all within-subject values tie")
        q = (12 / (n * k * (k + 1)) * sum(v * v for v in rank_sums)
             - 3 * n * (k + 1)) / tie_correction
        q = max(0.0, q)
        df = k - 1
        p = distribution("chi_square", "sf", q, df=df)["result"]
        comparisons = _friedman_posthoc(gs, adjustment, alpha)
        return done("chi_square", q, p, {
            "df": df, "subjects": n, "conditions": k,
            "rank_sums": rank_sums, "tie_correction": tie_correction,
            "posthoc_adjustment": adjustment, "posthoc": comparisons,
            "method": "Friedman rank test with within-subject tie correction"})
    if test == "anova_oneway":
        if not isinstance(groups, list) or len(groups) < 2:
            raise StatsError("groups >= 2")
        gs = [nums(g, "group", 2) for g in groups]
        allv = [v for g in gs for v in g]
        grand = statistics.fmean(allv)
        ssb = sum(len(g) * (statistics.fmean(g) - grand) ** 2 for g in gs)
        ssw = sum(sum((v - statistics.fmean(g)) ** 2 for v in g) for g in gs)
        dfb, dfw = len(gs) - 1, len(allv) - len(gs)
        if ssw == 0:
            raise StatsError("zero within-group variance")
        f = (ssb / dfb) / (ssw / dfw)
        p = 1 - distribution("f", "cdf", f, df=dfb, df2=dfw)["result"]
        return done("F", f, p, {"df_between": dfb, "df_within": dfw,
                                "eta_squared": ssb / (ssb + ssw),
                                "group_means": [statistics.fmean(g) for g in gs]})
    if test == "mann_whitney":
        a, b = nums(x, "x"), nums(y, "y")
        ranks = _ranks(a + b)
        ra = sum(ranks[:len(a)])
        u1 = ra - len(a) * (len(a) + 1) / 2
        u2 = len(a) * len(b) - u1
        u = min(u1, u2)
        mu_u = len(a) * len(b) / 2
        if method not in ("auto", "exact", "asymptotic"):
            raise StatsError("method must be auto|exact|asymptotic")
        permutations = math.comb(len(a) + len(b), len(a))
        exact = method == "exact" or (method == "auto"
                                       and permutations <= _MAX_EXACT_PERMUTATIONS)
        if exact:
            p = _mann_whitney_exact(ranks, len(a), u1)
            return done("U", u, p, {"U_x": u1, "U_y": u2,
                                    "method": "exact permutation",
                                    "note": "two-sided exact permutation p-value; ties retained"})
        sd_u = math.sqrt(len(a) * len(b) * (len(a) + len(b) + 1) / 12)
        z = (u - mu_u) / sd_u if sd_u else 0.0
        p = 2 * min(_ND.cdf(z), 1 - _ND.cdf(z))
        return done("U", u, p, {"U_x": u1, "U_y": u2, "z_approx": z,
                                "method": "normal approximation",
                                "note": "p via normal approximation; no tie correction"})
    if test == "wilcoxon":
        a, b = pair(x, y)
        diffs = [i - j for i, j in zip(a, b) if i != j]
        if not diffs:
            raise StatsError("all differences zero")
        ranks = _ranks([abs(d) for d in diffs])
        wpos = sum(r for r, d in zip(ranks, diffs) if d > 0)
        wneg = sum(r for r, d in zip(ranks, diffs) if d < 0)
        w = min(wpos, wneg)
        n = len(diffs)
        if method not in ("auto", "exact", "asymptotic"):
            raise StatsError("method must be auto|exact|asymptotic")
        exact = method == "exact" or (method == "auto"
                                       and (1 << n) <= _MAX_EXACT_PERMUTATIONS)
        if exact:
            p = _wilcoxon_exact(ranks, wpos)
            return done("W", w, p, {"W_positive": wpos,
                                    "W_negative": wneg,
                                    "method": "exact sign permutation",
                                    "note": "two-sided exact sign-permutation p-value; zero differences omitted"})
        mu_w, sd_w = n * (n + 1) / 4, math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        z = (w - mu_w) / sd_w
        p = 2 * min(_ND.cdf(z), 1 - _ND.cdf(z))
        return done("W", w, p, {"W_positive": wpos, "W_negative": wneg,
                                "method": "normal approximation",
                                "note": "p via normal approximation"})
    if test == "sample_size_mean":
        sigma, margin = num(p0, "p0 (sigma)"), num(mu0, "mu0 (margin)")
        if sigma <= 0 or margin <= 0:
            raise StatsError("sigma, margin > 0")
        n = math.ceil((zcrit * sigma / margin) ** 2)
        return {"result": n, "formatted": str(n)}
    if test == "sample_size_proportion":
        margin = num(mu0, "mu0 (margin)")
        phat = num(p0, "p0 (anticipated p, 0.5 worst case)") if p0 is not None else 0.5
        if margin <= 0 or not 0 < phat < 1:
            raise StatsError("margin>0, p in (0,1)")
        n = math.ceil(zcrit ** 2 * phat * (1 - phat) / margin ** 2)
        return {"result": n, "formatted": str(n)}
    raise StatsError(f"unknown hypothesis test: {test}")


# ---------------------------------------------------------------- timeseries
def timeseries(op, values, window=None, periods=None, alpha=None, lag=1,
               digits=None, rounding="half_even"):
    vs = nums(values, "values", 2)
    if op == "deltas":
        r = [vs[i + 1] - vs[i] for i in range(len(vs) - 1)]
        return {"result": r, "formatted": str([fmt(v, digits, rounding) for v in r])}
    if op == "percent_changes":
        if any(v == 0 for v in vs[:-1]):
            raise StatsError("percent change from 0 undefined")
        r = [(vs[i + 1] - vs[i]) / abs(vs[i]) * 100 for i in range(len(vs) - 1)]
        return {"result": r, "formatted": str([fmt(v, digits, rounding) + "%" for v in r])}
    if op in ("rolling_mean", "rolling_median", "rolling_sd"):
        w = _int(num(window, "window"), "window")
        if not 1 <= w <= len(vs):
            raise StatsError("window 1..len(values)")
        fn = {"rolling_mean": statistics.fmean,
              "rolling_median": statistics.median,
              "rolling_sd": lambda s: statistics.pstdev(s)}[op]
        r = [fn(vs[i:i + w]) for i in range(len(vs) - w + 1)]
        return {"result": r, "formatted": str([fmt(v, digits, rounding) for v in r])}
    if op == "ema":
        a = num(alpha, "alpha")
        if not 0 < a <= 1:
            raise StatsError("alpha in (0,1]")
        out, cur = [], vs[0]
        for v in vs:
            cur = a * v + (1 - a) * cur if out else v
            out.append(cur)
        return {"result": out, "formatted": str([fmt(v, digits, rounding) for v in out])}
    if op == "cagr":
        per = num(periods, "periods") if periods is not None else len(vs) - 1
        if vs[0] <= 0 or vs[-1] < 0 or per <= 0:
            raise StatsError("CAGR needs start>0, end>=0, periods>0")
        r = (vs[-1] / vs[0]) ** (1 / per) - 1
        return _out({"result": r * 100, "rate": r},
                    fmt(r * 100, digits, rounding, percent=True))
    if op == "compound_projection":
        per = _int(num(periods, "periods"), "periods")
        rate = num(alpha, "alpha (rate per period, e.g. 0.05)")
        if per < 0 or per > 10000:
            raise StatsError("periods 0..10000")
        r = [vs[-1] * (1 + rate) ** i for i in range(1, per + 1)]
        return {"result": r, "formatted": str([fmt(v, digits, rounding) for v in r])}
    if op == "linear_forecast":
        per = _int(num(periods, "periods"), "periods")
        reg = regression(x=list(range(len(vs))), y=vs)
        b0, b1 = reg["coefficients"]
        r = [b0 + b1 * (len(vs) + i) for i in range(per)]
        return {"result": r, "slope": b1, "intercept": b0,
                "r_squared": reg["r_squared"],
                "formatted": str([fmt(v, digits, rounding) for v in r])}
    if op == "moving_average_forecast":
        w = _int(num(window, "window"), "window")
        per = _int(num(periods, "periods"), "periods")
        if not 1 <= w <= len(vs):
            raise StatsError("window 1..len(values)")
        hist, out = vs[:], []
        for _ in range(per):
            nxt = statistics.fmean(hist[-w:])
            out.append(nxt)
            hist.append(nxt)
        return {"result": out, "formatted": str([fmt(v, digits, rounding) for v in out])}
    if op == "autocorrelation":
        k = _int(num(lag, "lag"), "lag")
        if not 1 <= k < len(vs):
            raise StatsError("lag 1..len-1")
        r, _, _, _ = _pearson(vs[:-k], vs[k:])
        return _out(r, digits=digits, rounding=rounding)
    if op == "rebase_index":
        if vs[0] == 0:
            raise StatsError("base value 0")
        base = num(alpha, "alpha (index base)") if alpha is not None else 100.0
        r = [v / vs[0] * base for v in vs]
        return {"result": r, "formatted": str([fmt(v, digits, rounding) for v in r])}
    if op == "summary":
        d = [vs[i + 1] - vs[i] for i in range(len(vs) - 1)]
        out = {"start": vs[0], "end": vs[-1], "total_change": vs[-1] - vs[0],
               "mean_delta": statistics.fmean(d), "min": min(vs), "max": max(vs)}
        if vs[0] != 0:
            out["total_percent_change"] = (vs[-1] - vs[0]) / abs(vs[0]) * 100
        out["formatted"] = (f"{fmt(vs[0], digits, rounding)} → "
                            f"{fmt(vs[-1], digits, rounding)} "
                            f"({fmt(out['total_change'], digits, rounding)})")
        return out
    raise StatsError(f"unknown timeseries op: {op}")


# ---------------------------------------------------------------- bayes
def bayes(op, prior=None, sensitivity=None, specificity=None,
          likelihood_true=None, likelihood_false=None, evidence=None,
          alpha_prior=1.0, beta_prior=1.0, successes=None, trials=None,
          credible=0.95, training=None, features=None, digits=None,
          rounding="half_even"):
    if op == "theorem":
        pr = num(prior, "prior")
        if not 0 <= pr <= 1:
            raise StatsError("prior in [0,1]")
        if sensitivity is not None or specificity is not None:
            se, sp = num(sensitivity, "sensitivity"), num(specificity, "specificity")
            lt, lf = se, 1 - sp
        else:
            lt = num(likelihood_true, "likelihood_true")
            lf = num(likelihood_false, "likelihood_false")
        den = lt * pr + lf * (1 - pr)
        if den == 0:
            raise StatsError("evidence has zero probability under both hypotheses")
        post = lt * pr / den
        return _out({"result": post, "posterior": post,
                     "prior": pr, "evidence_probability": den},
                    fmt(post, digits, rounding))
    if op == "posterior_odds":
        pr = num(prior, "prior")
        if not 0 < pr < 1:
            raise StatsError("prior in (0,1)")
        if not isinstance(evidence, list) or not evidence:
            raise StatsError("evidence: list of likelihood ratios")
        odds = pr / (1 - pr)
        steps = []
        for lr in evidence:
            lr = num(lr, "likelihood ratio")
            if lr < 0:
                raise StatsError("likelihood ratio >= 0")
            odds *= lr
            steps.append(odds / (1 + odds))
        post = odds / (1 + odds)
        return _out({"result": post, "posterior": post,
                     "posterior_odds": odds, "steps": steps},
                    fmt(post, digits, rounding))
    if op == "beta_binomial":
        a0, b0 = num(alpha_prior, "alpha_prior"), num(beta_prior, "beta_prior")
        s, n = _int(num(successes, "successes")), _int(num(trials, "trials"))
        if a0 <= 0 or b0 <= 0 or n < 0 or not 0 <= s <= n:
            raise StatsError("alpha,beta>0; 0<=successes<=trials")
        a, b = a0 + s, b0 + n - s
        mean = a / (a + b)
        mode = (a - 1) / (a + b - 2) if a > 1 and b > 1 else None
        tail = (1 - num(credible, "credible")) / 2
        lo = distribution("beta", "quantile", p=tail, a=a, b=b)["result"]
        hi = distribution("beta", "quantile", p=1 - tail, a=a, b=b)["result"]
        out = {"posterior_alpha": a, "posterior_beta": b, "mean": mean,
               "mode": mode, "credible_interval": [lo, hi],
               "credible_level": credible,
               "predictive_next_success": mean,
               "variance": a * b / ((a + b) ** 2 * (a + b + 1))}
        out["formatted"] = (f"posterior mean={fmt(mean, digits, rounding)}, "
                            f"{credible:.0%} CI [{fmt(lo, digits, rounding)}, "
                            f"{fmt(hi, digits, rounding)}]")
        return out
    if op == "bayes_factor":
        lt = num(likelihood_true, "likelihood_true (marginal, H1)")
        lf = num(likelihood_false, "likelihood_false (marginal, H0)")
        if lf == 0:
            raise StatsError("division by zero")
        bf = lt / lf
        label = ("decisive for H1" if bf > 100 else "very strong for H1" if bf > 30
                 else "strong for H1" if bf > 10 else "moderate for H1" if bf > 3
                 else "anecdotal for H1" if bf > 1 else "anecdotal for H0" if bf > 1 / 3
                 else "moderate for H0" if bf > 1 / 10 else "strong for H0"
                 if bf > 1 / 30 else "very strong for H0" if bf > 1 / 100
                 else "decisive for H0")
        return _out({"result": bf, "interpretation": label},
                    f"BF={fmt(bf, digits, rounding)} ({label})")
    if op == "naive_bayes":
        # training: [{"label": ..., "features": {name: value}}]
        # features: {name: value} to classify. Numeric values -> Gaussian,
        # strings -> categorical with Laplace smoothing.
        if not isinstance(training, list) or len(training) < 2 \
                or not isinstance(features, dict) or not features:
            raise StatsError("training list >=2 and features dict required")
        labels = {}
        for row in training:
            if not isinstance(row, dict) or "label" not in row \
                    or not isinstance(row.get("features"), dict):
                raise StatsError("training rows: {label, features}")
            labels.setdefault(str(row["label"]), []).append(row["features"])
        scores = {}
        for label, rows in labels.items():
            logp = math.log(len(rows) / len(training))
            for fname, fval in features.items():
                vals = [r[fname] for r in rows if fname in r]
                if not vals:
                    continue
                if isinstance(fval, (int, float)) and all(
                        isinstance(v, (int, float)) for v in vals):
                    mu = statistics.fmean(vals)
                    var = statistics.pvariance(vals) or 1e-9
                    logp += -0.5 * (math.log(2 * math.pi * var)
                                    + (fval - mu) ** 2 / var)
                else:
                    cats = {str(r[fname]) for r in training
                            for r in [r["features"]] if fname in r}
                    count = sum(1 for v in vals if str(v) == str(fval))
                    logp += math.log((count + 1) / (len(vals) + len(cats)))
            scores[label] = logp
        mx = max(scores.values())
        probs = {k: math.exp(v - mx) for k, v in scores.items()}
        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}
        best = max(probs, key=probs.get)
        return {"result": best, "probabilities": probs,
                "formatted": f"{best} ({fmt(probs[best] * 100, digits, rounding)}%)"}
    raise StatsError(f"unknown bayes op: {op}")
