#!/usr/bin/env python3
"""Exact polynomial / functional algebra. Fractions throughout.

Polynomials are coefficient lists, lowest degree first:
[1, 2, 1] = 1 + 2x + x^2. Strings like "x^2+2x+1" are also accepted.
"""
import ast
import cmath
import math
import re
from fractions import Fraction

from core import StatsError, evaluate, fmt, num


def _frac(v):
    if isinstance(v, str):
        return Fraction(v)
    if isinstance(v, (int, float)):
        return Fraction(str(v))
    raise StatsError("coefficients must be numbers or fraction strings")


def parse_poly(p):
    if isinstance(p, list):
        if not p or len(p) > 51:
            raise StatsError("polynomial coefficient list 1..51")
        return _trim([_frac(c) for c in p])
    if not isinstance(p, str) or not p.strip() or len(p) > 500:
        raise StatsError("polynomial must be coefficient list or string")
    s = p.replace(" ", "").replace("-", "+-").replace("**", "^")
    coeffs = {}
    for term in s.split("+"):
        if not term:
            continue
        m = re.fullmatch(r"([+-]?\d*(?:\.\d+)?(?:/\d+)?)?x(?:\^(\d+))?", term)
        if m and ("x" in term):
            c = m.group(1)
            coef = Fraction(1) if c in (None, "", "+") else \
                Fraction(-1) if c == "-" else Fraction(c)
            deg = int(m.group(2) or 1)
        elif re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:/\d+)?", term):
            coef, deg = Fraction(term), 0
        else:
            raise StatsError(f"cannot parse polynomial term: {term!r}")
        if deg > 50:
            raise StatsError("degree <= 50")
        coeffs[deg] = coeffs.get(deg, Fraction(0)) + coef
    if not coeffs:
        raise StatsError("empty polynomial")
    return _trim([coeffs.get(i, Fraction(0)) for i in range(max(coeffs) + 1)])


def _trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p or [Fraction(0)]


def poly_str(p, var="x"):
    p = _trim(p)
    if all(c == 0 for c in p):
        return "0"
    parts = []
    for deg in range(len(p) - 1, -1, -1):
        c = p[deg]
        if c == 0:
            continue
        mag = "" if abs(c) == 1 and deg > 0 else str(abs(c))
        term = mag + (var if deg == 1 else f"{var}^{deg}" if deg > 1 else "")
        parts.append(("-" if c < 0 else "+", term))
    out = parts[0][1] if parts[0][0] == "+" else "-" + parts[0][1]
    for sign, term in parts[1:]:
        out += f" {sign} {term}"
    return out


def _add(a, b, sign=1):
    n = max(len(a), len(b))
    return _trim([(a[i] if i < len(a) else 0)
                  + sign * (b[i] if i < len(b) else 0) for i in range(n)])


def _mul(a, b):
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        for j, cb in enumerate(b):
            out[i + j] += ca * cb
    return _trim(out)


def _divmod(a, b):
    if all(c == 0 for c in b):
        raise StatsError("division by zero polynomial")
    a = _trim(a)[:]
    q = [Fraction(0)] * max(1, len(a) - len(b) + 1)
    while len(a) >= len(b) and any(c != 0 for c in a):
        deg = len(a) - len(b)
        coef = a[-1] / b[-1]
        q[deg] = coef
        for i in range(len(b)):
            a[deg + i] -= coef * b[i]
        a = _trim(a)
        if len(a) == 1 and a[0] == 0:
            break
    return _trim(q), _trim(a)


def _eval_poly(p, x):
    return sum(c * x ** i for i, c in enumerate(p))


def _deriv(p):
    return _trim([p[i] * i for i in range(1, len(p))] or [Fraction(0)])


def _integ(p):
    return _trim([Fraction(0)] + [p[i] / (i + 1) for i in range(len(p))])


def _rational_roots(p):
    """All rational roots with multiplicity, via rational root theorem."""
    p = _trim(p)
    roots = []
    while len(p) > 1 and p[0] == 0:
        roots.append(Fraction(0))
        p = _trim(p[1:])
    while len(p) > 1:
        # clear denominators
        from math import gcd
        den = 1
        for c in p:
            den = den * c.denominator // gcd(den, c.denominator)
        ints = [int(c * den) for c in p]
        a0, an = abs(ints[0]), abs(ints[-1])
        cand = set()
        for d1 in range(1, a0 + 1):
            if a0 % d1 == 0:
                for d2 in range(1, an + 1):
                    if an % d2 == 0:
                        cand.add(Fraction(d1, d2))
                        cand.add(Fraction(-d1, d2))
        found = None
        for r in sorted(cand, key=lambda v: (abs(v), v)):
            if _eval_poly(p, r) == 0:
                found = r
                break
        if found is None:
            break
        roots.append(found)
        p, rem = _divmod(p, [-found, Fraction(1)])
        assert all(c == 0 for c in rem)
    return roots, p


def _numeric_roots(p):
    """Durand-Kerner for remaining factor; returns complex roots."""
    deg = len(p) - 1
    if deg <= 0:
        return []
    coeffs = [complex(c / p[-1]) for c in p]
    roots = [cmath.exp(2j * math.pi * i / deg) * (1 + 0.1 * i)
             for i in range(deg)]
    for _ in range(500):
        delta = 0.0
        for i in range(deg):
            val = sum(coeffs[j] * roots[i] ** j for j in range(deg + 1))
            den = 1 + 0j
            for j in range(deg):
                if j != i:
                    den *= roots[i] - roots[j]
            step = val / den if den else 0
            roots[i] -= step
            delta = max(delta, abs(step))
        if delta < 1e-14:
            break
    return roots


def _root_json(r):
    if isinstance(r, Fraction):
        return {"exact": str(r), "value": float(r)}
    if abs(r.imag) < 1e-9:
        return {"value": r.real}
    return {"real": r.real, "imag": r.imag}


def factor(p):
    p = parse_poly(p)
    if all(c == 0 for c in p):
        return {"result": "0", "factors": [], "formatted": "0"}
    roots, rest = _rational_roots(p)
    # leading coefficient of remaining factor carries the constant
    factors = []
    for r in roots:
        factors.append(f"(x - {r})" if r >= 0 else f"(x + {abs(r)})")
    if len(rest) > 1:
        factors.append(f"({poly_str(rest)})")
        lead = Fraction(1)
    else:
        lead = rest[0]
    text = " * ".join(factors) if factors else str(lead)
    if lead != 1 and factors:
        text = f"{lead} * " + text
    return {"result": text, "factors": factors,
            "leading_coefficient": str(lead),
            "rational_roots": [str(r) for r in roots],
            "remaining_factor": poly_str(rest), "formatted": text}


def solve_poly(p):
    p = parse_poly(p)
    if len(p) == 1:
        if p[0] == 0:
            return {"result": "all real numbers (identity)",
                    "formatted": "all real numbers"}
        return {"result": [], "formatted": "no solution"}
    roots, rest = _rational_roots(p)
    out = [_root_json(r) for r in roots]
    if len(rest) > 1:
        out += [_root_json(r) for r in _numeric_roots(rest)]
    # deterministic order: real ascending, then complex by (real, imag)
    out.sort(key=lambda r: (r.get("value", r.get("real", 0)),
                            r.get("imag", 0)))
    text = ", ".join(r.get("exact", fmt(r.get("value", 0))) if "imag" not in r
                     else f"{fmt(r['real'])} {'+' if r['imag'] >= 0 else '-'} "
                          f"{fmt(abs(r['imag']))}i" for r in out)
    return {"result": out, "formatted": f"x = {text}" if text else "no solution"}


def _matrix(m, name="matrix"):
    if not isinstance(m, list) or not m or len(m) > 20:
        raise StatsError(f"{name} must be a list of 1..20 rows")
    rows = []
    for r in m:
        if not isinstance(r, list) or not r or len(r) > 20:
            raise StatsError(f"{name} rows must be lists of 1..20")
        rows.append([_frac(v) for v in r])
    if any(len(r) != len(rows[0]) for r in rows):
        raise StatsError(f"{name} must be rectangular")
    return rows


def _rref(M):
    M = [row[:] for row in M]
    rows, cols = len(M), len(M[0])
    pivots, r = [], 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        d = M[r][c]
        M[r] = [v / d for v in M[r]]
        for i in range(rows):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [v - f * w for v, w in zip(M[i], M[r])]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    return M, pivots


def _det(M):
    n = len(M)
    if any(len(r) != n for r in M):
        raise StatsError("determinant needs a square matrix")
    M = [row[:] for row in M]
    det = Fraction(1)
    for c in range(n):
        piv = next((i for i in range(c, n) if M[i][c] != 0), None)
        if piv is None:
            return Fraction(0)
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            det = -det
        det *= M[c][c]
        for i in range(c + 1, n):
            f = M[i][c] / M[c][c]
            M[i] = [v - f * w for v, w in zip(M[i], M[c])]
    return det


def algebra(op, p=None, q=None, matrix=None, vector=None, x=None,
            expression=None, variable="x", a=None, b=None, n=None,
            digits=None, rounding="half_even"):
    if op in ("simplify", "expand"):
        poly = parse_poly(p)
        return {"result": poly_str(poly, variable),
                "coefficients": [str(c) for c in poly],
                "degree": len(poly) - 1, "formatted": poly_str(poly, variable)}
    if op in ("add", "subtract", "multiply", "divide"):
        pa, pb = parse_poly(p), parse_poly(q)
        if op == "add":
            r = _add(pa, pb)
        elif op == "subtract":
            r = _add(pa, pb, -1)
        elif op == "multiply":
            r = _mul(pa, pb)
        else:
            quo, rem = _divmod(pa, pb)
            return {"quotient": poly_str(quo, variable),
                    "remainder": poly_str(rem, variable),
                    "formatted": f"{poly_str(quo, variable)}"
                                 + (f" + ({poly_str(rem, variable)})/({poly_str(pb, variable)})"
                                    if any(c != 0 for c in rem) else "")}
        return {"result": poly_str(r, variable),
                "coefficients": [str(c) for c in r],
                "formatted": poly_str(r, variable)}
    if op == "factor":
        return factor(p)
    if op == "solve":
        return solve_poly(p)
    if op == "evaluate_poly":
        poly, xv = parse_poly(p), _frac(x)
        r = _eval_poly(poly, xv)
        return {"result": float(r), "exact": str(r), "formatted": str(r)}
    if op == "derivative":
        if expression:
            return _numeric_derivative(expression, variable, x, digits, rounding)
        r = _deriv(parse_poly(p))
        return {"result": poly_str(r, variable),
                "coefficients": [str(c) for c in r],
                "formatted": poly_str(r, variable)}
    if op == "integral":
        if expression:
            return _numeric_integral(expression, variable, a, b, n,
                                     digits, rounding)
        r = _integ(parse_poly(p))
        return {"result": poly_str(r, variable) + " + C",
                "coefficients": [str(c) for c in r],
                "formatted": poly_str(r, variable) + " + C"}
    if op == "definite_integral_poly":
        anti = _integ(parse_poly(p))
        r = _eval_poly(anti, _frac(b)) - _eval_poly(anti, _frac(a))
        return {"result": float(r), "exact": str(r), "formatted": str(r)}
    if op == "compose":
        # p(q(x))
        outer, inner = parse_poly(p), parse_poly(q)
        result = [Fraction(0)]
        power = [Fraction(1)]
        for c in outer:
            result = _add(result, [c * v for v in power])
            power = _mul(power, inner)
        return {"result": poly_str(result, variable),
                "coefficients": [str(c) for c in result],
                "formatted": poly_str(result, variable)}
    if op == "inverse_linear":
        poly = parse_poly(p)
        if len(poly) != 2 or poly[1] == 0:
            raise StatsError("inverse_linear needs a degree-1 polynomial")
        # y = m x + c  ->  x = (y - c)/m
        inv = [-poly[0] / poly[1], Fraction(1) / poly[1]]
        return {"result": poly_str(inv, variable),
                "coefficients": [str(c) for c in inv],
                "formatted": poly_str(inv, variable)}
    if op == "simplify_rational":
        # cancel common rational-root factors of p/q
        pa, pb = parse_poly(p), parse_poly(q)
        ra, _ = _rational_roots(pa)
        rb, _ = _rational_roots(pb)
        common = []
        for r in ra:
            if r in rb:
                common.append(r)
                rb.remove(r)
        for r in common:
            pa, _ = _divmod(pa, [-r, Fraction(1)])
            pb, _ = _divmod(pb, [-r, Fraction(1)])
        excluded = sorted({str(r) for r in _rational_roots(parse_poly(q))[0]})
        return {"result": f"({poly_str(pa, variable)})/({poly_str(pb, variable)})",
                "numerator": poly_str(pa, variable),
                "denominator": poly_str(pb, variable),
                "excluded_x": excluded,
                "formatted": f"({poly_str(pa, variable)})/({poly_str(pb, variable)})"}
    if op == "solve_system":
        M = _matrix(matrix)
        if not isinstance(vector, list) or len(vector) != len(M):
            raise StatsError("vector length must match matrix rows")
        aug = [row[:] + [_frac(vector[i])] for i, row in enumerate(M)]
        R, pivots = _rref(aug)
        ncols = len(M[0])
        for row in R:
            if all(v == 0 for v in row[:ncols]) and row[ncols] != 0:
                return {"result": None, "formatted": "no solution"}
        if len([c for c in pivots if c < ncols]) < ncols:
            free = [c for c in range(ncols) if c not in pivots]
            return {"result": None, "free_variables": free,
                    "formatted": f"infinitely many solutions; free variables "
                                 f"{[f'x{c + 1}' for c in free]}"}
        sol = [Fraction(0)] * ncols
        for i, c in enumerate(pivots):
            if c < ncols:
                sol[c] = R[i][ncols]
        return {"result": [str(s) for s in sol],
                "values": [float(s) for s in sol],
                "formatted": ", ".join(f"x{i + 1} = {s}"
                                        for i, s in enumerate(sol))}
    if op == "determinant":
        d = _det(_matrix(matrix))
        return {"result": float(d), "exact": str(d), "formatted": str(d)}
    if op == "inverse_matrix":
        M = _matrix(matrix)
        n_ = len(M)
        if any(len(r) != n_ for r in M):
            raise StatsError("inverse needs a square matrix")
        aug = [row[:] + [Fraction(1) if i == j else Fraction(0)
                          for j in range(n_)] for i, row in enumerate(M)]
        R, pivots = _rref(aug)
        if pivots[:n_] != list(range(n_)):
            raise StatsError("matrix is singular")
        inv = [row[n_:] for row in R]
        return {"result": [[str(v) for v in row] for row in inv],
                "formatted": str([[str(v) for v in row] for row in inv])}
    if op == "rank":
        M = _matrix(matrix)
        _, pivots = _rref(M)
        return {"result": len(pivots), "formatted": str(len(pivots))}
    if op == "matrix_multiply":
        A, B = _matrix(matrix), _matrix(q if isinstance(q, list) else None, "q")
        if len(A[0]) != len(B):
            raise StatsError("inner dimensions must match")
        R = [[sum(A[i][k] * B[k][j] for k in range(len(B)))
              for j in range(len(B[0]))] for i in range(len(A))]
        return {"result": [[str(v) for v in row] for row in R],
                "formatted": str([[str(v) for v in row] for row in R])}
    if op == "function_value":
        if not expression:
            raise StatsError("expression required")
        return evaluate(expression, {variable: num(x, "x")},
                        digits=digits, rounding=rounding)
    raise StatsError(f"unknown algebra op: {op}")


def _numeric_derivative(expression, variable, x, digits, rounding):
    xv = num(x, "x")
    h = 1e-6
    f = lambda v: evaluate(expression, {variable: v})["result"]  # noqa: E731
    r = (f(xv + h) - f(xv - h)) / (2 * h)
    return {"result": r, "method": "central difference h=1e-6",
            "formatted": fmt(r, digits, rounding)}


def _numeric_integral(expression, variable, a, b, n, digits, rounding):
    lo, hi = num(a, "a"), num(b, "b")
    steps = int(n) if n is not None else 1000
    if steps <= 0 or steps > 100_000:
        raise StatsError("n 1..100000")
    if steps % 2:
        steps += 1
    f = lambda v: evaluate(expression, {variable: v})["result"]  # noqa: E731
    h = (hi - lo) / steps
    total = f(lo) + f(hi)
    for i in range(1, steps):
        total += (4 if i % 2 else 2) * f(lo + i * h)
    r = total * h / 3
    return {"result": r, "method": f"Simpson n={steps}",
            "formatted": fmt(r, digits, rounding)}
