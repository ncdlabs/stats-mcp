#!/usr/bin/env python3
"""Exact symbolic math via SymPy -- an OPTIONAL extra.

SymPy is imported lazily; without it every op raises SymbolicUnavailable
(a StatsError) naming the missing dependency. Nothing here silently
falls back to floating point: results are exact (radicals stay radicals,
0.1 is the exact decimal 1/10, division is rational).

Security: expressions are NEVER passed to eval/exec/sympify. They are
parsed with ast.parse and translated node-by-node through an allowlist
(arithmetic, allowlisted functions, declared symbols, pi/E/I/oo) into
SymPy constructors. Attributes, subscripts, comprehensions, lambdas,
string literals, keyword arguments, dunder names and unknown functions
are all rejected. Input length, AST node count, symbol count, literal
size, exponent size and output length are capped.

Timeout isolation: by default each computation runs in a subprocess
worker (this same file with --worker) fed JSON on stdin, killed after
`timeout` seconds (default 10, max 60; cold SymPy import
in the worker takes ~1-3s of that); the worker also sets CPU/memory
rlimits where the platform supports them. Pass isolated=False only for
trusted in-process use (tests); timeout is then not enforced.

Entry point: symbolic_math(op, expression=..., timeout=10.0,
isolated=True, **kw) -> JSON-serialisable dict with `result` (exact
string, or list for solve), `latex`, `formatted` (copy verbatim),
`exact: True`, `symbols`, and `unevaluated` when SymPy could not
evaluate the operation (e.g. an Integral left standing).

Ops
  simplify / expand / factor   expression
  latex                        expression (formatted = the LaTeX)
  diff (alias derivative)      expression, variable, order=1..10
  integrate (alias integral)   expression, variable, a+b for definite
                               (indefinite result omits +C, noted)
  limit                        expression, variable, point=0,
                               side="+-"|"+"|"-" (default two-sided)
  series                       expression, variable, point=0,
                               order=1..20 (keeps the O(...) term)
  substitute (alias subs)      expression, values={"x": 2, "y": "sqrt(2)"}
  solve                        expression/equation (may contain "="),
                               or equations=[...] with variables=[...];
                               rhs=0 for a bare expression
  apart/together/cancel        rational-function normal forms
  trigsimp/powsimp             trig/power simplification
  roots                        polynomial roots with multiplicity
  summation/product            expression, variable, a, b (exact;
                               a/b may be oo for convergent series)
  dsolve                       dy/dx = expression in x,y; variable=x,
                               dependent="y", optional ics={"x0":0,"y0":1}

Syntax: ** or ^ for powers; implicit multiplication after a number or
closing paren (2x, 2(x+1), (x+1)(x+2)); functions sin cos tan sec csc
cot asin acos atan atan2 sinh cosh tanh asinh acosh atanh exp log
sqrt root Abs sign floor ceiling factorial gamma erf conjugate re im
arg Min Max; constants pi E I oo EulerGamma Catalan GoldenRatio.
Symbols are general (complex) SymPy symbols, so sqrt(x**2) does not
pretend to be x.
"""
import ast
import json
import math
import os
import re
import subprocess
import sys
from fractions import Fraction

try:
    from core import StatsError
except ImportError:  # standalone use without the rest of stats-mcp
    class StatsError(ValueError):
        pass


class SymbolicUnavailable(StatsError):
    """Raised when the optional sympy dependency is not installed."""


MAX_EXPRESSION_LEN = 500
MAX_NODES = 200
MAX_DEPTH = 60
MAX_SYMBOLS = 8
MAX_OUTPUT_LEN = 2000
MAX_LATEX_LEN = 4000
MAX_EQUATIONS = 4
MAX_SOLUTIONS = 50
DEFAULT_TIMEOUT = 30.0
MAX_TIMEOUT = 60.0

_OPS = {
    "simplify": "simplify", "expand": "expand", "factor": "factor",
    "latex": "latex", "diff": "diff", "derivative": "diff",
    "differentiate": "diff", "integrate": "integrate",
    "integral": "integrate", "limit": "limit", "series": "series",
    "substitute": "substitute", "subs": "substitute", "solve": "solve",
    "apart": "apart", "together": "together", "cancel": "cancel",
    "trigsimp": "trigsimp", "powsimp": "powsimp", "roots": "roots",
    "summation": "summation", "sum": "summation",
    "product": "product", "dsolve": "dsolve", "ode": "dsolve",
}
_ALLOWED_KW = {
    "expression", "expr", "equation", "equations", "variable", "variables",
    "order", "point", "center", "side", "a", "b", "lower", "upper",
    "values", "substitutions", "rhs", "n_terms", "terms",
    "dependent", "ics",
}
_SYMBOL_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,15}\Z")
_CONSTANTS = {"pi", "E", "I", "oo", "EulerGamma", "Catalan", "GoldenRatio"}
_FUNCTIONS = {  # name -> (min_args, max_args)
    "sin": (1, 1), "cos": (1, 1), "tan": (1, 1), "sec": (1, 1),
    "csc": (1, 1), "cot": (1, 1), "asin": (1, 1), "acos": (1, 1),
    "atan": (1, 1), "atan2": (2, 2), "sinh": (1, 1), "cosh": (1, 1),
    "tanh": (1, 1), "asinh": (1, 1), "acosh": (1, 1), "atanh": (1, 1),
    "exp": (1, 1), "log": (1, 2), "sqrt": (1, 1), "root": (2, 2),
    "Abs": (1, 1), "abs": (1, 1), "sign": (1, 1), "floor": (1, 1),
    "ceiling": (1, 1), "ceil": (1, 1), "factorial": (1, 1),
    "gamma": (1, 1), "erf": (1, 1), "conjugate": (1, 1), "re": (1, 1),
    "im": (1, 1), "arg": (1, 1), "Min": (1, 8), "Max": (1, 8),
}

_sp = None


def _import_sympy():
    import sympy
    return sympy


def _load_sympy():
    global _sp
    if _sp is None:
        try:
            _sp = _import_sympy()
        except ImportError as e:
            raise SymbolicUnavailable(
                "symbolic math unavailable: optional dependency 'sympy' "
                "is not installed (install the symbolic extra, e.g. "
                "pip install sympy); no approximate fallback is offered"
            ) from e
    return _sp


def symbolic_available():
    """True iff the optional sympy dependency can be imported."""
    try:
        _load_sympy()
        return True
    except SymbolicUnavailable:
        return False


# ------------------------------------------------------------ AST -> SymPy

def _function_table(sp):
    return {
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sec": sp.sec,
        "csc": sp.csc, "cot": sp.cot, "asin": sp.asin, "acos": sp.acos,
        "atan": sp.atan, "atan2": sp.atan2, "sinh": sp.sinh,
        "cosh": sp.cosh, "tanh": sp.tanh, "asinh": sp.asinh,
        "acosh": sp.acosh, "atanh": sp.atanh, "exp": sp.exp,
        "log": sp.log, "sqrt": sp.sqrt, "root": sp.real_root,
        "Abs": sp.Abs, "abs": sp.Abs, "sign": sp.sign,
        "floor": sp.floor, "ceiling": sp.ceiling, "ceil": sp.ceiling,
        "factorial": sp.factorial, "gamma": sp.gamma, "erf": sp.erf,
        "conjugate": sp.conjugate, "re": sp.re, "im": sp.im,
        "arg": sp.arg, "Min": sp.Min, "Max": sp.Max,
    }


def _constant_table(sp):
    return {"pi": sp.pi, "E": sp.E, "I": sp.I, "oo": sp.oo,
            "EulerGamma": sp.EulerGamma, "Catalan": sp.Catalan,
            "GoldenRatio": sp.GoldenRatio}


def _symbol(sp, name, symbols):
    if name in _CONSTANTS or name in _FUNCTIONS:
        raise StatsError(f"{name!r} is reserved and cannot be a symbol")
    if not _SYMBOL_RE.match(name):
        raise StatsError(f"invalid symbol name: {name!r}")
    if name not in symbols:
        if len(symbols) >= MAX_SYMBOLS:
            raise StatsError(f"at most {MAX_SYMBOLS} symbols")
        symbols[name] = sp.Symbol(name)
    return symbols[name]


def _number(sp, value):
    if isinstance(value, bool):
        raise StatsError("booleans are not numbers here")
    if isinstance(value, int):
        if len(str(abs(value))) > 30:
            raise StatsError("integer literal too large (30 digits max)")
        return sp.Integer(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise StatsError("non-finite number; use oo for infinity")
        frac = Fraction(str(value))  # exact decimal, e.g. 0.1 -> 1/10
        if len(str(abs(frac.numerator))) > 30 or \
                len(str(frac.denominator)) > 30:
            raise StatsError("number literal too large")
        return sp.Rational(frac.numerator, frac.denominator)
    raise StatsError(f"unsupported literal: {type(value).__name__}")


def _translate(sp, node, symbols, depth=0):
    if depth > MAX_DEPTH:
        raise StatsError("expression nested too deeply")
    if isinstance(node, ast.Expression):
        return _translate(sp, node.body, symbols, depth + 1)
    if isinstance(node, ast.Constant):
        return _number(sp, node.value)
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _constant_table(sp)[node.id]
        return _symbol(sp, node.id, symbols)
    if isinstance(node, ast.UnaryOp) and \
            isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _translate(sp, node.operand, symbols, depth + 1)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
                      ast.Mod)):
        left = _translate(sp, node.left, symbols, depth + 1)
        right = _translate(sp, node.right, symbols, depth + 1)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Mod):
            return sp.Mod(left, right)
        # Pow: cap constant exponents so 9**9**9-style blowups are refused
        # before SymPy tries to materialise them.
        if getattr(right, "is_number", False) and right.is_real and \
                abs(float(right)) > 100:
            raise StatsError("constant exponent magnitude <= 100")
        return left ** right
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or \
                node.func.id not in _FUNCTIONS:
            raise StatsError(
                "only allowlisted functions may be called: "
                + ", ".join(sorted(_FUNCTIONS)))
        if node.keywords:
            raise StatsError("keyword arguments are not allowed")
        lo, hi = _FUNCTIONS[node.func.id]
        if not lo <= len(node.args) <= hi:
            raise StatsError(
                f"{node.func.id} takes {lo}" +
                (f"..{hi}" if hi != lo else "") + " argument(s)")
        args = [_translate(sp, a, symbols, depth + 1) for a in node.args]
        if node.func.id in ("factorial", "gamma") and \
                getattr(args[0], "is_Integer", False) and \
                abs(int(args[0])) > 1000:
            raise StatsError("factorial/gamma integer argument <= 1000")
        return _function_table(sp)[node.func.id](*args)
    raise StatsError(
        f"disallowed syntax: {type(node).__name__} "
        "(arithmetic, symbols and allowlisted functions only)")


def _parse(sp, text, symbols):
    """Parse one expression string into SymPy via the AST allowlist."""
    if not isinstance(text, str) or not text.strip():
        raise StatsError("expression must be a non-empty string")
    if len(text) > MAX_EXPRESSION_LEN:
        raise StatsError(
            f"expression too long ({MAX_EXPRESSION_LEN} chars max)")
    if "=" in text:
        raise StatsError("'=' is only allowed in solve equations")
    if re.search(r"\b0[xXbBoO]", text):
        raise StatsError("hex/binary/octal literals are not allowed")
    if re.search(r"\d[jJ]\b", text):
        raise StatsError("complex literals are not allowed; use I")
    s = text.replace("^", "**")
    # Implicit multiplication: 2x, 2(x+1), (x+1)(x+2), (x+1)y, sin(x)cos(x),
    # x(x+1). The lookahead spares scientific notation (1e3); a name before
    # "(" is multiplication unless it is an allowlisted function.
    s = re.sub(r"(\d)(?![eE][+-]?\d)([A-Za-z(])", r"\1*\2", s)
    s = re.sub(r"\)\s*([A-Za-z(])", r")*\1", s)
    # Only a single-letter symbol (or constant) gets implicit
    # multiplication before "("; a longer name stays a call, so an
    # unknown function like foo(x) is rejected, not read as foo*(x).
    s = re.sub(r"\b([A-Za-z][A-Za-z0-9_]*)\s*\(",
               lambda m: m.group(1) + "*("
               if len(m.group(1)) == 1 or m.group(1) in _CONSTANTS
               else m.group(0), s)
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError as e:
        raise StatsError(f"cannot parse expression: {e.msg}") from e
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise StatsError(f"expression too complex ({MAX_NODES} nodes max)")
    return _translate(sp, tree, symbols)


def _parse_value(sp, value, symbols, name="value"):
    """A bound/point/substitution: number, or expression string."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _number(sp, value)
    if isinstance(value, str):
        return _parse(sp, value, symbols)
    raise StatsError(f"{name} must be a number or expression string")


# ------------------------------------------------------------------ output

def _s(expr):
    try:
        out = str(expr)
    except ValueError as e:  # int->str digit cap on a huge exact integer
        raise StatsError("result too large to render exactly") from e
    if len(out) > MAX_OUTPUT_LEN:
        raise StatsError(
            f"result too large ({MAX_OUTPUT_LEN} chars max); "
            "refusing to truncate an exact result")
    return out


def _latex(sp, expr):
    out = sp.latex(expr)
    if len(out) > MAX_LATEX_LEN:
        raise StatsError(
            f"LaTeX result too large ({MAX_LATEX_LEN} chars max)")
    return out


def _unevaluated(sp, expr):
    return bool(expr.has(sp.Integral, sp.Derivative, sp.Limit,
                         sp.ConditionSet, sp.Piecewise))


def _result(sp, op, expr, symbols, extra=None, formatted=None):
    out = {
        "op": op,
        "result": _s(expr),
        "latex": _latex(sp, expr),
        "formatted": formatted if formatted is not None else _s(expr),
        "exact": True,
        "symbols": sorted(symbols),
        "unevaluated": _unevaluated(sp, expr),
        "method": "SymPy exact symbolic (AST-allowlist parser)",
    }
    # Labelled decimal approximation alongside -- never instead of -- the
    # exact result, and only for a closed numeric value.
    if getattr(expr, "is_number", False) and expr.count_ops() <= 500 \
            and expr not in (sp.oo, -sp.oo, sp.zoo, sp.nan):
        try:
            approx = complex(expr.evalf(15))
        except Exception:
            approx = None
        if approx is not None and math.isfinite(approx.real) and \
                math.isfinite(approx.imag):
            out["approximate_value"] = approx.real if approx.imag == 0 \
                else [approx.real, approx.imag]
    if extra:
        out.update(extra)
    return out


def _check_defined(sp, expr):
    if expr in (sp.zoo, sp.nan):
        raise StatsError("undefined result (e.g. division by zero)")
    return expr


# --------------------------------------------------------------------- ops

def _pick(kw, *names, default=None):
    found = [kw[n] for n in names if kw.get(n) is not None]
    if len(found) > 1 and any(v != found[0] for v in found[1:]):
        raise StatsError(f"conflicting values for {'/'.join(names)}")
    return found[0] if found else default


def _int_kw(kw, name, default, lo, hi):
    v = kw.get(name, default)
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise StatsError(f"{name} must be an integer {lo}..{hi}")
    return v


def _variables(sp, kw, symbols, required_single=False):
    names = _pick(kw, "variables")
    single = _pick(kw, "variable")
    if names is None and single is not None:
        names = [single]
    if names is not None:
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, (list, tuple)) or not names or \
                len(names) > MAX_SYMBOLS or \
                not all(isinstance(n, str) for n in names):
            raise StatsError("variables must be a name or list of names")
        if len(set(names)) != len(names):
            raise StatsError("duplicate variable names")
        return [_symbol(sp, n, symbols) for n in names]
    if len(symbols) == 1:
        return [next(iter(symbols.values()))]
    if not symbols and not required_single:
        return [_symbol(sp, "x", symbols)]
    if required_single and len(symbols) > 1:
        raise StatsError(
            "multiple symbols present; pass variable= to choose one")
    raise StatsError("pass variable= (or variables=) to choose")


def _one_var(sp, kw, symbols):
    var = _variables(sp, kw, symbols, required_single=True)
    if len(var) != 1:
        raise StatsError("this op takes exactly one variable")
    return var[0]


def _expression(sp, kw, symbols):
    text = _pick(kw, "expression", "expr", "equation")
    if text is None:
        raise StatsError("expression is required")
    return text, _parse(sp, text, symbols)


def _solve(sp, kw, symbols):
    equations = kw.get("equations")
    if equations is not None:
        if kw.get("rhs") is not None:
            raise StatsError("rhs only applies to a single expression")
        if not isinstance(equations, (list, tuple)) or \
                not 1 <= len(equations) <= MAX_EQUATIONS:
            raise StatsError(f"equations must be 1..{MAX_EQUATIONS} strings")
        texts = list(equations)
    else:
        text = _pick(kw, "expression", "expr", "equation")
        if text is None:
            raise StatsError("expression (or equations) is required")
        texts = [text]
    # Keep lhs-rhs differences: sp.Eq(x+1, x) collapses to BooleanFalse
    # immediately, losing the distinction identity vs contradiction.
    diffs = []
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise StatsError("each equation must be a non-empty string")
        if text.count("=") > 1:
            raise StatsError("an equation may contain at most one '='")
        if "=" in text:
            lhs, rhs = text.split("=")
            diffs.append(_parse(sp, lhs, symbols)
                         - _parse(sp, rhs, symbols))
        else:
            rhs = kw.get("rhs", 0)
            diffs.append(_parse(sp, text, symbols)
                         - _parse_value(sp, rhs, symbols, "rhs"))
    variables = _variables(sp, kw, symbols)
    solutions = sp.solve(diffs, variables, dict=True)
    # sp.solve returns [] for an identity (x = x) just as for a
    # contradiction (x + 1 = x); distinguish them honestly.
    identity = not solutions and all(
        sp.simplify(d) == 0 for d in diffs)
    if len(solutions) > MAX_SOLUTIONS:
        raise StatsError(f"more than {MAX_SOLUTIONS} solutions; refusing "
                         "to truncate")
    names = [str(v) for v in variables]
    if len(variables) == 1:
        result = [_s(sol[variables[0]]) for sol in solutions
                  if variables[0] in sol]
        latex = [_latex(sp, sol[variables[0]]) for sol in solutions
                 if variables[0] in sol]
        formatted = "; ".join(f"{names[0]} = {r}" for r in result) or (
            f"identity: true for all {names[0]}" if identity
            else "no solutions")
        extra = {"variable": names[0]}
        if identity:
            extra["identity"] = True
    else:
        result = [{str(k): _s(v) for k, v in sol.items()}
                  for sol in solutions]
        latex = [_latex(sp, sp.Tuple(*[sol[v] for v in variables
                                        if v in sol]))
                 for sol in solutions]
        formatted = "; ".join(
            ", ".join(f"{k} = {v}" for k, v in sol.items())
            for sol in result) or (
            "identity: true for all " + ", ".join(names) if identity
            else "no solutions")
        extra = {"variables": names}
        if identity:
            extra["identity"] = True
    if len(formatted) > MAX_OUTPUT_LEN:
        raise StatsError("solution set too large to render exactly")
    return {
        "op": "solve", "result": result, "latex": latex,
        "formatted": formatted, "exact": True,
        "symbols": sorted(symbols),
        "unevaluated": any(_unevaluated(sp, v) for sol in solutions
                           for v in sol.values()),
        "method": "SymPy exact symbolic (AST-allowlist parser)",
        **extra,
    }


def _dsolve(sp, kw, symbols, expr):
    """dy/dx = expr(x, y), exact, with optional initial condition."""
    var = _one_var(sp, kw, symbols) if kw.get("variable") else \
        _symbol(sp, "x", symbols)
    dep_name = kw.get("dependent", "y")
    if not isinstance(dep_name, str) or not _SYMBOL_RE.match(dep_name):
        raise StatsError("dependent must be a symbol name like \"y\"")
    if dep_name == str(var):
        raise StatsError("dependent and variable must differ")
    dep = _symbol(sp, dep_name, symbols)
    func = sp.Function(dep_name)(var)
    rhs = expr.subs(dep, func)
    ics = kw.get("ics")
    kwargs = {}
    if ics is not None:
        if not isinstance(ics, dict) or set(ics) != {"x0", "y0"}:
            raise StatsError('ics must be {"x0": ..., "y0": ...}')
        x0 = _parse_value(sp, ics["x0"], symbols, "ics.x0")
        y0 = _parse_value(sp, ics["y0"], symbols, "ics.y0")
        kwargs["ics"] = {func.subs(var, x0): y0}
    sol = sp.dsolve(sp.Eq(sp.Derivative(func, var), rhs), func, **kwargs)
    sols = sol if isinstance(sol, list) else [sol]
    if len(sols) > MAX_SOLUTIONS:
        raise StatsError("too many ODE solutions; refusing to truncate")
    result = [_s(s) for s in sols]
    formatted = "; ".join(result)
    if len(formatted) > MAX_OUTPUT_LEN:
        raise StatsError("ODE solution too large to render exactly")
    return {"op": "dsolve", "result": result, "formatted": formatted,
            "latex": [_latex(sp, s) for s in sols], "exact": True,
            "symbols": sorted(symbols), "variable": str(var),
            "dependent": dep_name,
            "unevaluated": any(_unevaluated(sp, s) for s in sols),
            "method": "SymPy exact symbolic (AST-allowlist parser)"}


def _compute(op, kw):
    """Run one op in-process. Callers go through symbolic_math."""
    sp = _load_sympy()
    symbols = {}
    if op == "solve":
        return _solve(sp, kw, symbols)
    _, expr = _expression(sp, kw, symbols)
    if op in ("simplify", "expand", "factor", "latex"):
        out = {"simplify": sp.simplify, "expand": sp.expand,
               "factor": sp.factor}.get(op, lambda e: e)(expr)
        _check_defined(sp, out)
        if op == "latex":
            return _result(sp, op, out, symbols,
                           formatted=_latex(sp, out))
        return _result(sp, op, out, symbols)
    if op == "substitute":
        values = _pick(kw, "values", "substitutions")
        if not isinstance(values, dict) or not values or \
                len(values) > MAX_SYMBOLS:
            raise StatsError(
                f"values must be a dict of 1..{MAX_SYMBOLS} substitutions")
        subs = {}
        for name, value in values.items():
            if name not in symbols:
                raise StatsError(
                    f"cannot substitute {name!r}: not a symbol in the "
                    f"expression ({', '.join(sorted(symbols)) or 'none'})")
            subs[symbols[name]] = _parse_value(
                sp, value, symbols, f"values[{name!r}]")
        out = _check_defined(sp, expr.subs(subs))
        return _result(sp, op, out, symbols)
    if op in ("apart", "together", "cancel", "trigsimp", "powsimp"):
        fn = {"apart": sp.apart, "together": sp.together,
              "cancel": sp.cancel, "trigsimp": sp.trigsimp,
              "powsimp": sp.powsimp}[op]
        return _result(sp, op, _check_defined(sp, fn(expr)), symbols)
    if op == "roots":
        var = _one_var(sp, kw, symbols)
        found = sp.roots(expr, var)
        if len(found) > MAX_SOLUTIONS:
            raise StatsError("too many roots; refusing to truncate")
        result = [{"root": _s(r), "multiplicity": int(m)}
                  for r, m in sorted(found.items(),
                                     key=lambda kv: _s(kv[0]))]
        formatted = "; ".join(
            f"{var} = {r['root']}" + (f" (x{r['multiplicity']})"
                                      if r["multiplicity"] > 1 else "")
            for r in result) or "no roots found (not a polynomial?)"
        return {"op": "roots", "result": result, "formatted": formatted,
                "latex": [_latex(sp, r) for r in found],
                "exact": True, "symbols": sorted(symbols),
                "variable": str(var), "unevaluated": False,
                "method": "SymPy exact symbolic (AST-allowlist parser)"}
    if op in ("summation", "product"):
        var = _one_var(sp, kw, symbols)
        a = _pick(kw, "a", "lower")
        b = _pick(kw, "b", "upper")
        if a is None or b is None:
            raise StatsError(f"{op} needs both a and b")
        lo = _parse_value(sp, a, symbols, "a")
        hi = _parse_value(sp, b, symbols, "b")
        fn = sp.summation if op == "summation" else sp.product
        out = fn(expr, (var, lo, hi))
        return _result(sp, op, _check_defined(sp, out), symbols,
                       {"variable": str(var), "a": _s(lo), "b": _s(hi)})
    if op == "dsolve":
        return _dsolve(sp, kw, symbols, expr)
    var = _one_var(sp, kw, symbols)
    extra = {"variable": str(var)}
    if op == "diff":
        order = _int_kw(kw, "order", 1, 1, 10)
        out = sp.diff(expr, var, order)
        return _result(sp, op, _check_defined(sp, out), symbols,
                       {**extra, "order": order})
    if op == "integrate":
        a = _pick(kw, "a", "lower")
        b = _pick(kw, "b", "upper")
        if (a is None) != (b is None):
            raise StatsError("definite integral needs both a and b")
        if a is None:
            out = sp.integrate(expr, var)
            extra["note"] = "indefinite integral; constant +C omitted"
        else:
            out = sp.integrate(
                expr, (var, _parse_value(sp, a, symbols, "a"),
                       _parse_value(sp, b, symbols, "b")))
        return _result(sp, op, _check_defined(sp, out), symbols, extra)
    if op == "limit":
        point = _parse_value(sp, _pick(kw, "point", "center", default=0),
                             symbols, "point")
        side = kw.get("side", "+-")
        if side not in ("+", "-", "+-", "both"):
            raise StatsError('side must be "+", "-" or "+-"')
        out = sp.limit(expr, var, point, dir="+-" if side == "both"
                       else side)
        return _result(sp, op, out, symbols,
                       {**extra, "point": _s(point), "side": side})
    if op == "series":
        point = _parse_value(sp, _pick(kw, "point", "center", default=0),
                             symbols, "point")
        order = _int_kw(
            {"order": _pick(kw, "order", "n_terms", "terms", default=6)},
            "order", 6, 1, 20)
        out = expr.series(var, point, order)
        return _result(sp, op, out, symbols,
                       {**extra, "point": _s(point), "order": order})
    raise StatsError(f"unknown symbolic op: {op!r}")  # unreachable


# ------------------------------------------------------- isolated worker

def _worker_main():
    """Subprocess entry: JSON request on stdin, JSON reply on stdout."""
    raw = sys.stdin.buffer.read(65537)
    try:
        if len(raw) > 65536:
            raise StatsError("request too large")
        req = json.loads(raw.decode("utf-8"))
        timeout = float(req.get("timeout", DEFAULT_TIMEOUT))
        try:  # best-effort hard caps; rlimit is POSIX-only
            import resource
            cpu = int(timeout) + 2
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
            mem = 2 * 1024 ** 3
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        except (ImportError, OSError, ValueError, OverflowError):
            pass
        reply = {"ok": True, "result": _compute(req["op"], req["kw"])}
    except SymbolicUnavailable as e:
        reply = {"ok": False, "kind": "unavailable", "error": str(e)}
    except StatsError as e:
        reply = {"ok": False, "kind": "stats", "error": str(e)}
    except Exception as e:  # never leak a traceback to the caller
        reply = {"ok": False, "kind": "internal",
                 "error": f"symbolic computation failed ({type(e).__name__})"}
    sys.stdout.write(json.dumps(reply))
    return 0


def symbolic_math(op, timeout=DEFAULT_TIMEOUT, isolated=True, **kw):
    """Run one exact symbolic op. See module docstring for ops/kwargs."""
    if not isinstance(op, str) or op not in _OPS:
        raise StatsError(
            f"unknown symbolic op: {op!r} (one of {', '.join(sorted(_OPS))})")
    op = _OPS[op]
    unknown = set(kw) - _ALLOWED_KW
    if unknown:
        raise StatsError(
            f"unknown argument(s): {', '.join(sorted(unknown))}")
    if isinstance(timeout, bool) or \
            not isinstance(timeout, (int, float)) or \
            not 0 < timeout <= MAX_TIMEOUT:
        raise StatsError(f"timeout must be 0 < seconds <= {MAX_TIMEOUT}")
    _load_sympy()  # honest unavailable, before any subprocess is spawned
    if not isolated or os.environ.get("SYMBOLIC_WORKER"):
        return _compute(op, kw)
    try:
        payload = json.dumps({"op": op, "kw": kw, "timeout": timeout})
    except (TypeError, ValueError) as e:
        raise StatsError(f"arguments must be JSON-serialisable: {e}") from e
    env = {**os.environ, "SYMBOLIC_WORKER": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--worker"],
            input=payload, capture_output=True, text=True,
            timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise StatsError(
            f"symbolic computation timed out after {timeout:g}s and was "
            "killed; simplify the expression or raise timeout "
            f"(max {MAX_TIMEOUT:g}s)") from None
    except OSError as e:
        raise StatsError(
            f"could not start symbolic worker subprocess: {e}") from e
    if len(proc.stdout) > 262144:
        raise StatsError("symbolic worker reply too large")
    try:
        reply = json.loads(proc.stdout)
    except ValueError:
        raise StatsError(
            "symbolic worker failed without a reply "
            f"(exit {proc.returncode})") from None
    if reply.get("ok"):
        return reply["result"]
    if reply.get("kind") == "unavailable":
        raise SymbolicUnavailable(reply["error"])
    raise StatsError(reply.get("error", "symbolic computation failed"))


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    sys.exit(_worker_main())
