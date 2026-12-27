#!/usr/bin/env python3
"""Exact / arbitrary-precision arithmetic. Stdlib only, deterministic.

Conventions follow core.py / compsci.py: StatsError on any bad input
(fail loud, including unknown ops and unknown parameters),
JSON-serialisable dicts with a `formatted` string to copy verbatim.

Why strings: JSON numbers (and Python floats) cannot carry big integers
or long decimals exactly, so numeric inputs should be strings
("12345678901234567890", "0.1", "22/7", "1.5e-30", mixed "1 1/2").
Plain ints are accepted; floats are interpreted by their shortest repr
(0.1 means the decimal 1/10, as in core.py), never by binary value.
Exact results are returned as strings for the same reason, with a
`digits` count where the result is a big integer.

Entry point: exact(op, digits=None, rounding="half_even", **kw)
`digits` (0..2000) only controls decimal places in `formatted` for the
decimal ops; exact results are never rounded. `rounding` is one of
core.ROUNDING. `precision` (per-op, default 50, max 2000) is the number
of significant decimal digits for decimal_evaluate / decimal_arithmetic
/ decimal approximations.

Ops (canonical; see _ALIASES for synonyms):
  decimal_evaluate(expression, variables={name: value}, precision=50)
      Safe-AST arbitrary-precision Decimal evaluation. Operators
      + - * / // % ** (or ^), unary +/-, parentheses. Constants pi, e,
      tau. Functions sqrt, cbrt, exp, ln, log10, log2, log(x[, base]),
      sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, tanh, abs,
      floor, ceil, trunc, factorial, gcd, lcm, comb, perm, min, max,
      round(x[, digits]). Literals keep every digit typed (parsed from
      source text, not via float). Result is rounded once to
      `precision` significant digits (work budget: precision *
      (function calls + 1) <= 10000); `exact_fraction` is included when
      the expression is pure rational arithmetic. Trig arguments are
      capped at |x| <= 1e6 so range reduction stays accurate.
  decimal_arithmetic(operation, a, b=None, precision=50)
      operation: add, subtract, multiply, divide, power, modulo,
      floor_divide, sqrt, reciprocal, abs, negate (symbols + - * / **
      % // also accepted). Decimal semantics at `precision` digits.
  fraction_arithmetic(operation, a, b=None, precision=50)
      Same operations except sqrt, exact Fraction semantics (power
      needs an integer exponent). Result is the simplified fraction
      string, plus
      numerator/denominator strings and a decimal approximation.
  fraction(value, max_denominator=None, precision=50)
      Simplify/convert to a fraction. With max_denominator, the best
      rational approximation with denominator <= that bound (labelled).
  to_decimal(value, precision=50)  -- fraction/decimal -> decimal string
  decimal_expansion(value)  -- e.g. 1/6 -> "0.1(6)" with repetend
  continued_fraction(value) -- exact terms + convergents for a rational
  compare(a, b)             -- result -1/0/1, exact
  sum/product/mean/minimum/maximum(values=[...])  -- exact rationals

  factorial(n)              -- n <= 20000, exact string + trailing zeros
  double_factorial(n)       -- n <= 20000
  combinations(n, k)        -- n <= 100000 (alias binomial/choose/comb)
  permutations(n, k)        -- result capped at 100000 digits
  multinomial(n, groups=[...])  -- sum(groups) <= n, remainder reported
  catalan(n)                -- n <= 50000
  derangements(n)           -- n <= 5000 (subfactorial !n)
  fibonacci(n)              -- n <= 100000, fast doubling; F(0)=0, F(1)=1
  power(a, b)               -- exact rational a**b, integer b,
                               result capped at 100000 digits
  integer_sqrt(n)           -- floor sqrt + remainder + exact flag
  integer_nth_root(n, index=2)  -- integer root truncated toward zero
                               (odd index for negative n), remainder

  gcd(a, b) / gcd(values=[...]), lcm likewise (big integers)
  extended_gcd(a, b)        -- gcd + Bezout coefficients x, y
  modulo(a, b)              -- Python-style, sign follows divisor b
  remainder(a, b)           -- truncating, sign follows dividend a
  mod_pow(base, exponent, modulus)  -- exponent may be negative when
                               base is invertible mod modulus;
                               modulus/exponent <= 2000 digits
  mod_inverse(a, modulus)   -- error when not coprime
  crt(remainders=[...], moduli=[...])  -- general CRT, moduli need not
                               be coprime; inconsistent systems error
  jacobi(a, n)              -- Jacobi symbol, n odd positive
  is_prime(n)               -- n <= 1000 digits. Deterministic for
                               n < 3.317e24 (7-base Miller-Rabin set below
                               2^64, first 13 prime bases above it); above
                               that Baillie-PSW (base-2 strong Miller-Rabin
                               + strong Lucas) plus Miller-Rabin bases
                               3, 5, 7, 11, labelled deterministic=false
                               because no finite base set is proven for
                               all n (no Baillie-PSW counterexample known)
  next_prime(n) / prev_prime(n)  -- strict, n <= 200 digits;
                               prev of <=2 is null
  prime_pi(x)               -- pi(x) for x <= 10^7 by sieve
  prime_factorization(n)    -- trial division + Miller-Rabin + Pollard
                               rho (deterministic sequence, capped);
                               also totient/divisor count/divisor sum
  totient(n)                -- Euler phi via factorization

  simplify_radical(radicand, index=2, coefficient=1, precision=30)
      e.g. radicand=72 -> coefficient "6", radicand "2",
      formatted "6*sqrt(2)". Fraction radicands and odd roots of
      negatives supported; decimal approximation included.

Caps everywhere (input length, precision, result digits, list sizes,
factorization steps) raise StatsError instead of running unbounded.
"""
import ast
import math
import re
import sys
import threading
from contextlib import contextmanager
from decimal import (Decimal, InvalidOperation, ROUND_HALF_EVEN,
                     localcontext)
from fractions import Fraction

from core import ROUNDING, StatsError

MAX_INPUT_CHARS = 10_000        # per numeric string
MAX_RESULT_DIGITS = 100_000     # exact integer/fraction result digits
MAX_PRECISION = 2_000           # significant decimal digits
MAX_VALUES = 1_000              # list inputs
_MISSING = object()
_INT_STR_LOCK = threading.RLock()


@contextmanager
def _big_digits():
    """Allow str()/int() conversion past Python's 4300-digit guard.

    Our own caps bound every conversion, so raising the guard inside
    exact() (and restoring it after) is safe; the lock keeps concurrent
    exact() calls from restoring it under each other.
    """
    with _INT_STR_LOCK:
        old = sys.get_int_max_str_digits()
        if old < 300_000:
            sys.set_int_max_str_digits(300_000)
        try:
            yield
        finally:
            if sys.get_int_max_str_digits() != old:
                sys.set_int_max_str_digits(old)


# ------------------------------------------------------------------ inputs
def _pop(kw, names, default=_MISSING, label=None):
    """Pop the first present alias; two aliases at once is an error."""
    found = [n for n in names if n in kw]
    if len(found) > 1:
        raise StatsError(f"give only one of {found}")
    if not found:
        if default is _MISSING:
            raise StatsError("missing required parameter: "
                             f"{label or names[0]}")
        return default
    return kw.pop(found[0])


_NUM_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_MIXED_RE = re.compile(r"([+-]?)(\d+)\s+(\d+)/(\d+)")
_HEX_RE = re.compile(r"([+-]?)0[xX]([0-9a-fA-F]+)")
_BIN_RE = re.compile(r"([+-]?)0[bB]([01]+)")
_OCT_RE = re.compile(r"([+-]?)0[oO]([0-7]+)")


def _clean_str(x, name):
    if not isinstance(x, str):
        return None
    s = x.strip().replace("_", "")
    if not s or len(s) > MAX_INPUT_CHARS:
        raise StatsError(f"{name} must be a non-empty string "
                         f"<={MAX_INPUT_CHARS} chars")
    return s


def _check_exponent(s, name, cap=10_000):
    m = re.search(r"[eE]([+-]?\d+)$", s)
    if m and abs(int(m.group(1))) > cap:
        raise StatsError(f"{name} exponent magnitude must be <={cap}")


def parse_fraction(x, name="value"):
    """Exact Fraction from int / float(repr) / decimal / fraction string."""
    if isinstance(x, bool):
        raise StatsError(f"{name} must be a number or numeric string")
    if isinstance(x, int):
        if x.bit_length() > 332_193:  # ~100000 digits
            raise StatsError(f"{name} exceeds {MAX_RESULT_DIGITS} digits")
        return Fraction(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            raise StatsError(f"{name} must be finite")
        return Fraction(repr(x))
    s = _clean_str(x, name)
    if s is None:
        raise StatsError(f"{name} must be a number or numeric string")
    m = _MIXED_RE.fullmatch(s)
    if m:
        sign = -1 if m.group(1) == "-" else 1
        whole, num, den = int(m.group(2)), int(m.group(3)), int(m.group(4))
        if den == 0:
            raise StatsError(f"{name}: division by zero")
        return sign * (whole + Fraction(num, den))
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            raise StatsError(f"{name} is not a valid fraction: {x!r}")
        num = parse_fraction(parts[0].strip(), name)
        den = parse_fraction(parts[1].strip(), name)
        if den == 0:
            raise StatsError(f"{name}: division by zero")
        return num / den
    if _NUM_RE.fullmatch(s):
        _check_exponent(s, name)
        return Fraction(Decimal(s))
    raise StatsError(f"{name} is not a valid number: {x!r} "
                     f"(use a string like \"0.1\", \"22/7\", or \"1e30\")")


def parse_int(x, name="value"):
    """Exact integer from int / integral float / integer string.

    Decimal/fraction strings are accepted only when exactly integral;
    0x/0b/0o prefixed strings are accepted.
    """
    if isinstance(x, str):
        s = _clean_str(x, name)
        for regex, base in ((_HEX_RE, 16), (_BIN_RE, 2), (_OCT_RE, 8)):
            m = regex.fullmatch(s)
            if m:
                v = int(m.group(2), base)
                return -v if m.group(1) == "-" else v
    fr = parse_fraction(x, name)
    if fr.denominator != 1:
        raise StatsError(f"{name} must be an integer, got {fr}")
    return fr.numerator


def parse_decimal(x, name="value"):
    """Decimal from int / float(repr) / decimal / fraction string.

    Fraction strings are divided in the caller's context, so call this
    inside a localcontext with the wanted precision.
    """
    if isinstance(x, bool):
        raise StatsError(f"{name} must be a number or numeric string")
    if isinstance(x, int):
        if x.bit_length() > 332_193:
            raise StatsError(f"{name} exceeds {MAX_RESULT_DIGITS} digits")
        return Decimal(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            raise StatsError(f"{name} must be finite")
        return Decimal(repr(x))
    s = _clean_str(x, name)
    if s is None:
        raise StatsError(f"{name} must be a number or numeric string")
    m = _MIXED_RE.fullmatch(s)
    if m:
        sign = Decimal(-1) if m.group(1) == "-" else Decimal(1)
        if int(m.group(4)) == 0:
            raise StatsError(f"{name}: division by zero")
        return sign * (Decimal(m.group(2))
                       + Decimal(m.group(3)) / Decimal(m.group(4)))
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            raise StatsError(f"{name} is not a valid fraction: {x!r}")
        den = parse_decimal(parts[1].strip(), name)
        if den == 0:
            raise StatsError(f"{name}: division by zero")
        return parse_decimal(parts[0].strip(), name) / den
    if _NUM_RE.fullmatch(s):
        _check_exponent(s, name, cap=100_000)
        return Decimal(s)
    raise StatsError(f"{name} is not a valid number: {x!r}")


def _param_int(x, name, lo=None, hi=None):
    """Small control parameter (precision, index, ...): int-like only."""
    if isinstance(x, bool):
        raise StatsError(f"{name} must be an integer")
    if isinstance(x, float) and x.is_integer() and math.isfinite(x):
        x = int(x)
    if isinstance(x, str) and re.fullmatch(r"[+-]?\d+", x.strip()):
        x = int(x.strip())
    if not isinstance(x, int):
        raise StatsError(f"{name} must be an integer")
    if lo is not None and x < lo:
        raise StatsError(f"{name} must be >= {lo}")
    if hi is not None and x > hi:
        raise StatsError(f"{name} must be <= {hi}")
    return x


def _precision(kw, default=50):
    p = _pop(kw, ["precision", "prec", "significant_digits"], default)
    return _param_int(p, "precision", 1, MAX_PRECISION)


def _values(kw, names=("values",), label="values"):
    vs = _pop(kw, list(names), label=label)
    if not isinstance(vs, list) or not 1 <= len(vs) <= MAX_VALUES:
        raise StatsError(f"{label} must be a list of 1..{MAX_VALUES} values")
    return vs


# ----------------------------------------------------------------- outputs
def _int_str(n):
    return str(n)


def _digit_count(n):
    return len(str(abs(n))) if n else 1


def _check_int_result(n, what="result"):
    if _digit_count(n) > MAX_RESULT_DIGITS:
        raise StatsError(f"{what} would exceed {MAX_RESULT_DIGITS} digits")
    return n


def _int_out(n, extra=None, formatted=None):
    _check_int_result(n)
    out = {"result": _int_str(n), "digits": _digit_count(n)}
    if extra:
        out.update(extra)
    out["formatted"] = formatted if formatted is not None else _int_str(n)
    return out


def _decimal_str(d):
    """Plain notation for moderate magnitudes, scientific beyond."""
    if d == 0:
        return "0"
    if -50 <= d.adjusted() <= 1000:
        return format(d, "f")
    sign, digits, exp = d.as_tuple()
    ds = "".join(str(v) for v in digits).rstrip("0") or "0"
    mantissa = ds[0] + ("." + ds[1:] if len(ds) > 1 else "")
    return f"{'-' if sign else ''}{mantissa}E{d.adjusted():+d}"


def _format_places(d, digits, rounding):
    """Decimal rounded to `digits` places, for `formatted` only."""
    if digits is None:
        return _decimal_str(d)
    if digits + max(d.adjusted() + 1, 1) > MAX_RESULT_DIGITS + 2000:
        raise StatsError("formatted result would be too long")
    with localcontext() as ctx:
        ctx.prec = max(50, digits + max(d.adjusted() + 1, 1) + 10)
        ctx.rounding = ROUNDING[rounding]
        q = d.quantize(Decimal(1).scaleb(-digits))
    return format(abs(q) if q == 0 else q, "f")


def _is_terminating(fr):
    den = fr.denominator
    for p in (2, 5):
        while den % p == 0:
            den //= p
    return den == 1


def _fraction_decimal(fr, precision, rounding="half_even"):
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUNDING[rounding]
        ctx.Emax = 999_999
        ctx.Emin = -999_999
        return Decimal(fr.numerator) / Decimal(fr.denominator)


def _fraction_out(fr, precision=50, rounding="half_even", extra=None,
                  formatted=None):
    _check_int_result(fr.numerator, "numerator")
    _check_int_result(fr.denominator, "denominator")
    dec = _fraction_decimal(fr, precision, rounding)
    out = {"result": str(fr), "numerator": _int_str(fr.numerator),
           "denominator": _int_str(fr.denominator),
           "decimal": _decimal_str(dec),
           "decimal_terminating": _is_terminating(fr),
           "precision": precision}
    if extra:
        out.update(extra)
    out["formatted"] = formatted if formatted is not None else str(fr)
    return out


def _decimal_out(d, precision, digits, rounding, extra=None):
    if not d.is_finite():
        raise StatsError("result is not finite")
    if d and abs(d.adjusted()) > MAX_RESULT_DIGITS:
        raise StatsError(f"result exponent exceeds {MAX_RESULT_DIGITS}")
    out = {"result": _decimal_str(d), "precision": precision}
    if extra:
        out.update(extra)
    out["formatted"] = _format_places(d, digits, rounding)
    return out


# ------------------------------------------------------- fraction / decimal
_OP_SYMBOLS = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide",
               "**": "power", "^": "power", "%": "modulo",
               "//": "floor_divide"}
_BINARY_OPS = ("add", "subtract", "multiply", "divide", "power", "modulo",
               "floor_divide")
_UNARY_OPS = ("sqrt", "reciprocal", "abs", "negate")


def _operation(kw, allowed):
    op = _pop(kw, ["operation", "operator", "fn"])
    if not isinstance(op, str) or not op.strip():
        raise StatsError(f"operation must be one of {sorted(allowed)}")
    op = _OP_SYMBOLS.get(op.strip(), op.strip().lower().replace(" ", "_"))
    op = {"sub": "subtract", "mul": "multiply", "div": "divide",
          "pow": "power", "mod": "modulo", "neg": "negate"}.get(op, op)
    if op not in allowed:
        raise StatsError(f"operation must be one of {sorted(allowed)}")
    return op


def _log10_int(n):
    """log10(|n|) for a nonzero int, via its leading 53 bits."""
    n = abs(n)
    if n <= 1:
        return 0.0
    shift = max(n.bit_length() - 53, 0)
    return math.log10(n >> shift) + shift * math.log10(2)


def _estimate_power_digits(base, exponent):
    """Digits of the larger of numerator/denominator of base**exponent.

    Both must be bounded: (10^4000/(10^4000-1))**100000 is near 1, but
    its exact numerator and denominator have ~4*10^8 digits.
    """
    if base == 0 or exponent == 0:
        return 1
    per = max(_log10_int(base.numerator), _log10_int(base.denominator))
    return abs(exponent) * per + 1


def _fraction_arithmetic(kw, digits, rounding):
    precision = _precision(kw)
    operation = _operation(kw, _BINARY_OPS + _UNARY_OPS[1:])
    a = parse_fraction(_pop(kw, ["a", "value", "x", "first"]), "a")
    if operation in _UNARY_OPS:
        if operation == "reciprocal":
            if a == 0:
                raise StatsError("division by zero")
            r = 1 / a
        elif operation == "abs":
            r = abs(a)
        else:
            r = -a
        return _fraction_out(r, precision, rounding,
                             {"operation": operation})
    b_raw = _pop(kw, ["b", "y", "second"])
    if operation == "power":
        exponent = parse_int(b_raw, "b (exponent)")
        if abs(exponent) > 100_000:
            raise StatsError("exponent magnitude must be <= 100000")
        if a == 0 and exponent < 0:
            raise StatsError("0 cannot be raised to a negative power")
        if _estimate_power_digits(a, exponent) > MAX_RESULT_DIGITS:
            raise StatsError(f"result would exceed {MAX_RESULT_DIGITS} digits")
        r = a ** exponent
    else:
        b = parse_fraction(b_raw, "b")
        if operation == "add":
            r = a + b
        elif operation == "subtract":
            r = a - b
        elif operation == "multiply":
            r = a * b
        elif operation in ("divide", "modulo", "floor_divide"):
            if b == 0:
                raise StatsError("division by zero")
            r = {"divide": a / b, "modulo": a % b,
                 "floor_divide": Fraction(a // b)}[operation]
    return _fraction_out(r, precision, rounding, {"operation": operation})


def _decimal_arithmetic(kw, digits, rounding):
    precision = _precision(kw)
    operation = _operation(kw, _BINARY_OPS + _UNARY_OPS)
    a_raw = _pop(kw, ["a", "value", "x", "first"])
    b_raw = _pop(kw, ["b", "y", "second"], None)
    if operation in _BINARY_OPS and b_raw is None:
        raise StatsError(f"missing required parameter: b")
    if operation in _UNARY_OPS and b_raw is not None:
        raise StatsError(f"operation {operation} takes only a")
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUNDING[rounding]
        ctx.Emax = 999_999
        ctx.Emin = -999_999
        a = parse_decimal(a_raw, "a")
        try:
            if operation == "sqrt":
                if a < 0:
                    raise StatsError("sqrt of a negative number")
                r = a.sqrt()
            elif operation == "reciprocal":
                if a == 0:
                    raise StatsError("division by zero")
                r = Decimal(1) / a
            elif operation == "abs":
                r = abs(a)
            elif operation == "negate":
                r = -a
            else:
                b = parse_decimal(b_raw, "b")
                if operation == "add":
                    r = a + b
                elif operation == "subtract":
                    r = a - b
                elif operation == "multiply":
                    r = a * b
                elif operation in ("divide", "modulo", "floor_divide"):
                    if b == 0:
                        raise StatsError("division by zero")
                    if operation == "divide":
                        r = a / b
                    elif operation == "modulo":
                        # Python-style: sign follows the divisor.
                        r = a - (a / b).to_integral_value(
                            rounding="ROUND_FLOOR") * b
                    else:
                        r = (a / b).to_integral_value(rounding="ROUND_FLOOR")
                else:  # power
                    r = _decimal_power(a, b)
        except InvalidOperation as e:
            raise StatsError(f"undefined decimal operation: {e}")
    return _decimal_out(r, precision, digits, rounding,
                        {"operation": operation})


def _decimal_power(a, b):
    """a**b in the current Decimal context, with domain/size caps."""
    if b == b.to_integral_value():
        if abs(b) > 100_000:
            raise StatsError("exponent magnitude must be <= 100000")
        exponent = int(b)
        if a == 0 and exponent < 0:
            raise StatsError("0 cannot be raised to a negative power")
        if a and abs(exponent) * max(abs(a.adjusted()), 1) \
                > MAX_RESULT_DIGITS:
            raise StatsError(f"result would exceed {MAX_RESULT_DIGITS} digits")
        return a ** exponent
    if a < 0:
        raise StatsError("negative base with non-integer exponent "
                         "is not a real number")
    if a == 0:
        if b < 0:
            raise StatsError("0 cannot be raised to a negative power")
        return Decimal(0)
    # result exponent estimate: b * log10(a)
    est = float(b) * (a.adjusted() + float(a.scaleb(-a.adjusted()).log10()))
    if abs(est) > MAX_RESULT_DIGITS:
        raise StatsError(f"result would exceed {MAX_RESULT_DIGITS} digits")
    return (b * a.ln()).exp()


def _fraction_convert(kw, digits, rounding):
    precision = _precision(kw)
    value = parse_fraction(_pop(kw, ["value", "a", "x"]), "value")
    max_den = _pop(kw, ["max_denominator", "limit_denominator"], None)
    extra = {}
    if max_den is not None:
        max_den = parse_int(max_den, "max_denominator")
        if max_den < 1:
            raise StatsError("max_denominator must be >= 1")
        approx = value.limit_denominator(max_den)
        extra = {"approximation": approx != value,
                 "max_denominator": _int_str(max_den),
                 "exact_value": str(value)}
        value = approx
    return _fraction_out(value, precision, rounding, extra)


def _to_decimal(kw, digits, rounding):
    precision = _precision(kw)
    raw = _pop(kw, ["value", "a", "x"])
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUNDING[rounding]
        ctx.Emax = 999_999
        ctx.Emin = -999_999
        d = +parse_decimal(raw, "value")  # round once to precision
    return _decimal_out(d, precision, digits, rounding)


def _decimal_expansion(kw, digits, rounding):
    fr = parse_fraction(_pop(kw, ["value", "a", "x"]), "value")
    sign = "-" if fr < 0 else ""
    fr = abs(fr)
    integer, rem = divmod(fr.numerator, fr.denominator)
    seen, digits_list = {}, []
    while rem and rem not in seen:
        if len(digits_list) >= 10_000:
            raise StatsError("decimal expansion exceeds 10000 digits "
                             "before repeating; use to_decimal with "
                             "a precision instead")
        seen[rem] = len(digits_list)
        rem *= 10
        digit, rem = divmod(rem, fr.denominator)
        digits_list.append(str(digit))
    if rem == 0:
        preperiod, repetend = "".join(digits_list), ""
    else:
        start = seen[rem]
        preperiod = "".join(digits_list[:start])
        repetend = "".join(digits_list[start:])
    formatted = f"{sign}{integer}"
    if preperiod or repetend:
        formatted += "." + preperiod
        if repetend:
            formatted += f"({repetend})"
    return {"result": formatted, "sign": sign or "+",
            "integer_part": _int_str(integer), "preperiod": preperiod,
            "repetend": repetend, "terminating": not repetend,
            "formatted": formatted}


def _continued_fraction(kw, digits, rounding):
    fr = parse_fraction(_pop(kw, ["value", "a", "x"]), "value")
    terms, x = [], fr
    while True:
        term = math.floor(x)
        terms.append(term)
        if len(terms) > 10_000:
            raise StatsError("continued fraction exceeds 10000 terms")
        frac = x - term
        if frac == 0:
            break
        x = 1 / frac
    convergents = []
    if len(terms) <= 100:
        for i in range(len(terms)):
            conv = Fraction(terms[i])
            for term in reversed(terms[:i]):
                conv = term + 1 / conv
            convergents.append(str(conv))
    out = {"result": [_int_str(t) for t in terms],
           "terms": [_int_str(t) for t in terms],
           "convergents": convergents or None,
           "value": str(fr)}
    out["formatted"] = "[" + "; ".join(
        _int_str(terms[0]) if i == 0 else _int_str(t)
        for i, t in enumerate(terms)) + "]" if terms else "[]"
    # Conventional notation: [a0; a1, a2, ...]
    if len(terms) > 1:
        out["formatted"] = (f"[{terms[0]}; "
                            + ", ".join(_int_str(t) for t in terms[1:]) + "]")
    return out


def _compare(kw, digits, rounding):
    a = parse_fraction(_pop(kw, ["a", "first", "x"]), "a")
    b = parse_fraction(_pop(kw, ["b", "second", "y"]), "b")
    result = (a > b) - (a < b)
    relation = {(-1): "<", 0: "=", 1: ">"}[result]
    return {"result": result, "relation": relation, "a": str(a), "b": str(b),
            "difference": str(a - b),
            "formatted": f"{a} {relation} {b}"}


def _aggregate(op):
    def handler(kw, digits, rounding):
        precision = _precision(kw)
        raw = _values(kw)
        vals = [parse_fraction(v, f"values[{i}]")
                for i, v in enumerate(raw)]
        if op in ("sum", "mean", "product"):
            r = Fraction(0) if op != "product" else Fraction(1)
            for v in vals:
                r = r * v if op == "product" else r + v
                if _digit_count(r.numerator) > MAX_RESULT_DIGITS \
                        or _digit_count(r.denominator) > MAX_RESULT_DIGITS:
                    raise StatsError(f"result would exceed "
                                     f"{MAX_RESULT_DIGITS} digits")
            if op == "mean":
                r /= len(vals)
        elif op == "minimum":
            r = min(vals)
        else:
            r = max(vals)
        return _fraction_out(r, precision, rounding, {"count": len(vals)})
    return handler


# ------------------------------------------------------------ combinatorics
def _bounded_n(kw, names, cap, label="n", lo=0):
    n = parse_int(_pop(kw, names, label=label), label)
    if not lo <= n <= cap:
        raise StatsError(f"{label} must be {lo}..{cap}")
    return n


def _factorial(kw, digits, rounding):
    n = _bounded_n(kw, ["n", "value", "a"], 20_000)
    # Legendre: trailing zeros of n!
    zeros, m = 0, n
    while m:
        m //= 5
        zeros += m
    r = math.factorial(n)
    return _int_out(r, {"n": _int_str(n), "trailing_zeros": zeros},
                    formatted=f"{n}! = {_int_str(r)}")


def _double_factorial(kw, digits, rounding):
    n = _bounded_n(kw, ["n", "value", "a"], 20_000)
    r = 1
    for v in range(n, 1, -2):
        r *= v
    return _int_out(r, {"n": _int_str(n)}, formatted=f"{n}!! = {_int_str(r)}")


def _n_k(kw):
    n = _bounded_n(kw, ["n"], 100_000)
    k = parse_int(_pop(kw, ["k", "r"]), "k")
    if k < 0:
        raise StatsError("k must be >= 0")
    return n, k


def _combinations(kw, digits, rounding):
    n, k = _n_k(kw)
    if k > n:
        raise StatsError("k must be <= n")
    r = math.comb(n, k)
    return _int_out(r, {"n": _int_str(n), "k": _int_str(k)},
                    formatted=f"C({n}, {k}) = {_int_str(r)}")


def _permutations(kw, digits, rounding):
    n, k = _n_k(kw)
    if k > n:
        raise StatsError("k must be <= n")
    est = (math.lgamma(n + 1) - math.lgamma(n - k + 1)) / math.log(10)
    if est > MAX_RESULT_DIGITS:
        raise StatsError(f"result would exceed {MAX_RESULT_DIGITS} digits")
    r = math.perm(n, k)
    return _int_out(r, {"n": _int_str(n), "k": _int_str(k)},
                    formatted=f"P({n}, {k}) = {_int_str(r)}")


def _multinomial(kw, digits, rounding):
    n = _bounded_n(kw, ["n"], 100_000)
    raw = _values(kw, ("groups", "counts", "ks"), "groups")
    groups = [parse_int(v, f"groups[{i}]") for i, v in enumerate(raw)]
    if any(g < 0 for g in groups):
        raise StatsError("groups must be >= 0")
    total = sum(groups)
    if total > n:
        raise StatsError("sum(groups) must be <= n")
    remainder = n - total
    r, remaining = 1, n
    for g in groups + ([remainder] if remainder else []):
        r *= math.comb(remaining, g)
        remaining -= g
    return _int_out(r, {"n": _int_str(n),
                        "groups": [_int_str(g) for g in groups],
                        "remainder": _int_str(remainder)},
                    formatted=f"{n}!/({' '.join(
                        str(g) + '!' for g in
                        groups + ([remainder] if remainder else []))})"
                              f" = {_int_str(r)}")


def _catalan(kw, digits, rounding):
    n = _bounded_n(kw, ["n", "value", "a"], 50_000)
    r = math.comb(2 * n, n) // (n + 1)
    return _int_out(r, {"n": _int_str(n)},
                    formatted=f"Catalan({n}) = {_int_str(r)}")


def _derangements(kw, digits, rounding):
    n = _bounded_n(kw, ["n", "value", "a"], 5_000)
    # !n = n * !(n-1) + (-1)^n
    r = 1
    for i in range(1, n + 1):
        r = i * r + (1 if i % 2 == 0 else -1)
    return _int_out(r, {"n": _int_str(n)},
                    formatted=f"!{n} = {_int_str(r)}")


def _fibonacci(kw, digits, rounding):
    n = _bounded_n(kw, ["n", "value", "a"], 100_000)

    def pair(k):  # (F(k), F(k+1)), fast doubling
        if k == 0:
            return 0, 1
        a, b = pair(k >> 1)
        c = a * (2 * b - a)
        d = a * a + b * b
        return (d, c + d) if k & 1 else (c, d)

    r = pair(n)[0]
    return _int_out(r, {"n": _int_str(n)},
                    formatted=f"F({n}) = {_int_str(r)}")


def _power(kw, digits, rounding):
    precision = _precision(kw)
    a = parse_fraction(_pop(kw, ["a", "base", "value", "x"]), "a")
    exponent = parse_int(_pop(kw, ["b", "exponent", "exp", "y"]), "b")
    if abs(exponent) > 100_000:
        raise StatsError("exponent magnitude must be <= 100000")
    if a == 0 and exponent < 0:
        raise StatsError("0 cannot be raised to a negative power")
    if _estimate_power_digits(a, exponent) > MAX_RESULT_DIGITS:
        raise StatsError(f"result would exceed {MAX_RESULT_DIGITS} digits")
    r = a ** exponent
    out = _fraction_out(r, precision, rounding,
                        {"base": str(a), "exponent": _int_str(exponent)})
    out["formatted"] = f"({a})^{exponent} = {r}"
    return out


def _nth_root_floor(n, index):
    """Largest r >= 0 with r**index <= n (n >= 0), Newton iteration."""
    if n < 2 or index == 1:
        return n
    # Initial guess above the root: 2^ceil(bitlen/index)
    r = 1 << ((n.bit_length() + index - 1) // index + 1)
    while True:
        nxt = ((index - 1) * r + n // r ** (index - 1)) // index
        if nxt >= r:
            break
        r = nxt
    while r ** index > n:
        r -= 1
    while (r + 1) ** index <= n:
        r += 1
    return r


def _integer_nth_root(kw, digits, rounding, default_index=None):
    n = parse_int(_pop(kw, ["n", "value", "a", "radicand"]), "n")
    if _digit_count(n) > 10_000:
        raise StatsError("n must be <= 10000 digits")
    if default_index is not None and "index" not in kw \
            and "root" not in kw and "degree" not in kw:
        index = default_index
    else:
        index = _param_int(_pop(kw, ["index", "root", "degree"], 2),
                           "index", 1, 1000)
    if n < 0 and index % 2 == 0:
        raise StatsError("even root of a negative number is not real")
    root = math.isqrt(abs(n)) if index == 2 \
        else _nth_root_floor(abs(n), index)
    if n < 0:
        root = -root
    remainder = n - root ** index
    exact = remainder == 0
    label = "sqrt" if index == 2 else f"root[{index}]"
    return {"result": _int_str(root), "n": _int_str(n), "index": index,
            "remainder": _int_str(remainder), "exact": exact,
            "formatted": f"{label}({n}) truncated = {root}"
                         + ("" if exact else f" (remainder {remainder})")}


# ------------------------------------------------------------------ modular
def _int_list(kw, names, label):
    raw = _values(kw, names, label)
    return [parse_int(v, f"{label}[{i}]") for i, v in enumerate(raw)]


def _gcd_lcm(op):
    def handler(kw, digits, rounding):
        if any(name in kw for name in ("values", "numbers")):
            vals = _int_list(kw, ("values", "numbers"), "values")
        else:
            vals = [parse_int(_pop(kw, ["a", "first", "x"]), "a"),
                    parse_int(_pop(kw, ["b", "second", "y"]), "b")]
        if op == "gcd":
            r = math.gcd(*vals)
        else:
            r = 1
            for v in vals:
                r = math.lcm(r, v)
                if _digit_count(r) > MAX_RESULT_DIGITS:
                    raise StatsError(f"result would exceed "
                                     f"{MAX_RESULT_DIGITS} digits")
        return _int_out(r, {"values": [_int_str(v) for v in vals]},
                        formatted=f"{op}({', '.join(
                            _int_str(v) for v in vals)})"
                                  f" = {_int_str(r)}")
    return handler


def _extended_gcd(kw, digits, rounding):
    a = parse_int(_pop(kw, ["a", "first", "x"]), "a")
    b = parse_int(_pop(kw, ["b", "second", "y"]), "b")
    # Iterative extended Euclid on |a|, |b|, signs folded back.
    old_r, r = abs(a), abs(b)
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    x = old_s if a >= 0 else -old_s
    y = old_t if b >= 0 else -old_t
    return {"result": _int_str(old_r), "gcd": _int_str(old_r),
            "x": _int_str(x), "y": _int_str(y),
            "a": _int_str(a), "b": _int_str(b),
            "formatted": f"gcd({a}, {b}) = {old_r} = "
                         f"({x})*({a}) + ({y})*({b})"}


def _modulo(op):
    def handler(kw, digits, rounding):
        a = parse_int(_pop(kw, ["a", "value", "x", "dividend"]), "a")
        b = parse_int(_pop(kw, ["b", "y", "divisor", "modulus", "mod"]), "b")
        if b == 0:
            raise StatsError("division by zero")
        if op == "modulo":
            r, q = a % b, a // b
            note = "sign follows the divisor (Python-style)"
        else:
            q = abs(a) // abs(b)
            if (a < 0) != (b < 0):
                q = -q
            r = a - q * b
            note = "sign follows the dividend (truncating)"
        return _int_out(r, {"a": _int_str(a), "b": _int_str(b),
                            "quotient": _int_str(q), "note": note},
                        formatted=f"{a} {'mod' if op == 'modulo' else 'rem'} "
                                  f"{b} = {r}")
    return handler


def _modulus(kw, names=("modulus", "mod", "m")):
    modulus = parse_int(_pop(kw, list(names)), "modulus")
    if modulus <= 0:
        raise StatsError("modulus must be > 0")
    if _digit_count(modulus) > 2_000:
        raise StatsError("modulus must be <= 2000 digits")
    return modulus


def _mod_pow(kw, digits, rounding):
    base = parse_int(_pop(kw, ["base", "a", "x"]), "base")
    exponent = parse_int(_pop(kw, ["exponent", "exp", "e", "b", "y"]),
                         "exponent")
    modulus = _modulus(kw)
    if _digit_count(base) > 10_000 or _digit_count(exponent) > 2_000:
        raise StatsError("base must be <= 10000 digits, "
                         "exponent <= 2000 digits")
    try:
        r = pow(base, exponent, modulus)
    except ValueError:
        raise StatsError("base is not invertible modulo modulus "
                         "(negative exponent requires gcd(base, modulus)=1)")
    return _int_out(r, {"base": _int_str(base),
                        "exponent": _int_str(exponent),
                        "modulus": _int_str(modulus)},
                    formatted=f"{base}^{exponent} mod {modulus} = {r}")


def _mod_inverse(kw, digits, rounding):
    a = parse_int(_pop(kw, ["a", "value", "x"]), "a")
    modulus = _modulus(kw)
    if _digit_count(a) > 10_000:
        raise StatsError("a must be <= 10000 digits")
    try:
        r = pow(a, -1, modulus)
    except ValueError:
        raise StatsError(f"{a} has no inverse modulo {modulus} "
                         f"(gcd = {math.gcd(a, modulus)}, not 1)")
    return _int_out(r, {"a": _int_str(a), "modulus": _int_str(modulus)},
                    formatted=f"{a}^-1 mod {modulus} = {r}")


def _crt(kw, digits, rounding):
    remainders = _int_list(kw, ("remainders", "residues"), "remainders")
    moduli = _int_list(kw, ("moduli", "modulus"), "moduli")
    if len(remainders) != len(moduli):
        raise StatsError("remainders and moduli must have equal length")
    if len(moduli) > 100:
        raise StatsError("at most 100 congruences")
    if any(m <= 0 for m in moduli):
        raise StatsError("moduli must be > 0")
    # General CRT: merge x = r (mod m) one congruence at a time.
    r, m = remainders[0] % moduli[0], moduli[0]
    for ri, mi in zip(remainders[1:], moduli[1:]):
        ri %= mi
        g = math.gcd(m, mi)
        if (ri - r) % g:
            raise StatsError("inconsistent congruences: no solution")
        lcm = m // g * mi
        if _digit_count(lcm) > MAX_RESULT_DIGITS:
            raise StatsError(f"combined modulus would exceed "
                             f"{MAX_RESULT_DIGITS} digits")
        # Solve m*t = ri - r (mod mi) for t.
        t = ((ri - r) // g * pow(m // g, -1, mi // g)) % (mi // g)
        r = (r + m * t) % lcm
        m = lcm
    return _int_out(r, {"modulus": _int_str(m),
                        "remainders": [_int_str(v) for v in remainders],
                        "moduli": [_int_str(v) for v in moduli]},
                    formatted=f"x = {r} (mod {m})")


def _jacobi(a, n):
    """Jacobi symbol (a/n), n odd positive."""
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def _jacobi_op(kw, digits, rounding):
    a = parse_int(_pop(kw, ["a", "value", "x"]), "a")
    n = parse_int(_pop(kw, ["n", "modulus", "mod", "b"]), "n")
    if n <= 0 or n % 2 == 0:
        raise StatsError("n must be odd and positive")
    r = _jacobi(a, n)
    return {"result": r, "a": _int_str(a), "n": _int_str(n),
            "formatted": f"jacobi({a}, {n}) = {r}"}


# ---------------------------------------------------------------- primality
def _small_primes(limit=1000):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = b"\x00" * len(sieve[i * i::i])
    return [i for i, is_p in enumerate(sieve) if is_p]


_SMALL_PRIMES = _small_primes()
# Deterministic Miller-Rabin bases for n < 2^64 (Sinclair's set).
_MR_BASES_64 = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
# First 13 primes are deterministic below this bound (Sorenson-Webster).
_MR_DETERMINISTIC_LIMIT = 3_317_044_064_679_887_385_961_981
_MR_BASES_13 = tuple(_small_primes(41))  # 2..41
_MR_BASES_EXTRA = (3, 5, 7, 11)  # on top of Baillie-PSW above the limit


def _strong_mr(n, a):
    """True if n passes the strong Miller-Rabin test to base a."""
    a %= n
    if a == 0:
        return True
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    x = pow(a, d, n)
    if x in (1, n - 1):
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False


def _lucas_uv(n, p, q, k):
    """(U_k, V_k, Q^k) mod n for Lucas sequences, binary method."""
    u, v, qk = 1 % n, p % n, q % n  # k = 1
    for bit in bin(k)[3:]:  # bits after the leading 1: double, then step
        # Doubling: U_2k = U_k*V_k; V_2k = V_k^2 - 2Q^k
        u, v, qk = u * v % n, (v * v - 2 * qk) % n, qk * qk % n
        if bit == "1":
            # Increment: U_{k+1} = (P*U_k + V_k)/2, V_{k+1} = (D*U_k + P*V_k)/2
            d = p * p - 4 * q
            u, v = (p * u + v), (d * u + p * v)
            u = (u // 2) if u % 2 == 0 else ((u + n) // 2)
            v = (v // 2) if v % 2 == 0 else ((v + n) // 2)
            u %= n
            v %= n
            qk = qk * q % n
    return u, v, qk


def _strong_lucas(n):
    """Strong Lucas probable-prime test, Selfridge parameters (BPSW half)."""
    if math.isqrt(n) ** 2 == n:
        return False
    # D = 5, -7, 9, -11, ... first with jacobi(D, n) = -1
    d_abs, sign = 5, 1
    while True:
        d = sign * d_abs
        j = _jacobi(d, n)
        if j == -1:
            break
        if j == 0:
            return abs(d) == n
        d_abs += 2
        sign = -sign
        if d_abs > 10_000:  # unreachable in practice for composite-free search
            raise StatsError("Lucas parameter search exceeded cap")
    p, q = 1, (1 - d) // 4
    # n + 1 = dd * 2^s, dd odd; strong test on U_dd, V_dd, V_2dd, ...
    dd, s = n + 1, 0
    while dd % 2 == 0:
        dd //= 2
        s += 1
    u, v, qk = _lucas_uv(n, p, q, dd)
    if u == 0 or v == 0:
        return True
    for _ in range(s - 1):
        v = (v * v - 2 * qk) % n
        qk = qk * qk % n
        if v == 0:
            return True
    return False


def _is_prime(n):
    """(is_prime, deterministic, method) for any integer n."""
    if n < 2:
        return False, True, "n < 2"
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p, True, "trial division by primes <= 1000"
        if p * p > n:
            return True, True, "trial division by primes <= 1000"
    if n < 2 ** 64:
        ok = all(_strong_mr(n, a) for a in _MR_BASES_64)
        return ok, True, "deterministic Miller-Rabin for n < 2^64 " \
                         "(bases 2, 325, 9375, 28178, 450775, 9780504, " \
                         "1795265022)"
    if n < _MR_DETERMINISTIC_LIMIT:
        ok = all(_strong_mr(n, a) for a in _MR_BASES_13)
        return ok, True, "deterministic Miller-Rabin (first 13 prime " \
                         "bases, proven for n < 3.317e24)"
    if not _strong_mr(n, 2):
        return False, False, "Miller-Rabin base 2 (witness found)"
    if not _strong_lucas(n):
        return False, False, "strong Lucas test (Baillie-PSW)"
    ok = all(_strong_mr(n, a) for a in _MR_BASES_EXTRA)
    return ok, False, "Baillie-PSW (Miller-Rabin base 2 + strong Lucas) " \
                      "+ Miller-Rabin bases 3, 5, 7, 11; " \
                      "no counterexample known, not a proof for all n"


def _is_prime_op(kw, digits, rounding):
    n = parse_int(_pop(kw, ["n", "value", "a"]), "n")
    if _digit_count(n) > 1_000:
        raise StatsError("n must be <= 1000 digits")
    ok, deterministic, method = _is_prime(n)
    return {"result": ok, "n": _int_str(n), "deterministic": deterministic,
            "method": method,
            "formatted": f"{n} is {'prime' if ok else 'not prime'}"}


def _next_prev_prime(op):
    def handler(kw, digits, rounding):
        n = parse_int(_pop(kw, ["n", "value", "a"]), "n")
        if _digit_count(n) > 200:
            raise StatsError("n must be <= 200 digits")
        if op == "next_prime":
            cand = max(n + 1, 2)
            if cand > 2 and cand % 2 == 0:
                cand += 1
            while not _is_prime(cand)[0]:
                cand += 1 if cand == 2 else 2
            return {"result": _int_str(cand), "n": _int_str(n),
                    "formatted": f"next prime after {n} is {cand}"}
        if n <= 2:
            return {"result": None, "n": _int_str(n),
                    "formatted": f"no prime below {n}"}
        cand = n - 1
        if cand > 2 and cand % 2 == 0:
            cand -= 1
        while not _is_prime(cand)[0]:
            cand -= 1 if cand == 3 else 2
        return {"result": _int_str(cand), "n": _int_str(n),
                "formatted": f"previous prime before {n} is {cand}"}
    return handler


def _prime_pi(kw, digits, rounding):
    x = parse_int(_pop(kw, ["x", "n", "value", "a"]), "x")
    if not 0 <= x <= 10_000_000:
        raise StatsError("x must be 0..10000000")
    if x < 2:
        count = 0
    else:
        sieve = bytearray(b"\x01") * (x + 1)
        sieve[0:2] = b"\x00\x00"
        for i in range(2, math.isqrt(x) + 1):
            if sieve[i]:
                sieve[i * i::i] = b"\x00" * len(sieve[i * i::i])
        count = sum(sieve)
    return {"result": count, "x": _int_str(x),
            "formatted": f"pi({x}) = {count}"}


# ------------------------------------------------------------- factorization
def _pollard_rho(n, budget):
    """A nontrivial factor of composite n, or None if budget runs out.

    Brent's variant with the deterministic polynomial sequence
    x^2 + c for c = 1, 2, 3, ...; `budget` is a one-element list of
    remaining iterations shared across the whole factorization.
    """
    if n % 2 == 0:
        return 2
    for c in range(1, 100):
        y, r, q = 2, 1, 1
        g = 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
                budget[0] -= 1
                if budget[0] < 0:
                    return None
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(128, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                    budget[0] -= 1
                    if budget[0] < 0:
                        return None
                g = math.gcd(q, n)
                k += 128
            r *= 2
        if g == n:
            # Backtrack one step at a time to isolate the factor.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                budget[0] -= 1
                if budget[0] < 0:
                    return None
            if g == n:
                continue  # try next polynomial
        return g
    return None


def _factorize(n):
    """{prime: exponent} for n >= 1. StatsError if Pollard rho caps out."""
    if n == 1:
        return {}
    factors = {}
    stack = [n]
    budget = [max(50_000, min(2_000_000,
                               20_000_000 // max(_digit_count(n), 10)))]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        small = next((p for p in _SMALL_PRIMES if m % p == 0), None)
        if small is not None:
            factors[small] = factors.get(small, 0) + 1
            stack.append(m // small)
            continue
        if _is_prime(m)[0]:
            factors[m] = factors.get(m, 0) + 1
            continue
        d = _pollard_rho(m, budget)
        if d is None or d in (1, m):
            raise StatsError(
                "could not factor within the Pollard rho iteration cap "
                "(number may have a large prime factor)")
        stack.extend((d, m // d))
    return dict(sorted(factors.items()))


def _factorization_out(n, factors):
    parts = [f"{p}^{e}" if e > 1 else str(p) for p, e in factors.items()]
    totient, divisor_count, divisor_sum = n, 1, 1
    for p, e in factors.items():
        totient = totient // p * (p - 1)
        divisor_count *= e + 1
        divisor_sum *= (p ** (e + 1) - 1) // (p - 1)
    mobius = 0 if any(e > 1 for e in factors.values()) \
        else (-1) ** len(factors)
    return {"factors": {_int_str(p): e for p, e in factors.items()},
            "factor_list": [[_int_str(p), e] for p, e in factors.items()],
            "is_prime": len(factors) == 1 and list(factors.values()) == [1]
                        and n > 1,
            "totient": _int_str(totient if n > 0 else 0),
            "divisor_count": _int_str(divisor_count),
            "divisor_sum": _int_str(divisor_sum),
            "mobius": mobius,
            "formatted": " * ".join(parts) if parts else "1"}


def _prime_factorization(kw, digits, rounding):
    n = parse_int(_pop(kw, ["n", "value", "a"]), "n")
    if n == 0:
        raise StatsError("0 has infinitely many factors")
    if _digit_count(n) > 1_000:
        raise StatsError("n must be <= 1000 digits")
    factors = _factorize(abs(n))
    out = _factorization_out(abs(n), factors)
    out.update({"result": out["formatted"], "n": _int_str(n),
                "sign": -1 if n < 0 else 1})
    if n < 0:
        out["is_prime"] = False
    if n < 0:
        out["formatted"] = "-" + out["formatted"]
        out["result"] = out["formatted"]
    out["formatted"] = f"{n} = {out['formatted']}"
    return out


def _totient(kw, digits, rounding):
    n = parse_int(_pop(kw, ["n", "value", "a"]), "n")
    if n < 1:
        raise StatsError("totient needs n >= 1")
    if _digit_count(n) > 1_000:
        raise StatsError("n must be <= 1000 digits")
    factors = _factorize(n)
    r = n
    for p in factors:
        r = r // p * (p - 1)
    return _int_out(r, {"n": _int_str(n),
                        "factors": {_int_str(p): e
                                    for p, e in factors.items()}},
                    formatted=f"phi({n}) = {r}")


# ------------------------------------------------------------------ radicals
def _simplify_radical(kw, digits, rounding):
    precision = _precision(kw, default=30)
    radicand = parse_fraction(
        _pop(kw, ["radicand", "value", "a", "n"]), "radicand")
    index = _param_int(_pop(kw, ["index", "root", "degree"], 2),
                       "index", 2, 100)
    coefficient = parse_fraction(
        _pop(kw, ["coefficient", "coeff"], 1), "coefficient")
    if radicand == 0 or coefficient == 0:
        return {"result": "0", "coefficient": "0", "radicand": "0",
                "index": index, "is_rational": True, "decimal": "0",
                "formatted": "0"}
    if radicand < 0 and index % 2 == 0:
        raise StatsError("even root of a negative number is not real")
    if radicand < 0:
        coefficient, radicand = -coefficient, -radicand
    if _digit_count(radicand.numerator) > 1_000 \
            or _digit_count(radicand.denominator) > 1_000:
        raise StatsError("radicand numerator/denominator <= 1000 digits")
    # Prime exponents of the rational radicand; extract whole index-th
    # powers into the coefficient (floor division handles denominator
    # primes, e.g. sqrt(1/2) = (1/2)*sqrt(2)).
    exponents = {}
    for p, e in _factorize(radicand.numerator).items():
        exponents[p] = exponents.get(p, 0) + e
    for p, e in _factorize(radicand.denominator).items():
        exponents[p] = exponents.get(p, 0) - e
    remaining = 1
    for p, e in exponents.items():
        whole, rem = divmod(e, index)
        if whole:
            coefficient *= Fraction(p) ** whole
        if rem:
            remaining *= p ** rem
    if remaining == 1:
        out = _fraction_out(coefficient, precision, rounding,
                            {"coefficient": str(coefficient),
                             "radicand": "1", "index": index,
                             "is_rational": True})
        out["result"] = str(coefficient)
        return out
    root_label = {2: f"sqrt({remaining})",
                  3: f"cbrt({remaining})"}.get(
                      index, f"{remaining}^(1/{index})")
    if coefficient == 1:
        formatted = root_label
    elif coefficient == -1:
        formatted = f"-{root_label}"
    elif coefficient.denominator == 1:
        formatted = f"{coefficient}*{root_label}"
    else:
        formatted = f"({coefficient})*{root_label}"
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUNDING[rounding]
        ctx.Emax = 999_999
        ctx.Emin = -999_999
        approx = (Decimal(coefficient.numerator)
                  / Decimal(coefficient.denominator)
                  * (Decimal(remaining).ln() / index).exp())
    return {"result": formatted, "coefficient": str(coefficient),
            "radicand": _int_str(remaining), "index": index,
            "is_rational": False, "decimal": _decimal_str(approx),
            "precision": precision, "formatted": formatted}


# ------------------------------------------------- decimal evaluate (AST)
def _eps(prec):
    return Decimal(1).scaleb(-(prec + 10))


def _arctan_reciprocal(m, prec):
    """arctan(1/m) by Taylor series; m >= 2 so it converges fast."""
    x = Decimal(1) / m
    x2 = x * x
    term, total, sign, denom = x, x, -1, 3
    while True:
        term *= x2
        add = term / denom
        total += sign * add
        if abs(add) < _eps(prec):
            return total
        sign, denom = -sign, denom + 2


def _pi_decimal(prec):
    """pi to the current context precision (Machin formula)."""
    return 16 * _arctan_reciprocal(5, prec) \
        - 4 * _arctan_reciprocal(239, prec)


def _atan_decimal(x, prec, pi):
    if x < 0:
        return -_atan_decimal(-x, prec, pi)
    if x > 1:
        return pi / 2 - _atan_decimal(1 / x, prec, pi)
    # Half-angle reduction atan(x) = 2*atan(x/(1+sqrt(1+x^2))) until the
    # Taylor series converges in a handful of terms.
    reductions = 0
    while x > Decimal("0.2"):
        x = x / (1 + (1 + x * x).sqrt())
        reductions += 1
    x2 = x * x
    term, total, sign, denom = x, x, -1, 3
    while True:
        term *= x2
        add = term / denom
        total += sign * add
        if abs(add) < _eps(prec):
            break
        sign, denom = -sign, denom + 2
    return total * (2 ** reductions)


def _reduce_angle(x, pi):
    if abs(x) > 1_000_000:
        raise StatsError("trig argument magnitude must be <= 1000000 "
                         "(range-reduction accuracy cap)")
    two_pi = 2 * pi
    k = (x / two_pi).to_integral_value(rounding=ROUND_HALF_EVEN)
    return x - k * two_pi


def _sin_decimal(x, prec, pi):
    x = _reduce_angle(x, pi)
    term, total, n = x, x, 1
    while True:
        term *= -x * x / ((2 * n) * (2 * n + 1))
        total += term
        if abs(term) < _eps(prec):
            return total
        n += 1


def _cos_decimal(x, prec, pi):
    x = _reduce_angle(x, pi)
    term, total, n = Decimal(1), Decimal(1), 1
    while True:
        term *= -x * x / ((2 * n - 1) * (2 * n))
        total += term
        if abs(term) < _eps(prec):
            return total
        n += 1


_EVAL_ARITY = {  # function: (min_args, max_args or None)
    "sqrt": (1, 1), "cbrt": (1, 1), "exp": (1, 1), "ln": (1, 1),
    "log10": (1, 1), "log2": (1, 1), "log": (1, 2),
    "sin": (1, 1), "cos": (1, 1), "tan": (1, 1),
    "asin": (1, 1), "acos": (1, 1), "atan": (1, 1), "atan2": (2, 2),
    "sinh": (1, 1), "cosh": (1, 1), "tanh": (1, 1),
    "abs": (1, 1), "floor": (1, 1), "ceil": (1, 1), "trunc": (1, 1),
    "factorial": (1, 1), "gcd": (1, None), "lcm": (1, None),
    "comb": (2, 2), "perm": (2, 2), "min": (1, None), "max": (1, None),
    "round": (1, 2), "hypot": (2, 2), "pow": (2, 2),
}


def _decimal_int_arg(x, name, lo=None, hi=None):
    if x != x.to_integral_value():
        raise StatsError(f"{name} must be an integer")
    if lo is not None and x < lo:
        raise StatsError(f"{name} must be >= {lo}")
    if hi is not None and x > hi:
        raise StatsError(f"{name} must be <= {hi}")
    if x and x.adjusted() > 10_000:
        raise StatsError(f"{name} must be <= 10000 digits")
    return int(x)


def _eval_function(name, args, prec, pi_of):
    lo, hi = _EVAL_ARITY[name]
    if len(args) < lo or (hi is not None and len(args) > hi):
        raise StatsError(f"{name} takes "
                         f"{lo if hi == lo else f'{lo}..{hi or chr(8734)}'} "
                         f"argument(s), got {len(args)}")
    x = args[0]
    if name == "sqrt":
        if x < 0:
            raise StatsError("sqrt of a negative number")
        return x.sqrt()
    if name == "cbrt":
        if x == 0:
            return Decimal(0)
        return (abs(x).ln() / 3).exp() if x > 0 \
            else -(((-x).ln() / 3).exp())
    if name == "exp":
        if abs(x) > 10_000:
            raise StatsError("exp argument magnitude must be <= 10000")
        return x.exp()
    if name in ("ln", "log10", "log2", "log"):
        if x <= 0:
            raise StatsError(f"{name} of a non-positive number")
        if name == "ln":
            return x.ln()
        if name == "log10":
            return x.log10()
        if name == "log2":
            return x.ln() / Decimal(2).ln()
        base = args[1] if len(args) > 1 else Decimal(10)
        if base <= 0 or base == 1:
            raise StatsError("log base must be > 0 and != 1")
        return x.ln() / base.ln()
    if name in ("sin", "cos", "tan"):
        pi = pi_of()
        if name == "sin":
            return _sin_decimal(x, prec, pi)
        if name == "cos":
            return _cos_decimal(x, prec, pi)
        cos = _cos_decimal(x, prec, pi)
        if cos == 0:
            raise StatsError("tan is undefined here (cos = 0)")
        return _sin_decimal(x, prec, pi) / cos
    if name in ("asin", "acos", "atan", "atan2"):
        pi = pi_of()
        if name == "atan":
            return _atan_decimal(x, prec, pi)
        if name == "atan2":
            y, xv = args
            if xv > 0:
                return _atan_decimal(y / xv, prec, pi)
            if xv < 0:
                return _atan_decimal(y / xv, prec, pi) \
                    + (pi if y >= 0 else -pi)
            if y > 0:
                return pi / 2
            if y < 0:
                return -pi / 2
            raise StatsError("atan2(0, 0) is undefined")
        if not -1 <= x <= 1:
            raise StatsError(f"{name} argument must be in [-1, 1]")
        if x == 1:
            asin = pi / 2
        elif x == -1:
            asin = -pi / 2
        else:
            asin = _atan_decimal(x / (1 - x * x).sqrt(), prec, pi)
        return asin if name == "asin" else pi / 2 - asin
    if name in ("sinh", "cosh", "tanh"):
        if name == "tanh":
            if abs(x) > 10_000:
                return Decimal(1) if x > 0 else Decimal(-1)
            e = (-2 * abs(x)).exp()
            return (1 - e) / (1 + e) if x >= 0 else -(1 - e) / (1 + e)
        if abs(x) > 10_000:
            raise StatsError(f"{name} argument magnitude must be <= 10000")
        return (x.exp() - (-x).exp()) / 2 if name == "sinh" \
            else (x.exp() + (-x).exp()) / 2
    if name == "abs":
        return abs(x)
    if name in ("floor", "ceil", "trunc"):
        rounding = {"floor": "ROUND_FLOOR", "ceil": "ROUND_CEILING",
                    "trunc": "ROUND_DOWN"}[name]
        return x.to_integral_value(rounding=rounding)
    if name == "factorial":
        n = _decimal_int_arg(x, "factorial argument", 0, 5_000)
        return Decimal(math.factorial(n))
    if name in ("gcd", "lcm"):
        vals = [_decimal_int_arg(v, f"{name} argument") for v in args]
        if name == "lcm" and sum(_digit_count(abs(v)) for v in vals) \
                > MAX_RESULT_DIGITS:
            raise StatsError("lcm would exceed digit cap")
        return Decimal(math.gcd(*vals) if name == "gcd"
                       else math.lcm(*vals))
    if name in ("comb", "perm"):
        n = _decimal_int_arg(args[0], "n", 0, 10_000)
        k = _decimal_int_arg(args[1], "k", 0, 10_000)
        if k > n:
            raise StatsError("k must be <= n")
        return Decimal(math.comb(n, k) if name == "comb"
                       else math.perm(n, k))
    if name == "min":
        return min(args)
    if name == "max":
        return max(args)
    if name == "round":
        places = _decimal_int_arg(args[1], "round digits", -2000, 2000) \
            if len(args) > 1 else 0
        with localcontext() as ctx:
            ctx.prec = max(prec, places + max(x.adjusted() + 1, 1) + 10) \
                if x else prec
            return x.quantize(Decimal(1).scaleb(-places))
    if name == "hypot":
        return (args[0] * args[0] + args[1] * args[1]).sqrt()
    if name == "pow":
        return _decimal_power(args[0], args[1])
    raise StatsError(f"unknown function: {name}")  # pragma: no cover


def _literal_decimal(node, source):
    segment = ast.get_source_segment(source, node)
    if isinstance(node.value, bool) or \
            not isinstance(node.value, (int, float)):
        raise StatsError("only numeric literals are allowed")
    if segment is None:
        return Decimal(repr(node.value))
    segment = segment.replace("_", "")
    if re.fullmatch(r"0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+", segment):
        return Decimal(int(segment, 0))
    _check_exponent(segment, "literal", cap=100_000)
    return Decimal(segment)


def _eval_decimal(node, source, variables, prec, pi_of, depth=0):
    if depth > 100:
        raise StatsError("expression nested too deeply")
    if isinstance(node, ast.Expression):
        return _eval_decimal(node.body, source, variables, prec, pi_of,
                             depth + 1)
    if isinstance(node, ast.Constant):
        return _literal_decimal(node, source)
    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]
        if node.id == "pi":
            return pi_of()
        if node.id == "e":
            return Decimal(1).exp()
        if node.id == "tau":
            return 2 * pi_of()
        raise StatsError(f"unknown name: {node.id}")
    if isinstance(node, ast.UnaryOp) \
            and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval_decimal(node.operand, source, variables, prec, pi_of,
                          depth + 1)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        a = _eval_decimal(node.left, source, variables, prec, pi_of,
                          depth + 1)
        b = _eval_decimal(node.right, source, variables, prec, pi_of,
                          depth + 1)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            if b == 0:
                raise StatsError("division by zero")
            return a / b
        if isinstance(node.op, ast.FloorDiv):
            if b == 0:
                raise StatsError("division by zero")
            return (a / b).to_integral_value(rounding="ROUND_FLOOR")
        if isinstance(node.op, ast.Mod):
            if b == 0:
                raise StatsError("division by zero")
            # Python-style modulo: sign follows the divisor.
            return a - (a / b).to_integral_value(
                rounding="ROUND_FLOOR") * b
        if isinstance(node.op, ast.Pow):
            return _decimal_power(a, b)
        raise StatsError(f"disallowed operator: {type(node.op).__name__}")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _EVAL_ARITY and not node.keywords:
        args = [_eval_decimal(arg, source, variables, prec, pi_of,
                              depth + 1) for arg in node.args]
        return _eval_function(node.func.id, args, prec, pi_of)
    raise StatsError(f"disallowed expression element: "
                     f"{type(node).__name__}")


def _eval_exact_fraction(node, source, variables, depth=0):
    """Exact Fraction value, or raise if not pure rational arithmetic."""
    if depth > 100:
        raise StatsError("not exact")
    if isinstance(node, ast.Expression):
        return _eval_exact_fraction(node.body, source, variables, depth + 1)
    if isinstance(node, ast.Constant):
        d = _literal_decimal(node, source)
        if d and abs(d.adjusted()) > 10_000:
            raise StatsError("not exact")
        return Fraction(d)
    if isinstance(node, ast.Name) and node.id in variables:
        return variables[node.id]
    if isinstance(node, ast.UnaryOp) \
            and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval_exact_fraction(node.operand, source, variables, depth + 1)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        a = _eval_exact_fraction(node.left, source, variables, depth + 1)
        b = _eval_exact_fraction(node.right, source, variables, depth + 1)
        if isinstance(node.op, ast.Add):
            r = a + b
        elif isinstance(node.op, ast.Sub):
            r = a - b
        elif isinstance(node.op, ast.Mult):
            r = a * b
        elif isinstance(node.op, ast.Div):
            r = a / b
        elif isinstance(node.op, ast.FloorDiv):
            r = Fraction(a // b)
        elif isinstance(node.op, ast.Mod):
            r = a % b
        elif isinstance(node.op, ast.Pow):
            if b.denominator != 1 or abs(b) > 100_000 \
                    or _estimate_power_digits(a, int(b)) \
                    > MAX_RESULT_DIGITS:
                raise StatsError("not exact")
            r = a ** int(b)
        else:
            raise StatsError("not exact")
        if r.numerator.bit_length() > 332_193 \
                or r.denominator.bit_length() > 332_193:
            raise StatsError("not exact")
        return r
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and not node.keywords:
        name = node.func.id
        args = [_eval_exact_fraction(arg, source, variables, depth + 1)
                for arg in node.args]
        if name == "abs" and len(args) == 1:
            return abs(args[0])
        if name in ("floor", "ceil", "trunc") and len(args) == 1:
            return Fraction({"floor": math.floor, "ceil": math.ceil,
                             "trunc": math.trunc}[name](args[0]))
        if name in ("min", "max") and args:
            return min(args) if name == "min" else max(args)
        if name == "sqrt" and len(args) == 1 and args[0] >= 0:
            num, den = args[0].numerator, args[0].denominator
            rn, rd = math.isqrt(num), math.isqrt(den)
            if rn * rn == num and rd * rd == den:
                return Fraction(rn, rd)
            raise StatsError("not exact")
        if name in ("factorial", "gcd", "lcm", "comb", "perm"):
            ints = []
            for v in args:
                if v.denominator != 1:
                    raise StatsError("not exact")
                ints.append(v.numerator)
            if name == "factorial" and len(ints) == 1 \
                    and 0 <= ints[0] <= 5_000:
                return Fraction(math.factorial(ints[0]))
            if name == "gcd" and ints:
                return Fraction(math.gcd(*ints))
            if name == "lcm" and ints:
                return Fraction(math.lcm(*ints))
            if name in ("comb", "perm") and len(ints) == 2 \
                    and 0 <= ints[1] <= ints[0] <= 10_000:
                return Fraction(math.comb(*ints) if name == "comb"
                                else math.perm(*ints))
    raise StatsError("not exact")


def _decimal_evaluate(kw, digits, rounding):
    precision = _precision(kw)
    expression = _pop(kw, ["expression", "expr", "formula"])
    if not isinstance(expression, str) or not expression.strip() \
            or len(expression) > 2_000:
        raise StatsError("expression must be a non-empty string "
                         "<=2000 chars")
    variables_raw = _pop(kw, ["variables", "vars"], {})
    if not isinstance(variables_raw, dict) or len(variables_raw) > 100:
        raise StatsError("variables must be an object of <=100 values")
    for name in variables_raw:
        if not isinstance(name, str) or not name.isidentifier():
            raise StatsError(f"invalid variable name: {name!r}")
    source = expression.replace("^", "**")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as e:
        raise StatsError(f"invalid expression: {e.msg}")
    if sum(1 for _ in ast.walk(tree)) > 1_000:
        raise StatsError("expression has too many elements (<=1000)")
    calls = sum(1 for node in ast.walk(tree)
                if isinstance(node, ast.Call))
    if precision * (calls + 1) > 10_000:
        raise StatsError("expression work budget exceeded: precision * "
                         "(function calls + 1) must be <= 10000; "
                         "lower precision or split the expression")
    work_prec = precision + 30  # guard digits; rounded once at the end
    with localcontext() as ctx:
        ctx.prec = work_prec
        ctx.rounding = ROUNDING[rounding]
        ctx.Emax = 999_999
        ctx.Emin = -999_999
        variables = {name: parse_decimal(value, name)
                     for name, value in variables_raw.items()}
        pi_cache = []

        def pi_of():
            if not pi_cache:
                pi_cache.append(_pi_decimal(work_prec))
            return pi_cache[0]

        try:
            value = _eval_decimal(tree, source, variables, work_prec, pi_of)
        except InvalidOperation as e:
            raise StatsError(f"undefined decimal operation: {e}")
        if not value.is_finite():
            raise StatsError("result is not finite")
        if value and abs(value.adjusted()) > MAX_RESULT_DIGITS:
            raise StatsError(f"result exponent exceeds {MAX_RESULT_DIGITS}")
        with localcontext() as final:
            final.prec = precision
            final.rounding = ROUNDING[rounding]
            final.Emax = 999_999
            final.Emin = -999_999
            result = +value
    extra = {"expression": expression}
    try:
        exact_vars = {name: parse_fraction(value, name)
                      for name, value in variables_raw.items()}
        extra["exact_fraction"] = str(
            _eval_exact_fraction(tree, source, exact_vars))
    except Exception:
        pass  # not pure rational arithmetic; decimal result stands alone
    return _decimal_out(result, precision, digits, rounding, extra)


# ------------------------------------------------------------------ dispatch
_OPS = {
    "decimal_evaluate": _decimal_evaluate,
    "decimal_arithmetic": _decimal_arithmetic,
    "fraction_arithmetic": _fraction_arithmetic,
    "fraction": _fraction_convert,
    "to_decimal": _to_decimal,
    "decimal_expansion": _decimal_expansion,
    "continued_fraction": _continued_fraction,
    "compare": _compare,
    "sum": _aggregate("sum"),
    "product": _aggregate("product"),
    "mean": _aggregate("mean"),
    "minimum": _aggregate("minimum"),
    "maximum": _aggregate("maximum"),
    "factorial": _factorial,
    "double_factorial": _double_factorial,
    "combinations": _combinations,
    "permutations": _permutations,
    "multinomial": _multinomial,
    "catalan": _catalan,
    "derangements": _derangements,
    "fibonacci": _fibonacci,
    "power": _power,
    "integer_sqrt": lambda kw, d, r: _integer_nth_root(kw, d, r, 2),
    "integer_nth_root": _integer_nth_root,
    "gcd": _gcd_lcm("gcd"),
    "lcm": _gcd_lcm("lcm"),
    "extended_gcd": _extended_gcd,
    "modulo": _modulo("modulo"),
    "remainder": _modulo("remainder"),
    "mod_pow": _mod_pow,
    "mod_inverse": _mod_inverse,
    "crt": _crt,
    "jacobi": _jacobi_op,
    "is_prime": _is_prime_op,
    "next_prime": _next_prev_prime("next_prime"),
    "prev_prime": _next_prev_prime("prev_prime"),
    "prime_pi": _prime_pi,
    "prime_factorization": _prime_factorization,
    "totient": _totient,
    "simplify_radical": _simplify_radical,
}

EXACT_OPS = sorted(_OPS)

_ALIASES = {
    "evaluate": "decimal_evaluate", "decimal_eval": "decimal_evaluate",
    "eval_decimal": "decimal_evaluate",
    "simplify_fraction": "fraction", "to_fraction": "fraction",
    "decimal": "to_decimal",
    "average": "mean", "min": "minimum", "max": "maximum",
    "binomial": "combinations", "choose": "combinations",
    "comb": "combinations", "combination": "combinations",
    "perm": "permutations", "permutation": "permutations",
    "subfactorial": "derangements", "fib": "fibonacci",
    "isqrt": "integer_sqrt", "nth_root": "integer_nth_root",
    "pow": "power",
    "modpow": "mod_pow", "modular_exponentiation": "mod_pow",
    "modular_inverse": "mod_inverse", "inverse_mod": "mod_inverse",
    "chinese_remainder": "crt", "chinese_remainder_theorem": "crt",
    "prime": "is_prime", "primality": "is_prime",
    "factor": "prime_factorization", "factorization": "prime_factorization",
    "prime_factors": "prime_factorization",
    "euler_totient": "totient", "phi": "totient",
    "radical": "simplify_radical", "simplify_sqrt": "simplify_radical",
    "sqrt_simplify": "simplify_radical",
    "previous_prime": "prev_prime",
}

__all__ = ["exact", "EXACT_OPS", "parse_fraction", "parse_int",
           "parse_decimal"]


def exact(op, digits=None, rounding="half_even", **kw):
    """Exact arithmetic; see module docstring for ops and parameters."""
    if rounding not in ROUNDING:
        raise StatsError(f"rounding must be one of {sorted(ROUNDING)}")
    if digits is not None and (isinstance(digits, bool)
                               or not isinstance(digits, int)
                               or not 0 <= digits <= MAX_PRECISION):
        raise StatsError(f"digits must be an integer 0..{MAX_PRECISION}")
    if not isinstance(op, str) or not op.strip():
        raise StatsError(f"op must be one of {EXACT_OPS}")
    key = op.strip().lower().replace(" ", "_").replace("-", "_")
    canonical = _ALIASES.get(key, key)
    if canonical not in _OPS:
        raise StatsError(f"unknown exact op: {op!r}; use one of {EXACT_OPS}")
    with _big_digits():
        try:
            out = _OPS[canonical](kw, digits, rounding)
        except StatsError:
            raise
        except (InvalidOperation, OverflowError, ZeroDivisionError,
                ValueError) as e:
            raise StatsError(str(e) or type(e).__name__)
    if kw:
        raise StatsError(f"unknown parameter(s) for {canonical}: "
                         f"{sorted(kw)}")
    out.setdefault("op", canonical)
    return out
