#!/usr/bin/env python3
"""Computer-science math. Stdlib only, deterministic, no clock/network.

Conventions follow core.py / units.py: StatsError on any bad input
(fail loud, including unknown ops and unknown parameters),
JSON-serialisable dicts with a `formatted` string to copy verbatim,
and rounding once at formatting via `digits`/`rounding`. Exact
integer results (combinatorics, RAID, subnet hosts, ...) stay exact
ints; anything approximate says so in a `note`/`approximation` field.

Entry point: compsci(op, digits=None, rounding="half_even", **kw)

Ops (canonical; see _ALIASES for synonyms):
  big_o_table(n) / big_o_compare(n, f, g) / big_o_crossover(f, g)
      growth functions: 1, log_n, n, n_log_n, n_squared, n_cubed,
      2^n, n_factorial (aliases n^2, n!, exp, ...). Crossover is a
      numeric root-find, labelled approximate; optional f_coef/g_coef.
  base_convert(value, from_base=10, to_base=2, frac_digits=16)
      bases 2..36; value is an int (decimal) or a string in from_base;
      fractional strings supported, truncation labelled approximate.
  bits_bytes(value, from_unit, to_unit)
      bit/byte/KB/MB/GB/TB/PB (decimal) and KiB/MiB/GiB/TiB (binary),
      kbit/Mbit/Gbit.
  entropy(probabilities=[...] | counts=[...], base=2)
  text_entropy(text, base=2)  -- per-symbol, iid assumption labelled
  bits_needed(states)
  birthday(n, space=365) / hash_collision(n, bits=... | space=...)
      exact product when feasible + labelled approximation
      1 - exp(-n(n-1)/(2*space)).
  amdahl(parallel_fraction, processors) / gustafson(...)
  littles_law(L=, arrival_rate=, W=)  -- give exactly two, solve third
  mm1_queue(arrival_rate, service_rate)  -- rho>=1 is an error
  transfer_time(size_bytes|size_bits|..., bandwidth_bps|bandwidth_mbps|...,
                latency_s|latency_ms=0)
  serialization_delay(size_..., bandwidth_...)
  bandwidth_delay_product(bandwidth_..., rtt_s|rtt_ms)
  throughput(size_..., time_s) or throughput(window_bytes, rtt_s)
  raid(level, disks, disk_size, size_unit="GB")  -- levels 0,1,5,6,10
  checksum(values=[...] | text=..., modulus=256)  -- sum-mod + xor
  crc32(text=... | values=[bytes])  -- CRC-32 IEEE via binascii
  hamming_distance(a, b)  -- equal-length strings, or ints (xor popcount)
  hamming_parity(data_bits)  -- parity r, SECDED bits, Hamming(7,4) at 4
  subnet(cidr="192.168.1.10/24") or subnet(ip=..., prefix=24)
  float_epsilon(precision=64|32|16) / ulp(value, precision=64)
  combinations(n, k, repetition=False) / permutations(n, k, repetition=False)
  stirling(n)  -- labelled approximation of n!
  complete_graph(n) / degree_sum(degrees=[...]) / tree_edges(n)
  graph_density(n, edges, directed=False)
  binary_search(n) / linear_search(n) / sort_comparisons(n, algorithm)
  amat(hit_time, miss_rate|hit_rate, miss_penalty)
  hit_rate(hits, misses) or hit_rate(hits, accesses)
  availability(nines=3) or availability(percent=99.9) or
      availability(availability=0.999)  -- downtime per year/month
"""
import binascii
import ipaddress
import math
from collections import Counter
from fractions import Fraction

from core import ROUNDING, StatsError, _out, fmt, num, nums

_MISSING = object()


def _pop(kw, names, default=_MISSING, label=None):
    """Pop the first present alias; two aliases at once is an error."""
    found = [n for n in names if n in kw]
    if len(found) > 1:
        raise StatsError(f"give only one of {found}")
    if not found:
        if default is _MISSING:
            raise StatsError(f"missing required parameter: {label or names[0]}")
        return default
    return kw.pop(found[0])


def _int(x, name):
    v = num(x, name)
    if v != int(v):
        raise StatsError(f"{name} must be an integer")
    return int(v)


def _pos(x, name):
    v = num(x, name)
    if v <= 0:
        raise StatsError(f"{name} must be > 0")
    return v


def _nonneg(x, name):
    v = num(x, name)
    if v < 0:
        raise StatsError(f"{name} must be >= 0")
    return v


def _prob(x, name):
    v = num(x, name)
    if not 0 <= v <= 1:
        raise StatsError(f"{name} must be in [0, 1]")
    return v


def _bool(x, name):
    if not isinstance(x, bool):
        raise StatsError(f"{name} must be true or false")
    return x


def _str(x, name, max_len=100_000):
    if not isinstance(x, str) or len(x) > max_len:
        raise StatsError(f"{name} must be a string <={max_len} chars")
    return x


# ------------------------------------------------------------------ Big-O
_GROWTH_ORDER = ["1", "log_n", "n", "n_log_n", "n_squared", "n_cubed",
                 "2^n", "n_factorial"]
_GROWTH_ALIASES = {
    "1": "1", "constant": "1", "o(1)": "1",
    "log_n": "log_n", "log": "log_n", "logn": "log_n", "log2_n": "log_n",
    "n": "n", "linear": "n",
    "n_log_n": "n_log_n", "nlogn": "n_log_n", "n*log_n": "n_log_n",
    "n_squared": "n_squared", "n^2": "n_squared", "n2": "n_squared",
    "quadratic": "n_squared",
    "n_cubed": "n_cubed", "n^3": "n_cubed", "n3": "n_cubed",
    "cubic": "n_cubed",
    "2^n": "2^n", "exp": "2^n", "exponential": "2^n", "2**n": "2^n",
    "n_factorial": "n_factorial", "n!": "n_factorial",
    "factorial": "n_factorial",
}


def _growth_name(x, name):
    if not isinstance(x, str):
        raise StatsError(f"{name} must be a growth-function name string")
    key = x.strip().lower().replace(" ", "")
    if key not in _GROWTH_ALIASES:
        raise StatsError(f"unknown growth function {x!r}; "
                         f"use one of {_GROWTH_ORDER}")
    return _GROWTH_ALIASES[key]


def _growth_ln(name, n):
    """ln(f(n)); log is base 2. n > 1 assumed for log terms."""
    if name == "1":
        return 0.0
    if name == "log_n":
        return math.log(math.log2(n)) if n > 1 else -math.inf
    if name == "n":
        return math.log(n)
    if name == "n_log_n":
        return math.log(n) + (math.log(math.log2(n)) if n > 1 else -math.inf)
    if name == "n_squared":
        return 2 * math.log(n)
    if name == "n_cubed":
        return 3 * math.log(n)
    if name == "2^n":
        return n * math.log(2)
    return math.lgamma(n + 1)  # n_factorial (gamma extension off integers)


def _growth_value(name, n):
    ln_v = _growth_ln(name, n)
    if ln_v == -math.inf:
        return 0.0, None
    log10_v = ln_v / math.log(10)
    value = 10 ** log10_v if log10_v <= 308 else None
    return value, log10_v


def _big_o_table(kw, d, r):
    n = _pos(_pop(kw, ["n", "size"]), "n")
    table, log10s = {}, {}
    for name in _GROWTH_ORDER:
        value, log10_v = _growth_value(name, n)
        table[name] = value
        log10s[name] = log10_v
    out = {"result": table, "n": n, "table": table, "log10": log10s,
           "note": "log is base 2; null value = exceeds float range, "
                   "see log10; Big-O hides constant factors"}
    if n == int(n) and n <= 100:
        out["exact_factorial"] = math.factorial(int(n))
    parts = []
    for name in _GROWTH_ORDER:
        v = table[name]
        parts.append(f"{name}={fmt(v, d, r) if v is not None else '10^' + fmt(log10s[name], d, r)}")
    out["formatted"] = f"n={fmt(n, d, r)}: " + ", ".join(parts)
    return out


def _big_o_compare(kw, d, r):
    n = _pos(_pop(kw, ["n", "size"]), "n")
    f = _growth_name(_pop(kw, ["f", "a", "function_a", "first"]), "f")
    g = _growth_name(_pop(kw, ["g", "b", "function_b", "second"]), "g")
    fc = _pos(_pop(kw, ["f_coef", "a_coef"], 1.0), "f_coef")
    gc = _pos(_pop(kw, ["g_coef", "b_coef"], 1.0), "g_coef")
    ln_f = math.log(fc) + _growth_ln(f, n)
    ln_g = math.log(gc) + _growth_ln(g, n)
    log10_ratio = (ln_f - ln_g) / math.log(10)
    ratio = 10 ** log10_ratio if abs(log10_ratio) <= 308 else None
    smaller = f if ln_f < ln_g else g if ln_g < ln_f else None
    out = {"result": ratio, "n": n, "f": f, "g": g,
           "f_value": _growth_value(f, n)[0] and fc * _growth_value(f, n)[0],
           "g_value": _growth_value(g, n)[0] and gc * _growth_value(g, n)[0],
           "ratio_f_over_g": ratio, "log10_ratio": log10_ratio,
           "smaller_at_n": smaller,
           "asymptotically_smaller": (
               f if _GROWTH_ORDER.index(f) < _GROWTH_ORDER.index(g)
               else g if _GROWTH_ORDER.index(g) < _GROWTH_ORDER.index(f)
               else None),
           "note": "values ignore hidden Big-O constants unless "
                   "f_coef/g_coef are given"}
    out["formatted"] = (
        f"at n={fmt(n, d, r)}: {f} vs {g}, ratio f/g="
        + (fmt(ratio, d, r) if ratio is not None
           else f"10^{fmt(log10_ratio, d, r)}")
        + (f"; {smaller} is smaller" if smaller else "; equal"))
    return out


def _big_o_crossover(kw, d, r):
    f = _growth_name(_pop(kw, ["f", "a", "function_a", "first"]), "f")
    g = _growth_name(_pop(kw, ["g", "b", "function_b", "second"]), "g")
    fc = _pos(_pop(kw, ["f_coef", "a_coef"], 1.0), "f_coef")
    gc = _pos(_pop(kw, ["g_coef", "b_coef"], 1.0), "g_coef")
    if f == g and fc == gc:
        raise StatsError("identical functions: no crossover")
    def h(n):
        return (math.log(fc) + _growth_ln(f, n)
                - math.log(gc) - _growth_ln(g, n))
    # Scan geometrically for the first sign change above n=1.
    lo, hi, prev_n, prev_h = None, None, 1.000001, h(1.000001)
    n = prev_n
    while n < 1e12:
        n = min(n * 1.02 + 0.001, 1e12)
        hn = h(n)
        if hn == 0.0:
            lo = hi = n
            break
        if (prev_h < 0) != (hn < 0) and math.isfinite(prev_h):
            lo, hi = prev_n, n
            break
        prev_n, prev_h = n, hn
    note = ("approximate numeric root of f(n)=g(n) for n>1; Big-O "
            "hides constants, so treat as order-of-magnitude only")
    if lo is None:
        return {"result": None, "f": f, "g": g, "crossover_n": None,
                "note": note + "; no sign change found for 1 < n <= 1e12",
                "formatted": f"no crossover of {f} and {g} for 1 < n <= 1e12"}
    if lo != hi:
        flo = h(lo)
        for _ in range(200):
            mid = (lo + hi) / 2
            if (flo < 0) == (h(mid) < 0):
                lo, flo = mid, h(mid)
            else:
                hi = mid
    cross = (lo + hi) / 2
    return {"result": cross, "f": f, "g": g, "crossover_n": cross,
            "approximation": True, "note": note,
            "formatted": f"{f} and {g} cross at n ≈ {fmt(cross, d, r)} "
                         f"(approximate)"}


# ------------------------------------------------------------- base / data
_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def _base(x, name):
    b = _int(x, name)
    if not 2 <= b <= 36:
        raise StatsError(f"{name} must be 2..36")
    return b


def _to_base_str(value, base):
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    value, out = abs(value), []
    while value:
        value, rem = divmod(value, base)
        out.append(_DIGITS[rem])
    return sign + "".join(reversed(out))


def _base_convert(kw, d, r):
    value = _pop(kw, ["value", "number", "input"])
    from_base = _base(_pop(kw, ["from_base", "base_from", "source_base"], 10),
                      "from_base")
    to_base = _base(_pop(kw, ["to_base", "base_to", "target_base"], 2),
                    "to_base")
    frac_digits = _int(_pop(kw, ["frac_digits", "fraction_digits"], 16),
                       "frac_digits")
    if not 0 <= frac_digits <= 64:
        raise StatsError("frac_digits must be 0..64")
    if isinstance(value, bool):
        raise StatsError("value must be an int or a string")
    if isinstance(value, int):
        if from_base != 10:
            raise StatsError("integer value is decimal; pass a string "
                             "to interpret digits in from_base")
        exact = Fraction(value)
    elif isinstance(value, float):
        if from_base != 10 or not math.isfinite(value):
            raise StatsError("float value requires from_base=10; "
                             "pass a string for other bases")
        exact = Fraction(str(value))
    elif isinstance(value, str):
        s = value.strip().lower().replace("_", "")
        if not s or len(s) > 10_000:
            raise StatsError("value string must be 1..10000 chars")
        sign = -1 if s.startswith("-") else 1
        s = s.lstrip("+-")
        for prefix, base in (("0x", 16), ("0b", 2), ("0o", 8)):
            if s.startswith(prefix):
                if from_base != base:
                    raise StatsError(f"{prefix} prefix implies base {base}, "
                                     f"not from_base={from_base}")
                s = s[2:]
                break
        if s.count(".") > 1:
            raise StatsError("value has more than one decimal point")
        int_part, _, frac_part = s.partition(".")
        if not int_part and not frac_part:
            raise StatsError("value has no digits")
        for ch in int_part + frac_part:
            if ch not in _DIGITS[:from_base]:
                raise StatsError(f"digit {ch!r} is not valid in base {from_base}")
        exact = Fraction(int(int_part, from_base) if int_part else 0)
        for i, ch in enumerate(frac_part):
            exact += Fraction(_DIGITS.index(ch), from_base ** (i + 1))
        exact *= sign
    else:
        raise StatsError("value must be an int, float, or string")

    sign = "-" if exact < 0 else ""
    mag = abs(exact)
    int_part = mag.numerator // mag.denominator
    frac = mag - int_part
    frac_str, terminated = "", frac == 0
    for _ in range(frac_digits):
        if frac == 0:
            terminated = True
            break
        frac *= to_base
        digit = frac.numerator // frac.denominator
        frac_str += _DIGITS[digit]
        frac -= digit
    else:
        terminated = frac == 0
    result = sign + _to_base_str(int_part, to_base)
    if frac_str:
        result += "." + frac_str
    out = {"result": result, "from_base": from_base, "to_base": to_base,
           "decimal": int(exact) if exact.denominator == 1 else float(exact),
           "exact_fraction": str(exact), "terminated": terminated}
    if exact.denominator == 1:
        v = int(exact)
        out.update({"binary": _to_base_str(v, 2),
                    "octal": _to_base_str(v, 8),
                    "decimal_str": str(v), "hex": _to_base_str(v, 16)})
    if not terminated:
        out["approximation"] = True
        out["note"] = (f"fraction does not terminate within "
                       f"{frac_digits} digits in base {to_base}; truncated")
    out["formatted"] = (f"{result} (base {to_base})"
                        + ("" if terminated else " (approximate, truncated)"))
    return out


_DATA_BITS = {  # unit -> bits
    "bit": 1.0, "byte": 8.0,
    "kbit": 1e3, "mbit": 1e6, "gbit": 1e9, "tbit": 1e12,
    "kb": 8e3, "mb": 8e6, "gb": 8e9, "tb": 8e12, "pb": 8e15,
    "kib": 8192.0, "mib": 8 * 1024.0 ** 2, "gib": 8 * 1024.0 ** 3,
    "tib": 8 * 1024.0 ** 4, "pib": 8 * 1024.0 ** 5,
}
_DATA_LABEL = {"bit": "bit", "byte": "byte", "kbit": "kbit", "mbit": "Mbit",
               "gbit": "Gbit", "tbit": "Tbit", "kb": "KB", "mb": "MB",
               "gb": "GB", "tb": "TB", "pb": "PB", "kib": "KiB",
               "mib": "MiB", "gib": "GiB", "tib": "TiB", "pib": "PiB"}
_DATA_ALIASES = {"bits": "bit", "b": "bit", "bytes": "byte", "B": "byte",
                 "kilobit": "kbit", "megabit": "mbit", "gigabit": "gbit",
                 "kilobyte": "kb", "megabyte": "mb", "gigabyte": "gb",
                 "terabyte": "tb", "kibibyte": "kib", "mebibyte": "mib",
                 "gibibyte": "gib", "tebibyte": "tib"}


def _data_unit(x, name):
    if not isinstance(x, str) or not x.strip():
        raise StatsError(f"{name} must be a data unit string")
    key = x.strip()
    if key in _DATA_ALIASES:
        return _DATA_ALIASES[key]
    lowered = key.lower()
    if lowered in _DATA_BITS:
        return lowered
    if lowered in _DATA_ALIASES:
        return _DATA_ALIASES[lowered]
    raise StatsError(f"unknown data unit {x!r}; use one of "
                     f"{sorted(_DATA_LABEL.values())}")


def _bits_bytes(kw, d, r):
    value = _nonneg(_pop(kw, ["value", "amount"]), "value")
    src = _data_unit(_pop(kw, ["from_unit", "from", "source_unit"]), "from_unit")
    dst = _data_unit(_pop(kw, ["to_unit", "to", "target_unit"]), "to_unit")
    result = value * _DATA_BITS[src] / _DATA_BITS[dst]
    if not math.isfinite(result):
        raise StatsError("result is not finite")
    out = {"result": result, "value": value,
           "from_unit": _DATA_LABEL[src], "to_unit": _DATA_LABEL[dst],
           "bits": value * _DATA_BITS[src],
           "note": "KB/MB/GB are decimal (1000-based); KiB/MiB/GiB are "
                   "binary (1024-based); 1 byte = 8 bits"}
    return _out(out, f"{fmt(value, d, r)} {_DATA_LABEL[src]} = "
                     f"{fmt(result, d, r)} {_DATA_LABEL[dst]}")


# ----------------------------------------------------------------- entropy
def _entropy_base(kw):
    base = _pop(kw, ["base", "log_base"], 2)
    if isinstance(base, str):
        key = base.strip().lower()
        mapping = {"2": (2.0, "bits"), "bits": (2.0, "bits"),
                   "e": (math.e, "nats"), "nats": (math.e, "nats"),
                   "10": (10.0, "hartleys"), "hartleys": (10.0, "hartleys")}
        if key not in mapping:
            raise StatsError("base must be 2, e, 10, or a number > 0, != 1")
        return mapping[key]
    b = num(base, "base")
    if b <= 0 or b == 1:
        raise StatsError("base must be > 0 and != 1")
    unit = {2.0: "bits", 10.0: "hartleys"}.get(b, "nats" if b == math.e
                                               else f"log_{b} units")
    return b, unit


def _entropy_of(probs, base):
    return -sum(p * math.log(p, base) for p in probs if p > 0)


def _entropy(kw, d, r):
    base, unit = _entropy_base(kw)
    probs_in = _pop(kw, ["probabilities", "probs", "distribution"], None)
    counts_in = _pop(kw, ["counts", "frequencies"], None)
    if (probs_in is None) == (counts_in is None):
        raise StatsError("give exactly one of probabilities or counts")
    if probs_in is not None:
        probs = nums(probs_in, "probabilities")
        if any(p < 0 or p > 1 for p in probs):
            raise StatsError("probabilities must each be in [0, 1]")
        total = sum(probs)
        if abs(total - 1) > 1e-6:
            raise StatsError(f"probabilities must sum to 1 (got {total})")
        probs = [p / total for p in probs]
    else:
        counts = nums(counts_in, "counts")
        if any(c < 0 for c in counts) or sum(counts) <= 0:
            raise StatsError("counts must be >= 0 with positive sum")
        probs = [c / sum(counts) for c in counts]
    h = _entropy_of(probs, base)
    k = sum(1 for p in probs if p > 0)
    max_h = math.log(k, base) if k > 1 else 0.0
    out = {"result": h, "entropy": h, "unit": unit, "base": base,
           "symbols": len(probs), "nonzero_symbols": k,
           "max_entropy": max_h,
           "efficiency": h / max_h if max_h else None,
           "redundancy": max_h - h}
    return _out(out, f"H = {fmt(h, d, r)} {unit}")


def _text_entropy(kw, d, r):
    base, unit = _entropy_base(kw)
    text = _str(_pop(kw, ["text", "string", "value"]), "text")
    if not text:
        raise StatsError("text must be non-empty")
    counts = Counter(text)
    probs = [c / len(text) for c in counts.values()]
    h = _entropy_of(probs, base)
    out = {"result": h, "entropy_per_symbol": h, "unit": unit,
           "length": len(text), "distinct_symbols": len(counts),
           "total": h * len(text),
           "note": "empirical per-symbol entropy; total assumes "
                   "independent symbols (iid), so it overstates the "
                   "information in structured text"}
    return _out(out, f"H = {fmt(h, d, r)} {unit}/symbol "
                     f"({len(counts)} distinct symbols, length {len(text)})")


def _bits_needed(kw, d, r):
    states = _int(_pop(kw, ["states", "values", "outcomes"]), "states")
    if states < 1:
        raise StatsError("states must be >= 1")
    bits = (states - 1).bit_length()  # ceil(log2(states)), 0 for 1 state
    out = {"result": bits, "states": states, "bits": bits,
           "max_entropy_bits": math.log2(states) if states > 1 else 0.0}
    return _out(out, f"{states} states need {bits} bits")


# ------------------------------------------------------- collision / Amdahl
def _collision(kw, d, r, default_space):
    n = _int(_pop(kw, ["n", "items", "people", "draws", "hashes"]), "n")
    if n < 0:
        raise StatsError("n must be >= 0")
    bits = _pop(kw, ["bits", "hash_bits"], None)
    space_in = _pop(kw, ["space", "space_size", "days", "outcomes"], None)
    if bits is not None and space_in is not None:
        raise StatsError("give only one of bits or space")
    if bits is not None:
        bits = _pos(bits, "bits")
        log2_space = float(bits)
        space = 2.0 ** bits if bits <= 1023 else None
    elif space_in is not None:
        space = _pos(space_in, "space")
        if space != int(space):
            raise StatsError("space must be a whole number of outcomes")
        space = int(space)
        log2_space = math.log2(space)
    elif default_space is not None:
        space, log2_space = default_space, math.log2(default_space)
    else:
        raise StatsError("hash_collision requires bits or space")
    pairs = n * (n - 1) / 2
    # Approximation: 1 - exp(-pairs/space), computed stably.
    exponent = pairs / space if space is not None else \
        math.exp(math.log(pairs) - log2_space * math.log(2)) if pairs else 0.0
    approx = -math.expm1(-exponent) if exponent < 745 else 1.0
    exact = None
    if space is not None and space == int(space):
        if n > space:
            exact = 1.0
        elif n <= 100_000:
            no_collision = 1.0
            for i in range(n):
                no_collision *= 1 - i / space
            exact = 1 - no_collision
    result = exact if exact is not None else approx
    out = {"result": result, "n": n, "space": space,
           "space_bits": log2_space, "pairs": pairs,
           "probability_exact": exact, "probability_approx": approx,
           "expected_collisions_approx": exponent,
           "approximation": "probability_approx = 1 - exp(-n(n-1)/(2*space))",
           "note": "exact product 1 - prod(1 - i/space) used for result "
                   "when feasible; approx assumes uniform independent draws"}
    label = f"space={space}" if space is not None else f"{log2_space}-bit space"
    return _out(out, f"P(collision) for n={n}, {label} = {fmt(result, d, r)}"
                     + ("" if exact is not None else " (approximate)"))


def _parallel_fraction(kw):
    frac = _pop(kw, ["parallel_fraction", "fraction", "p"], None)
    pct = _pop(kw, ["parallel_percent", "percent"], None)
    if (frac is None) == (pct is None):
        raise StatsError("give exactly one of parallel_fraction or "
                         "parallel_percent")
    if pct is not None:
        v = num(pct, "parallel_percent")
        if not 0 <= v <= 100:
            raise StatsError("parallel_percent must be in [0, 100]")
        return v / 100
    return _prob(frac, "parallel_fraction")


def _amdahl(kw, d, r):
    p = _parallel_fraction(kw)
    s = _pos(_pop(kw, ["processors", "speedup_factor", "cores", "n", "s"]),
             "processors")
    speedup = 1 / ((1 - p) + p / s)
    out = {"result": speedup, "speedup": speedup, "parallel_fraction": p,
           "processors": s, "efficiency": speedup / s,
           "max_speedup": 1 / (1 - p) if p < 1 else None,
           "note": "Amdahl: fixed problem size; max_speedup is the "
                   "s -> infinity limit (null when p=1, unbounded)"}
    return _out(out, f"speedup = {fmt(speedup, d, r)}x "
                     f"(p={fmt(p, d, r)}, s={fmt(s, d, r)})")


def _gustafson(kw, d, r):
    p = _parallel_fraction(kw)
    s = _pos(_pop(kw, ["processors", "speedup_factor", "cores", "n", "s"]),
             "processors")
    speedup = (1 - p) + p * s
    out = {"result": speedup, "speedup": speedup, "parallel_fraction": p,
           "processors": s,
           "note": "Gustafson: scaled problem size (work grows with s)"}
    return _out(out, f"scaled speedup = {fmt(speedup, d, r)}x")


# ------------------------------------------------------------ queues / net
def _littles_law(kw, d, r):
    L = _pop(kw, ["L", "in_system", "number_in_system"], None)
    lam = _pop(kw, ["arrival_rate", "lambda", "lam", "throughput", "rate"],
               None)
    W = _pop(kw, ["W", "time_in_system", "wait", "latency"], None)
    given = [x is not None for x in (L, lam, W)]
    if sum(given) != 2:
        raise StatsError("give exactly two of L, arrival_rate, W")
    if L is not None:
        L = _nonneg(L, "L")
    if lam is not None:
        lam = _pos(lam, "arrival_rate")
    if W is not None:
        W = _nonneg(W, "W")
    if L is None:
        L, solved = lam * W, "L"
    elif lam is None:
        if W == 0:
            raise StatsError("cannot solve arrival_rate with W=0")
        lam, solved = L / W, "arrival_rate"
    else:
        W, solved = L / lam, "W"
    values = {"L": L, "arrival_rate": lam, "W": W}
    out = {"result": values[solved], "solved_for": solved, **values,
           "note": "Little's law L = arrival_rate * W (long-run averages)"}
    return _out(out, f"{solved} = {fmt(values[solved], d, r)} "
                     f"(L={fmt(L, d, r)}, arrival_rate={fmt(lam, d, r)}, "
                     f"W={fmt(W, d, r)})")


def _mm1(kw, d, r):
    lam = _pos(_pop(kw, ["arrival_rate", "lambda", "lam"]), "arrival_rate")
    mu = _pos(_pop(kw, ["service_rate", "mu"]), "service_rate")
    rho = lam / mu
    if rho >= 1:
        raise StatsError(f"M/M/1 unstable: rho={rho} >= 1 "
                         f"(arrival_rate must be < service_rate)")
    L = rho / (1 - rho)
    Lq = rho ** 2 / (1 - rho)
    W = 1 / (mu - lam)
    Wq = rho / (mu - lam)
    out = {"result": L, "rho": rho, "utilization": rho, "idle": 1 - rho,
           "L": L, "Lq": Lq, "W": W, "Wq": Wq,
           "arrival_rate": lam, "service_rate": mu,
           "mean_service_time": 1 / mu,
           "note": "M/M/1 steady state; L/W include service, Lq/Wq are "
                   "queue-only; time units are 1/rate units"}
    return _out(out, f"rho={fmt(rho, d, r)}, L={fmt(L, d, r)}, "
                     f"Lq={fmt(Lq, d, r)}, W={fmt(W, d, r)}, "
                     f"Wq={fmt(Wq, d, r)}")


def _size_bits(kw, required=True):
    specs = [("size_bits", 1.0), ("bits", 1.0),
             ("size_bytes", 8.0), ("bytes", 8.0),
             ("size_kb", 8e3), ("size_KB", 8e3), ("size_mb", 8e6),
             ("size_MB", 8e6), ("size_gb", 8e9), ("size_GB", 8e9),
             ("size_kib", 8192.0), ("size_mib", 8 * 1024.0 ** 2),
             ("size_gib", 8 * 1024.0 ** 3)]
    found = [(name, factor) for name, factor in specs if name in kw]
    if len(found) > 1:
        raise StatsError(f"give only one size parameter, got "
                         f"{[f[0] for f in found]}")
    if not found:
        if required:
            raise StatsError("missing size: give size_bits or size_bytes "
                             "(or size_KB/MB/GB/KiB/MiB/GiB)")
        return None
    name, factor = found[0]
    return _nonneg(kw.pop(name), name) * factor


def _bandwidth_bps(kw):
    specs = [("bandwidth_bps", 1.0), ("bps", 1.0),
             ("bandwidth_kbps", 1e3), ("kbps", 1e3),
             ("bandwidth_mbps", 1e6), ("mbps", 1e6),
             ("bandwidth_gbps", 1e9), ("gbps", 1e9)]
    found = [(name, factor) for name, factor in specs if name in kw]
    if len(found) > 1:
        raise StatsError("give only one bandwidth parameter")
    if not found:
        raise StatsError("missing bandwidth: give bandwidth_bps "
                         "(or bandwidth_kbps/mbps/gbps)")
    name, factor = found[0]
    return _pos(kw.pop(name), name) * factor


def _time_s(kw, names, default=_MISSING, label="time"):
    specs = [(n, 1.0) for n in names] + \
            [(n + "_ms", 1e-3) for n in names] + \
            [(n + "_us", 1e-6) for n in names]
    found = [(name, factor) for name, factor in specs if name in kw]
    if len(found) > 1:
        raise StatsError(f"give only one of {[f[0] for f in found]}")
    if not found:
        if default is _MISSING:
            raise StatsError(f"missing {label}: give {names[0]}_s "
                             f"(or {names[0]}_ms)")
        return default
    name, factor = found[0]
    return _nonneg(kw.pop(name), name) * factor


def _transfer_time(kw, d, r):
    bits = _size_bits(kw)
    bps = _bandwidth_bps(kw)
    latency = _time_s(kw, ["latency", "propagation", "latency_s",
                           "propagation_s"], 0.0, "latency")
    serialization = bits / bps
    total = latency + serialization
    out = {"result": total, "total_time_s": total,
           "serialization_time_s": serialization, "latency_s": latency,
           "size_bits": bits, "size_bytes": bits / 8, "bandwidth_bps": bps,
           "effective_throughput_bps": bits / total if total else None,
           "note": "total = latency + size/bandwidth (serialization); "
                   "ignores protocol overhead and queueing"}
    return _out(out, f"transfer time = {fmt(total, d, r)} s "
                     f"(serialization {fmt(serialization, d, r)} s + "
                     f"latency {fmt(latency, d, r)} s)")


def _serialization(kw, d, r):
    bits = _size_bits(kw)
    bps = _bandwidth_bps(kw)
    t = bits / bps
    out = {"result": t, "serialization_time_s": t, "size_bits": bits,
           "bandwidth_bps": bps,
           "note": "time to clock the bits onto the link: size/bandwidth"}
    return _out(out, f"serialization delay = {fmt(t, d, r)} s")


def _bdp(kw, d, r):
    bps = _bandwidth_bps(kw)
    rtt = _time_s(kw, ["rtt", "rtt_s", "round_trip", "round_trip_s"],
                  label="rtt")
    bits = bps * rtt
    out = {"result": bits, "bandwidth_delay_product_bits": bits,
           "bandwidth_delay_product_bytes": bits / 8,
           "bandwidth_bps": bps, "rtt_s": rtt,
           "note": "bytes in flight to fill the pipe; a receiver window "
                   "smaller than this caps throughput at window/rtt"}
    return _out(out, f"BDP = {fmt(bits, d, r)} bits "
                     f"({fmt(bits / 8, d, r)} bytes)")


def _throughput(kw, d, r):
    window_bits = None
    for name, factor in (("window_bytes", 8.0), ("window_bits", 1.0),
                         ("window_kb", 8e3), ("window_mb", 8e6)):
        if name in kw:
            if window_bits is not None:
                raise StatsError("give only one window parameter")
            window_bits = _nonneg(kw.pop(name), name) * factor
    if window_bits is not None:
        rtt = _time_s(kw, ["rtt", "rtt_s", "round_trip", "round_trip_s"],
                      label="rtt")
        if rtt == 0:
            raise StatsError("rtt must be > 0")
        bps = window_bits / rtt
        out = {"result": bps, "throughput_bps": bps,
               "throughput_mbps": bps / 1e6, "window_bits": window_bits,
               "rtt_s": rtt,
               "note": "window-limited maximum throughput = window/rtt "
                       "(approximate; ignores loss and overhead)"}
        return _out(out, f"max throughput ≈ {fmt(bps, d, r)} bps "
                         f"({fmt(bps / 1e6, d, r)} Mbps)")
    bits = _size_bits(kw)
    t = _time_s(kw, ["time", "time_s", "duration", "duration_s"],
                label="time")
    if t == 0:
        raise StatsError("time must be > 0")
    bps = bits / t
    out = {"result": bps, "throughput_bps": bps,
           "throughput_mbps": bps / 1e6, "size_bits": bits, "time_s": t}
    return _out(out, f"throughput = {fmt(bps, d, r)} bps "
                     f"({fmt(bps / 1e6, d, r)} Mbps)")


# -------------------------------------------------------------------- RAID
def _raid(kw, d, r):
    level_in = _pop(kw, ["level", "raid_level"])
    if isinstance(level_in, str):
        key = level_in.strip().lower().replace("raid", "").replace("-", "")
        if key not in ("0", "1", "5", "6", "10"):
            raise StatsError("RAID level must be 0, 1, 5, 6, or 10")
        level = int(key)
    else:
        level = _int(level_in, "level")
        if level not in (0, 1, 5, 6, 10):
            raise StatsError("RAID level must be 0, 1, 5, 6, or 10")
    disks = _int(_pop(kw, ["disks", "drives", "n", "disk_count"]), "disks")
    size = _pos(_pop(kw, ["disk_size", "size", "capacity_per_disk",
                          "drive_size"]), "disk_size")
    unit = _str(_pop(kw, ["size_unit", "unit"], "GB"), "size_unit", 20)
    if not unit.strip():
        raise StatsError("size_unit must be non-empty")
    min_disks = {0: 1, 1: 2, 5: 3, 6: 4, 10: 4}[level]
    if disks < min_disks:
        raise StatsError(f"RAID {level} needs at least {min_disks} disks")
    if level == 10 and disks % 2:
        raise StatsError("RAID 10 needs an even number of disks")
    usable_disks = {0: disks, 1: 1, 5: disks - 1, 6: disks - 2,
                    10: disks // 2}[level]
    tolerance = {0: 0, 1: disks - 1, 5: 1, 6: 2, 10: 1}[level]
    usable, total = usable_disks * size, disks * size
    out = {"result": usable, "level": level, "disks": disks,
           "disk_size": size, "size_unit": unit,
           "usable_capacity": usable, "total_capacity": total,
           "parity_or_mirror_capacity": total - usable,
           "efficiency": usable / total,
           "fault_tolerance_disks": tolerance,
           "min_disks": min_disks,
           "note": ("RAID 10 tolerates 1 failure guaranteed, up to "
                    f"{disks // 2} if failures land in different mirrors"
                    if level == 10 else
                    "fault_tolerance_disks = simultaneous disk failures "
                    "survivable; equal-size disks assumed")}
    return _out(out, f"RAID {level}: usable {fmt(usable, d, r)} {unit} of "
                     f"{fmt(total, d, r)} {unit} "
                     f"({fmt(usable / total * 100, d, r)}%), tolerates "
                     f"{tolerance} disk failure(s)")


# -------------------------------------------------------- checksum / codes
def _byte_values(kw):
    text = _pop(kw, ["text", "string"], None)
    values = _pop(kw, ["values", "bytes", "data"], None)
    if (text is None) == (values is None):
        raise StatsError("give exactly one of text or values")
    if text is not None:
        return list(_str(text, "text").encode("utf-8"))
    vals = nums(values, "values")
    out = []
    for v in vals:
        iv = _int(v, "values element")
        if not 0 <= iv <= 255:
            raise StatsError("values must be bytes 0..255 "
                             "(use text for strings)")
        out.append(iv)
    return out


def _checksum(kw, d, r):
    modulus = _int(_pop(kw, ["modulus", "mod"], 256), "modulus")
    if not 2 <= modulus <= 2 ** 32:
        raise StatsError("modulus must be 2..2^32")
    data = _byte_values(kw)
    total = sum(data)
    xor = 0
    for b in data:
        xor ^= b
    out = {"result": total % modulus, "sum_mod": total % modulus,
           "sum": total, "modulus": modulus, "xor_checksum": xor,
           "length_bytes": len(data),
           "note": "simple additive checksum over bytes; detects neither "
                   "reordering nor compensating errors -- use crc32 for "
                   "error detection"}
    return _out(out, f"sum mod {modulus} = {total % modulus} "
                     f"(xor {xor}, {len(data)} bytes)")


def _crc32(kw, d, r):
    data = bytes(_byte_values(kw))
    value = binascii.crc32(data) & 0xFFFFFFFF
    out = {"result": value, "crc32": value, "crc32_hex": f"{value:08x}",
           "length_bytes": len(data),
           "note": "CRC-32 IEEE (binascii.crc32), as in Ethernet/ZIP/PNG"}
    return _out(out, f"CRC32 = {value} (0x{value:08x})")


def _hamming_distance(kw, d, r):
    a = _pop(kw, ["a", "first", "x"])
    b = _pop(kw, ["b", "second", "y"])
    width = _pop(kw, ["width", "bits"], None)
    if isinstance(a, str) and isinstance(b, str):
        if len(a) != len(b):
            raise StatsError("strings must have equal length")
        dist = sum(1 for x, y in zip(a, b) if x != y)
        out = {"result": dist, "distance": dist, "length": len(a)}
        return _out(out, f"Hamming distance = {dist} of {len(a)} positions")
    ai, bi = _int(a, "a"), _int(b, "b")
    if ai < 0 or bi < 0:
        raise StatsError("integer inputs must be >= 0")
    dist = bin(ai ^ bi).count("1")
    out = {"result": dist, "distance": dist, "xor": ai ^ bi}
    if width is not None:
        width = _int(width, "width")
        if width < max(ai, bi).bit_length():
            raise StatsError("width too small for the values")
        out["width"] = width
    return _out(out, f"Hamming distance = {dist} bits")


def _hamming_parity(kw, d, r):
    m = _int(_pop(kw, ["data_bits", "m", "bits", "message_bits"]),
             "data_bits")
    if m < 1:
        raise StatsError("data_bits must be >= 1")
    parity = 0
    while 2 ** parity < m + parity + 1:
        parity += 1
    total = m + parity
    out = {"result": parity, "data_bits": m, "parity_bits": parity,
           "total_bits": total, "code_rate": m / total,
           "secded_parity_bits": parity + 1,
           "secded_total_bits": total + 1,
           "secded_code_rate": m / (total + 1),
           "min_distance": 3, "secded_min_distance": 4,
           "note": "smallest r with 2^r >= m + r + 1 (single-error "
                   "correcting Hamming); SECDED adds one overall parity "
                   "bit for double-error detection"
                   + ("; this is Hamming(7,4)" if (m, parity) == (4, 3)
                      else "")}
    return _out(out, f"{m} data bits need {parity} parity bits "
                     f"({total} total; SECDED {parity + 1} parity, "
                     f"{total + 1} total)")


# ------------------------------------------------------------------ subnet
def _subnet(kw, d, r):
    cidr = _pop(kw, ["cidr", "network"], None)
    ip = _pop(kw, ["ip", "address", "host"], None)
    prefix = _pop(kw, ["prefix", "prefix_length", "netmask_bits"], None)
    if cidr is not None and ip is not None:
        raise StatsError("give only one of cidr or ip")
    if cidr is not None:
        if prefix is not None:
            raise StatsError("prefix is already in cidr; give only cidr")
        spec = _str(cidr, "cidr", 100).strip()
        if "/" not in spec:
            raise StatsError("cidr must look like 192.168.1.10/24")
    elif ip is not None:
        ip_s = _str(ip, "ip", 100).strip()
        if "/" in ip_s:
            if prefix is not None:
                raise StatsError("prefix given twice")
            spec = ip_s
        else:
            if prefix is None:
                raise StatsError("give prefix with ip, or use cidr")
            spec = f"{ip_s}/{_int(prefix, 'prefix')}"
    else:
        raise StatsError("give cidr, or ip + prefix")
    try:
        iface = ipaddress.ip_interface(spec)
    except ValueError as e:
        raise StatsError(f"invalid IP/prefix: {e}")
    net = iface.network
    total = net.num_addresses
    if net.version == 4:
        if net.prefixlen <= 30:
            usable = total - 2
            first, last = net.network_address + 1, net.broadcast_address - 1
            note = "usable excludes network and broadcast addresses"
        elif net.prefixlen == 31:
            usable = 2
            first, last = net.network_address, net.broadcast_address
            note = "/31 point-to-point (RFC 3021): both addresses usable"
        else:
            usable = 1
            first = last = net.network_address
            note = "/32 host route: the single address"
        broadcast = str(net.broadcast_address)
    else:
        usable = total
        first, last = net.network_address, net.broadcast_address
        broadcast = None
        note = "IPv6 has no broadcast; usable = all addresses in prefix"
    out = {"result": usable, "usable_hosts": usable,
           "total_addresses": total, "network": str(net.network_address),
           "broadcast": broadcast, "prefix": net.prefixlen,
           "cidr": str(net), "netmask": str(net.netmask),
           "wildcard_mask": str(net.hostmask),
           "first_host": str(first), "last_host": str(last),
           "version": net.version, "is_private": net.is_private,
           "note": note}
    return _out(out, f"{net}: {usable} usable hosts "
                     f"({first} - {last})"
                     + (f", broadcast {broadcast}" if broadcast else ""))


# ------------------------------------------------------------------- float
_FLOAT_FORMATS = {  # bits: (name, mantissa stored bits, exponent bits)
    16: ("float16", 10, 5), 32: ("float32", 23, 8), 64: ("float64", 52, 11),
}


def _float_format(kw):
    prec = _pop(kw, ["precision", "format", "bits"], 64)
    if isinstance(prec, str):
        key = prec.strip().lower().replace("binary", "float")
        mapping = {"float16": 16, "half": 16, "float32": 32, "single": 32,
                   "float64": 64, "double": 64, "16": 16, "32": 32,
                   "64": 64}
        if key not in mapping:
            raise StatsError("precision must be float16, float32, or float64")
        prec = mapping[key]
    bits = _int(prec, "precision")
    if bits not in _FLOAT_FORMATS:
        raise StatsError("precision must be 16, 32, or 64")
    name, mantissa, exponent = _FLOAT_FORMATS[bits]
    return bits, name, mantissa, exponent


def _float_epsilon(kw, d, r):
    bits, name, mantissa, exponent = _float_format(kw)
    bias = 2 ** (exponent - 1) - 1
    epsilon = 2.0 ** -mantissa
    out = {"result": epsilon, "format": name, "bits": bits,
           "mantissa_bits_stored": mantissa,
           "significand_bits": mantissa + 1, "exponent_bits": exponent,
           "exponent_bias": bias, "machine_epsilon": epsilon,
           "unit_roundoff": epsilon / 2,
           "max_finite": (2 - epsilon) * 2.0 ** bias,
           "min_normal": 2.0 ** (1 - bias),
           "min_subnormal": 2.0 ** (1 - bias - mantissa),
           "decimal_digits_approx": mantissa * math.log10(2),
           "note": "machine epsilon = spacing between 1.0 and the next "
                   f"float = 2^-{mantissa}; unit roundoff is half that"}
    return _out(out, f"{name} epsilon = 2^-{mantissa} = "
                     f"{fmt(epsilon, d, r)}")


def _ulp(kw, d, r):
    value = num(_pop(kw, ["value", "x"]), "value")
    bits, name, mantissa, exponent = _float_format(kw)
    bias = 2 ** (exponent - 1) - 1
    min_normal = 2.0 ** (1 - bias)
    min_subnormal = 2.0 ** (1 - bias - mantissa)
    if value == 0 or abs(value) < min_normal:
        spacing = min_subnormal
    else:
        _, e = math.frexp(abs(value))  # value = m * 2^e, m in [0.5, 1)
        spacing = max(2.0 ** (e - 1 - mantissa), min_subnormal)
    out = {"result": spacing, "ulp": spacing, "value": value,
           "format": name,
           "note": "spacing between adjacent floats near value "
                   "(1 ULP); doubles at each power of two"}
    if bits == 64:
        out["next_up"] = math.nextafter(value, math.inf)
        out["next_down"] = math.nextafter(value, -math.inf)
    return _out(out, f"ULP({fmt(value, d, r)}) in {name} = "
                     f"{fmt(spacing, d, r)}")


# ------------------------------------------------------------ combinatorics
def _n_k(kw):
    n = _int(_pop(kw, ["n"]), "n")
    k = _int(_pop(kw, ["k", "r"]), "k")
    if n < 0 or k < 0:
        raise StatsError("n and k must be >= 0")
    if n > 10_000 or k > 10_000:
        raise StatsError("n and k must be <= 10000 (exact integer size)")
    repetition = _bool(_pop(kw, ["repetition", "with_repetition"], False),
                       "repetition")
    return n, k, repetition


def _combinations(kw, d, r):
    n, k, repetition = _n_k(kw)
    if repetition:
        if n == 0:
            raise StatsError("combinations with repetition need n >= 1")
        result = math.comb(n + k - 1, k)
        formula = f"C({n}+{k}-1, {k})"
    else:
        if k > n:
            raise StatsError("k must be <= n without repetition")
        result = math.comb(n, k)
        formula = f"C({n}, {k})"
    return {"result": result, "n": n, "k": k, "repetition": repetition,
            "formatted": f"{formula} = {result:,}"}


def _permutations(kw, d, r):
    n, k, repetition = _n_k(kw)
    if repetition:
        if n == 0 and k > 0:
            raise StatsError("permutations with repetition need n >= 1")
        if k * math.log10(max(n, 1)) > 100_000:
            raise StatsError("result would exceed 100000 digits")
        result = n ** k
        formula = f"{n}^{k}"
    else:
        if k > n:
            raise StatsError("k must be <= n without repetition")
        result = math.perm(n, k)
        formula = f"P({n}, {k})"
    return {"result": result, "n": n, "k": k, "repetition": repetition,
            "formatted": f"{formula} = {result:,}"}


def _stirling(kw, d, r):
    n = _pos(_pop(kw, ["n"]), "n")
    log_approx = 0.5 * math.log(2 * math.pi * n) + n * math.log(n / math.e)
    approx = math.exp(log_approx) if log_approx < 709 else None
    refined = approx * (1 + 1 / (12 * n)) if approx is not None else None
    out = {"result": approx, "n": n, "stirling_approx": approx,
           "refined_approx": refined,
           "log10_approx": log_approx / math.log(10),
           "approximation": True,
           "note": "Stirling: n! ≈ sqrt(2*pi*n)*(n/e)^n; refined "
                   "multiplies by (1 + 1/(12n))"}
    if n == int(n) and n <= 170:
        exact = math.factorial(int(n))
        out["exact_factorial"] = exact
        out["relative_error"] = abs(approx - exact) / exact
    shown = fmt(approx, d, r) if approx is not None else \
        f"10^{fmt(out['log10_approx'], d, r)}"
    out["formatted"] = f"{fmt(n, d, r)}! ≈ {shown} (Stirling approximation)"
    return out


# ------------------------------------------------------------------- graph
def _vertices(kw):
    n = _int(_pop(kw, ["n", "vertices", "nodes"]), "n")
    if n < 0:
        raise StatsError("n must be >= 0")
    return n


def _complete_graph(kw, d, r):
    n = _vertices(kw)
    directed = _bool(_pop(kw, ["directed"], False), "directed")
    edges = n * (n - 1) if directed else n * (n - 1) // 2
    out = {"result": edges, "n": n, "edges": edges, "directed": directed,
           "degree_per_vertex": n - 1 if n else 0}
    return _out(out, f"K_{n} has {edges} edges"
                     + (" (directed)" if directed else ""))


def _degree_sum(kw, d, r):
    degrees_in = _pop(kw, ["degrees", "degree_sequence"])
    if not isinstance(degrees_in, list) or not degrees_in:
        raise StatsError("degrees must be a non-empty list")
    degrees = [_int(v, "degree") for v in degrees_in]
    if any(v < 0 for v in degrees):
        raise StatsError("degrees must be >= 0")
    simple = _bool(_pop(kw, ["simple"], True), "simple")
    total = sum(degrees)
    if total % 2:
        raise StatsError("degree sum is odd: no such graph "
                         "(handshaking lemma)")
    if simple and degrees and max(degrees) >= len(degrees):
        raise StatsError("max degree must be < number of vertices "
                         "in a simple graph (pass simple=false otherwise)")
    out = {"result": total, "degree_sum": total, "edges": total // 2,
           "vertices": len(degrees),
           "note": "handshaking lemma: sum of degrees = 2 * edges"}
    return _out(out, f"degree sum = {total}, edges = {total // 2}")


def _tree_edges(kw, d, r):
    n = _vertices(kw)
    if n < 1:
        raise StatsError("a tree needs at least 1 vertex")
    edges = _pop(kw, ["edges"], None)
    out = {"result": n - 1, "n": n, "tree_edges": n - 1,
           "note": "a tree on n vertices has exactly n-1 edges"}
    if edges is not None:
        edges = _int(edges, "edges")
        out["given_edges"] = edges
        out["could_be_tree"] = edges == n - 1
        out["note"] += ("; edge count matches a tree (still needs "
                        "connected/acyclic to confirm)"
                        if edges == n - 1 else
                        "; edge count rules out a tree")
    return _out(out, f"tree on {n} vertices has {n - 1} edges")


def _graph_density(kw, d, r):
    n = _vertices(kw)
    if n < 2:
        raise StatsError("density needs at least 2 vertices")
    edges = _int(_pop(kw, ["edges", "m"]), "edges")
    directed = _bool(_pop(kw, ["directed"], False), "directed")
    max_edges = n * (n - 1) if directed else n * (n - 1) // 2
    if not 0 <= edges <= max_edges:
        raise StatsError(f"edges must be 0..{max_edges} for "
                         f"{'directed' if directed else 'undirected'} "
                         f"simple graph on {n} vertices")
    density = edges / max_edges
    out = {"result": density, "density": density, "n": n, "edges": edges,
           "max_edges": max_edges, "directed": directed,
           "average_degree": 2 * edges / n}
    return _out(out, f"density = {fmt(density, d, r)} "
                     f"({edges}/{max_edges} possible edges)")


# ------------------------------------------------------------ search / sort
def _binary_search(kw, d, r):
    n = _int(_pop(kw, ["n", "size"]), "n")
    if n < 1:
        raise StatsError("n must be >= 1")
    ceil_log2 = (n - 1).bit_length()  # ceil(log2 n); 0 for n=1
    worst = n.bit_length()  # floor(log2 n) + 1
    out = {"result": ceil_log2, "n": n, "ceil_log2_n": ceil_log2,
           "worst_case_comparisons": worst,
           "note": "result is ceil(log2 n) as commonly quoted; exact "
                   "worst-case probes for a standard binary search are "
                   "floor(log2 n) + 1"}
    return _out(out, f"binary search over {n}: ceil(log2 n) = {ceil_log2} "
                     f"(worst case {worst} comparisons)")


def _linear_search(kw, d, r):
    n = _int(_pop(kw, ["n", "size"]), "n")
    if n < 1:
        raise StatsError("n must be >= 1")
    avg = (n + 1) / 2
    out = {"result": avg, "n": n, "average_comparisons": avg,
           "best_case": 1, "worst_case": n, "unsuccessful": n,
           "note": "average assumes the target is present and equally "
                   "likely to be in any position"}
    return _out(out, f"linear search over {n}: average {fmt(avg, d, r)} "
                     f"comparisons, worst {n}")


def _sort_comparisons(kw, d, r):
    n = _int(_pop(kw, ["n", "size"]), "n")
    if n < 0:
        raise StatsError("n must be >= 0")
    algo_in = _str(_pop(kw, ["algorithm", "sort"], "mergesort"),
                   "algorithm", 50)
    algo = algo_in.strip().lower().replace(" ", "").replace("_", "") \
        .replace("-", "")
    aliases = {"merge": "mergesort", "mergesort": "mergesort",
               "quick": "quicksort", "quicksort": "quicksort",
               "heap": "heapsort", "heapsort": "heapsort",
               "bubble": "bubblesort", "bubblesort": "bubblesort",
               "insertion": "insertionsort", "insertionsort": "insertionsort",
               "selection": "selectionsort", "selectionsort": "selectionsort"}
    if algo not in aliases:
        raise StatsError(f"unknown algorithm {algo_in!r}; use one of "
                         f"{sorted(set(aliases.values()))}")
    algo = aliases[algo]
    log2n = math.log2(n) if n > 1 else 0.0
    harmonic = sum(1 / i for i in range(1, n + 1)) if n <= 1_000_000 else \
        math.log(n) + 0.5772156649015329 + 1 / (2 * n)
    table = {
        "mergesort": (n * log2n, n * math.ceil(log2n) if n > 1 else 0,
                      "≈ n log2 n comparisons (upper bound n*ceil(log2 n))"),
        "quicksort": (2 * (n + 1) * harmonic - 4 * n if n else 0.0,
                      n * (n - 1) / 2,
                      "expected ≈ 2(n+1)H_n - 4n ≈ 1.386 n log2 n; "
                      "worst case n(n-1)/2"),
        "heapsort": (2 * n * log2n, 2 * n * log2n,
                     "≈ 2 n log2 n comparisons (rough upper estimate)"),
        "bubblesort": (n * (n - 1) / 2, n * (n - 1) / 2,
                       "n(n-1)/2 comparisons without early exit"),
        "insertionsort": (n * (n - 1) / 4, n * (n - 1) / 2,
                          "average ≈ n(n-1)/4, worst n(n-1)/2, best n-1"),
        "selectionsort": (n * (n - 1) / 2, n * (n - 1) / 2,
                          "always n(n-1)/2 comparisons"),
    }
    average, worst, note = table[algo]
    out = {"result": average, "n": n, "algorithm": algo,
           "average_comparisons_approx": average,
           "worst_case_comparisons_approx": worst,
           "approximation": True, "note": note}
    return _out(out, f"{algo} on n={n}: ≈ {fmt(average, d, r)} comparisons "
                     f"average (approximate), worst ≈ {fmt(worst, d, r)}")


# --------------------------------------------------------- cache / uptime
def _amat(kw, d, r):
    hit_time = _nonneg(_pop(kw, ["hit_time", "hit"]), "hit_time")
    miss_penalty = _nonneg(_pop(kw, ["miss_penalty", "penalty"]),
                           "miss_penalty")
    miss_rate = _pop(kw, ["miss_rate"], None)
    hit_rate_in = _pop(kw, ["hit_rate"], None)
    if (miss_rate is None) == (hit_rate_in is None):
        raise StatsError("give exactly one of miss_rate or hit_rate")
    miss_rate = _prob(miss_rate, "miss_rate") if miss_rate is not None \
        else 1 - _prob(hit_rate_in, "hit_rate")
    amat = hit_time + miss_rate * miss_penalty
    out = {"result": amat, "amat": amat, "hit_time": hit_time,
           "miss_rate": miss_rate, "hit_rate": 1 - miss_rate,
           "miss_penalty": miss_penalty,
           "note": "AMAT = hit_time + miss_rate * miss_penalty; all times "
                   "in the caller's units"}
    return _out(out, f"AMAT = {fmt(amat, d, r)} "
                     f"(hit {fmt(hit_time, d, r)} + miss rate "
                     f"{fmt(miss_rate, d, r)} x penalty "
                     f"{fmt(miss_penalty, d, r)})")


def _hit_rate(kw, d, r):
    hits = _nonneg(_pop(kw, ["hits"]), "hits")
    misses = _pop(kw, ["misses"], None)
    accesses = _pop(kw, ["accesses", "total"], None)
    if (misses is None) == (accesses is None):
        raise StatsError("give exactly one of misses or accesses")
    if misses is not None:
        misses = _nonneg(misses, "misses")
        accesses = hits + misses
    else:
        accesses = _nonneg(accesses, "accesses")
        if hits > accesses:
            raise StatsError("hits cannot exceed accesses")
        misses = accesses - hits
    if accesses == 0:
        raise StatsError("no accesses: hit rate undefined")
    rate = hits / accesses
    out = {"result": rate, "hit_rate": rate, "miss_rate": 1 - rate,
           "hits": hits, "misses": misses, "accesses": accesses}
    return _out(out, f"hit rate = {fmt(rate, d, r)} "
                     f"({fmt(rate * 100, d, r)}%)")


def _availability(kw, d, r):
    nines = _pop(kw, ["nines"], None)
    percent = _pop(kw, ["percent", "availability_percent"], None)
    frac = _pop(kw, ["availability", "uptime_fraction"], None)
    given = [x is not None for x in (nines, percent, frac)]
    if sum(given) != 1:
        raise StatsError("give exactly one of nines, percent, availability")
    if nines is not None:
        nines = num(nines, "nines")
        if not 0 < nines <= 15:
            raise StatsError("nines must be in (0, 15] (3 = 99.9%); "
                             "use percent=99.9 for a percentage")
        availability = 1 - 10 ** -nines
    elif percent is not None:
        percent = num(percent, "percent")
        if not 0 < percent <= 100:
            raise StatsError("percent must be in (0, 100]")
        availability = percent / 100
        nines = -math.log10(1 - availability) if availability < 1 else None
    else:
        availability = _prob(frac, "availability")
        if availability == 0:
            raise StatsError("availability must be > 0")
        nines = -math.log10(1 - availability) if availability < 1 else None
    down = 1 - availability
    year_s = down * 365 * 86400
    month_s = year_s / 12

    def breakdown(seconds):
        return {"seconds": seconds, "minutes": seconds / 60,
                "hours": seconds / 3600, "days": seconds / 86400}

    out = {"result": year_s, "availability": availability,
           "availability_percent": availability * 100, "nines": nines,
           "downtime_per_year": breakdown(year_s),
           "downtime_per_month": breakdown(month_s),
           "downtime_per_week_seconds": down * 7 * 86400,
           "downtime_per_day_seconds": down * 86400,
           "note": "year = 365 days, month = year/12"}
    per_year = breakdown(year_s)
    human = (f"{fmt(per_year['hours'], d, r)} h/year"
             if per_year["hours"] >= 1 else
             f"{fmt(per_year['minutes'], d, r)} min/year"
             if per_year["minutes"] >= 1 else
             f"{fmt(year_s, d, r)} s/year")
    return _out(out, f"{fmt(availability * 100, d, r)}% availability = "
                     f"{human} downtime "
                     f"({fmt(month_s / 60, d, r)} min/month)")


# ---------------------------------------------------------------- dispatch
_OPS = {
    "big_o_table": _big_o_table,
    "big_o_compare": _big_o_compare,
    "big_o_crossover": _big_o_crossover,
    "base_convert": _base_convert,
    "bits_bytes": _bits_bytes,
    "entropy": _entropy,
    "text_entropy": _text_entropy,
    "bits_needed": _bits_needed,
    "birthday": lambda kw, d, r: _collision(kw, d, r, 365),
    "hash_collision": lambda kw, d, r: _collision(kw, d, r, None),
    "amdahl": _amdahl,
    "gustafson": _gustafson,
    "littles_law": _littles_law,
    "mm1_queue": _mm1,
    "transfer_time": _transfer_time,
    "serialization_delay": _serialization,
    "bandwidth_delay_product": _bdp,
    "throughput": _throughput,
    "raid": _raid,
    "checksum": _checksum,
    "crc32": _crc32,
    "hamming_distance": _hamming_distance,
    "hamming_parity": _hamming_parity,
    "subnet": _subnet,
    "float_epsilon": _float_epsilon,
    "ulp": _ulp,
    "combinations": _combinations,
    "permutations": _permutations,
    "stirling": _stirling,
    "complete_graph": _complete_graph,
    "degree_sum": _degree_sum,
    "tree_edges": _tree_edges,
    "graph_density": _graph_density,
    "binary_search": _binary_search,
    "linear_search": _linear_search,
    "sort_comparisons": _sort_comparisons,
    "amat": _amat,
    "hit_rate": _hit_rate,
    "availability": _availability,
}

COMPSCI_OPS = sorted(_OPS)

_ALIASES = {
    "big_o": "big_o_table", "growth_table": "big_o_table",
    "growth_compare": "big_o_compare", "crossover": "big_o_crossover",
    "base_conversion": "base_convert", "convert_base": "base_convert",
    "data_convert": "bits_bytes", "bits_to_bytes": "bits_bytes",
    "shannon_entropy": "entropy", "entropy_distribution": "entropy",
    "birthday_paradox": "birthday", "collision": "hash_collision",
    "amdahl_speedup": "amdahl", "gustafson_speedup": "gustafson",
    "little_law": "littles_law", "littles": "littles_law",
    "mm1": "mm1_queue", "m_m_1": "mm1_queue", "queue_mm1": "mm1_queue",
    "bdp": "bandwidth_delay_product", "serialization": "serialization_delay",
    "raid_capacity": "raid", "secded": "hamming_parity",
    "hamming_bits": "hamming_parity", "error_correction": "hamming_parity",
    "cidr": "subnet", "subnet_calc": "subnet", "ip_subnet": "subnet",
    "epsilon": "float_epsilon", "machine_epsilon": "float_epsilon",
    "float_info": "float_epsilon",
    "comb": "combinations", "choose": "combinations",
    "perm": "permutations", "stirling_approx": "stirling",
    "handshaking": "degree_sum", "density": "graph_density",
    "sorting_comparisons": "sort_comparisons",
    "search_comparisons": "binary_search",
    "cache_amat": "amat", "cache_hit_rate": "hit_rate",
    "nines": "availability", "downtime": "availability",
}


def compsci(op, digits=None, rounding="half_even", **kw):
    """Computer-science calculations; see module docstring for ops."""
    if rounding not in ROUNDING:
        raise StatsError(f"rounding must be one of {sorted(ROUNDING)}")
    if digits is not None and (isinstance(digits, bool)
                               or not isinstance(digits, int)
                               or not 0 <= digits <= 15):
        raise StatsError("digits must be an integer 0..15")
    if not isinstance(op, str) or not op.strip():
        raise StatsError(f"op must be one of {COMPSCI_OPS}")
    canonical = _ALIASES.get(op.strip().lower(), op.strip().lower())
    if canonical not in _OPS:
        raise StatsError(f"unknown compsci op: {op!r}; "
                         f"use one of {COMPSCI_OPS}")
    out = _OPS[canonical](kw, digits, rounding)
    if kw:
        raise StatsError(f"unknown parameter(s) for {canonical}: "
                         f"{sorted(kw)}")
    out.setdefault("op", canonical)
    return out
