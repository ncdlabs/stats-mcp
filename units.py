#!/usr/bin/env python3
"""Unit conversion and currency/finance math. Stdlib only.

Deterministic: no network, no RNG, no clock. Currency conversion NEVER
fetches a rate -- the caller supplies `rate` explicitly (units of
`to_code` per 1 unit of `from_code`) and may attach `as_of`/`source`,
which are echoed back verbatim so the provenance travels with the number.

Conventions follow core.py: StatsError on any bad input (fail loud),
JSON-serialisable dicts with a `formatted` string to copy verbatim, and
rounding once at formatting via `digits`/`rounding`. Money splitting is
exact Decimal arithmetic in whole cents.
"""
import math
from decimal import Decimal, InvalidOperation

from core import ROUNDING, StatsError, _out, fmt, num, nums


def _int(x, name):
    v = num(x, name)
    if v != int(v):
        raise StatsError(f"{name} must be an integer")
    return int(v)


def _dec(x, name):
    """Exact Decimal from an int/float/str; floats via str() so 0.1 is 0.1."""
    if isinstance(x, bool) or not isinstance(x, (int, float, str)):
        raise StatsError(f"{name} must be a number")
    if isinstance(x, float) and not math.isfinite(x):
        raise StatsError(f"{name} must be finite")
    try:
        d = Decimal(str(x).strip())
    except InvalidOperation:
        raise StatsError(f"{name} must be a number")
    if not d.is_finite():
        raise StatsError(f"{name} must be finite")
    return d


def _check_rounding(rounding):
    if rounding not in ROUNDING:
        raise StatsError(f"rounding must be one of {sorted(ROUNDING)}")
    return ROUNDING[rounding]


# ------------------------------------------------------------------- units
# category -> {canonical unit: factor to the category base unit}
# Bases: m, kg, L, m2, m/s, s, byte, J, Pa. Temperature is affine (below).
# Factors are exact definitions where one exists (inch, pound, mile,
# US gallon, acre, atm, thermochemical calorie, eV, knot).
_UNITS = {
    "length": {
        "mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0,
        "um": 1e-6, "nm": 1e-9,
        "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344,
        "nmi": 1852.0,
    },
    "mass": {
        "mg": 1e-6, "g": 0.001, "kg": 1.0, "t": 1000.0,
        "oz": 0.028349523125, "lb": 0.45359237, "st": 6.35029318,
        "ton_us": 907.18474, "ton_uk": 1016.0469088,
    },
    "volume": {
        "mL": 0.001, "L": 1.0, "m3": 1000.0, "cm3": 0.001,
        "gal_us": 3.785411784, "qt_us": 0.946352946, "pt_us": 0.473176473,
        "cup_us": 0.2365882365, "fl_oz_us": 0.0295735295625,
        "tbsp_us": 0.01478676478125, "tsp_us": 0.00492892159375,
        "gal_uk": 4.54609, "pt_uk": 0.56826125, "fl_oz_uk": 0.0284130625,
    },
    "area": {
        "mm2": 1e-6, "cm2": 1e-4, "m2": 1.0, "km2": 1e6, "ha": 1e4,
        "in2": 0.00064516, "ft2": 0.09290304, "yd2": 0.83612736,
        "acre": 4046.8564224, "mi2": 2589988.110336,
    },
    "speed": {
        "m/s": 1.0, "km/h": 1000 / 3600, "mph": 1609.344 / 3600,
        "ft/s": 0.3048, "knot": 1852 / 3600,
    },
    "time": {
        "ns": 1e-9, "us": 1e-6, "ms": 0.001, "s": 1.0, "min": 60.0,
        "h": 3600.0, "day": 86400.0, "week": 604800.0,
        "year": 365.25 * 86400,  # Julian year; "month" is ambiguous, omitted
    },
    "data": {  # decimal SI prefixes (KB=1000 B) vs binary IEC (KiB=1024 B)
        "bit": 0.125, "byte": 1.0,
        "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "PB": 1e15, "EB": 1e18,
        "KiB": 1024.0, "MiB": 1024.0 ** 2, "GiB": 1024.0 ** 3,
        "TiB": 1024.0 ** 4, "PiB": 1024.0 ** 5, "EiB": 1024.0 ** 6,
        "kbit": 125.0, "Mbit": 125000.0, "Gbit": 125000000.0,
    },
    "energy": {
        "J": 1.0, "kJ": 1e3, "MJ": 1e6, "GJ": 1e9,
        "cal": 4.184, "kcal": 4184.0,
        "Wh": 3600.0, "kWh": 3.6e6, "MWh": 3.6e9,
        "BTU": 1055.05585262, "eV": 1.602176634e-19, "erg": 1e-7,
        "ft_lb": 1.3558179483314004,
    },
    "pressure": {
        "Pa": 1.0, "hPa": 100.0, "kPa": 1e3, "MPa": 1e6,
        "bar": 1e5, "mbar": 100.0, "atm": 101325.0,
        "psi": 6894.757293168361, "mmHg": 133.322387415,
        "torr": 101325 / 760, "inHg": 3386.389,
    },
    "temperature": {"C": None, "F": None, "K": None},  # affine, see below
}

_ALIASES = {
    "millimeter": "mm", "millimetre": "mm", "centimeter": "cm",
    "centimetre": "cm", "meter": "m", "metre": "m", "kilometer": "km",
    "kilometre": "km", "micrometer": "um", "micrometre": "um", "µm": "um",
    "nanometer": "nm", "inch": "in", "inches": "in", "foot": "ft",
    "feet": "ft", "yard": "yd", "mile": "mi", "nautical_mile": "nmi",
    "milligram": "mg", "gram": "g", "kilogram": "kg", "tonne": "t",
    "metric_ton": "t", "ounce": "oz", "pound": "lb", "stone": "st",
    "short_ton": "ton_us", "long_ton": "ton_uk",
    "milliliter": "mL", "millilitre": "mL", "ml": "mL", "liter": "L",
    "litre": "L", "l": "L", "cubic_meter": "m3", "cubic_metre": "m3",
    "gallon": "gal_us", "gallon_us": "gal_us", "gallon_uk": "gal_uk",
    "quart": "qt_us", "pint": "pt_us", "cup": "cup_us",
    "fluid_ounce": "fl_oz_us", "tablespoon": "tbsp_us",
    "teaspoon": "tsp_us",
    "square_meter": "m2", "square_metre": "m2", "square_km": "km2",
    "hectare": "ha", "square_foot": "ft2", "square_feet": "ft2",
    "square_mile": "mi2", "acres": "acre",
    "mps": "m/s", "kmh": "km/h", "kph": "km/h", "knots": "knot", "kt": "knot",
    "nanosecond": "ns", "microsecond": "us", "µs": "us",
    "millisecond": "ms", "second": "s", "sec": "s", "minute": "min",
    "hour": "h", "hr": "h", "days": "day", "weeks": "week",
    "years": "year", "yr": "year",
    "bits": "bit", "bytes": "byte", "B": "byte",
    "kilobyte": "KB", "megabyte": "MB", "gigabyte": "GB",
    "terabyte": "TB", "kibibyte": "KiB", "mebibyte": "MiB",
    "gibibyte": "GiB", "tebibyte": "TiB",
    "joule": "J", "kilojoule": "kJ", "calorie": "cal",
    "kilocalorie": "kcal", "Cal": "kcal", "watt_hour": "Wh",
    "kilowatt_hour": "kWh", "btu": "BTU",
    "pascal": "Pa", "kilopascal": "kPa", "atmosphere": "atm",
    "celsius": "C", "centigrade": "C", "°C": "C", "degC": "C",
    "fahrenheit": "F", "°F": "F", "degF": "F", "kelvin": "K",
}

# canonical unit -> category
_UNIT_CATEGORY = {u: cat for cat, table in _UNITS.items() for u in table}


def _canonical_unit(name, param):
    if not isinstance(name, str) or not name.strip():
        raise StatsError(f"{param} must be a unit name string")
    key = name.strip().replace(" ", "_")
    if key in _UNIT_CATEGORY:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    lowered = key.lower()
    for cand in (_ALIASES, _UNIT_CATEGORY):
        for k, v in cand.items():
            if k.lower() == lowered:
                return v if cand is _ALIASES else k
    raise StatsError(f"unknown unit: {name!r} (see list_units)")


def _to_kelvin(v, unit):
    return {"C": v + 273.15, "F": (v - 32) * 5 / 9 + 273.15, "K": v}[unit]


def _from_kelvin(k, unit):
    return {"C": k - 273.15, "F": (k - 273.15) * 9 / 5 + 32, "K": k}[unit]


def units(op, value=None, from_unit=None, to_unit=None, category=None,
          digits=None, rounding="half_even", unit=None, lhs=None, rhs=None,
          operation=None, a=None, b=None, exponent=None):
    """Convert between units, or do dimensional analysis.

    op="convert": value, from_unit, to_unit -> result in to_unit.
    op="list_units": optional category filter -> units per category.
    op="dimension": unit expression ("kg*m/s^2", "kWh", "N") ->
        dimension vector, SI factor and canonical SI unit.
    op="dimensional_check": lhs, rhs unit expressions -> compatible?
    op="quantity": operation add|sub|mul|div|pow|sqrt|compare with
        a={"value":..,"unit":..}, b=... (pow: exponent), optional
        to_unit. Add/sub/compare refuse mismatched dimensions.
    """
    _check_rounding(rounding)
    if op == "list_units":
        if category is not None:
            if category not in _UNITS:
                raise StatsError(
                    f"category must be one of {sorted(_UNITS)}")
            table = {category: sorted(_UNITS[category])}
        else:
            table = {cat: sorted(t) for cat, t in sorted(_UNITS.items())}
        return {"result": table, "categories": sorted(table),
                "formatted": "; ".join(
                    f"{cat}: {', '.join(us)}" for cat, us in table.items())}
    if op == "dimension":
        return _dimension_op(unit if unit is not None else from_unit)
    if op == "dimensional_check":
        return _dimensional_check(lhs, rhs)
    if op == "quantity":
        return _quantity(operation, a, b, exponent, to_unit,
                         digits, rounding)
    if op != "convert":
        raise StatsError(
            "units op must be convert|list_units|dimension|"
            "dimensional_check|quantity")
    v = num(value, "value")
    src = _canonical_unit(from_unit, "from_unit")
    dst = _canonical_unit(to_unit, "to_unit")
    cat_src, cat_dst = _UNIT_CATEGORY[src], _UNIT_CATEGORY[dst]
    if cat_src != cat_dst:
        raise StatsError(
            f"cannot convert {cat_src} ({src}) to {cat_dst} ({dst})")
    if cat_src == "temperature":
        kelvin = _to_kelvin(v, src)
        if kelvin < -1e-9:
            raise StatsError("temperature below absolute zero")
        result = _from_kelvin(max(kelvin, 0.0), dst)
    else:
        result = v * _UNITS[cat_src][src] / _UNITS[cat_src][dst]
    if not math.isfinite(result):
        raise StatsError("result is not finite")
    out = {"result": result, "value": v, "from_unit": src, "to_unit": dst,
           "category": cat_src}
    return _out(out, f"{fmt(v, digits, rounding)} {src} = "
                     f"{fmt(result, digits, rounding)} {dst}")


# ---------------------------------------------------------------- currency
_SYMBOLS = {
    "USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "CNY": "¥",
    "INR": "₹", "KRW": "₩", "RUB": "₽", "BRL": "R$", "MXN": "Mex$",
    "CAD": "CA$", "AUD": "A$", "NZD": "NZ$", "HKD": "HK$", "SGD": "S$",
    "CHF": "CHF ", "SEK": "kr ", "NOK": "kr ", "DKK": "kr ",
    "PLN": "zł ", "CZK": "Kč ", "HUF": "Ft ", "ILS": "₪", "TRY": "₺",
    "ZAR": "R ", "THB": "฿", "VND": "₫", "PHP": "₱", "IDR": "Rp ",
    "MYR": "RM ", "AED": "د.إ ", "SAR": "﷼ ", "KWD": "د.ك ",
    "BHD": "ب.د ", "OMR": "﷼ ", "CLP": "CLP$",
}
# ISO 4217 minor-unit exponents for the common non-2 cases.
_MINOR_DIGITS = {"JPY": 0, "KRW": 0, "VND": 0, "CLP": 0, "ISK": 0,
                 "BHD": 3, "KWD": 3, "OMR": 3, "JOD": 3, "TND": 3}


def _code(code, param="code"):
    if not isinstance(code, str) or len(code.strip()) != 3 \
            or not code.strip().isalpha():
        raise StatsError(f"{param} must be a 3-letter ISO 4217 code")
    return code.strip().upper()


def _money(amount, code, digits, rounding):
    """'$1,234.50 USD'; unknown-but-wellformed codes get no symbol."""
    if digits is None:
        digits = _MINOR_DIGITS.get(code, 2)
    symbol = _SYMBOLS.get(code)
    body = fmt(abs(amount), digits, rounding, thousands=True)
    sign = "-" if amount < 0 else ""
    return (f"{sign}{symbol}{body} {code}" if symbol
            else f"{sign}{body} {code}")


def _echo(out, as_of, source):
    for name, val in (("as_of", as_of), ("source", source)):
        if val is not None:
            if not isinstance(val, str) or not val.strip() or len(val) > 200:
                raise StatsError(f"{name} must be a non-empty string <=200 chars")
            out[name] = val
    return out


def currency(op, amount=None, code=None, from_code=None, to_code=None,
             rate=None, as_of=None, source=None, total=None, people=None,
             tip_percent=0, tax_percent=0, principal=None,
             annual_rate_percent=None, years=None, compounds_per_year=12,
             months=None, cashflows=None, rate_percent=None,
             digits=None, rounding="half_even"):
    """Currency conversion/formatting and elementary finance math.

    convert: amount, from_code, to_code, rate (caller-supplied ONLY;
        result = amount * rate, rate = to_code per 1 from_code).
        Optional as_of/source strings are echoed, never fetched.
    format: amount, code -> symbol + grouped amount + ISO code.
    split: total (subtotal), people, tip_percent, tax_percent (both
        percents apply to the subtotal) -> exact per-person cents.
    compound: principal, annual_rate_percent, years, compounds_per_year.
    loan: principal, annual_rate_percent, months -> monthly payment.
    npv: rate_percent (per period), cashflows (cashflows[0] is t=0).
    irr: cashflows -> internal rate of return, percent per period.
    """
    _check_rounding(rounding)

    if op == "convert":
        if rate is None:
            raise StatsError(
                "convert requires a caller-supplied rate "
                "(rates are never fetched)")
        amt, r = _dec(amount, "amount"), _dec(rate, "rate")
        if r <= 0:
            raise StatsError("rate must be > 0")
        src, dst = _code(from_code, "from_code"), _code(to_code, "to_code")
        exact = amt * r
        result = float(exact)
        if not math.isfinite(result):
            raise StatsError("result is not finite")
        out = {"result": result, "exact": str(exact), "amount": float(amt),
               "from_code": src, "to_code": dst, "rate": float(r)}
        _echo(out, as_of, source)
        return _out(out, _money(result, dst, digits, rounding))

    if op == "format":
        amt = num(amount, "amount")
        c = _code(code)
        return {"result": amt, "code": c, "symbol": _SYMBOLS.get(c),
                "formatted": _money(amt, c, digits, rounding)}

    if op == "split":
        subtotal = _dec(total, "total")
        tip_pct, tax_pct = _dec(tip_percent, "tip_percent"), \
            _dec(tax_percent, "tax_percent")
        n = _int(people, "people")
        if subtotal < 0:
            raise StatsError("total must be >= 0")
        if not 1 <= n <= 10_000:
            raise StatsError("people must be 1..10000")
        if tip_pct < 0 or tax_pct < 0:
            raise StatsError("tip_percent and tax_percent must be >= 0")
        tax = subtotal * tax_pct / 100
        tip = subtotal * tip_pct / 100
        grand = (subtotal + tax + tip).quantize(
            Decimal("0.01"), rounding=ROUNDING[rounding])
        cents = int(grand * 100)
        base, remainder = divmod(cents, n)
        shares = [base + 1] * remainder + [base] * (n - remainder)
        per_person = [s / 100 for s in shares]
        c = _code(code) if code is not None else "USD"
        out = {"result": per_person, "per_person": per_person, "code": c,
               "per_person_exact": [f"{s // 100}.{s % 100:02d}"
                                    for s in shares],
               "shares_cents": shares, "people": n,
               "subtotal": float(subtotal), "tax_amount": float(tax),
               "tip_amount": float(tip), "grand_total": float(grand),
               "grand_total_exact": str(grand)}
        return _out(out, f"{_money(float(grand), c, 2, rounding)} split "
                         f"{n} ways: "
                         + ", ".join(out["per_person_exact"]))

    if op == "compound":
        p = num(principal, "principal")
        annual = num(annual_rate_percent, "annual_rate_percent")
        yrs = num(years, "years")
        n = _int(compounds_per_year, "compounds_per_year")
        if p < 0:
            raise StatsError("principal must be >= 0")
        if yrs < 0:
            raise StatsError("years must be >= 0")
        if not 1 <= n <= 36_500:
            raise StatsError("compounds_per_year must be 1..36500")
        if 1 + annual / 100 / n <= 0:
            raise StatsError("annual_rate_percent too negative for compounding")
        fv = p * (1 + annual / 100 / n) ** (n * yrs)
        if not math.isfinite(fv):
            raise StatsError("result is not finite")
        out = {"result": fv, "future_value": fv, "interest": fv - p,
               "principal": p, "annual_rate_percent": annual, "years": yrs,
               "compounds_per_year": n,
               "effective_annual_rate_percent":
                   ((1 + annual / 100 / n) ** n - 1) * 100}
        d = 2 if digits is None else digits
        return _out(out, f"future value {fmt(fv, d, rounding, thousands=True)}"
                         f" (interest {fmt(fv - p, d, rounding, thousands=True)})")

    if op == "loan":
        p = num(principal, "principal")
        annual = num(annual_rate_percent, "annual_rate_percent")
        m = _int(months, "months")
        if p <= 0:
            raise StatsError("principal must be > 0")
        if annual < 0:
            raise StatsError("annual_rate_percent must be >= 0")
        if not 1 <= m <= 1200:
            raise StatsError("months must be 1..1200")
        r = annual / 1200
        payment = p / m if r == 0 else p * r / (1 - (1 + r) ** -m)
        total_paid = payment * m
        out = {"result": payment, "monthly_payment": payment,
               "principal": p, "annual_rate_percent": annual, "months": m,
               "total_paid": total_paid, "total_interest": total_paid - p}
        d = 2 if digits is None else digits
        return _out(out, f"monthly payment "
                         f"{fmt(payment, d, rounding, thousands=True)}"
                         f" (total interest "
                         f"{fmt(total_paid - p, d, rounding, thousands=True)})")

    if op == "npv":
        r_pct = num(rate_percent, "rate_percent")
        if r_pct <= -100:
            raise StatsError("rate_percent must be > -100")
        cfs = nums(cashflows, "cashflows")
        r = r_pct / 100
        value = sum(cf / (1 + r) ** t for t, cf in enumerate(cfs))
        if not math.isfinite(value):
            raise StatsError("result is not finite")
        d = 2 if digits is None else digits
        return _out({"result": value, "rate_percent": r_pct,
                     "cashflows": cfs},
                    f"NPV {fmt(value, d, rounding, thousands=True)}")

    if op == "irr":
        cfs = nums(cashflows, "cashflows", min_n=2)
        if not (any(cf > 0 for cf in cfs) and any(cf < 0 for cf in cfs)):
            raise StatsError(
                "irr undefined: cashflows have no sign change")
        value = _irr(cfs)
        pct = value * 100
        d = 4 if digits is None else digits
        return _out({"result": pct, "rate": value, "cashflows": cfs,
                     "note": "one root, found by bisection; cashflows with "
                             "multiple sign changes can have several IRRs"},
                    fmt(pct, d, rounding, percent=True))

    raise StatsError(
        "currency op must be convert|format|split|compound|loan|npv|irr")


def _npv_at(cfs, r):
    return sum(cf / (1 + r) ** t for t, cf in enumerate(cfs))


def _irr(cfs):
    """Bisection on a deterministic geometric scan of (1+r)."""
    if _npv_at(cfs, 0.0) == 0.0:
        return 0.0
    # (1+r) from 0.001 to 1e6, ratio 1.5: covers -99.9% .. +99,999,900%.
    grid, x = [], 0.001
    while x <= 1e6:
        grid.append(x - 1)
        x *= 1.5
    grid.append(1e6 - 1)
    prev_r, prev_v = grid[0], _npv_at(cfs, grid[0])
    if prev_v == 0.0:
        return prev_r
    for r in grid[1:]:
        v = _npv_at(cfs, r)
        if v == 0.0:
            return r
        if (prev_v < 0) != (v < 0):
            lo, hi, flo = prev_r, r, prev_v
            for _ in range(200):
                mid = (lo + hi) / 2
                fm = _npv_at(cfs, mid)
                if fm == 0.0:
                    return mid
                if (flo < 0) != (fm < 0):
                    hi = mid
                else:
                    lo, flo = mid, fm
            return (lo + hi) / 2
        prev_r, prev_v = r, v
    raise StatsError("irr: no sign change in NPV over the searched range")


# ------------------------------------------------------- dimensional analysis
# Dimension vector order: mass, length, time, current, temperature,
# amount, luminous intensity, data.  Data is tracked as its own
# dimension so bytes can never silently add to metres.  Temperature
# C/F are affine and therefore refused inside compound expressions;
# K (and temperature differences) compose normally.
_DIM_NAMES = ("mass", "length", "time", "current", "temperature",
              "amount", "luminous", "data")
_DIM_SYMBOLS = ("kg", "m", "s", "A", "K", "mol", "cd", "byte")


def _dim(m=0, l=0, t=0, i=0, th=0, n=0, j=0, d=0):
    return (m, l, t, i, th, n, j, d)


_CATEGORY_DIM = {  # category -> (dimension, factor scale to SI base)
    "length": (_dim(l=1), 1.0), "mass": (_dim(m=1), 1.0),
    "volume": (_dim(l=3), 1e-3),  # _UNITS volume factors are per litre
    "area": (_dim(l=2), 1.0), "speed": (_dim(l=1, t=-1), 1.0),
    "time": (_dim(t=1), 1.0), "data": (_dim(d=1), 1.0),
    "energy": (_dim(m=1, l=2, t=-2), 1.0),
    "pressure": (_dim(m=1, l=-1, t=-2), 1.0),
}

# unit -> (dimension, factor to coherent SI).  Derived SI + common
# prefixed forms; everything in _UNITS is folded in below.
_DERIVED = {
    "A": (_dim(i=1), 1.0), "mA": (_dim(i=1), 1e-3),
    "uA": (_dim(i=1), 1e-6), "kA": (_dim(i=1), 1e3),
    "K": (_dim(th=1), 1.0), "mol": (_dim(n=1), 1.0),
    "mmol": (_dim(n=1), 1e-3), "umol": (_dim(n=1), 1e-6),
    "kmol": (_dim(n=1), 1e3), "cd": (_dim(j=1), 1.0),
    "Hz": (_dim(t=-1), 1.0), "kHz": (_dim(t=-1), 1e3),
    "MHz": (_dim(t=-1), 1e6), "GHz": (_dim(t=-1), 1e9),
    "N": (_dim(m=1, l=1, t=-2), 1.0), "kN": (_dim(m=1, l=1, t=-2), 1e3),
    "mN": (_dim(m=1, l=1, t=-2), 1e-3),
    "dyn": (_dim(m=1, l=1, t=-2), 1e-5),
    "lbf": (_dim(m=1, l=1, t=-2), 4.4482216152605),
    "W": (_dim(m=1, l=2, t=-3), 1.0), "kW": (_dim(m=1, l=2, t=-3), 1e3),
    "MW": (_dim(m=1, l=2, t=-3), 1e6), "mW": (_dim(m=1, l=2, t=-3), 1e-3),
    "hp": (_dim(m=1, l=2, t=-3), 745.6998715822702),
    "C": (_dim(t=1, i=1), 1.0),  # coulomb; degC stays temperature-only
    "V": (_dim(m=1, l=2, t=-3, i=-1), 1.0),
    "mV": (_dim(m=1, l=2, t=-3, i=-1), 1e-3),
    "kV": (_dim(m=1, l=2, t=-3, i=-1), 1e3),
    "ohm": (_dim(m=1, l=2, t=-3, i=-2), 1.0),
    "Ω": (_dim(m=1, l=2, t=-3, i=-2), 1.0),
    "F": (_dim(m=-1, l=-2, t=4, i=2), 1.0),
    "uF": (_dim(m=-1, l=-2, t=4, i=2), 1e-6),
    "H": (_dim(m=1, l=2, t=-2, i=-2), 1.0),
    "T": (_dim(m=1, t=-2, i=-1), 1.0),
    "Wb": (_dim(m=1, l=2, t=-2, i=-1), 1.0),
    "lm": (_dim(j=1), 1.0), "lx": (_dim(l=-2, j=1), 1.0),
    "Bq": (_dim(t=-1), 1.0), "Gy": (_dim(l=2, t=-2), 1.0),
    "Sv": (_dim(l=2, t=-2), 1.0), "kat": (_dim(t=-1, n=1), 1.0),
    "rad": (_dim(), 1.0), "sr": (_dim(), 1.0),
    "deg": (_dim(), math.pi / 180), "rev": (_dim(), 2 * math.pi),
    "rpm": (_dim(t=-1), 2 * math.pi / 60),
    "L": (_dim(l=3), 1e-3), "mL": (_dim(l=3), 1e-6),
    "g": (_dim(m=1), 1e-3),
}
# NOTE: bare "C"/"F" are coulomb/farad in compound expressions;
# temperature conversion keeps its own affine path in convert.

_DIMENSION_NAMES = {
    _dim(): "dimensionless", _dim(l=1): "length", _dim(m=1): "mass",
    _dim(t=1): "time", _dim(l=2): "area", _dim(l=3): "volume",
    _dim(l=1, t=-1): "speed", _dim(l=1, t=-2): "acceleration",
    _dim(m=1, l=1, t=-2): "force", _dim(m=1, l=2, t=-2): "energy",
    _dim(m=1, l=2, t=-3): "power", _dim(m=1, l=-1, t=-2): "pressure",
    _dim(t=-1): "frequency", _dim(m=1, l=1, t=-1): "momentum",
    _dim(m=1, l=2, t=-1): "angular momentum",
    _dim(i=1): "electric current", _dim(t=1, i=1): "electric charge",
    _dim(m=1, l=2, t=-3, i=-1): "electric potential",
    _dim(m=1, l=2, t=-3, i=-2): "electric resistance",
    _dim(th=1): "temperature", _dim(n=1): "amount of substance",
    _dim(d=1): "data", _dim(d=1, t=-1): "data rate",
    _dim(m=1, l=-3): "density", _dim(n=1, l=-3): "molar concentration",
}


def _unit_dimension(name):
    """(dimension, SI factor) for one unit token, or StatsError."""
    if name in _DERIVED:
        return _DERIVED[name]
    try:
        canon = _canonical_unit(name, "unit")
    except StatsError:
        raise StatsError(f"unknown unit in expression: {name!r}")
    cat = _UNIT_CATEGORY[canon]
    if cat == "temperature":
        if canon == "K":
            return _dim(th=1), 1.0
        raise StatsError(
            f"{canon} is affine and cannot compose in a unit "
            "expression; use K for temperature dimensions")
    dim, scale = _CATEGORY_DIM[cat]
    return dim, _UNITS[cat][canon] * scale


def _parse_unit_expr(text):
    """Parse 'kg*m/s^2', 'km/h', '(m/s)^2', 'N*m' -> (dim, si_factor).

    Grammar: expr := term (('*'|'/'|whitespace) term)*;
    term := factor (('^'|'**') int)?; factor := unit | '(' expr ')'.
    """
    if not isinstance(text, str) or not text.strip() or len(text) > 200:
        raise StatsError("unit expression must be a string <=200 chars")
    tokens, i, s = [], 0, text.strip()
    while i < len(s):
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "*/()":
            tokens.append(ch)
            i += 1
        elif ch == "^" or s.startswith("**", i):
            tokens.append("^")
            i += 2 if s.startswith("**", i) else 1
        elif ch in "+-" and tokens and tokens[-1] == "^":
            j = i + 1
            while j < len(s) and s[j].isdigit():
                j += 1
            tokens.append(s[i:j])
            i = j
        elif ch.isdigit() and tokens and tokens[-1] == "^":
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            tokens.append(s[i:j])
            i = j
        elif ch.isalpha() or ch in "µΩ°":
            j = i
            while j < len(s) and (s[j].isalnum() or s[j] in "_µΩ°"):
                j += 1
            tokens.append(s[i:j])
            i = j
        else:
            raise StatsError(
                f"invalid character {ch!r} in unit expression {text!r}")
    if not tokens or len(tokens) > 64:
        raise StatsError("unit expression is empty or too complex")
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def parse_expr():
        nonlocal pos
        dim, factor = parse_term()
        while True:
            tok = peek()
            if tok in ("*", "/"):
                pos += 1
                d2, f2 = parse_term()
                if tok == "*":
                    dim = tuple(x + y for x, y in zip(dim, d2))
                    factor *= f2
                else:
                    dim = tuple(x - y for x, y in zip(dim, d2))
                    factor /= f2
            elif tok is not None and tok not in (")", "^"):
                # whitespace juxtaposition means multiplication
                d2, f2 = parse_term()
                dim = tuple(x + y for x, y in zip(dim, d2))
                factor *= f2
            else:
                return dim, factor

    def parse_term():
        nonlocal pos
        dim, factor = parse_factor()
        if peek() == "^":
            pos += 1
            tok = peek()
            if tok is None or not tok.lstrip("+-").isdigit():
                raise StatsError("unit exponent must be an integer")
            pos += 1
            exp = int(tok)
            if not -12 <= exp <= 12:
                raise StatsError("unit exponent must be -12..12")
            dim = tuple(x * exp for x in dim)
            factor = factor ** exp
        return dim, factor

    def parse_factor():
        nonlocal pos
        tok = peek()
        if tok == "(":
            pos += 1
            dim, factor = parse_expr()
            if peek() != ")":
                raise StatsError("unbalanced '(' in unit expression")
            pos += 1
            return dim, factor
        if tok is None or tok in ("*", "/", ")", "^"):
            raise StatsError(f"malformed unit expression {text!r}")
        pos += 1
        # trailing digits are part of units like m2/cm3 handled by the
        # tokenizer; a bare number is never a unit
        if tok[0].isdigit():
            raise StatsError(f"{tok!r} is not a unit")
        return _unit_dimension(tok)

    dim, factor = parse_expr()
    if pos != len(tokens):
        raise StatsError(f"malformed unit expression {text!r}")
    if not math.isfinite(factor) or factor <= 0:
        raise StatsError("unit factor is not finite")
    return dim, factor


def _canonical_si(dim):
    num_parts, den_parts = [], []
    for sym, exp in zip(_DIM_SYMBOLS, dim):
        if exp > 0:
            num_parts.append(sym if exp == 1 else f"{sym}^{exp}")
        elif exp < 0:
            den_parts.append(sym if exp == -1 else f"{sym}^{-exp}")
    if not num_parts and not den_parts:
        return "1"
    out = "*".join(num_parts) if num_parts else "1"
    if den_parts:
        out += "/" + "*".join(den_parts)
    return out


def _dim_dict(dim):
    return {name: exp for name, exp in zip(_DIM_NAMES, dim) if exp}


def _dimension_op(unit_expr):
    dim, factor = _parse_unit_expr(unit_expr)
    name = _DIMENSION_NAMES.get(dim)
    out = {"result": _canonical_si(dim), "unit": unit_expr,
           "dimension": _dim_dict(dim), "dimension_name": name,
           "si_factor": factor, "canonical_si_unit": _canonical_si(dim)}
    label = f" ({name})" if name else ""
    return _out(out, f"{unit_expr} = {fmt(factor)} "
                     f"{_canonical_si(dim)}{label}")


def _dimensional_check(lhs, rhs):
    if lhs is None or rhs is None:
        raise StatsError("dimensional_check requires lhs and rhs")
    d_lhs, _ = _parse_unit_expr(lhs)
    d_rhs, _ = _parse_unit_expr(rhs)
    compatible = d_lhs == d_rhs
    out = {"result": compatible, "compatible": compatible,
           "lhs": lhs, "rhs": rhs,
           "lhs_dimension": _dim_dict(d_lhs),
           "rhs_dimension": _dim_dict(d_rhs),
           "lhs_canonical_si_unit": _canonical_si(d_lhs),
           "rhs_canonical_si_unit": _canonical_si(d_rhs),
           "dimension_name": _DIMENSION_NAMES.get(d_lhs)
           if compatible else None}
    verdict = "compatible" if compatible else "INCOMPATIBLE"
    return _out(out, f"{lhs} [{_canonical_si(d_lhs)}] vs "
                     f"{rhs} [{_canonical_si(d_rhs)}]: {verdict}")


def _quantity_arg(q, name):
    if not isinstance(q, dict) or "value" not in q or "unit" not in q:
        raise StatsError(
            f'{name} must be {{"value": number, "unit": "m/s"}}')
    value = num(q["value"], f"{name}.value")
    dim, factor = _parse_unit_expr(q["unit"])
    return value, q["unit"], dim, factor


def _quantity(operation, a, b, exponent, to_unit, digits, rounding):
    if operation not in ("add", "sub", "mul", "div", "pow", "sqrt",
                         "compare"):
        raise StatsError(
            "quantity operation must be add|sub|mul|div|pow|sqrt|compare")
    if a is None:
        raise StatsError("quantity requires a={value, unit}")
    va, ua, da, fa = _quantity_arg(a, "a")
    si_a = va * fa
    if operation in ("pow", "sqrt"):
        exp = 0.5 if operation == "sqrt" else num(exponent, "exponent")
        if exp == int(exp):
            exp = int(exp)
            dim = tuple(x * exp for x in da)
        else:
            if any(x * exp != int(x * exp) for x in da):
                raise StatsError(
                    "fractional power would give fractional dimensions")
            dim = tuple(int(x * exp) for x in da)
        if si_a < 0 and not float(exp).is_integer():
            raise StatsError("fractional power of a negative quantity")
        si_result = si_a ** exp
        expr = f"({fmt(va, digits, rounding)} {ua})^{fmt(exp, digits, rounding)}"
    else:
        if b is None:
            raise StatsError(f"quantity {operation} requires b={{value, unit}}")
        vb, ub, db, fb = _quantity_arg(b, "b")
        si_b = vb * fb
        if operation in ("add", "sub", "compare"):
            if da != db:
                raise StatsError(
                    f"dimension mismatch: {ua} is {_canonical_si(da)} "
                    f"but {ub} is {_canonical_si(db)}")
            dim = da
            if operation == "compare":
                rel = ("<" if si_a < si_b else
                       ">" if si_a > si_b else "=")
                out = {"result": rel, "a_si": si_a, "b_si": si_b,
                       "dimension": _dim_dict(dim),
                       "canonical_si_unit": _canonical_si(dim)}
                return _out(out, f"{fmt(va, digits, rounding)} {ua} {rel} "
                                 f"{fmt(vb, digits, rounding)} {ub}")
            si_result = si_a + si_b if operation == "add" else si_a - si_b
            sign = "+" if operation == "add" else "-"
            expr = (f"{fmt(va, digits, rounding)} {ua} {sign} "
                    f"{fmt(vb, digits, rounding)} {ub}")
        elif operation == "mul":
            dim = tuple(x + y for x, y in zip(da, db))
            si_result = si_a * si_b
            expr = (f"{fmt(va, digits, rounding)} {ua} * "
                    f"{fmt(vb, digits, rounding)} {ub}")
        else:  # div
            if si_b == 0:
                raise StatsError("division by a zero quantity")
            dim = tuple(x - y for x, y in zip(da, db))
            si_result = si_a / si_b
            expr = (f"{fmt(va, digits, rounding)} {ua} / "
                    f"{fmt(vb, digits, rounding)} {ub}")
    if not math.isfinite(si_result):
        raise StatsError("result is not finite")
    if to_unit is not None:
        d_to, f_to = _parse_unit_expr(to_unit)
        if d_to != dim:
            raise StatsError(
                f"cannot express {_canonical_si(dim)} in {to_unit} "
                f"({_canonical_si(d_to)})")
        result, unit_out = si_result / f_to, to_unit
    else:
        result, unit_out = si_result, _canonical_si(dim)
    out = {"result": result, "unit": unit_out, "si_value": si_result,
           "canonical_si_unit": _canonical_si(dim),
           "dimension": _dim_dict(dim),
           "dimension_name": _DIMENSION_NAMES.get(dim)}
    return _out(out, f"{expr} = {fmt(result, digits, rounding)} {unit_out}")
