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
          digits=None, rounding="half_even"):
    """Convert between units, or list what is supported.

    op="convert": value, from_unit, to_unit -> result in to_unit.
    op="list_units": optional category filter -> units per category.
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
    if op != "convert":
        raise StatsError("units op must be convert|list_units")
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
