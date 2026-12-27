#!/usr/bin/env python3
"""Deterministic date/datetime arithmetic. Stdlib only, no clock/RNG/network.

One tool function, `dates(op, ...)`, following core.py conventions: invalid
input raises StatsError (fail loud, never guess), every result is
JSON-serialisable and carries a `formatted` string to copy verbatim, and
`digits`/`rounding` apply once, at formatting, to the fractional conversion
fields (`*_formatted`); exact integer/ISO results are never rounded.

Strict ISO input (anything else is an error, including surrounding
whitespace, slash dates, single-digit fields, and a space separator):

- date:     ``YYYY-MM-DD``                    e.g. ``2024-02-29``
- datetime: ``YYYY-MM-DDTHH:MM[:SS[.ffffff]]`` with an optional fixed offset
  ``Z`` or ``+HH:MM`` / ``-HH:MM``            e.g. ``2024-01-01T12:00:00+02:00``

Named time zones (``Europe/London``) and DST rules are NOT supported: offsets
are fixed, so aware arithmetic never springs forward or falls back. Mixing a
naive datetime with an aware one, or a date with a datetime, is an error
rather than a silent coercion. There is no "today"/"now": every reference
date is supplied by the caller.

Conventions, pinned by tests:

- ``diff`` is signed ``b - a``. Date breakdowns are calendar years/months/days
  (components carry the sign); datetime breakdowns are exact
  days/hours/minutes/seconds/microseconds from total microseconds.
- ``add`` applies years+months first (clamping to month end: Jan 31 + 1 month
  = Feb 29 in a leap year, Feb 28 otherwise; Feb 29 + 1 year = Feb 28), then
  weeks/days, then hours/minutes/seconds. Time-of-day offsets on a plain date
  are an error. ``clamped`` reports whether month-end clamping occurred.
- ``business_days`` counts Mon-Fri days in ``(a, b]``: start excluded, end
  included, so Fri->Mon = 1 and a same-day range = 0. Reversed ranges are the
  negative of the forward count. Holidays falling on a weekend are not
  double-subtracted.
- ``add_business_days`` steps one calendar day at a time in the sign
  direction, landing only on business days; amount 0 returns the start date
  unchanged, even on a weekend/holiday (no implicit roll).
- ``age`` uses the same clamp convention: a Feb 29 birthday is reached on
  Feb 28 in non-leap years, and Jan 31 + 1 month of age completes on Feb
  28/29. (Legal observance varies by jurisdiction; this is the documented
  arithmetic convention, consistent with ``add``.)
- ``duration`` months/years are rejected: they have no fixed length in
  seconds. Durations must resolve to whole microseconds.
"""
import calendar
import re
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction

from core import ROUNDING, StatsError, fmt, num

OPS = ("diff", "add", "business_days", "add_business_days", "age",
       "weekday", "duration", "parse", "format")

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DT_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2})"
    r"(?::(\d{2})(?:\.(\d{1,6}))?)?"
    r"(Z|[+-]\d{2}:\d{2})?")
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
             "Saturday", "Sunday")
_MAX_HOLIDAYS = 10_000
_MAX_OFFSET = 10_000_000          # per add-offset component
_MAX_BUSINESS_STEP = 100_000      # ~383 years of business days
_MAX_DURATION_US = 10 ** 18       # ~31,700 years, exact in int arithmetic
_UNIT_SECONDS = {
    "microsecond": Fraction(1, 10 ** 6), "microseconds": Fraction(1, 10 ** 6),
    "us": Fraction(1, 10 ** 6), "µs": Fraction(1, 10 ** 6),
    "millisecond": Fraction(1, 1000), "milliseconds": Fraction(1, 1000),
    "ms": Fraction(1, 1000),
    "second": Fraction(1), "seconds": Fraction(1), "s": Fraction(1),
    "minute": Fraction(60), "minutes": Fraction(60), "m": Fraction(60),
    "hour": Fraction(3600), "hours": Fraction(3600), "h": Fraction(3600),
    "day": Fraction(86400), "days": Fraction(86400), "d": Fraction(86400),
    "week": Fraction(604800), "weeks": Fraction(604800), "w": Fraction(604800),
}
_STRFTIME_CODES = set("YmdHMSfzZjUWVGuwaAbBpI%")


# ------------------------------------------------------------------ parsing
def _parse(value, name):
    """Strict ISO -> (date|datetime, kind). kind is 'date' or 'datetime'."""
    if not isinstance(value, str) or not value or len(value) > 40 \
            or value != value.strip():
        raise StatsError(
            f"{name} must be a strict ISO date (YYYY-MM-DD) or datetime "
            f"(YYYY-MM-DDTHH:MM[:SS[.ffffff]][Z|+HH:MM]) string")
    if _DATE_RE.fullmatch(value):
        try:
            return date.fromisoformat(value), "date"
        except ValueError as e:
            raise StatsError(f"{name} is not a real calendar date: {value} ({e})")
    m = _DT_RE.fullmatch(value)
    if not m:
        raise StatsError(
            f"{name} must be strict ISO YYYY-MM-DD or "
            f"YYYY-MM-DDTHH:MM[:SS[.ffffff]][Z|+HH:MM], got {value!r}")
    dpart, hh, mm, ss, frac, offset = m.groups()
    try:
        d = date.fromisoformat(dpart)
    except ValueError as e:
        raise StatsError(f"{name} is not a real calendar date: {value} ({e})")
    micro = int(frac.ljust(6, "0")) if frac else 0
    tz = None
    if offset:
        if offset == "Z":
            tz = timedelta(0)
        else:
            sign = 1 if offset[0] == "+" else -1
            oh, om = int(offset[1:3]), int(offset[4:6])
            if om > 59:
                raise StatsError(f"{name} has an invalid UTC offset: {offset}")
            tz = sign * timedelta(hours=oh, minutes=om)
            if abs(tz) >= timedelta(hours=24):
                raise StatsError(f"{name} UTC offset must be < 24h: {offset}")
    try:
        return datetime(d.year, d.month, d.day, int(hh), int(mm),
                        int(ss or 0), micro,
                        tzinfo=timezone(tz) if tz is not None else None), \
            "datetime"
    except ValueError as e:
        raise StatsError(f"{name} is not a real datetime: {value} ({e})")


def _parse_date(value, name):
    v, kind = _parse(value, name)
    if kind != "date":
        raise StatsError(f"{name} must be a date (YYYY-MM-DD), not a datetime")
    return v


def _require(value, name):
    if value is None:
        raise StatsError(f"{name} is required")
    return value


def _int(value, name, bound=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or value != int(value):
        raise StatsError(f"{name} must be an integer")
    v = int(value)
    if bound is not None and abs(v) > bound:
        raise StatsError(f"{name} must be within +/-{bound}")
    return v


def _holidays(holidays):
    if holidays is None:
        return set()
    if not isinstance(holidays, list) or len(holidays) > _MAX_HOLIDAYS:
        raise StatsError(f"holidays must be a list of <= {_MAX_HOLIDAYS} dates")
    return {_parse_date(h, f"holidays[{i}]") for i, h in enumerate(holidays)}


def _plural(n, word):
    return f"{n} {word}" if abs(n) == 1 else f"{n} {word}s"


def _ymd_text(years, months, days):
    return ", ".join((_plural(years, "year"), _plural(months, "month"),
                      _plural(days, "day")))


def _is_leap(year):
    return calendar.isleap(year)


def _date_fields(d):
    iso = d.isocalendar()
    return {"weekday": _WEEKDAYS[d.weekday()], "iso_weekday": d.isoweekday(),
            "is_weekend": d.weekday() >= 5, "day_of_year": d.timetuple().tm_yday,
            "iso_year": iso[0], "iso_week": iso[1], "is_leap_year": _is_leap(d.year)}


# ------------------------------------------------------------ calendar math
def _add_months(d, months):
    """date/datetime + months, day clamped to month end. -> (value, clamped)"""
    total = (d.year * 12 + (d.month - 1)) + months
    year, month = divmod(total, 12)
    month += 1
    if not 1 <= year <= 9999:
        raise StatsError("result year out of range 1..9999")
    last = calendar.monthrange(year, month)[1]
    clamped = d.day > last
    return d.replace(year=year, month=month, day=min(d.day, last)), clamped


def _breakdown_ymd(start, end):
    """Calendar (years, months, days) from start to end; requires start<=end.

    Defined so start + years/months (clamped) + days == end, with months in
    0..11. This is the age/diff breakdown convention.
    """
    years = end.year - start.year
    anchor, _ = _add_months(start, years * 12)
    if anchor > end:
        years -= 1
        anchor, _ = _add_months(start, years * 12)
    months = 0
    while months < 11:
        nxt, _ = _add_months(anchor, months + 1)
        if nxt > end:
            break
        months += 1
    anchor, _ = _add_months(anchor, months)
    return years, months, (end - anchor).days


def _is_business(d, holidays):
    return d.weekday() < 5 and d not in holidays


def _business_count(a, b, holidays):
    """Business days in (a, b]; requires a <= b. -> (count, applied_holidays)"""
    n = (b - a).days
    weeks, rem = divmod(n, 7)
    count = weeks * 5
    d = a + timedelta(days=weeks * 7)
    for _ in range(rem):
        d += timedelta(days=1)
        if d.weekday() < 5:
            count += 1
    applied = sorted(h for h in holidays if a < h <= b and h.weekday() < 5)
    return count - len(applied), applied


# ---------------------------------------------------------------------- ops
def _diff(a, b, digits, rounding):
    va, ka = _parse(_require(a, "a"), "a")
    vb, kb = _parse(_require(b, "b"), "b")
    if ka != kb:
        raise StatsError("a and b must both be dates or both be datetimes; "
                         "mixing a date with a datetime is not coerced")
    if ka == "date":
        days = (vb - va).days
        if days >= 0:
            y, m, d = _breakdown_ymd(va, vb)
        else:
            y, m, d = (-v for v in _breakdown_ymd(vb, va))
        out = {"result": days, "days": days, "absolute_days": abs(days),
               "weeks": days / 7, "years": y, "months": m, "days_remainder": d,
               "a": va.isoformat(), "b": vb.isoformat(),
               "a_weekday": _WEEKDAYS[va.weekday()],
               "b_weekday": _WEEKDAYS[vb.weekday()],
               "weeks_formatted": fmt(days / 7, digits, rounding)}
        out["formatted"] = f"{_plural(days, 'day')} ({_ymd_text(y, m, d)})"
        return out
    aware_a, aware_b = va.tzinfo is not None, vb.tzinfo is not None
    if aware_a != aware_b:
        raise StatsError("cannot diff a naive datetime with a timezone-aware "
                         "one; give both an offset or neither")
    delta = vb - va  # aware: absolute difference across fixed offsets
    total_us = (delta.days * 86400 + delta.seconds) * 10 ** 6 \
        + delta.microseconds
    sign = -1 if total_us < 0 else 1
    rest = abs(total_us)
    bd = {}
    for key, size in (("days", 86400 * 10 ** 6), ("hours", 3600 * 10 ** 6),
                      ("minutes", 60 * 10 ** 6), ("seconds", 10 ** 6),
                      ("microseconds", 1)):
        bd[key], rest = divmod(rest, size)
        bd[key] *= sign
    total_seconds = total_us / 10 ** 6
    if total_us % 10 ** 6 == 0:
        total_seconds = total_us // 10 ** 6
    parts = [_plural(abs(bd[k]), k[:-1]) for k in
             ("days", "hours", "minutes", "seconds", "microseconds") if bd[k]]
    breakdown = (("-" if sign < 0 else "") + ", ".join(parts)) if parts \
        else "0 seconds"
    out = {"result": total_seconds, "total_seconds": total_seconds,
           "total_microseconds": total_us,
           "total_minutes": total_us / (60 * 10 ** 6),
           "total_hours": total_us / (3600 * 10 ** 6),
           "total_days": total_us / (86400 * 10 ** 6),
           **{f"{k}_remainder" if k in ("days", "seconds") else k: v
              for k, v in bd.items()},
           "a": va.isoformat(), "b": vb.isoformat(),
           "a_weekday": _WEEKDAYS[va.weekday()],
           "b_weekday": _WEEKDAYS[vb.weekday()],
           "timezone_aware": aware_a,
           "total_hours_formatted": fmt(total_us / (3600 * 10 ** 6),
                                        digits, rounding),
           "total_days_formatted": fmt(total_us / (86400 * 10 ** 6),
                                       digits, rounding)}
    secs_text = str(total_seconds) if digits is None \
        and isinstance(total_seconds, int) \
        else fmt(total_seconds, digits, rounding)
    out["formatted"] = f"{secs_text} seconds ({breakdown})"
    return out


def _add(a, offsets):
    v, kind = _parse(_require(a, "a"), "a")
    if kind == "date" and any(offsets[k] for k in ("hours", "minutes", "seconds")):
        raise StatsError("hours/minutes/seconds offsets require a datetime, "
                         "not a plain date")
    try:
        result, clamped = _add_months(
            v, offsets["years"] * 12 + offsets["months"])
        result = result + timedelta(
            weeks=offsets["weeks"], days=offsets["days"],
            hours=offsets["hours"], minutes=offsets["minutes"],
            seconds=offsets["seconds"])
    except (OverflowError, ValueError) as e:
        raise StatsError(f"result out of representable range: {e}")
    out = {"result": result.isoformat(), "kind": kind, "input": v.isoformat(),
           "offsets": offsets, "clamped": clamped,
           **_date_fields(result.date() if kind == "datetime" else result)}
    out["formatted"] = f"{result.isoformat()} ({out['weekday']})"
    return out


def _business_days(a, b, holidays):
    va = _parse_date(_require(a, "a"), "a")
    vb = _parse_date(_require(b, "b"), "b")
    hol = _holidays(holidays)
    if vb >= va:
        count, applied = _business_count(va, vb, hol)
    else:
        count, applied = _business_count(vb, va, hol)
        count = -count
    out = {"result": count, "business_days": count,
           "calendar_days": (vb - va).days,
           "a": va.isoformat(), "b": vb.isoformat(),
           "convention": "business days in (a, b]: start excluded, end included",
           "holidays_applied": [h.isoformat() for h in applied]}
    out["formatted"] = _plural(count, "business day")
    return out


def _add_business_days(a, amount, holidays):
    va = _parse_date(_require(a, "a"), "a")
    n = _int(_require(amount, "amount"), "amount", _MAX_BUSINESS_STEP)
    hol = _holidays(holidays)
    step = timedelta(days=1 if n > 0 else -1)
    result, remaining = va, abs(n)
    try:
        while remaining:
            result += step
            if _is_business(result, hol):
                remaining -= 1
    except OverflowError as e:
        raise StatsError(f"result out of representable range: {e}")
    out = {"result": result.isoformat(), "input": va.isoformat(),
           "amount": n, **_date_fields(result)}
    out["formatted"] = f"{result.isoformat()} ({out['weekday']})"
    return out


def _age(a, b):
    birth = _parse_date(_require(a, "a (birthdate)"), "a (birthdate)")
    on = _parse_date(_require(b, "b (on date)"), "b (on date)")
    if on < birth:
        raise StatsError("on date (b) is before birthdate (a)")
    y, m, d = _breakdown_ymd(birth, on)
    # Next anniversary on/after `on`, under the same clamp convention.
    nxt, _ = _add_months(birth, y * 12)
    if nxt < on:
        nxt, _ = _add_months(birth, (y + 1) * 12)
    out = {"result": y, "years": y, "months": m, "days": d,
           "total_days": (on - birth).days,
           "birthdate": birth.isoformat(), "on": on.isoformat(),
           "next_birthday": nxt.isoformat(),
           "days_until_next_birthday": (nxt - on).days}
    out["formatted"] = _ymd_text(y, m, d)
    return out


def _weekday(a):
    v, kind = _parse(_require(a, "a"), "a")
    d = v.date() if kind == "datetime" else v
    out = {"result": _WEEKDAYS[d.weekday()], "date": d.isoformat(),
           "input": v.isoformat(), "kind": kind, **_date_fields(d)}
    out["formatted"] = f"{d.isoformat()} is a {out['result']}"
    return out


def _duration(amount, value, unit, seconds, digits, rounding):
    if amount is not None and value is not None:
        raise StatsError("give amount or value, not both")
    amount = value if amount is None else amount
    if amount is not None and seconds is not None:
        raise StatsError("give amount/unit or seconds, not both")
    if amount is None and seconds is None:
        raise StatsError("duration requires amount (with optional unit) "
                         "or seconds")
    if seconds is not None and unit is not None:
        raise StatsError("unit applies to amount, not seconds")
    if unit is not None:
        if not isinstance(unit, str) or unit.lower() not in _UNIT_SECONDS:
            raise StatsError(
                f"unit must be one of {sorted(_UNIT_SECONDS)}; months/years "
                "have no fixed length in seconds")
        factor = _UNIT_SECONDS[unit.lower()]
        raw = Fraction(str(num(amount, "amount"))) * factor
        input_desc = {"amount": amount, "unit": unit.lower()}
    else:
        raw = Fraction(str(num(amount if amount is not None else seconds,
                               "seconds")))
        input_desc = {"amount": amount if amount is not None else seconds,
                      "unit": "seconds"}
    total_us_frac = raw * 10 ** 6
    if total_us_frac.denominator != 1:
        raise StatsError("duration must resolve to whole microseconds")
    total_us = int(total_us_frac)
    if abs(total_us) > _MAX_DURATION_US:
        raise StatsError("duration magnitude too large")
    sign = -1 if total_us < 0 else 1
    rest = abs(total_us)
    bd = {}
    for key, size in (("days", 86400 * 10 ** 6), ("hours", 3600 * 10 ** 6),
                      ("minutes", 60 * 10 ** 6), ("seconds", 10 ** 6),
                      ("milliseconds", 1000), ("microseconds", 1)):
        bd[key], rest = divmod(rest, size)
        bd[key] *= sign
    total_seconds = total_us // 10 ** 6 if total_us % 10 ** 6 == 0 \
        else total_us / 10 ** 6
    parts = [_plural(abs(bd[k]), k[:-1]) for k in bd if bd[k]]
    text = (("-" if sign < 0 else "") + ", ".join(parts)) if parts \
        else "0 seconds"
    out = {"result": total_seconds, "total_seconds": total_seconds,
           "total_microseconds": total_us,
           "total_minutes": total_us / (60 * 10 ** 6),
           "total_hours": total_us / (3600 * 10 ** 6),
           "total_days": total_us / (86400 * 10 ** 6),
           **bd, **input_desc,
           "total_hours_formatted": fmt(total_us / (3600 * 10 ** 6),
                                        digits, rounding),
           "total_days_formatted": fmt(total_us / (86400 * 10 ** 6),
                                       digits, rounding),
           "formatted": text}
    return out


def _parse_op(a, format_str):
    v, kind = _parse(_require(a, "a"), "a")
    d = v.date() if kind == "datetime" else v
    out = {"result": v.isoformat(), "kind": kind, "input": a,
           "year": v.year, "month": v.month, "day": v.day,
           **_date_fields(d)}
    if kind == "datetime":
        offset = v.utcoffset()
        out.update({"hour": v.hour, "minute": v.minute, "second": v.second,
                    "microsecond": v.microsecond,
                    "timezone_aware": offset is not None,
                    "utc_offset_seconds": (int(offset.total_seconds())
                                           if offset is not None else None),
                    "utc_offset": (v.strftime("%z") if offset is not None
                                   else None)})
    if format_str is None:
        out["formatted"] = v.isoformat()
        return out
    if not isinstance(format_str, str) or not format_str \
            or len(format_str) > 200:
        raise StatsError("format must be a non-empty strftime string <=200 chars")
    codes = re.findall(r"%(.)", format_str, flags=re.DOTALL)
    if format_str.endswith("%") or any(c not in _STRFTIME_CODES for c in codes):
        raise StatsError(f"format uses unsupported strftime codes; allowed: "
                         f"{''.join(sorted(_STRFTIME_CODES))} (each %-prefixed)")
    if kind == "date" and any(c in "HMSfzZpI" for c in codes):
        raise StatsError("time/offset format codes require a datetime input")
    out["format"] = format_str
    out["formatted"] = v.strftime(format_str)
    return out


# ------------------------------------------------------------------- entry
def dates(op, a=None, b=None, amount=None, value=None, unit=None,
          years=None, months=None, weeks=None, days=None,
          hours=None, minutes=None, seconds=None,
          holidays=None, format=None, digits=None, rounding="half_even"):
    """Date/datetime tool. See module docstring for conventions.

    Ops: diff(a, b) | add(a, years/months/weeks/days/hours/minutes/seconds)
    | business_days(a, b, holidays) | add_business_days(a, amount, holidays)
    | age(a=birthdate, b=on) | weekday(a) | duration(amount, unit) or
    duration(seconds) | parse(a) | format(a, format=strftime).
    Arguments irrelevant to the op are errors, never silently ignored.
    """
    if op not in OPS:
        raise StatsError(f"op must be one of {list(OPS)}")
    if isinstance(digits, bool):
        raise StatsError("digits must be an integer 0..15")
    if rounding not in ROUNDING:  # core fmt only checks this when digits set
        raise StatsError(f"rounding must be one of {sorted(ROUNDING)}")
    fmt(0, digits, rounding)  # validate digits for every op
    offsets = {"years": years, "months": months, "weeks": weeks, "days": days,
               "hours": hours, "minutes": minutes, "seconds": seconds}
    given = {k: v for k, v in
             {"b": b, "amount": amount, "value": value, "unit": unit,
              "holidays": holidays, "format": format, **offsets}.items()
             if v is not None}

    def only(*allowed):
        extra = sorted(set(given) - set(allowed))
        if extra:
            raise StatsError(f"{op} does not take: {', '.join(extra)}")

    if op == "diff":
        only("b")
        return _diff(a, b, digits, rounding)
    if op == "add":
        only(*offsets)
        return _add(a, {k: _int(v, k, _MAX_OFFSET) if v is not None else 0
                        for k, v in offsets.items()})
    if op == "business_days":
        only("b", "holidays")
        return _business_days(a, b, holidays)
    if op == "add_business_days":
        only("amount", "holidays")
        return _add_business_days(a, amount, holidays)
    if op == "age":
        only("b")
        return _age(a, b)
    if op == "weekday":
        only()
        return _weekday(a)
    if op == "duration":
        only("amount", "value", "unit", "seconds")
        return _duration(amount, value, unit, seconds, digits, rounding)
    if op == "parse":
        only()
        return _parse_op(a, None)
    only("format")  # format
    return _parse_op(a, format)
