#!/usr/bin/env python3
"""Known-value tests for dates.py.

Run from this directory: python3 -m unittest test_dates -v
(core.py lives in ../../stats-mcp until this module is integrated there.)
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import StatsError  # noqa: E402
from dates import dates  # noqa: E402


class DiffDates(unittest.TestCase):
    def test_leap_years(self):
        self.assertEqual(dates("diff", "2024-02-28", "2024-03-01")["days"], 2)
        self.assertEqual(dates("diff", "2023-02-28", "2023-03-01")["days"], 1)
        self.assertEqual(dates("diff", "1900-02-28", "1900-03-01")["days"], 1)
        self.assertEqual(dates("diff", "2000-02-28", "2000-03-01")["days"], 2)
        self.assertEqual(dates("diff", "2024-01-01", "2025-01-01")["days"], 366)

    def test_breakdown_and_weekdays(self):
        r = dates("diff", "2023-01-31", "2024-03-01")
        self.assertEqual(r["days"], 395)
        self.assertEqual((r["years"], r["months"], r["days_remainder"]), (1, 1, 1))
        self.assertEqual(r["formatted"], "395 days (1 year, 1 month, 1 day)")
        self.assertEqual((r["a_weekday"], r["b_weekday"]), ("Tuesday", "Friday"))

    def test_negative_and_same_day(self):
        r = dates("diff", "2024-03-01", "2023-01-31")
        self.assertEqual(r["days"], -395)
        self.assertEqual((r["years"], r["months"], r["days_remainder"]),
                         (-1, -1, -1))
        self.assertEqual(dates("diff", "2024-02-29", "2024-02-29")["formatted"],
                         "0 days (0 years, 0 months, 0 days)")

    def test_weeks_digits_rounding(self):
        r = dates("diff", "2024-01-01", "2024-01-11", digits=2)
        self.assertAlmostEqual(r["weeks"], 10 / 7)
        self.assertEqual(r["weeks_formatted"], "1.43")


class DiffDatetimes(unittest.TestCase):
    def test_naive(self):
        r = dates("diff", "2024-01-01T00:00:00", "2024-01-02T01:01:01")
        self.assertEqual(r["total_seconds"], 90061)
        self.assertEqual((r["days_remainder"], r["hours"], r["minutes"],
                          r["seconds_remainder"]), (1, 1, 1, 1))
        self.assertEqual(r["formatted"],
                         "90061 seconds (1 day, 1 hour, 1 minute, 1 second)")
        self.assertFalse(r["timezone_aware"])

    def test_offsets_are_absolute(self):
        # 12:00+02:00 is 10:00Z, so noon UTC is 2h later.
        r = dates("diff", "2024-01-01T12:00:00+02:00", "2024-01-01T12:00:00Z")
        self.assertEqual(r["total_seconds"], 7200)
        self.assertTrue(r["timezone_aware"])
        # Same instant, different offsets.
        r = dates("diff", "2024-01-01T05:30:00+05:30", "2024-01-01T00:00:00Z")
        self.assertEqual(r["total_seconds"], 0)

    def test_fractional_and_negative(self):
        r = dates("diff", "2024-01-01T00:00:01.500000", "2024-01-01T00:00:00")
        self.assertEqual(r["total_seconds"], -1.5)
        self.assertEqual(r["total_microseconds"], -1_500_000)
        self.assertEqual((r["seconds_remainder"], r["microseconds"]),
                         (-1, -500000))

    def test_mixing_is_an_error(self):
        with self.assertRaises(StatsError):
            dates("diff", "2024-01-01T00:00:00", "2024-01-01T00:00:00Z")
        with self.assertRaises(StatsError):
            dates("diff", "2024-01-01", "2024-01-02T00:00:00")


class Add(unittest.TestCase):
    def test_month_end_clamp(self):
        r = dates("add", "2024-01-31", months=1)
        self.assertEqual(r["result"], "2024-02-29")  # leap year
        self.assertTrue(r["clamped"])
        self.assertEqual(dates("add", "2023-01-31", months=1)["result"],
                         "2023-02-28")
        self.assertEqual(dates("add", "2024-03-31", months=-1)["result"],
                         "2024-02-29")
        r = dates("add", "2024-01-15", months=1)
        self.assertEqual((r["result"], r["clamped"]), ("2024-02-15", False))

    def test_leap_day_plus_years(self):
        self.assertEqual(dates("add", "2024-02-29", years=1)["result"],
                         "2025-02-28")
        self.assertEqual(dates("add", "2024-02-29", years=4)["result"],
                         "2028-02-29")

    def test_order_months_then_days(self):
        # Jan 30 +1mo clamps to Feb 29, then +1 day = Mar 1 (documented order).
        self.assertEqual(dates("add", "2024-01-30", months=1, days=1)["result"],
                         "2024-03-01")
        self.assertEqual(dates("add", "2024-01-01", weeks=2, days=1)["result"],
                         "2024-01-16")
        self.assertEqual(dates("add", "2024-12-31", days=1)["formatted"],
                         "2025-01-01 (Wednesday)")

    def test_datetime_offsets(self):
        r = dates("add", "2024-01-31T23:30:00+01:00", months=1, hours=2)
        self.assertEqual(r["result"], "2024-03-01T01:30:00+01:00")
        self.assertTrue(r["clamped"])
        # Fixed offset: no DST spring-forward, ever.
        r = dates("add", "2024-03-10T01:30:00-05:00", hours=2)
        self.assertEqual(r["result"], "2024-03-10T03:30:00-05:00")
        r = dates("add", "2024-01-01T00:00:00Z", minutes=-1, seconds=30)
        self.assertEqual(r["result"], "2023-12-31T23:59:30+00:00")

    def test_errors(self):
        with self.assertRaises(StatsError):  # time offset on a plain date
            dates("add", "2024-01-01", hours=1)
        with self.assertRaises(StatsError):  # non-integer offset
            dates("add", "2024-01-01", days=1.5)
        with self.assertRaises(StatsError):  # bool is not an integer here
            dates("add", "2024-01-01", days=True)
        with self.assertRaises(StatsError):  # out of representable range
            dates("add", "9999-12-31", days=1)


class BusinessDays(unittest.TestCase):
    def test_convention_excl_start_incl_end(self):
        # Mon Jan 1 -> Mon Jan 8, 2024: Tue,Wed,Thu,Fri,Mon = 5.
        r = dates("business_days", "2024-01-01", "2024-01-08")
        self.assertEqual(r["result"], 5)
        self.assertEqual(r["formatted"], "5 business days")
        self.assertEqual(dates("business_days", "2024-01-05", "2024-01-08")
                         ["result"], 1)  # Fri -> Mon
        self.assertEqual(dates("business_days", "2024-01-08", "2024-01-08")
                         ["result"], 0)
        self.assertEqual(dates("business_days", "2024-01-08", "2024-01-01")
                         ["result"], -5)

    def test_holidays(self):
        r = dates("business_days", "2024-01-01", "2024-01-08",
                  holidays=["2024-01-08"])
        self.assertEqual(r["result"], 4)
        self.assertEqual(r["holidays_applied"], ["2024-01-08"])
        # Weekend holiday is not double-subtracted; duplicates dedupe.
        r = dates("business_days", "2024-01-01", "2024-01-08",
                  holidays=["2024-01-06", "2024-01-06", "2024-01-07"])
        self.assertEqual(r["result"], 5)
        self.assertEqual(r["holidays_applied"], [])
        with self.assertRaises(StatsError):
            dates("business_days", "2024-01-01", "2024-01-08",
                  holidays=["2024-01-08T00:00:00"])

    def test_long_span_known_value(self):
        # 2024 is a leap year starting Monday: 262 weekdays in the year, so
        # (2023-12-31, 2024-12-31] contains all of them.
        self.assertEqual(dates("business_days", "2023-12-31", "2024-12-31")
                         ["result"], 262)

    def test_add_business_days(self):
        self.assertEqual(dates("add_business_days", "2024-01-05", amount=1)
                         ["result"], "2024-01-08")  # Fri -> Mon
        self.assertEqual(dates("add_business_days", "2024-01-05", amount=1,
                               holidays=["2024-01-08"])["result"],
                         "2024-01-09")
        self.assertEqual(dates("add_business_days", "2024-01-08", amount=-1)
                         ["result"], "2024-01-05")  # Mon -> Fri
        self.assertEqual(dates("add_business_days", "2024-01-01", amount=5)
                         ["result"], "2024-01-08")
        # Zero returns the start unchanged, even on a Saturday.
        self.assertEqual(dates("add_business_days", "2024-01-06", amount=0)
                         ["result"], "2024-01-06")
        # Round trip agrees with business_days from a business-day start.
        landed = dates("add_business_days", "2024-01-01", amount=20)["result"]
        self.assertEqual(landed, "2024-01-29")
        self.assertEqual(dates("business_days", "2024-01-01", landed)["result"],
                         20)
        with self.assertRaises(StatsError):
            dates("add_business_days", "2024-01-05")  # amount required


class Age(unittest.TestCase):
    def test_birthday_edge(self):
        r = dates("age", "2000-06-15", "2024-06-15")
        self.assertEqual((r["years"], r["months"], r["days"]), (24, 0, 0))
        self.assertEqual(r["days_until_next_birthday"], 0)
        r = dates("age", "2000-06-15", "2024-06-14")  # day before
        self.assertEqual((r["years"], r["months"], r["days"]), (23, 11, 30))
        self.assertEqual(r["next_birthday"], "2024-06-15")
        self.assertEqual(r["days_until_next_birthday"], 1)
        self.assertEqual(r["formatted"], "23 years, 11 months, 30 days")

    def test_total_days_and_leap_birthday(self):
        self.assertEqual(dates("age", "2000-01-01", "2001-01-01")["total_days"],
                         366)
        # Clamp convention: Feb 29 birthday reached Feb 28 in non-leap years.
        r = dates("age", "2000-02-29", "2023-02-28")
        self.assertEqual((r["years"], r["months"], r["days"]), (23, 0, 0))
        r = dates("age", "2000-02-29", "2023-02-27")
        self.assertEqual((r["years"], r["months"], r["days"]), (22, 11, 30))
        r = dates("age", "2000-02-29", "2024-02-29")
        self.assertEqual((r["years"], r["months"], r["days"]), (24, 0, 0))

    def test_month_end_birth(self):
        r = dates("age", "2023-01-31", "2023-02-28")
        self.assertEqual((r["years"], r["months"], r["days"]), (0, 1, 0))

    def test_errors(self):
        with self.assertRaises(StatsError):  # no clock: on-date is required
            dates("age", "2000-06-15")
        with self.assertRaises(StatsError):
            dates("age", "2000-06-15", "2000-06-14")
        with self.assertRaises(StatsError):
            dates("age", "2000-06-15T00:00:00", "2024-06-15")


class Weekday(unittest.TestCase):
    def test_known(self):
        r = dates("weekday", "2024-02-29")
        self.assertEqual((r["result"], r["iso_weekday"]), ("Thursday", 4))
        self.assertEqual(r["formatted"], "2024-02-29 is a Thursday")
        self.assertTrue(r["is_leap_year"])
        self.assertEqual(r["day_of_year"], 60)
        r = dates("weekday", "2026-12-26")
        self.assertEqual((r["result"], r["iso_weekday"], r["is_weekend"]),
                         ("Saturday", 6, True))
        self.assertEqual(dates("weekday", "2000-01-01")["result"], "Saturday")
        self.assertEqual(dates("weekday", "2024-01-01T23:00:00-05:00")
                         ["result"], "Monday")  # date as written, no conversion


class Duration(unittest.TestCase):
    def test_seconds_breakdown(self):
        r = dates("duration", seconds=90061)
        self.assertEqual(r["result"], 90061)
        self.assertEqual((r["days"], r["hours"], r["minutes"], r["seconds"]),
                         (1, 1, 1, 1))
        self.assertEqual(r["formatted"], "1 day, 1 hour, 1 minute, 1 second")
        self.assertEqual(dates("duration", amount=0)["formatted"], "0 seconds")
        r = dates("duration", seconds=-90061)
        self.assertEqual(r["formatted"], "-1 day, 1 hour, 1 minute, 1 second")
        self.assertEqual(r["days"], -1)

    def test_value_unit_to_seconds(self):
        self.assertEqual(dates("duration", amount=1.5, unit="hours")["result"],
                         5400)
        self.assertEqual(dates("duration", value=2, unit="weeks")["result"],
                         1209600)
        r = dates("duration", amount=1500, unit="ms")
        self.assertEqual(r["result"], 1.5)
        self.assertEqual((r["seconds"], r["milliseconds"]), (1, 500))
        self.assertEqual(dates("duration", amount=0.1, unit="seconds")
                         ["total_microseconds"], 100000)  # exact, not float dust

    def test_digits_rounding(self):
        # 90s = 0.025h: half_even -> 0.02, half_up -> 0.03.
        self.assertEqual(dates("duration", seconds=90, digits=2)
                         ["total_hours_formatted"], "0.02")
        self.assertEqual(dates("duration", seconds=90, digits=2,
                               rounding="half_up")["total_hours_formatted"],
                         "0.03")

    def test_errors(self):
        with self.assertRaises(StatsError):  # no fixed length
            dates("duration", amount=1, unit="months")
        with self.assertRaises(StatsError):
            dates("duration", amount=1, unit="fortnights")
        with self.assertRaises(StatsError):  # sub-microsecond
            dates("duration", seconds=0.0000001)
        with self.assertRaises(StatsError):
            dates("duration")
        with self.assertRaises(StatsError):
            dates("duration", amount=1, seconds=1)


class ParseFormat(unittest.TestCase):
    def test_parse_date(self):
        r = dates("parse", "2024-02-29")
        self.assertEqual((r["result"], r["kind"]), ("2024-02-29", "date"))
        self.assertEqual((r["year"], r["month"], r["day"]), (2024, 2, 29))
        self.assertEqual(r["formatted"], "2024-02-29")

    def test_parse_datetime_canonicalises(self):
        r = dates("parse", "2024-01-01T12:00Z")
        self.assertEqual(r["result"], "2024-01-01T12:00:00+00:00")
        self.assertEqual(r["utc_offset_seconds"], 0)
        r = dates("parse", "2024-01-01T12:00:00.5+05:30")
        self.assertEqual(r["microsecond"], 500000)
        self.assertEqual(r["utc_offset_seconds"], 19800)
        self.assertEqual(r["utc_offset"], "+0530")
        r = dates("parse", "2024-01-01T12:00:00")
        self.assertFalse(r["timezone_aware"])
        self.assertIsNone(r["utc_offset"])

    def test_strict_rejects(self):
        for bad in ("2024-02-30", "2023-02-29", "2024-2-03", "02/03/2024",
                    "20240203", "2024-01-01 12:00:00", "2024-01-01T25:00:00",
                    "2024-01-01T12:00:60", "2024-01-01T12:00:00.1234567",
                    "2024-01-01Z", "2024-01-01T12:00:00+24:00",
                    "2024-01-01T12:00:00+05:60", " 2024-01-01", "",
                    "2024-13-01", "0000-01-01"):
            with self.assertRaises(StatsError, msg=bad):
                dates("parse", bad)
        for bad in (20240229, None, ["2024-02-29"]):
            with self.assertRaises(StatsError, msg=repr(bad)):
                dates("parse", bad)

    def test_format(self):
        r = dates("format", "2024-02-29", format="%A %Y-%m-%d")
        self.assertEqual(r["formatted"], "Thursday 2024-02-29")
        self.assertEqual(r["result"], "2024-02-29")  # canonical ISO kept
        r = dates("format", "2024-01-01T13:05:09+02:00",
                  format="%Y-%m-%d %H:%M %z")
        self.assertEqual(r["formatted"], "2024-01-01 13:05 +0200")
        self.assertEqual(dates("format", "2024-02-29")["formatted"],
                         "2024-02-29")
        with self.assertRaises(StatsError):
            dates("format", "2024-02-29", format="%Q")
        with self.assertRaises(StatsError):  # time codes need a datetime
            dates("format", "2024-02-29", format="%H:%M")


class Contract(unittest.TestCase):
    def test_unknown_op_and_irrelevant_args(self):
        with self.assertRaises(StatsError):
            dates("tomorrow", "2024-01-01")
        with self.assertRaises(StatsError):  # never silently ignored
            dates("diff", "2024-01-01", "2024-01-02", days=5)
        with self.assertRaises(StatsError):
            dates("weekday", "2024-01-01", holidays=["2024-01-01"])
        with self.assertRaises(StatsError):
            dates("parse", "2024-01-01", format="%Y")

    def test_digits_rounding_validated_everywhere(self):
        with self.assertRaises(StatsError):
            dates("weekday", "2024-01-01", digits=99)
        with self.assertRaises(StatsError):
            dates("weekday", "2024-01-01", rounding="bankers-ish")

    def test_json_serialisable_with_formatted(self):
        calls = [
            dates("diff", "2024-01-01", "2024-03-01"),
            dates("diff", "2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z"),
            dates("add", "2024-01-31", months=1),
            dates("business_days", "2024-01-01", "2024-01-08",
                  holidays=["2024-01-08"]),
            dates("add_business_days", "2024-01-05", amount=3),
            dates("age", "2000-02-29", "2024-02-29"),
            dates("weekday", "2024-02-29"),
            dates("duration", amount=1.5, unit="hours"),
            dates("parse", "2024-01-01T12:00:00+02:00"),
            dates("format", "2024-02-29", format="%A"),
        ]
        for r in calls:
            self.assertIsInstance(r["formatted"], str)
            json.dumps(r)  # must not raise


if __name__ == "__main__":
    unittest.main()
