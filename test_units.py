#!/usr/bin/env python3
"""Known-value tests. Run: python3 -m unittest test_units -v"""
import json
import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from units import StatsError, currency, units  # noqa: E402


def conv(v, a, b, **kw):
    return units("convert", value=v, from_unit=a, to_unit=b, **kw)


class UnitsConvert(unittest.TestCase):
    def test_length_mass_volume_area(self):
        self.assertAlmostEqual(conv(1, "mi", "km")["result"], 1.609344)
        self.assertAlmostEqual(conv(1, "mile", "kilometer")["result"],
                               1.609344)
        self.assertAlmostEqual(conv(12, "in", "ft")["result"], 1.0)
        self.assertAlmostEqual(conv(1, "lb", "kg")["result"], 0.45359237)
        self.assertAlmostEqual(conv(1, "gal_us", "L")["result"], 3.785411784)
        self.assertAlmostEqual(conv(1, "acre", "m2")["result"], 4046.8564224)
        self.assertAlmostEqual(conv(1, "ha", "acre")["result"], 2.4710538,
                               places=6)

    def test_speed_time_energy_pressure(self):
        self.assertAlmostEqual(conv(60, "mph", "km/h")["result"], 96.56064)
        self.assertAlmostEqual(conv(1, "knot", "km/h")["result"], 1.852)
        self.assertAlmostEqual(conv(1, "year", "day")["result"], 365.25)
        self.assertAlmostEqual(conv(2, "h", "min")["result"], 120.0)
        self.assertAlmostEqual(conv(1, "kWh", "MJ")["result"], 3.6)
        self.assertAlmostEqual(conv(1, "kcal", "kJ")["result"], 4.184)
        self.assertAlmostEqual(conv(1, "atm", "kPa")["result"], 101.325)
        self.assertAlmostEqual(conv(1, "psi", "kPa")["result"], 6.894757,
                               places=6)

    def test_data_decimal_vs_binary(self):
        self.assertEqual(conv(1, "GiB", "byte")["result"], 1073741824)
        self.assertEqual(conv(1, "GB", "byte")["result"], 1e9)
        self.assertAlmostEqual(conv(1, "GiB", "GB")["result"], 1.073741824)
        self.assertEqual(conv(1, "KiB", "byte")["result"], 1024)
        self.assertEqual(conv(8, "bit", "byte")["result"], 1.0)

    def test_temperature_affine(self):
        self.assertAlmostEqual(conv(32, "F", "C")["result"], 0.0)
        self.assertAlmostEqual(conv(212, "fahrenheit", "celsius")["result"],
                               100.0)
        self.assertAlmostEqual(conv(-40, "F", "C")["result"], -40.0)
        self.assertAlmostEqual(conv(0, "C", "K")["result"], 273.15)
        self.assertAlmostEqual(conv(0, "K", "F")["result"], -459.67)
        self.assertAlmostEqual(conv(98.6, "°F", "°C")["result"], 37.0)
        with self.assertRaises(StatsError):
            conv(-500, "F", "C")  # below absolute zero
        with self.assertRaises(StatsError):
            conv(-1, "K", "C")

    def test_formatted_digits_rounding(self):
        r = conv(1, "mi", "km", digits=2)
        self.assertEqual(r["formatted"], "1.00 mi = 1.61 km")
        r = conv(2.5, "m", "cm", digits=0, rounding="half_up")
        self.assertEqual(r["formatted"], "3 m = 250 cm")
        with self.assertRaises(StatsError):
            conv(1, "m", "cm", digits=99)
        with self.assertRaises(StatsError):
            conv(1, "m", "cm", rounding="bankers-ish")

    def test_errors_fail_loud(self):
        with self.assertRaises(StatsError):
            conv(1, "m", "kg")          # cross-category
        with self.assertRaises(StatsError):
            conv(1, "furlong", "m")     # unknown unit
        with self.assertRaises(StatsError):
            conv("one", "m", "cm")      # non-numeric value
        with self.assertRaises(StatsError):
            units("teleport", value=1, from_unit="m", to_unit="cm")

    def test_list_units(self):
        r = units("list_units", category="data")
        self.assertIn("GiB", r["result"]["data"])
        self.assertIn("GB", r["result"]["data"])
        all_cats = units("list_units")["result"]
        self.assertEqual(sorted(all_cats),
                         ["area", "data", "energy", "length", "mass",
                          "pressure", "speed", "temperature", "time",
                          "volume"])
        with self.assertRaises(StatsError):
            units("list_units", category="currency")


class CurrencyConvertFormat(unittest.TestCase):
    def test_convert_caller_rate_echoed(self):
        r = currency("convert", amount=100, from_code="usd", to_code="EUR",
                     rate=0.92, as_of="2026-12-26", source="caller quote")
        self.assertEqual(r["result"], 92.0)
        self.assertEqual(r["exact"], "92.00")
        self.assertEqual(r["formatted"], "€92.00 EUR")
        self.assertEqual((r["as_of"], r["source"]),
                         ("2026-12-26", "caller quote"))
        self.assertEqual((r["from_code"], r["to_code"]), ("USD", "EUR"))

    def test_convert_never_fetches(self):
        with self.assertRaises(StatsError):  # no rate -> no conversion
            currency("convert", amount=100, from_code="USD", to_code="EUR")
        with self.assertRaises(StatsError):
            currency("convert", amount=100, from_code="USD", to_code="EUR",
                     rate=0)
        with self.assertRaises(StatsError):
            currency("convert", amount=100, from_code="US", to_code="EUR",
                     rate=0.92)

    def test_format(self):
        self.assertEqual(currency("format", amount=1234.5, code="USD")
                         ["formatted"], "$1,234.50 USD")
        self.assertEqual(currency("format", amount=-1234.5, code="GBP")
                         ["formatted"], "-£1,234.50 GBP")
        self.assertEqual(currency("format", amount=1234.6, code="JPY")
                         ["formatted"], "¥1,235 JPY")  # 0 minor digits
        r = currency("format", amount=10, code="XYZ")  # well-formed, no symbol
        self.assertEqual(r["formatted"], "10.00 XYZ")
        self.assertIsNone(r["symbol"])
        with self.assertRaises(StatsError):
            currency("format", amount=10, code="USDD")


class CurrencySplit(unittest.TestCase):
    def test_remainder_sums_exactly(self):
        r = currency("split", total=10, people=3)
        self.assertEqual(r["per_person_exact"], ["3.34", "3.33", "3.33"])
        self.assertEqual(sum(r["shares_cents"]), 1000)
        self.assertEqual(sum(Decimal(s) for s in r["per_person_exact"]),
                         Decimal(r["grand_total_exact"]))

    def test_tip_and_tax_on_subtotal(self):
        r = currency("split", total=100, people=3, tip_percent=15,
                     tax_percent=8.5)
        self.assertEqual(r["grand_total_exact"], "123.50")
        self.assertEqual(r["per_person_exact"], ["41.17", "41.17", "41.16"])
        self.assertEqual(sum(r["shares_cents"]), 12350)
        self.assertAlmostEqual(r["tip_amount"], 15.0)
        self.assertAlmostEqual(r["tax_amount"], 8.5)

    def test_exact_decimal_inputs(self):
        # 0.1-style float traps must not leak into the cent distribution.
        r = currency("split", total="19.99", people=2, tip_percent="20")
        self.assertEqual(r["grand_total_exact"], "23.99")  # 19.99*1.2=23.988
        self.assertEqual(r["per_person_exact"], ["12.00", "11.99"])
        self.assertEqual(sum(r["shares_cents"]), 2399)

    def test_split_errors(self):
        for kw in ({"total": 10, "people": 0}, {"total": -5, "people": 2},
                   {"total": 10, "people": 2, "tip_percent": -1},
                   {"total": 10, "people": 2.5}):
            with self.assertRaises(StatsError, msg=str(kw)):
                currency("split", **kw)


class Finance(unittest.TestCase):
    def test_compound_known(self):
        r = currency("compound", principal=1000, annual_rate_percent=10,
                     years=2, compounds_per_year=1)
        self.assertAlmostEqual(r["future_value"], 1210.0)
        self.assertAlmostEqual(r["interest"], 210.0)
        r = currency("compound", principal=1000, annual_rate_percent=5,
                     years=10, compounds_per_year=12)
        self.assertAlmostEqual(r["future_value"], 1647.01, places=2)
        self.assertAlmostEqual(r["effective_annual_rate_percent"], 5.1162,
                               places=4)

    def test_loan_known_payment(self):
        r = currency("loan", principal=100000, annual_rate_percent=6,
                     months=360)
        self.assertAlmostEqual(r["monthly_payment"], 599.55, places=2)
        self.assertAlmostEqual(r["total_interest"], 115838.19, places=2)
        self.assertIn("599.55", r["formatted"])

    def test_loan_zero_rate_edge(self):
        r = currency("loan", principal=1200, annual_rate_percent=0, months=12)
        self.assertEqual(r["monthly_payment"], 100.0)
        self.assertEqual(r["total_interest"], 0.0)
        with self.assertRaises(StatsError):
            currency("loan", principal=1200, annual_rate_percent=5, months=0)
        with self.assertRaises(StatsError):
            currency("loan", principal=0, annual_rate_percent=5, months=12)

    def test_npv_known(self):
        r = currency("npv", rate_percent=10, cashflows=[-1000, 600, 600])
        self.assertAlmostEqual(r["result"], 41.3223, places=4)
        r = currency("npv", rate_percent=0, cashflows=[-1000, 600, 600])
        self.assertEqual(r["result"], 200.0)
        with self.assertRaises(StatsError):
            currency("npv", rate_percent=-100, cashflows=[1, 2])

    def test_irr_known(self):
        r = currency("irr", cashflows=[-1000, 1100])
        self.assertAlmostEqual(r["result"], 10.0, places=6)
        self.assertEqual(r["formatted"], "10.0000%")
        r = currency("irr", cashflows=[-100, 60, 60])
        self.assertAlmostEqual(r["result"], 13.066, places=3)
        # NPV at the IRR is zero (definition check).
        self.assertAlmostEqual(
            currency("npv", rate_percent=r["result"],
                     cashflows=[-100, 60, 60])["result"], 0.0, places=6)
        r = currency("irr", cashflows=[-100, 100])
        self.assertAlmostEqual(r["result"], 0.0, places=9)

    def test_irr_no_sign_change_fails_loud(self):
        for cfs in ([100, 200], [-100, -50], [0, 0], [100]):
            with self.assertRaises(StatsError, msg=str(cfs)):
                currency("irr", cashflows=cfs)

    def test_unknown_op_and_json_serialisable(self):
        with self.assertRaises(StatsError):
            currency("exchange_rate", from_code="USD", to_code="EUR")
        for out in (conv(1, "mi", "km"), units("list_units"),
                    currency("split", total=10, people=3),
                    currency("loan", principal=1000,
                             annual_rate_percent=5, months=12),
                    currency("irr", cashflows=[-100, 60, 60])):
            json.dumps(out)  # must not raise
            self.assertIn("formatted", out)


if __name__ == "__main__":
    unittest.main()
