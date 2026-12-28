#!/usr/bin/env python3
"""Dimensional analysis tests: compound units, quantity arithmetic."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from units import StatsError, units  # noqa: E402


def dim(u):
    return units("dimension", unit=u)


def qty(op, a, b=None, **kw):
    return units("quantity", operation=op, a=a, b=b, **kw)


class Dimension(unittest.TestCase):
    def test_force(self):
        out = dim("kg*m/s^2")
        self.assertEqual(out["dimension_name"], "force")
        self.assertEqual(out["canonical_si_unit"], "kg*m/s^2")
        self.assertEqual(out["si_factor"], 1.0)

    def test_derived_and_prefixed(self):
        self.assertEqual(dim("N")["dimension"], dim("kg*m/s^2")["dimension"])
        self.assertAlmostEqual(dim("kWh")["si_factor"], 3.6e6)
        self.assertEqual(dim("kWh")["dimension_name"], "energy")
        self.assertAlmostEqual(dim("km/h")["si_factor"], 1000 / 3600)
        self.assertEqual(dim("ohm")["dimension_name"],
                         "electric resistance")

    def test_parentheses_and_juxtaposition(self):
        self.assertEqual(dim("(m/s)^2")["dimension"],
                         dim("m^2/s^2")["dimension"])
        self.assertEqual(dim("kg m/s^2")["dimension_name"], "force")

    def test_dimensionless_and_data(self):
        self.assertEqual(dim("rad")["dimension_name"], "dimensionless")
        self.assertEqual(dim("MB/s")["dimension_name"], "data rate")

    def test_affine_temperature_refused_in_compound(self):
        with self.assertRaises(StatsError):
            dim("degC/s")
        self.assertEqual(dim("K/s")["dimension"],
                         {"temperature": 1, "time": -1})

    def test_bad_expressions_fail_loud(self):
        for bad in ("", "m//s", "m^", "furlong", "2*m", "m^99", "(m"):
            with self.assertRaises(StatsError, msg=bad):
                dim(bad)


class DimensionalCheck(unittest.TestCase):
    def test_compatible(self):
        out = units("dimensional_check", lhs="J", rhs="N*m")
        self.assertTrue(out["compatible"])
        self.assertEqual(out["dimension_name"], "energy")

    def test_incompatible(self):
        out = units("dimensional_check", lhs="J", rhs="W")
        self.assertFalse(out["compatible"])
        self.assertIn("INCOMPATIBLE", out["formatted"])


class Quantity(unittest.TestCase):
    def test_mul_to_newtons(self):
        out = qty("mul", {"value": 2, "unit": "kg"},
                  {"value": 3, "unit": "m/s^2"}, to_unit="N")
        self.assertEqual(out["result"], 6.0)
        self.assertEqual(out["dimension_name"], "force")

    def test_add_mixed_units(self):
        out = qty("add", {"value": 1, "unit": "km"},
                  {"value": 500, "unit": "m"})
        self.assertEqual(out["result"], 1500.0)
        self.assertEqual(out["unit"], "m")

    def test_add_mismatch_refused(self):
        with self.assertRaises(StatsError):
            qty("add", {"value": 1, "unit": "m"},
                {"value": 1, "unit": "s"})

    def test_div_speed(self):
        out = qty("div", {"value": 100, "unit": "km"},
                  {"value": 2, "unit": "h"}, to_unit="km/h")
        self.assertEqual(out["result"], 50.0)

    def test_pow_and_sqrt(self):
        out = qty("pow", {"value": 3, "unit": "m"}, exponent=2)
        self.assertEqual((out["result"], out["unit"]), (9.0, "m^2"))
        out = qty("sqrt", {"value": 9, "unit": "m^2"})
        self.assertEqual((out["result"], out["unit"]), (3.0, "m"))
        with self.assertRaises(StatsError):
            qty("sqrt", {"value": 9, "unit": "m"})

    def test_compare(self):
        out = qty("compare", {"value": 1, "unit": "mi"},
                  {"value": 1, "unit": "km"})
        self.assertEqual(out["result"], ">")

    def test_to_unit_mismatch_refused(self):
        with self.assertRaises(StatsError):
            qty("mul", {"value": 2, "unit": "kg"},
                {"value": 3, "unit": "m"}, to_unit="N")


if __name__ == "__main__":
    unittest.main()
