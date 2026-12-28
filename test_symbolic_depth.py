#!/usr/bin/env python3
"""Symbolic depth tests: dsolve, summation/product, roots, normal forms."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from symbolic import StatsError, symbolic_math as sm  # noqa: E402

try:
    import sympy  # noqa: F401
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False


def fast(op, **kw):
    return sm(op, isolated=False, **kw)


@unittest.skipUnless(HAS_SYMPY, "sympy extra not installed")
class SymbolicDepth(unittest.TestCase):
    def test_dsolve_with_ics(self):
        out = fast("dsolve", expression="y", ics={"x0": 0, "y0": 1})
        self.assertEqual(out["formatted"], "Eq(y(x), exp(x))")

    def test_dsolve_general(self):
        out = fast("dsolve", expression="x*y")
        self.assertIn("exp(x**2/2)", out["formatted"])

    def test_dsolve_bad_ics(self):
        with self.assertRaises(StatsError):
            fast("dsolve", expression="y", ics={"x0": 0})

    def test_summation_exact(self):
        out = fast("summation", expression="1/k**2", variable="k",
                   a=1, b="oo")
        self.assertEqual(out["result"], "pi**2/6")
        out = fast("summation", expression="k", variable="k", a=1, b=100)
        self.assertEqual(out["result"], "5050")

    def test_product_exact(self):
        out = fast("product", expression="k", variable="k", a=1, b=5)
        self.assertEqual(out["result"], "120")

    def test_roots_with_multiplicity(self):
        out = fast("roots", expression="(x-1)**2*(x+2)")
        self.assertIn("x = 1 (x2)", out["formatted"])
        self.assertIn("x = -2", out["formatted"])

    def test_normal_forms(self):
        self.assertIn("1/(2*(x - 1))",
                      fast("apart", expression="1/(x**2-1)")["result"])
        self.assertEqual(
            fast("cancel", expression="(x**2-1)/(x-1)")["result"],
            "x + 1")
        self.assertEqual(
            fast("trigsimp", expression="sin(x)**2+cos(x)**2")["result"],
            "1")
        self.assertIn("together",
                      fast("together", expression="1/x+1/y")["op"])


if __name__ == "__main__":
    unittest.main()
