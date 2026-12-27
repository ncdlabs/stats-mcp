#!/usr/bin/env python3
"""Known-value tests. Run: python3 -m unittest test_symbolic -v

SymPy is an optional extra: the symbolic tests skip when it is absent,
while the unavailable-path tests always run (mocked). Most calls use
isolated=False for speed; the subprocess worker and its timeout get
their own tests.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import symbolic  # noqa: E402
from symbolic import StatsError, SymbolicUnavailable, symbolic_math as sm  # noqa: E402

try:
    import sympy  # noqa: F401
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False


def fast(op, **kw):
    return sm(op, isolated=False, **kw)


class Unavailable(unittest.TestCase):
    """Honest unavailable: mocked absence, runs with or without sympy."""

    def _absent(self):
        return mock.patch.multiple(
            symbolic, _sp=None,
            _import_sympy=mock.Mock(
                side_effect=ImportError("No module named 'sympy'")))

    def test_unavailable_raises_named_error(self):
        with self._absent():
            self.assertFalse(symbolic.symbolic_available())
            with self.assertRaises(SymbolicUnavailable) as cm:
                sm("simplify", expression="x+1")
            self.assertIn("sympy", str(cm.exception))
            self.assertIn("unavailable", str(cm.exception))
            # SymbolicUnavailable is a StatsError, so existing handlers
            # that catch StatsError keep working.
            with self.assertRaises(StatsError):
                sm("solve", expression="x^2-2")

    def test_available_flag(self):
        self.assertEqual(symbolic.symbolic_available(), HAS_SYMPY)


@unittest.skipUnless(HAS_SYMPY, "optional dependency sympy not installed")
class Algebra(unittest.TestCase):
    def test_simplify_exact_radicals(self):
        r = fast("simplify", expression="sqrt(8)+sqrt(2)")
        self.assertEqual(r["result"], "3*sqrt(2)")
        self.assertTrue(r["exact"])
        self.assertAlmostEqual(r["approximate_value"], 4.242640687119286)

    def test_simplify_rational_and_trig(self):
        self.assertEqual(fast("simplify", expression="2/4+1/3")["result"],
                         "5/6")
        self.assertEqual(
            fast("simplify", expression="sin(x)^2+cos(x)^2")["result"], "1")

    def test_decimal_is_exact(self):
        self.assertEqual(fast("simplify", expression="0.1+0.2")["result"],
                         "3/10")

    def test_expand_and_factor(self):
        self.assertEqual(fast("expand", expression="(x+1)^2")["result"],
                         "x**2 + 2*x + 1")
        self.assertEqual(fast("factor", expression="x^2-1")["result"],
                         "(x - 1)*(x + 1)")
        self.assertEqual(
            fast("factor", expression="x^3-2*x^2+x")["result"],
            "x*(x - 1)**2")

    def test_implicit_multiplication_and_caret(self):
        self.assertEqual(fast("expand", expression="2x(x+1)")["result"],
                         "2*x**2 + 2*x")
        self.assertEqual(fast("simplify", expression="2pi")["result"],
                         "2*pi")

    def test_general_symbols_not_assumed_real(self):
        # sqrt(x**2) is not x for general complex x; do not pretend.
        self.assertNotEqual(
            fast("simplify", expression="sqrt(x^2)")["result"], "x")

    def test_latex(self):
        r = fast("latex", expression="sqrt(x)/2")
        self.assertEqual(r["latex"], r"\frac{\sqrt{x}}{2}")
        self.assertEqual(r["formatted"], r["latex"])
        r = fast("simplify", expression="x^2/2")
        self.assertEqual(r["latex"], r"\frac{x^{2}}{2}")


@unittest.skipUnless(HAS_SYMPY, "optional dependency sympy not installed")
class Calculus(unittest.TestCase):
    def test_diff(self):
        self.assertEqual(fast("diff", expression="x^3+sin(x)")["result"],
                         "3*x**2 + cos(x)")
        r = fast("derivative", expression="x^4", order=2)
        self.assertEqual(r["result"], "12*x**2")
        self.assertEqual(r["variable"], "x")

    def test_diff_named_variable(self):
        r = fast("diff", expression="x*y^2", variable="y")
        self.assertEqual(r["result"], "2*x*y")
        with self.assertRaises(StatsError):  # ambiguous: two symbols
            fast("diff", expression="x*y")

    def test_integrate_indefinite_and_definite(self):
        r = fast("integrate", expression="x^2")
        self.assertEqual(r["result"], "x**3/3")
        self.assertIn("+C", r["note"])
        r = fast("integral", expression="sin(x)", a=0, b="pi")
        self.assertEqual(r["result"], "2")
        r = fast("integrate", expression="1/x", a=1, b="E")
        self.assertEqual(r["result"], "1")
        with self.assertRaises(StatsError):  # one bound only
            fast("integrate", expression="x", a=0)

    def test_limit(self):
        self.assertEqual(
            fast("limit", expression="sin(x)/x", point=0)["result"], "1")
        self.assertEqual(
            fast("limit", expression="1/x", point=0, side="+")["result"],
            "oo")
        self.assertEqual(
            fast("limit", expression="1/x", point=0, side="-")["result"],
            "-oo")
        self.assertEqual(
            fast("limit", expression="(1+1/x)^x", point="oo")["result"],
            "E")

    def test_series(self):
        r = fast("series", expression="exp(x)", order=4)
        self.assertEqual(r["result"], "1 + x + x**2/2 + x**3/6 + O(x**4)")
        r = fast("series", expression="sin(x)", order=6)
        self.assertIn("-x**3/6", r["result"].replace(" ", ""))
        with self.assertRaises(StatsError):
            fast("series", expression="exp(x)", order=21)


@unittest.skipUnless(HAS_SYMPY, "optional dependency sympy not installed")
class SolveSubstitute(unittest.TestCase):
    def test_solve_exact_radicals(self):
        r = fast("solve", expression="x^2-2")
        self.assertEqual(r["result"], ["-sqrt(2)", "sqrt(2)"])
        self.assertEqual(r["formatted"], "x = -sqrt(2); x = sqrt(2)")
        self.assertIn(r"\sqrt{2}", r["latex"][1])

    def test_solve_equation_and_rhs(self):
        self.assertEqual(
            fast("solve", expression="2*x+4=10")["result"], ["3"])
        self.assertEqual(
            fast("solve", expression="x^2", rhs=9)["result"], ["-3", "3"])

    def test_solve_system(self):
        r = fast("solve", equations=["x+y=3", "x-y=1"],
                 variables=["x", "y"])
        self.assertEqual(r["result"], [{"x": "2", "y": "1"}])

    def test_solve_no_solution_and_identity(self):
        r = fast("solve", expression="x+1=x")
        self.assertEqual(r["result"], [])
        self.assertEqual(r["formatted"], "no solutions")
        r = fast("solve", expression="x=x")
        self.assertEqual(r["result"], [])
        self.assertTrue(r["identity"])

    def test_substitute_exact(self):
        r = fast("substitute", expression="x^2+1",
                 values={"x": "sqrt(2)"})
        self.assertEqual(r["result"], "3")
        r = fast("subs", expression="x+y", values={"x": 1, "y": "1/3"})
        self.assertEqual(r["result"], "4/3")
        with self.assertRaises(StatsError):  # typo guard
            fast("substitute", expression="x+1", values={"z": 1})


@unittest.skipUnless(HAS_SYMPY, "optional dependency sympy not installed")
class Safety(unittest.TestCase):
    def test_no_eval_surface(self):
        for expr in ("__import__('os').system('id')", "x.__class__",
                     "eval('1')", "open('/etc/passwd')", "[x for x in y]",
                     "lambda x: x", "x[0]", "'string'", "x; y",
                     "foo(x)", "sin(x=1)", "sin()", "sin(x, y)",
                     "__x__+1", "x if y else z", "{1: 2}", "1j",
                     "True", "0x10", "x & y", "x // 2"):
            with self.assertRaises(StatsError, msg=expr):
                fast("simplify", expression=expr)

    def test_caps(self):
        with self.assertRaises(StatsError):  # length
            fast("simplify", expression="x+" * 300 + "1")
        with self.assertRaises(StatsError):  # symbols
            fast("simplify", expression="a+b+c+d+e+f+g+h+i")
        with self.assertRaises(StatsError):  # exponent blowup
            fast("simplify", expression="9^9^9")
        with self.assertRaises(StatsError):  # factorial blowup
            fast("simplify", expression="factorial(10000)")
        with self.assertRaises(StatsError):  # huge literal
            fast("simplify", expression="1" + "0" * 40)
        with self.assertRaises(StatsError):  # output cap, no truncation
            fast("expand", expression="(x+1)^100")

    def test_bad_calls_fail_loud(self):
        with self.assertRaises(StatsError):
            fast("nonsense", expression="x")
        with self.assertRaises(StatsError):
            fast("simplify", expression="x", bogus=1)
        with self.assertRaises(StatsError):
            fast("simplify")  # missing expression
        with self.assertRaises(StatsError):
            fast("simplify", expression="x=1")  # '=' outside solve
        with self.assertRaises(StatsError):
            fast("simplify", expression="1/0")  # undefined, not zoo
        with self.assertRaises(StatsError):
            sm("simplify", expression="x", timeout=0)
        with self.assertRaises(StatsError):
            sm("simplify", expression="x", timeout=1000)

    def test_isolated_worker_round_trip(self):
        r = sm("solve", expression="x^2-2")  # isolated by default
        self.assertEqual(r["result"], ["-sqrt(2)", "sqrt(2)"])
        with self.assertRaises(StatsError):  # error crosses the boundary
            sm("simplify", expression="foo(x)")

    def test_isolated_timeout_kills_worker(self):
        # Worker spawn + sympy import cannot finish in 50ms; the call
        # must be killed and reported, not hang.
        with self.assertRaises(StatsError) as cm:
            sm("simplify", expression="x+1", timeout=0.05)
        self.assertIn("timed out", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
