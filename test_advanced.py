#!/usr/bin/env python3
"""Known-value tests. Run: python3 -m unittest test_advanced -v"""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from advanced import StatsError, advanced_math as am  # noqa: E402


class Calculus(unittest.TestCase):
    def test_integral_sin(self):
        r = am("integral", expression="sin(x)", a=0, b=math.pi)
        self.assertAlmostEqual(r["result"], 2.0, places=9)
        self.assertTrue(r["approximate"] and r["converged"])
        self.assertIn("Simpson", r["method"])
        self.assertLess(r["error_estimate"], 1e-8)

    def test_integral_polynomial_and_reversed(self):
        r = am("definite_integral", expression="x^2", a=0, b=3)
        self.assertAlmostEqual(r["result"], 9.0, places=9)
        r = am("integral", expression="x^2", a=3, b=0)
        self.assertAlmostEqual(r["result"], -9.0, places=9)

    def test_derivative_exp(self):
        r = am("derivative", expression="exp(x)", x=1)
        self.assertAlmostEqual(r["result"], math.e, places=9)
        r = am("derivative", expression="sin(x)", x=0)
        self.assertAlmostEqual(r["result"], 1.0, places=9)

    def test_second_derivative(self):
        r = am("second_derivative", expression="x^3", x=2)
        self.assertAlmostEqual(r["result"], 12.0, places=7)

    def test_roots(self):
        for op, kw in (("root_bisection", {"a": 0, "b": 2}),
                       ("root_newton", {"x0": 1}),
                       ("root_secant", {"x0": 1, "x1": 2}),
                       ("root_find", {"a": 0, "b": 2}),
                       ("root_find", {"x0": 1})):
            r = am(op, expression="x^2-2", **kw)
            self.assertAlmostEqual(r["result"], math.sqrt(2), places=10,
                                   msg=op)
            self.assertAlmostEqual(r["f_value"], 0.0, places=9, msg=op)

    def test_root_newton_supplied_derivative(self):
        r = am("root_newton", expression="cos(x)-x",
               derivative_expression="-sin(x)-1", x0=0.5)
        self.assertAlmostEqual(r["result"], 0.7390851332151607, places=10)

    def test_extrema(self):
        r = am("extrema", expression="x^3-3*x", a=-2, b=2)
        kinds = {e["kind"]: e for e in r["result"]}
        self.assertAlmostEqual(kinds["max"]["x"], -1.0, places=5)
        self.assertAlmostEqual(kinds["max"]["value"], 2.0, places=7)
        self.assertAlmostEqual(kinds["min"]["x"], 1.0, places=5)
        self.assertAlmostEqual(kinds["min"]["value"], -2.0, places=7)
        self.assertAlmostEqual(r["global_min"]["value"], -2.0, places=7)

    def test_limit(self):
        r = am("limit", expression="sin(x)/x", point=0)
        self.assertAlmostEqual(r["result"], 1.0, places=8)
        r = am("limit", expression="(x^2-1)/(x-1)", point=1)
        self.assertAlmostEqual(r["result"], 2.0, places=6)
        r = am("limit", expression="(2*x+1)/x", point="inf")
        self.assertAlmostEqual(r["result"], 2.0, places=7)

    def test_limit_dne(self):
        r = am("limit", expression="abs(x)/x", point=0)
        self.assertIsNone(r["result"])
        self.assertFalse(r["exists"])
        r = am("limit", expression="1/x", point=0)
        self.assertFalse(r["exists"])
        self.assertEqual(r["diverges_to"],
                         {"left": "-inf", "right": "inf"})

    def test_taylor_exp(self):
        r = am("taylor", expression="exp(x)", center=0, order=5,
               value_at=0.5)
        for got, want in zip(r["coefficients"],
                             [1, 1, 1 / 2, 1 / 6, 1 / 24, 1 / 120]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(r["taylor_value"], math.exp(0.5), places=3)

    def test_series(self):
        r = am("geometric_series", a=1, r=0.5)
        self.assertAlmostEqual(r["result"], 2.0)
        r = am("geometric_series", a=3, r=2, n=4)
        self.assertAlmostEqual(r["result"], 45.0)
        r = am("arithmetic_series", a=1, d=2, n=100)
        self.assertAlmostEqual(r["result"], 10000.0)
        r = am("series_sum", expression="1/2^n")
        self.assertAlmostEqual(r["result"], 1.0, places=9)
        self.assertTrue(r["converged"])
        r = am("series_sum", expression="1/n^2")
        self.assertAlmostEqual(r["result"], math.pi ** 2 / 6, places=8)
        r = am("series_sum", expression="(-1)^(n+1)/n")
        self.assertAlmostEqual(r["result"], math.log(2), places=8)
        r = am("series_sum", expression="n", start=1, end=100)
        self.assertAlmostEqual(r["result"], 5050.0)
        r = am("series_sum", expression="1/n", max_terms=500)
        self.assertFalse(r["converged"])

    def test_ode_rk4_exp(self):
        r = am("ode_rk4", expression="y", x0=0, y0=1, x_end=1, steps=20)
        self.assertAlmostEqual(r["result"], math.e, places=8)
        self.assertLess(r["error_estimate"], 1e-6)

    def test_ode_rk4_decay_and_points(self):
        r = am("ode_rk4", expression="-y", x0=0, y0=1, x_end=1,
               steps=50, include_points=True)
        self.assertAlmostEqual(r["result"], 1 / math.e, places=9)
        self.assertEqual(len(r["points"]), 51)
        self.assertEqual(r["points"][0], [0.0, 1.0])

    def test_fixed_point(self):
        r = am("fixed_point", expression="cos(x)", x0=0.5)
        self.assertAlmostEqual(r["result"], 0.7390851332151607, places=10)


class Vectors(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(am("vector_add", u=[1, 2], v=[3, 4])["result"],
                         [4.0, 6.0])
        self.assertEqual(am("vector_sub", u=[1, 2], v=[3, 4])["result"],
                         [-2.0, -2.0])
        self.assertEqual(am("vector_scale", u=[1, -2], scalar=3)["result"],
                         [3.0, -6.0])
        self.assertEqual(am("vector_dot", u=[1, 2, 3],
                            v=[4, 5, 6])["result"], 32.0)
        self.assertEqual(am("vector_cross", u=[1, 0, 0],
                            v=[0, 1, 0])["result"], [0.0, 0.0, 1.0])
        self.assertEqual(am("vector_cross", u=[2, 3, 4],
                            v=[5, 6, 7])["result"], [-3.0, 6.0, -3.0])
        self.assertAlmostEqual(am("vector_norm", u=[3, 4])["result"], 5.0)
        self.assertEqual(am("vector_unit", u=[3, 4])["result"], [0.6, 0.8])

    def test_angle_projection_triple(self):
        r = am("vector_angle", u=[1, 0], v=[0, 1])
        self.assertAlmostEqual(r["result"], 90.0)
        self.assertAlmostEqual(r["result_rad"], math.pi / 2)
        r = am("vector_projection", u=[2, 2], v=[1, 0])
        self.assertEqual(r["result"], [2.0, 0.0])
        self.assertEqual(r["rejection"], [0.0, 2.0])
        r = am("scalar_triple_product", u=[1, 0, 0], v=[0, 1, 0],
               w=[0, 0, 1])
        self.assertEqual(r["result"], 1.0)


class Complex(unittest.TestCase):
    def test_arithmetic(self):
        r = am("complex_mul", z=[1, 2], w=[3, 4])
        self.assertEqual(r["result"], {"real": -5.0, "imag": 10.0})
        r = am("complex_div", z=[1, 2], w=[3, 4])
        self.assertAlmostEqual(r["result"]["real"], 11 / 25)
        self.assertAlmostEqual(r["result"]["imag"], 2 / 25)
        r = am("complex_add", z=[1, 2], w={"real": 3, "imag": -1})
        self.assertEqual(r["result"], {"real": 4.0, "imag": 1.0})
        r = am("complex_power", z=[0, 1], exponent=2)
        self.assertAlmostEqual(r["result"]["real"], -1.0)
        self.assertAlmostEqual(r["result"]["imag"], 0.0, places=12)

    def test_roots_polar_exp_log(self):
        r = am("complex_roots", z=[-1, 0], n=2)
        imags = sorted(t["imag"] for t in r["result"])
        self.assertAlmostEqual(imags[0], -1.0, places=12)
        self.assertAlmostEqual(imags[1], 1.0, places=12)
        r = am("complex_polar", z=[1, 1])
        self.assertAlmostEqual(r["result"]["r"], math.sqrt(2))
        self.assertAlmostEqual(r["result"]["theta_deg"], 45.0)
        r = am("complex_from_polar", r=2, angle_deg=60)
        self.assertAlmostEqual(r["result"]["real"], 1.0, places=12)
        self.assertAlmostEqual(r["result"]["imag"], math.sqrt(3), places=12)
        r = am("complex_exp", z=[0, math.pi])  # Euler
        self.assertAlmostEqual(r["result"]["real"], -1.0, places=12)
        self.assertAlmostEqual(r["result"]["imag"], 0.0, places=12)
        r = am("complex_log", z=[-1, 0])
        self.assertAlmostEqual(r["result"]["imag"], math.pi, places=12)
        r = am("complex_sin", z=[0, 1])
        self.assertAlmostEqual(r["result"]["imag"], math.sinh(1), places=12)


class Geometry(unittest.TestCase):
    def test_triangle_345(self):
        r = am("triangle_sss", a=3, b=4, c=5)
        res = r["result"]
        self.assertAlmostEqual(res["angle_c_deg"], 90.0, places=9)
        self.assertAlmostEqual(res["angle_a_deg"], 36.86989764584402,
                               places=9)
        self.assertAlmostEqual(res["area"], 6.0)
        self.assertAlmostEqual(res["perimeter"], 12.0)
        self.assertIn("right", r["type"])

    def test_triangle_sas_asa(self):
        r = am("triangle_sas", a=3, b=4, included_angle_deg=90)
        self.assertAlmostEqual(r["result"]["side_c"], 5.0, places=12)
        r = am("triangle_asa", angle_a_deg=45, angle_b_deg=45, side_c=2)
        self.assertAlmostEqual(r["result"]["side_a"], math.sqrt(2),
                               places=12)
        self.assertAlmostEqual(r["result"]["angle_c_deg"], 90.0)

    def test_laws_circle_sector(self):
        self.assertAlmostEqual(
            am("law_of_cosines", a=3, b=4, angle_c_deg=90)["result"], 5.0)
        self.assertAlmostEqual(
            am("law_of_cosines", a=3, b=4, c=5)["result"], 90.0)
        self.assertAlmostEqual(
            am("law_of_sines", a=2, angle_a_deg=30,
               angle_b_deg=90)["result"], 4.0, places=12)
        r = am("circle", radius=2)
        self.assertAlmostEqual(r["result"]["area"], 4 * math.pi)
        self.assertAlmostEqual(r["result"]["circumference"], 4 * math.pi)
        r = am("circle", area=math.pi)
        self.assertAlmostEqual(r["result"]["radius"], 1.0)
        r = am("sector", radius=2, angle_deg=90)
        self.assertAlmostEqual(r["result"]["arc_length"], math.pi)
        self.assertAlmostEqual(r["result"]["area"], math.pi)

    def test_polygon_distance_angle(self):
        r = am("polygon_area", points=[[0, 0], [4, 0], [4, 3], [0, 3]])
        self.assertAlmostEqual(r["result"], 12.0)
        self.assertEqual(r["centroid"], [2.0, 1.5])
        r = am("polygon_area", points=[[0, 0], [0, 3], [4, 0]])
        self.assertAlmostEqual(r["result"], 6.0)
        self.assertEqual(r["orientation"], "cw")
        self.assertAlmostEqual(
            am("distance", p=[0, 0, 0], q=[1, 2, 2])["result"], 3.0)
        self.assertEqual(am("midpoint", p=[0, 0], q=[2, 4])["result"],
                         [1.0, 2.0])
        r = am("angle_between", points=[[1, 0], [0, 0], [0, 1]])
        self.assertAlmostEqual(r["result"], 90.0)
        r = am("trig_values", angle_deg=30)
        self.assertAlmostEqual(r["result"]["sin"], 0.5, places=12)


class LinearAlgebra(unittest.TestCase):
    def test_eigen_2x2(self):
        r = am("eigenvalues", matrix=[[2, 1], [1, 2]])
        self.assertAlmostEqual(r["result"][0], 3.0, places=12)
        self.assertAlmostEqual(r["result"][1], 1.0, places=12)
        v = r["eigenvectors"][0]
        self.assertAlmostEqual(abs(v[0]), abs(v[1]), places=12)

    def test_eigen_complex_and_symmetric_3x3(self):
        r = am("eigenvalues", matrix=[[0, -1], [1, 0]])
        self.assertAlmostEqual(r["result"][0]["imag"], 1.0)
        r = am("eigenvalues", matrix=[[2, 0, 0], [0, 3, 1], [0, 1, 3]])
        for got, want in zip(r["result"], [4.0, 2.0, 2.0]):
            self.assertAlmostEqual(got, want, places=9)
        # A v = lambda v for the top pair
        A = [[2, 0, 0], [0, 3, 1], [0, 1, 3]]
        v, lam = r["eigenvectors"][0], r["result"][0]
        for i in range(3):
            self.assertAlmostEqual(sum(A[i][j] * v[j] for j in range(3)),
                                   lam * v[i], places=9)

    def test_matrix_power(self):
        r = am("matrix_power", matrix=[[1, 1], [0, 1]], exponent=3)
        self.assertEqual(r["result"], [[1.0, 3.0], [0.0, 1.0]])
        r = am("matrix_power", matrix=[[2, 0], [0, 4]], exponent=-1)
        self.assertEqual(r["result"], [[0.5, 0.0], [0.0, 0.25]])
        r = am("matrix_power", matrix=[[5, 6], [7, 8]], exponent=0)
        self.assertEqual(r["result"], [[1.0, 0.0], [0.0, 1.0]])

    def test_least_squares(self):
        r = am("least_squares", x=[0, 1, 2, 3], y=[1, 3, 5, 7])
        self.assertAlmostEqual(r["result"][0], 1.0, places=10)
        self.assertAlmostEqual(r["result"][1], 2.0, places=10)
        self.assertAlmostEqual(r["residual_norm"], 0.0, places=10)
        r = am("least_squares", matrix=[[1, 0], [1, 1], [1, 2]],
               vector=[1, 2, 2])
        self.assertAlmostEqual(r["result"][0], 7 / 6, places=10)
        self.assertAlmostEqual(r["result"][1], 0.5, places=10)

    def test_rank_nullity_trace_gram(self):
        r = am("rank_nullity", matrix=[[1, 2], [2, 4], [3, 6]])
        self.assertEqual((r["rank"], r["nullity"]), (1, 1))
        r = am("rank_nullity", matrix=[[1, 0], [0, 1]])
        self.assertEqual((r["rank"], r["nullity"]), (2, 0))
        self.assertEqual(am("trace", matrix=[[1, 2], [3, 4]])["result"],
                         5.0)
        self.assertAlmostEqual(
            am("frobenius_norm", matrix=[[3, 4]])["result"], 5.0)
        r = am("gram_schmidt", vectors=[[1, 1], [1, 0]])
        q1, q2 = r["result"]
        self.assertAlmostEqual(q1[0] * q2[0] + q1[1] * q2[1], 0.0,
                               places=12)
        self.assertAlmostEqual(math.hypot(*q2), 1.0, places=12)


class Numerical(unittest.TestCase):
    def test_interpolation(self):
        for op in ("interpolate_lagrange", "interpolate_newton"):
            r = am(op, xs=[0, 1, 2], ys=[0, 1, 4], x=1.5)
            self.assertAlmostEqual(r["result"], 2.25, places=12, msg=op)
            r = am(op, xs=[0, 1, 2, 3], ys=[0, 1, 8, 27], x=2.5)
            self.assertAlmostEqual(r["result"], 15.625, places=10, msg=op)

    def test_differentiation_table(self):
        r = am("differentiation_table", xs=[0, 1, 2, 3],
               ys=[0, 1, 4, 9])
        for got, want in zip(r["result"], [0, 2, 4, 6]):
            self.assertAlmostEqual(got, want, places=10)

    def test_integration_table(self):
        r = am("integration_table", xs=[0, 0.5, 1], ys=[0, 0.25, 1])
        self.assertAlmostEqual(r["result"], 1 / 3, places=12)
        r = am("integration_table", xs=[0, 1, 3], ys=[0, 1, 9],
               method="trapezoid")
        self.assertAlmostEqual(r["result"], 0.5 + 10.0)


class ConventionsAndErrors(unittest.TestCase):
    def test_digits_rounding_formatted_json(self):
        r = am("integral", expression="sin(x)", a=0, b=math.pi, digits=4)
        self.assertEqual(r["formatted"], "2.0000")
        r = am("vector_norm", u=[1, 1], digits=2, rounding="half_up")
        self.assertEqual(r["formatted"], "1.41")
        json.dumps(am("eigenvalues", matrix=[[2, 1], [1, 2]]))
        json.dumps(am("limit", expression="1/x", point=0))

    def test_fail_loud(self):
        bad = [
            lambda: am("nope"),
            lambda: am("derivative", expression="x", x=1, bogus=1),
            lambda: am("derivative", expression="__import__('os')", x=1),
            lambda: am("derivative", expression="x.__class__", x=1),
            lambda: am("root_bisection", expression="x^2+1", a=-1, b=1),
            lambda: am("triangle_sss", a=1, b=2, c=10),
            lambda: am("vector_cross", u=[1, 2], v=[3, 4]),
            lambda: am("vector_angle", u=[0, 0], v=[1, 0]),
            lambda: am("complex_div", z=[1, 0], w=[0, 0]),
            lambda: am("eigenvalues", matrix=[[1, 2, 3], [0, 1, 4],
                                              [0, 0, 1]]),
            lambda: am("least_squares", matrix=[[1, 2], [2, 4]],
                       vector=[1, 2]),
            lambda: am("integral", expression="1/x", a=-1, b=1),
            lambda: am("ode_rk4", expression="y", x0=0, y0=1, x_end=0),
            lambda: am("circle", radius=1, area=3),
            lambda: am("interpolate_lagrange", xs=[0, 0], ys=[1, 2], x=1),
            lambda: am("vector_norm", u=[1, 2], digits=99),
            lambda: am("vector_norm", u=[1, 2], rounding="bankers"),
        ]
        for fn in bad:
            with self.assertRaises(StatsError):
                fn()


if __name__ == "__main__":
    unittest.main()
