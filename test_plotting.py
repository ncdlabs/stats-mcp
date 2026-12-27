"""Tests for plotting.py. Run: python3 -m pytest test_plotting.py -q
(or python3 -m unittest test_plotting)."""

import json
import math
import unittest
import xml.etree.ElementTree as ET

from plotting import (
    MAX_BINS,
    MAX_CATEGORIES,
    MAX_EXPRESSION_LENGTH,
    MAX_LABEL_LENGTH,
    MAX_POINTS_PER_SERIES,
    MAX_SERIES,
    MAX_TOTAL_POINTS,
    MAX_WIDTH,
    evaluate_expression,
    plot,
    plot_svg,
)

NS = "{http://www.w3.org/2000/svg}"


def tags(svg, name):
    return ET.fromstring(svg).findall(f".//{NS}{name}")


class ChartKinds(unittest.TestCase):
    def test_line_underlying_data_and_spec(self):
        r = plot({"kind": "line", "title": "T", "x_label": "x", "y_label": "y",
                  "series": [{"name": "a", "x": [0, 1, 2], "y": [0, 1, 4]}]})
        self.assertEqual(r["data"]["series"][0]["points"],
                         [[0.0, 0.0], [1.0, 1.0], [2.0, 4.0]])
        self.assertEqual(r["spec"]["kind"], "line")
        self.assertEqual(r["spec"]["series"][0]["n"], 3)
        self.assertEqual(len(tags(r["svg"], "polyline")), 1)
        json.dumps(r)  # whole result is JSON-serializable

    def test_line_y_only_uses_index_x_and_single_point(self):
        r = plot("line", y=[7])
        self.assertEqual(r["data"]["series"][0]["points"], [[0.0, 7.0]])
        self.assertTrue(tags(r["svg"], "circle"))

    def test_scatter_points_and_circles(self):
        r = plot("scatter", series=[{"name": "p", "points": [[1, 2], [3, 4]]}])
        self.assertEqual(r["data"]["series"][0]["points"], [[1.0, 2.0], [3.0, 4.0]])
        self.assertGreaterEqual(len(tags(r["svg"], "circle")), 2)
        with self.assertRaises(ValueError):  # scatter needs x
            plot("scatter", y=[1, 2])

    def test_bar_negative_and_grouped(self):
        r = plot("bar", categories=["a", "b"],
                 series=[{"name": "s1", "values": [3, -1]},
                         {"name": "s2", "values": [1, 2]}])
        self.assertEqual(r["data"]["categories"], ["a", "b"])
        self.assertEqual(r["data"]["series"][0]["values"], [3.0, -1.0])
        # 4 bars + background + 2 legend swatches
        self.assertEqual(len(tags(r["svg"], "rect")), 7)
        self.assertIn("s1", r["svg"])  # legend

    def test_bar_default_categories(self):
        r = plot("bar", values=[5, 6, 7])
        self.assertEqual(r["data"]["categories"], ["1", "2", "3"])

    def test_histogram_counts_last_bin_right_inclusive(self):
        r = plot("histogram", values=[0, 1, 2, 3], bins=[0, 1, 2, 3])
        self.assertEqual(r["data"]["counts"], [1, 1, 2])  # 3 lands in last bin
        self.assertEqual(r["data"]["n"], 4)
        self.assertEqual(r["spec"]["edges"], [0.0, 1.0, 2.0, 3.0])

    def test_histogram_bin_count_and_constant_values(self):
        r = plot("histogram", values=[2, 2, 2], bins=2)
        self.assertEqual(sum(r["data"]["counts"]), 3)
        r = plot("histogram", values=[1, 100], bins=[0, 10, 20])
        self.assertEqual(r["data"]["outside_range"], 1)

    def test_deterministic_byte_identical(self):
        spec = {"kind": "line", "title": "t",
                "series": [{"name": "a", "expression": "sin(x) + x/10", "n": 50},
                           {"name": "b", "x": [0, 1], "y": [1, 0]}]}
        self.assertEqual(plot(spec)["svg"], plot(spec)["svg"])
        self.assertEqual(plot_svg(spec), plot(spec)["svg"])

    def test_svg_is_well_formed_xml_no_script(self):
        svg = plot("bar", categories=["<x>"], values=[1])["svg"]
        ET.fromstring(svg)
        self.assertNotIn("<script", svg)
        self.assertNotIn("href", svg)


class EscapingAndCaps(unittest.TestCase):
    def test_labels_escaped_everywhere(self):
        evil = '<script>alert("x")</script> & \'y\''
        r = plot({"kind": "bar", "title": evil, "x_label": evil,
                  "categories": [evil], "values": [1]})
        self.assertNotIn("<script>", r["svg"])
        self.assertIn("&lt;script&gt;", r["svg"])
        self.assertIn("&quot;", r["svg"])  # aria-label attribute
        ET.fromstring(r["svg"])

    def test_label_truncated_and_control_chars_stripped(self):
        r = plot("line", title="a\x00b" + "z" * 500, y=[1, 2])
        self.assertLessEqual(len(r["spec"]["title"]), MAX_LABEL_LENGTH)
        self.assertTrue(r["spec"]["title"].endswith("…"))
        self.assertNotIn("\x00", r["svg"])

    def test_caps_enforced(self):
        with self.assertRaises(ValueError):
            plot("line", series=[{"y": [1]}] * (MAX_SERIES + 1))
        with self.assertRaises(ValueError):
            plot("line", y=[0] * (MAX_POINTS_PER_SERIES + 1))
        with self.assertRaises(ValueError):  # total across series
            plot("line", series=[{"y": [0] * 4000}] * 3)
            self.assertLess(3 * 4000, MAX_TOTAL_POINTS + 4000)
        with self.assertRaises(ValueError):
            plot("bar", values=[1] * (MAX_CATEGORIES + 1))
        with self.assertRaises(ValueError):
            plot("histogram", values=[1, 2], bins=MAX_BINS + 1)
        with self.assertRaises(ValueError):
            plot("line", y=[1], width=MAX_WIDTH + 1)
        with self.assertRaises(ValueError):
            plot("line", y=[1], height=10)

    def test_invalid_inputs_rejected(self):
        for spec in (
            {"kind": "pie", "values": [1]},
            {"kind": "line", "x": [1, 2], "y": [1]},          # mismatch
            {"kind": "line", "y": []},                        # empty
            {"kind": "line", "y": [1, float("nan")]},
            {"kind": "line", "y": [1, float("inf")]},
            {"kind": "line", "y": [True, False]},             # bools aren't data
            {"kind": "line", "y": ["1", "2"]},
            {"kind": "bar", "categories": ["a"], "values": [1, 2]},
            {"kind": "histogram", "values": [1], "bins": [2, 1]},
            {"kind": "histogram", "values": []},
            {"kind": "line"},                                 # no data at all
        ):
            with self.assertRaises(ValueError, msg=str(spec)):
                plot(spec)


class SafeExpressions(unittest.TestCase):
    def test_allowed_math(self):
        self.assertAlmostEqual(evaluate_expression("sin(pi/2) + x**2", 3), 10.0)
        self.assertAlmostEqual(evaluate_expression("-abs(x) + max(x, 1)", -5), -4.0)
        self.assertAlmostEqual(evaluate_expression("log(e) + sqrt(4)", 0), 3.0)
        self.assertAlmostEqual(evaluate_expression("x % 3 + x // 2", 7), 4.0)

    def test_rejected_syntax_and_names(self):
        for expr in (
            '__import__("os").system("id")',
            "x.__class__",
            "open('/etc/passwd')",
            "[x for x in y]",
            "lambda x: x",
            "y + 1",               # unknown name
            "sin",                 # bare function name
            "sin(x, y=1)",         # keyword arg
            "sin()",               # arity
            "x[0]",                # subscript
            "'a' * 3",             # string constant
            "x if x else 1",       # conditional expression
            "x; 1",
            "",
            "x" * (MAX_EXPRESSION_LENGTH + 1),
            "+".join(["x"] * 150),  # AST node cap
        ):
            with self.assertRaises(ValueError, msg=expr):
                evaluate_expression(expr, 1.0)

    def test_undefined_points_are_gaps_not_failures(self):
        r = plot("line", series=[{"name": "inv", "expression": "1/x",
                                  "x_min": -1, "x_max": 1, "n": 5}])
        ys = [p[1] for p in r["data"]["series"][0]["points"]]
        self.assertEqual(ys, [-1.0, -2.0, None, 2.0, 1.0])
        self.assertEqual(len(tags(r["svg"], "polyline")), 2)  # split at the gap

    def test_expression_series_spec_and_sampling(self):
        r = plot("line", series=[{"name": "f", "expression": "x**2",
                                  "x_range": [0, 2], "n": 3}])
        self.assertEqual(r["data"]["series"][0]["points"],
                         [[0.0, 0.0], [1.0, 1.0], [2.0, 4.0]])
        self.assertEqual(r["spec"]["series"][0]["source"], "expression")
        self.assertEqual(r["spec"]["series"][0]["expression"], "x**2")

    def test_all_undefined_and_bad_range_rejected(self):
        with self.assertRaises(ValueError):
            plot("line", series=[{"expression": "sqrt(x)",
                                  "x_min": -2, "x_max": -1, "n": 3}])
        with self.assertRaises(ValueError):
            plot("line", series=[{"expression": "x", "x_min": 1, "x_max": 1}])
        with self.assertRaises(ValueError):  # overflow is undefined, not inf
            evaluate_expression("exp(x)", 10000)
        with self.assertRaises(ValueError):
            evaluate_expression("(-8) ** (1/3)", 0)
        self.assertTrue(math.isfinite(evaluate_expression("x**100", 1.5)))


if __name__ == "__main__":
    unittest.main()
