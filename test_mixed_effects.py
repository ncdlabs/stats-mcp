"""Known-value and validation tests for deterministic mixed effects."""
import math
import unittest

import core
from mixed_effects import mixed_effects_regression


def _intercept_only(y, groups, **kwargs):
    return mixed_effects_regression([[] for _ in y], y, groups, **kwargs)


class MixedEffectsTests(unittest.TestCase):
    def test_balanced_one_way_reml_matches_exact_anova_components(self):
        y = [1, 2, 3, 5, 6, 7, 9, 10, 11]
        groups = ["A"] * 3 + ["B"] * 3 + ["C"] * 3
        result = _intercept_only(y, groups)
        self.assertEqual(result["method"], "REML")
        self.assertAlmostEqual(result["variance_components"]["residual"], 1.0, delta=2e-6)
        self.assertAlmostEqual(result["variance_components"]["random_intercept"], 47 / 3, delta=2e-5)
        self.assertAlmostEqual(result["intraclass_correlation"], 47 / 50, delta=2e-6)
        self.assertAlmostEqual(result["fixed_effects"][0]["coefficient"], 6.0)
        self.assertAlmostEqual(result["random_effects"][0]["random_intercept"], -47 / 12, delta=2e-5)
        self.assertAlmostEqual(result["fitted_values"][0], 6.0)
        self.assertAlmostEqual(result["conditional_fitted_values"][0], 6.0 - 47 / 12, delta=2e-5)
        self.assertTrue(result["converged"])

    def test_unbalanced_groups_and_fixed_slope_are_deterministic(self):
        groups = ["z"] * 2 + ["a"] * 4 + ["m"] * 3
        x = [[float(i)] for i in range(9)]
        y = [3 + 2 * i + offset + noise for i, (offset, noise) in enumerate(
            [(4, -.5), (4, .5), (-2, -.5), (-2, .5), (-2, 0), (-2, 0),
             (1, -.5), (1, .5), (1, 0)])]
        first = mixed_effects_regression(x, y, groups, method="ml")
        self.assertEqual(first, mixed_effects_regression(x, y, groups, method="ml"))
        self.assertEqual(first["method"], "ML")
        self.assertAlmostEqual(first["fixed_effects"][1]["coefficient"], 2.0, delta=.5)
        self.assertEqual([item["group"] for item in first["random_effects"]], ["z", "a", "m"])
        self.assertEqual([item["observations"] for item in first["random_effects"]], [2, 4, 3])
        self.assertTrue(all(math.isfinite(v) for v in first["fitted_values"]))
        self.assertTrue(0 <= first["intraclass_correlation"] <= 1)
        self.assertIn("no small-sample correction", first["inference_note"])
        self.assertTrue(all("p_value" not in term for term in first["fixed_effects"]))

    def test_zero_random_intercept_is_reported_as_boundary(self):
        result = _intercept_only([0, 1, 2, 2, 1, 0, 0, 1, 2],
                                 ["A"] * 3 + ["B"] * 3 + ["C"] * 3)
        self.assertTrue(result["boundary_random_intercept"])
        self.assertEqual(result["variance_components"]["random_intercept"], 0.0)
        self.assertEqual(result["intraclass_correlation"], 0.0)
        self.assertIn("zero boundary", result["warnings"][0])

    def test_group_order_changes_only_output_order_not_estimates(self):
        y = [1, 2, 3, 5, 6, 7, 9, 10, 11]
        groups = ["A"] * 3 + ["B"] * 3 + ["C"] * 3
        original = _intercept_only(y, groups)
        permutation = [6, 7, 8, 0, 1, 2, 3, 4, 5]
        shuffled = _intercept_only([y[i] for i in permutation],
                                   [groups[i] for i in permutation])
        for key in original["variance_components"]:
            self.assertAlmostEqual(shuffled["variance_components"][key],
                                   original["variance_components"][key], delta=1e-7)
        self.assertEqual(shuffled["fixed_effects"], original["fixed_effects"])

    def test_invalid_or_unidentifiable_inputs(self):
        cases = [
            ([[0], [1], [2]], [1, 2, 3], ["a", "b", "c"], "4..10000 rows"),
            ([[]] * 4, [1, 2, 3, 4], ["a"] * 4, "at least two groups"),
            ([[] for _ in range(4)], [1, 1, 1, 1], ["a", "a", "b", "b"], "zero or non-finite residual variance"),
            ([[1], [1], [1], [1]], [1, 2, 3, 4], ["a", "a", "b", "b"], "predictor must vary"),
            ([[0, 0], [1, 2], [2, 4], [3, 6], [4, 8]], [1, 2, 3, 4, 5], ["a", "a", "b", "b", "c"], "singular or ill-conditioned"),
        ]
        for x, y, groups, match in cases:
            with self.subTest(match=match):
                with self.assertRaisesRegex(core.StatsError, match):
                    mixed_effects_regression(x, y, groups)

    def test_all_singleton_groups_are_not_identifiable(self):
        with self.assertRaisesRegex(core.StatsError, "repeated observations"):
            mixed_effects_regression([[] for _ in range(4)], [1, 2, 3, 4], ["a", "b", "c", "d"])

    def test_rejects_nonfinite_and_bad_options(self):
        x = [[] for _ in range(6)]
        groups = ["a", "a", "a", "b", "b", "b"]
        with self.assertRaisesRegex(core.StatsError, "finite"):
            mixed_effects_regression(x, [1, 2, float("nan"), 4, 5, 6], groups)
        with self.assertRaisesRegex(core.StatsError, "method must be"):
            _intercept_only([1, 2, 3, 4, 5, 6], groups, method="gls")
        with self.assertRaisesRegex(core.StatsError, "max_iter"):
            _intercept_only([1, 2, 3, 4, 5, 6], groups, max_iter=1)


if __name__ == "__main__":
    unittest.main()
