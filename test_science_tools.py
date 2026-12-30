import json
import math
import unittest

import agreement
import core
import multivariate
import uncertainty


class UncertaintyTests(unittest.TestCase):
    def test_independent_product_propagation(self):
        result = uncertainty.propagate("x*y", {"x": 2, "y": 3},
                                       {"x": 0.1, "y": 0.2})
        self.assertAlmostEqual(result["result"], 6)
        self.assertAlmostEqual(result["standard_uncertainty"], 0.5)
        self.assertEqual(result["assumption"], "independent inputs")
        json.dumps(result, allow_nan=False)

    def test_correlated_inputs(self):
        result = uncertainty.propagate(
            "x+y", {"x": 2, "y": 3}, {"x": 0.1, "y": 0.2},
            [[0.01, 0.01], [0.01, 0.04]])
        self.assertAlmostEqual(result["standard_uncertainty"], math.sqrt(0.07))

    def test_rejects_mismatched_or_asymmetric_covariance(self):
        with self.assertRaises(core.StatsError):
            uncertainty.propagate("x+y", {"x": 2, "y": 3}, {"x": 0.1})
        with self.assertRaises(core.StatsError):
            uncertainty.propagate("x+y", {"x": 2, "y": 3},
                                  {"x": 0.1, "y": 0.2},
                                  [[0.01, 0.0], [0.01, 0.04]])
        with self.assertRaises(core.StatsError):
            uncertainty.propagate("x+y", {"x": 2, "y": 3},
                                  {"x": 0.1, "y": 0.1},
                                  [[0.01, 0.02], [0.02, 0.01]])


class MultivariateLogisticTests(unittest.TestCase):
    def test_fit_and_predict(self):
        x = [[i, j] for i in range(5) for j in range(5)]
        y = [int((i * 7 + j * 3) % 5 < 2) for i, j in x]
        result = multivariate.logistic_regression(x, y, predict=[3, 2])
        self.assertTrue(result["converged"])
        self.assertEqual(len(result["coefficients"]), 3)
        self.assertGreater(result["prediction_probability"], 0.0)
        self.assertLess(result["prediction_probability"], 1.0)
        raw_eta = (result["coefficients"][0]["coefficient"]
                   + 3 * result["coefficients"][1]["coefficient"]
                   + 2 * result["coefficients"][2]["coefficient"])
        self.assertAlmostEqual(result["prediction_probability"],
                               1 / (1 + math.exp(-raw_eta)))
        self.assertEqual(result["inference_method"], "Wald normal approximation")
        json.dumps(result, allow_nan=False)

    def test_rejects_bad_dimensions_and_separation(self):
        with self.assertRaises(core.StatsError):
            multivariate.logistic_regression([[1, 2], [2, 3], [3, 4], [4, 5]],
                                             [0, 0, 1, 1])
        with self.assertRaises(core.StatsError):
            multivariate.logistic_regression(
                [[0, 0], [1, 0], [2, 1], [3, 1], [4, 2], [5, 2]],
                [0, 0, 0, 1, 1, 1])


class AgreementTests(unittest.TestCase):
    def test_bland_altman(self):
        result = agreement.bland_altman([1, 2, 3, 4], [1.1, 2.1, 2.9, 4.2])
        self.assertAlmostEqual(result["bias"], -0.075)
        self.assertLess(result["lower_limit"], result["bias"])
        self.assertGreater(result["upper_limit"], result["bias"])
        self.assertEqual(len(result["lower_limit_ci"]), 2)

    def test_icc_one_way_single_measure(self):
        result = agreement.icc([[1, 1.1], [2, 2.1], [3, 2.9], [4, 4.2]])
        self.assertEqual(result["type"], "ICC(1,1)")
        self.assertGreater(result["icc"], 0.9)
        self.assertLessEqual(result["ci"][0], result["icc"])
        self.assertGreaterEqual(result["ci"][1], result["icc"])

    def test_rejects_unbalanced_icc(self):
        with self.assertRaises(core.StatsError):
            agreement.icc([[1, 1], [2, 2, 3], [3, 3]])


if __name__ == "__main__":
    unittest.main()
