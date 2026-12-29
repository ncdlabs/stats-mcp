import unittest

from core import StatsError
from count_regression import count_regression


class CountRegressionTests(unittest.TestCase):
    X = [[i] for i in range(10)]
    Y = [2, 2, 3, 3, 4, 5, 5, 6, 7, 8]

    def test_poisson_and_exposure_offset(self):
        result = count_regression(self.X, self.Y)
        self.assertEqual(result["family"], "poisson")
        self.assertGreater(result["terms"][1]["incidence_rate_ratio"], 1)
        self.assertGreater(result["terms"][1]["irr_ci"][1],
                           result["terms"][1]["irr_ci"][0])
        offset = count_regression(self.X, [2 * y for y in self.Y], exposure=[2] * 10)
        self.assertAlmostEqual(offset["terms"][0]["coefficient"],
                               result["terms"][0]["coefficient"], places=7)

    def test_negative_binomial_and_validation(self):
        result = count_regression(self.X, self.Y, family="negative_binomial", alpha=0.5)
        self.assertEqual(result["alpha"], 0.5)
        self.assertIn("NB2", result["method"])
        with self.assertRaises(StatsError):
            count_regression(self.X, self.Y, family="negative_binomial")
        with self.assertRaises(StatsError):
            count_regression(self.X, [1, 2, 3, 4, 1.2, 2, 3, 4, 5, 6])
        with self.assertRaises(StatsError):
            count_regression(self.X, self.Y, exposure=[0.0] * 10)


if __name__ == "__main__":
    unittest.main()
