import math
import unittest

import core
import timeseries_models as tm


class AutoregressiveModelTests(unittest.TestCase):
    def test_ar1_known_linear_series(self):
        result = tm.fit_ar([1, 2, 3, 4, 5, 6], order=1, steps=2, digits=2)
        self.assertAlmostEqual(result["model"]["intercept"], 1.0)
        self.assertAlmostEqual(result["model"]["coefficients"][0], 1.0)
        self.assertEqual(result["result"], [7.0, 8.0])
        self.assertEqual(result["formatted"], "['7.00', '8.00']")
        self.assertAlmostEqual(result["diagnostics"]["rmse"], 0.0)
        self.assertEqual(result["prediction_interval_95_approx"], [[7.0, 7.0], [8.0, 8.0]])

    def test_ar_fit_and_forecast_fixture(self):
        # Values follow y[t] = 1 + 0.5*y[t-1] exactly after the first value.
        values = [10.0]
        for _ in range(8):
            values.append(1 + 0.5 * values[-1])
        result = tm.fit_ar(values, order=1, steps=3)
        self.assertAlmostEqual(result["model"]["intercept"], 1.0, places=10)
        self.assertAlmostEqual(result["model"]["coefficients"][0], .5, places=10)
        self.assertEqual(len(result["prediction_interval_95_approx"]), 3)
        self.assertTrue(all(lo <= mid <= hi for lo, mid, hi in zip(
            (pair[0] for pair in result["prediction_interval_95_approx"]),
            result["result"],
            (pair[1] for pair in result["prediction_interval_95_approx"]))))

    def test_ar_validation_and_singular_design(self):
        for values, order, steps in [([1, 2, 3], 1, 0), ([1, 2, 3, 4], 0, 0),
                                     ([1, 2, 3, 4, 5], 1, -1),
                                     ([1, 2, float("nan"), 4], 1, 0),
                                     ([1, 2, 3, 4, 5, 6], 3, 0),
                                     ([1e151, 2, 3, 4], 1, 0)]:
            with self.subTest(values=values, order=order, steps=steps):
                with self.assertRaises(core.StatsError):
                    tm.fit_ar(values, order, steps)
        with self.assertRaisesRegex(core.StatsError, "singular"):
            tm.fit_ar([4, 4, 4, 4, 4, 4, 4, 4], order=1)

    def test_ar_output_is_finite_and_honest_about_intervals(self):
        result = tm.fit_ar([1, 2, 1, 2, 1, 2, 1, 2, 1], 1, 4)
        self.assertIn("exclude parameter uncertainty", result["interval_note"])
        self.assertTrue(all(math.isfinite(v) for pair in result["prediction_interval_95_approx"] for v in pair))


class SeasonalModelTests(unittest.TestCase):
    @staticmethod
    def series():
        seasonal = [0.0, 2.0, 0.0, -2.0]
        return [10.0 + 0.5 * t + seasonal[t % 4] for t in range(16)]

    def test_additive_decomposition_known_components(self):
        result = tm.seasonal_decompose(self.series(), period=4, digits=1)
        profile = result["result"]["seasonal_profile"]
        for actual, expected in zip(profile, [0, 2, 0, -2]):
            self.assertAlmostEqual(actual, expected, places=10)
        trend = result["result"]["trend"]
        for t in range(2, 14):
            self.assertAlmostEqual(trend[t], 10 + .5 * t, places=10)
        self.assertIsNone(trend[0])
        self.assertAlmostEqual(result["diagnostics"]["residual_rmse"], 0.0, places=10)
        self.assertEqual(result["result"]["seasonal_profile_formatted"],
                         ["0.0", "2.0", "0.0", "-2.0"])

    def test_even_period_forecast_known_fixture(self):
        result = tm.seasonal_forecast(self.series(), period=4, steps=4, digits=1)
        self.assertEqual(result["formatted"], "['18.0', '20.5', '19.0', '17.5']")
        self.assertIsNone(result["prediction_interval_95_approx"])
        self.assertIn("does not model residual autocorrelation", result["interval_note"])

    def test_odd_period_decomposition_and_forecast(self):
        profile = [1.0, -1.0, 0.0]
        values = [3.0 + .25*t + profile[t % 3] for t in range(12)]
        result = tm.seasonal_decompose(values, period=3)
        for actual, expected in zip(result["result"]["seasonal_profile"], profile):
            self.assertAlmostEqual(actual, expected, places=10)
        forecast = tm.seasonal_forecast(values, period=3, steps=3)
        self.assertAlmostEqual(forecast["result"][0], 7.0, places=10)
        self.assertAlmostEqual(forecast["result"][1], 5.25, places=10)
        self.assertAlmostEqual(forecast["result"][2], 6.5, places=10)

    def test_seasonal_errors_and_dispatch(self):
        with self.assertRaises(core.StatsError):
            tm.seasonal_decompose([1, 2, 3, 4, 5], period=2)
        with self.assertRaises(core.StatsError):
            tm.seasonal_decompose([1, 2, 3, 4, 5, 6, 7, 8, 9], period=0)
        with self.assertRaises(core.StatsError):
            tm.timeseries_model("seasonal_decompose", self.series(), period=4, steps=1)
        with self.assertRaises(core.StatsError):
            tm.timeseries_model("mystery", self.series())
        self.assertIn("seasonal_profile", tm.timeseries_model(
            "seasonal_decompose", self.series(), period=4)["result"])


if __name__ == "__main__":
    unittest.main()
