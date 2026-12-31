#!/usr/bin/env python3
"""Known-value tests. Run: python3 -m unittest test_stats -v"""
import http.client
import json
import math
import os
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import HTTPServer

import algebra
import board
import core
import server


class Evaluate(unittest.TestCase):
    def test_basic_and_exact(self):
        r = core.evaluate("2 + 3 * 4")
        self.assertEqual(r["result"], 14)
        self.assertEqual(r["exact"], "14")
        self.assertEqual(core.evaluate("1/3 + 1/6")["exact"], "1/2")
        self.assertEqual(core.evaluate("2^10")["result"], 1024)

    def test_functions_vars_degrees(self):
        self.assertAlmostEqual(core.evaluate("sqrt(2)")["result"], math.sqrt(2))
        self.assertEqual(core.evaluate("x*2", {"x": 21})["result"], 42)
        self.assertAlmostEqual(
            core.evaluate("sin(90)", angle="deg")["result"], 1.0)
        self.assertEqual(core.evaluate("factorial(5)")["result"], 120)
        self.assertEqual(core.evaluate("comb(10,3)")["result"], 120)

    def test_rejects_code(self):
        for bad in ("__import__('os')", "open('x')", "1;2", "[1,2]", "x.y"):
            with self.assertRaises(core.StatsError, msg=bad):
                core.evaluate(bad)
        with self.assertRaises(core.StatsError):
            core.evaluate("1/0")


class Arithmetic(unittest.TestCase):
    def test_ops(self):
        self.assertEqual(core.arithmetic("add", 2, 3)["exact"], "5")
        self.assertEqual(core.arithmetic("divide", 1, 4)["exact"], "1/4")
        self.assertEqual(core.arithmetic("power", 2, 10)["result"], 1024)
        self.assertAlmostEqual(core.arithmetic("root", 27, 3)["result"], 3)
        self.assertAlmostEqual(core.arithmetic("log_base", 8, 2)["result"], 3)
        self.assertEqual(core.arithmetic("comb", 10, 3)["result"], 120)
        self.assertEqual(core.arithmetic("perm", 10, 3)["result"], 720)
        self.assertEqual(core.arithmetic("gcd", 12, 18)["result"], 6)
        self.assertEqual(core.arithmetic("lcm", 4, 6)["result"], 12)
        self.assertTrue(core.arithmetic("is_prime", 97)["result"])
        self.assertFalse(core.arithmetic("is_prime", 91)["result"])
        self.assertEqual(core.arithmetic("prime_factors", 360)["result"],
                         {"2": 3, "3": 2, "5": 1})
        self.assertEqual(core.arithmetic("sum", values=[1, 2, 3])["result"], 6)
        self.assertEqual(core.arithmetic("to_fraction", 0.375)["result"], "3/8")
        with self.assertRaises(core.StatsError):
            core.arithmetic("divide", 1, 0)


class PercentRatio(unittest.TestCase):
    def test_ops(self):
        self.assertEqual(core.percent_ratio("percent_of", 25, 200)["result"], 12.5)
        self.assertEqual(core.percent_ratio("percent_change", 80, 100)["result"], 25)
        self.assertEqual(core.percent_ratio("percentage_points", 40, 55)["result"], 15)
        self.assertEqual(core.percent_ratio("ratio_simplify", 12, 18)["formatted"], "2:3")
        self.assertEqual(core.percent_ratio(
            "weighted_average", values=[10, 20], weights=[1, 3])["result"], 17.5)
        self.assertEqual(core.percent_ratio("margin", 80, 100)["result"], 20)


class Describe(unittest.TestCase):
    def test_known(self):
        r = core.describe([1, 2, 3, 4, 5])
        self.assertEqual((r["n"], r["mean"], r["median"]), (5, 3, 3))
        self.assertAlmostEqual(r["variance_population"], 2.0)
        self.assertAlmostEqual(r["variance_sample"], 2.5)
        self.assertEqual((r["q1"], r["q3"], r["iqr"]), (2, 4, 2))
        r2 = core.describe([1, 1, 1, 1, 100])
        self.assertEqual(r2["outliers_iqr"], [100])


class Distributions(unittest.TestCase):
    def test_normal(self):
        self.assertAlmostEqual(core.distribution("normal", "cdf", 0)["result"], 0.5)
        self.assertAlmostEqual(
            core.distribution("normal", "cdf", 1.959964)["result"], 0.975, places=5)
        self.assertAlmostEqual(
            core.distribution("normal", "quantile", p=0.975)["result"],
            1.959964, places=5)

    def test_discrete(self):
        # P(X=2), Bin(4, .5) = 6/16
        self.assertAlmostEqual(core.distribution(
            "binomial", "pmf", 2, n=4, prob=0.5)["result"], 0.375)
        self.assertAlmostEqual(core.distribution(
            "poisson", "pmf", 0, lam=3)["result"], math.exp(-3))
        self.assertAlmostEqual(core.distribution(
            "exponential", "cdf", 1, lam=1)["result"], 1 - math.exp(-1))

    def test_continuous_special(self):
        # chi2 df=2 is Exp(rate 1/2): cdf(2)=1-e^-1
        self.assertAlmostEqual(core.distribution(
            "chi_square", "cdf", 2, df=2)["result"], 1 - math.exp(-1), places=10)
        self.assertAlmostEqual(core.distribution(
            "t", "cdf", 0, df=10)["result"], 0.5)
        self.assertAlmostEqual(core.distribution(
            "t", "quantile", p=0.975, df=10)["result"], 2.228139, places=5)
        self.assertAlmostEqual(core.distribution(
            "beta", "mean", a=2, b=5)["result"], 2 / 7)
        self.assertAlmostEqual(core.distribution(
            "beta", "cdf", 0.5, a=1, b=1)["result"], 0.5)
        self.assertAlmostEqual(core.distribution(
            "f", "cdf", 1, df=1, df2=1)["result"], 0.5, places=10)
        self.assertAlmostEqual(core.distribution(
            "gamma", "mean", a=3, scale=2)["result"], 6)

    def test_f_variance_when_defined(self):
        # F(5, 10): 2*d2^2*(d1+d2-2) /
        # (d1*(d2-2)^2*(d2-4)) = 65/48.
        self.assertAlmostEqual(
            core.distribution("f", "variance", df=5, df2=10)["result"],
            65 / 48)
        for df2 in (2, 4):
            with self.assertRaises(core.StatsError):
                core.distribution("f", "variance", df=5, df2=df2)

    def test_pdf_support_boundaries(self):
        # Finite endpoint limits must be returned at the support boundary.
        self.assertEqual(core.distribution(
            "beta", "pdf", 0, a=1, b=1)["result"], 1.0)
        self.assertEqual(core.distribution(
            "beta", "pdf", 1, a=1, b=1)["result"], 1.0)
        self.assertEqual(core.distribution(
            "gamma", "pdf", 0, a=1, scale=2)["result"], 0.5)
        self.assertEqual(core.distribution(
            "f", "pdf", 0, df=2, df2=5)["result"], 1.0)

    def test_infinite_pdf_at_support_boundary_is_an_error(self):
        # These density limits diverge; do not serialize an infinity or report 0.
        cases = (
            ("beta", {"a": 0.5, "b": 2}, 0),
            ("beta", {"a": 2, "b": 0.5}, 1),
            ("gamma", {"a": 0.5, "scale": 2}, 0),
            ("f", {"df": 1, "df2": 5}, 0),
        )
        for name, params, x in cases:
            with self.subTest(name=name, params=params, x=x):
                with self.assertRaises(core.StatsError):
                    core.distribution(name, "pdf", x, **params)


class CorrelationRegression(unittest.TestCase):
    def test_correlation(self):
        r = core.correlation([1, 2, 3, 4], [2, 4, 6, 8])
        self.assertAlmostEqual(r["result"], 1.0)
        self.assertAlmostEqual(core.correlation(
            [1, 2, 3], [3, 2, 1], "spearman")["result"], -1.0)
        self.assertAlmostEqual(core.correlation(
            [1, 2, 3], [1, 3, 2], "kendall")["result"], 1 / 3)

    def test_rank_correlation_inference_and_joint_ties(self):
        spearman = core.correlation([1, 2, 3, 4, 5], [1, 2, 3, 5, 4],
                                    "spearman")
        self.assertGreaterEqual(spearman["p_value"], 0)
        self.assertLessEqual(spearman["p_value"], 1)
        self.assertEqual(len(spearman["ci"]), 2)
        self.assertLess(spearman["ci"][0], spearman["result"])
        self.assertGreater(spearman["ci"][1], spearman["result"])
        self.assertEqual(spearman["ci_method"],
                         "Fisher z approximation for rank correlation")
        perfect = core.correlation([1, 2, 3, 4], [4, 3, 2, 1], "spearman")
        self.assertEqual(perfect["p_value"], 0.0)
        self.assertIsNone(perfect["t"])
        self.assertIsNone(perfect["ci"])
        json.dumps(perfect, allow_nan=False)
        kendall = core.correlation([1, 1, 2, 3, 4], [1, 1, 2, 4, 3],
                                   "kendall")
        self.assertEqual(kendall["ties_x"], 1)
        self.assertEqual(kendall["ties_y"], 1)
        self.assertTrue(math.isfinite(kendall["p_value"]))
        self.assertAlmostEqual(kendall["p_value"], 0.06851328928038392)
        self.assertEqual(len(kendall["ci"]), 2)
        with self.assertRaises(core.StatsError):
            core.correlation([1, 2, 3, 4], [1, 2, 3, 4], "spearman",
                             confidence=1)

    def test_permutation_and_bootstrap_rank_inference(self):
        exact = core.correlation([1, 2, 3], [1, 2, 3], "spearman",
                                 p_method="permutation")
        self.assertAlmostEqual(exact["p_value"], 1 / 3)
        self.assertEqual(exact["p_method"], "exact two-sided permutation")
        self.assertEqual(exact["permutation_resamples"], 6)
        self.assertIsNone(exact["permutation_seed"])
        self.assertLessEqual(exact["permutation_work_units"],
                             exact["permutation_work_limit"])
        values = [1, 3, 2, 4, 6, 5, 7, 9, 8, 10]
        mc1 = core.correlation(list(range(10)), values, "kendall",
                               p_method="permutation", permutations=200,
                               seed=17)
        mc2 = core.correlation(list(range(10)), values, "kendall",
                               p_method="permutation", permutations=200,
                               seed=17)
        self.assertEqual(mc1["p_value"], mc2["p_value"])
        self.assertIn("Monte Carlo", mc1["p_method"])
        self.assertEqual(mc1["permutation_resamples"], 200)
        self.assertEqual(mc1["permutation_seed"], 17)
        self.assertLessEqual(mc1["permutation_work_units"],
                             mc1["permutation_work_limit"])
        x = list(range(12))
        y = [1, 3, 2, 5, 4, 7, 6, 8, 10, 9, 11, 12]
        boot = core.correlation(x, y, "spearman", ci_method="bootstrap",
                                bootstrap_samples=300, seed=9)
        repeat = core.correlation(x, y, "spearman", ci_method="bootstrap",
                                  bootstrap_samples=300, seed=9)
        self.assertEqual(boot["ci"], repeat["ci"])
        self.assertLess(boot["ci"][0], boot["result"])
        self.assertGreater(boot["ci"][1], boot["result"])
        with self.assertRaises(core.StatsError):
            core.correlation(list(range(101)), list(range(101)), "kendall",
                             ci_method="bootstrap")
        with self.assertRaises(core.StatsError):
            core.correlation([1, 2, 3], [1, 3, 2], "spearman",
                             p_method="permutation", seed=-1)
        with self.assertRaises(core.StatsError):
            core.correlation(list(range(12)), list(range(12)), "spearman",
                             ci_method="bootstrap", bootstrap_samples=10)
        with self.assertRaises(core.StatsError):
            core.correlation([1, 2, 3], [1, 3, 2], "spearman",
                             ci_method="bootstrap")

    def test_bca_bootstrap_and_resampling_metadata(self):
        x = [1, 2, 3, 4, 5, 6, 7, 8]
        y = [1, 3, 2, 5, 4, 7, 6, 8]
        first = core.correlation(x, y, "spearman", ci_method="bca",
                                 bootstrap_samples=500, seed=31)
        second = core.correlation(x, y, "spearman", ci_method="bca",
                                  bootstrap_samples=500, seed=31)
        self.assertEqual(first["ci"], second["ci"])
        self.assertEqual(first["ci_method"], "paired bca bootstrap")
        self.assertEqual(first["bootstrap_samples_requested"], 500)
        self.assertEqual(first["bootstrap_samples"],
                         500 - first["bootstrap_samples_invalid"])
        self.assertLessEqual(first["bootstrap_work_units"],
                             first["bootstrap_work_limit"])
        self.assertLess(first["ci"][0], first["result"])
        self.assertGreater(first["ci"][1], first["result"])
        json.dumps(first, allow_nan=False)

    def test_regression(self):
        r = core.regression(x=[0, 1, 2, 3], y=[1, 3, 5, 7])
        self.assertAlmostEqual(r["coefficients"][0], 1)
        self.assertAlmostEqual(r["coefficients"][1], 2)
        self.assertAlmostEqual(r["r_squared"], 1)
        r2 = core.regression(X=[[1, 0], [0, 1], [1, 1], [2, 1], [1, 2]],
                             y=[3, 5, 8, 11, 13])  # y=3x1+5x2
        self.assertAlmostEqual(r2["coefficients"][1], 3, places=9)
        self.assertAlmostEqual(r2["coefficients"][2], 5, places=9)
        r3 = core.regression(x=[0, 1, 2, 3, 4], y=[0, 1, 4, 9, 16], degree=2)
        self.assertAlmostEqual(r3["coefficients"][2], 1, places=9)
        self.assertEqual(len(r["diagnostics"]["leverage"]), 4)
        self.assertAlmostEqual(sum(r["diagnostics"]["leverage"]), 2)
        self.assertGreaterEqual(r["condition_number"], 1)
        self.assertFalse(r["condition_warning"])
        with self.assertRaises(core.StatsError):
            core.regression(X=[[], [], []], y=[1, 2, 3])

    def test_regression_reference_values_and_influence(self):
        # OLS reference calculated from closed-form centered sums: y=[1,2,1,3,4],
        # x=[0,1,2,3,4] gives slope 0.7 and intercept 0.8.
        result = core.regression(x=[0, 1, 2, 3, 4], y=[1, 2, 1, 3, 4])
        self.assertAlmostEqual(result["coefficients"][0], 0.8)
        self.assertAlmostEqual(result["coefficients"][1], 0.7)
        diag = result["diagnostics"]
        self.assertEqual(len(diag["studentized_residuals"]), 5)
        self.assertEqual(len(diag["cooks_distance"]), 5)
        self.assertTrue(all(value >= 0 for value in diag["cooks_distance"]))
        json.dumps(result, allow_nan=False)
        # Scaling a predictor by a small unit conversion must not trigger the
        # solver's absolute-pivot singularity threshold.
        scaled = core.regression(x=[0, 1e-8, 2e-8, 3e-8, 4e-8],
                                 y=[2, 2 + 3e-8, 2 + 6e-8,
                                    2 + 9e-8, 2 + 12e-8])
        self.assertAlmostEqual(scaled["coefficients"][0], 2, places=7)
        self.assertAlmostEqual(scaled["coefficients"][1], 3, places=6)

    def test_hc3_robust_standard_errors(self):
        x, y = [0, 1, 2, 3, 4, 5], [0, 1.1, 1.9, 3.2, 3.8, 8]
        classic = core.regression(x=x, y=y)
        robust = core.regression(x=x, y=y, robust=True)
        self.assertIn("HC3", robust["robust_method"])
        self.assertEqual(len(robust["robust_std_errors"]), 2)
        self.assertAlmostEqual(robust["robust_std_errors"][0],
                               0.8501575038531661)
        self.assertAlmostEqual(robust["robust_std_errors"][1],
                               0.49685383447424986)
        self.assertNotAlmostEqual(robust["robust_std_errors"][1],
                                  classic["std_errors"][1])
        json.dumps(robust, allow_nan=False)
        with self.assertRaises(core.StatsError):
            core.regression(x=x, y=y, robust=1)

    def test_logistic(self):
        r = core.logistic_regression([-2, -1, 0, 1, 2, -3, 3, 0.5, 2.5, -0.5],
                                     [0, 0, 0, 1, 1, 0, 1, 0, 0, 1], predict=2)
        self.assertGreater(r["slope"], 0)
        self.assertGreater(r["prediction_probability"], 0.5)
        self.assertTrue(r["converged"])
        self.assertGreater(r["iterations"], 0)
        self.assertFalse(r["separation_warning"])
        self.assertEqual(r["inference_method"], "Wald normal approximation")
        self.assertAlmostEqual(r["standard_errors"]["slope"],
                               0.4894102191059883)
        self.assertLess(r["coefficient_ci"]["slope"][0], r["slope"])
        self.assertGreater(r["coefficient_ci"]["slope"][1], r["slope"])
        self.assertLess(r["odds_ratio_ci"][0], r["odds_ratio_per_unit"])
        self.assertGreater(r["odds_ratio_ci"][1], r["odds_ratio_per_unit"])
        json.dumps(r, allow_nan=False)
        with self.assertRaises(core.StatsError):
            core.logistic_regression([-2, -1, 0, 1], [0, 0, 1, 1],
                                     confidence=1)

    def test_logistic_profile_likelihood_and_separation(self):
        x = [-2, -1, 0, 1, 2, -3, 3, 0.5, 2.5, -0.5]
        y = [0, 0, 0, 1, 1, 0, 1, 0, 0, 1]
        result = core.logistic_regression(x, y, ci_method="profile")
        low, high = result["coefficient_ci"]["slope"]
        self.assertLess(low, result["slope"])
        self.assertGreater(high, result["slope"])
        self.assertEqual(result["inference_method"],
                         "profile likelihood coefficient intervals")
        self.assertLess(result["coefficient_ci"]["intercept"][0],
                        result["intercept"])
        self.assertGreater(result["coefficient_ci"]["intercept"][1],
                           result["intercept"])
        self.assertAlmostEqual(result["odds_ratio_ci"][0], math.exp(low))
        # Profile endpoints are the values whose likelihood-ratio statistic
        # equals the chi-square(1) confidence cutoff.
        cutoff = core.distribution("chi_square", "quantile", p=0.95,
                                   df=1)["result"]
        ll = core._logistic_loglik(x, y, result["intercept"], result["slope"])
        for parameter, bounds in result["coefficient_ci"].items():
            for endpoint in bounds:
                nuisance = core._profile_other(x, y, endpoint, parameter)
                a, b = ((endpoint, nuisance) if parameter == "intercept"
                        else (nuisance, endpoint))
                lr = 2 * (ll - core._logistic_loglik(x, y, a, b))
                self.assertAlmostEqual(lr, cutoff, places=6)
        json.dumps(result, allow_nan=False)
        with self.assertRaises(core.StatsError):
            core.logistic_regression([-3, -2, -1, 1, 2, 3],
                                     [0, 0, 0, 1, 1, 1], ci_method="profile")


class Hypothesis(unittest.TestCase):
    def test_t_tests(self):
        r = core.hypothesis("t_one_sample", x=[5, 6, 7, 8, 9], mu0=5)
        self.assertAlmostEqual(r["mean"], 7)
        self.assertLess(r["p_value"], 0.05)
        r2 = core.hypothesis("t_welch", x=[1, 2, 3, 4], y=[10, 11, 12, 13])
        self.assertLess(r2["p_value"], 0.001)
        self.assertLess(r2["cohens_d"], -3)

    def test_proportion_chi2_anova(self):
        r = core.hypothesis("proportion_ci", successes=40, trials=100)
        self.assertAlmostEqual(r["proportion"], 0.4)
        self.assertLess(r["ci_wilson"][0], 0.4)
        self.assertGreater(r["ci_wilson"][1], 0.4)
        g = core.hypothesis("chi_square_gof", observed=[10, 20, 30],
                            expected=[20, 20, 20])
        self.assertAlmostEqual(g["chi_square"], 10)
        self.assertAlmostEqual(g["p_value"], math.exp(-5), places=6)
        a = core.hypothesis("anova_oneway",
                            groups=[[1, 2, 3], [10, 11, 12], [20, 21, 22]])
        self.assertLess(a["p_value"], 0.001)

    def test_rank_and_sample_size(self):
        r = core.hypothesis("mann_whitney", x=[1, 2, 3], y=[4, 5, 6])
        self.assertEqual(r["U"], 0)
        self.assertEqual(core.hypothesis(
            "sample_size_proportion", mu0=0.05)["result"], 385)

    def test_exact_small_sample_rank_tests(self):
        mw = core.hypothesis("mann_whitney", x=[1, 2, 3], y=[4, 5, 6])
        self.assertEqual(mw["method"], "exact permutation")
        self.assertAlmostEqual(mw["p_value"], 0.1)
        wx = core.hypothesis("wilcoxon", x=[1, 2, 3], y=[0, 0, 0])
        self.assertEqual(wx["method"], "exact sign permutation")
        self.assertAlmostEqual(wx["p_value"], 0.25)
        self.assertEqual(core.hypothesis(
            "mann_whitney", x=[1, 2], y=[3, 4], method="asymptotic")
            ["method"], "normal approximation")
        large_x, large_y = list(range(20)), list(range(20, 40))
        self.assertEqual(core.hypothesis("mann_whitney", x=large_x,
                                          y=large_y)["method"],
                         "normal approximation")
        with self.assertRaises(core.StatsError):
            core.hypothesis("mann_whitney", x=large_x, y=large_y,
                            method="exact")

    def test_kruskal_wallis_and_dunn_posthoc(self):
        result = core.hypothesis(
            "kruskal_wallis", groups=[[1, 2, 3], [6, 5, 4], [8, 9, 7]])
        self.assertAlmostEqual(result["H"], 7.2)
        self.assertAlmostEqual(result["p_value"], 0.02732372244729257)
        self.assertEqual(result["posthoc_adjustment"], "holm")
        self.assertEqual(len(result["posthoc"]), 3)
        self.assertEqual(result["posthoc"], core.hypothesis(
            "kruskal_wallis", groups=[[1, 2, 3], [6, 5, 4], [8, 9, 7]],
            posthoc="holm")["posthoc"])
        bh = core.hypothesis(
            "kruskal_wallis", groups=[[1, 2, 3], [6, 5, 4], [8, 9, 7]],
            posthoc="bh")
        self.assertEqual(bh["posthoc_adjustment"], "benjamini_hochberg")
        tied = core.hypothesis("kruskal_wallis",
                               groups=[[1, 1, 2], [1, 2, 2], [2, 3, 3]])
        self.assertLess(tied["tie_correction"], 1)
        self.assertAlmostEqual(result["posthoc"][1]["adjusted_p_value"],
                               0.02187107427460666)
        with self.assertRaises(core.StatsError):
            core.hypothesis("kruskal_wallis", groups=[[1], [1], [1]])
        with self.assertRaises(core.StatsError):
            core.hypothesis("kruskal_wallis", groups=[[1], [2], [3]],
                            posthoc="nope")

    def test_friedman_and_paired_posthoc(self):
        result = core.hypothesis(
            "friedman", groups=[[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]])
        self.assertAlmostEqual(result["chi_square"], 8)
        self.assertAlmostEqual(result["p_value"], 0.01831563888873418)
        self.assertEqual(result["subjects"], 4)
        self.assertEqual(result["posthoc"][0]["p_value"], 0.125)
        self.assertAlmostEqual(result["posthoc"][0]["adjusted_p_value"], 0.375)
        tied = core.hypothesis("friedman",
                               groups=[[1, 1, 2], [1, 2, 2], [2, 3, 3]])
        self.assertLess(tied["tie_correction"], 1)
        with self.assertRaises(core.StatsError):
            core.hypothesis("friedman", groups=[[1, 2], [1], [2, 3]])
        with self.assertRaises(core.StatsError):
            core.hypothesis("friedman", groups=[[1, 1], [1, 1], [1, 1]])

    def test_median_and_variance_intervals(self):
        median = core.hypothesis("median_ci", x=list(range(1, 11)))
        self.assertEqual(median["ci"], [2.0, 9.0])
        self.assertAlmostEqual(median["achieved_confidence"], 1002 / 1024)
        too_small = core.hypothesis("median_ci", x=[1, 2])
        self.assertFalse(too_small["finite"])
        self.assertEqual(too_small["ci"], [None, None])

        result = core.hypothesis("variance_ci", x=[1, 2, 3, 4, 5])
        self.assertAlmostEqual(result["variance"], 2.5)
        self.assertAlmostEqual(result["variance_ci"][0], 0.897, places=3)
        self.assertAlmostEqual(result["variance_ci"][1], 20.63, places=1)
        self.assertEqual(result["sd_ci"], [
            math.sqrt(result["variance_ci"][0]),
            math.sqrt(result["variance_ci"][1])])


class Timeseries(unittest.TestCase):
    def test_ops(self):
        self.assertEqual(core.timeseries("deltas", [1, 4, 9])["result"], [3, 5])
        self.assertEqual(core.timeseries(
            "rolling_mean", [1, 2, 3, 4], window=2)["result"], [1.5, 2.5, 3.5])
        self.assertAlmostEqual(core.timeseries(
            "cagr", [100, 121], periods=2)["result"], 10.0)
        self.assertEqual(core.timeseries(
            "linear_forecast", [1, 3, 5], periods=2)["result"], [7, 9])
        self.assertAlmostEqual(core.timeseries(
            "autocorrelation", [1, 2, 3, 4, 5], lag=1)["result"], 1.0)


class Bayes(unittest.TestCase):
    def test_theorem(self):
        # classic: prior 1%, sens 99%, spec 95% -> ~16.7%
        r = core.bayes("theorem", prior=0.01, sensitivity=0.99, specificity=0.95)
        self.assertAlmostEqual(r["posterior"], 0.0099 / (0.0099 + 0.0495))

    def test_odds_beta_naive(self):
        r = core.bayes("posterior_odds", prior=0.5, evidence=[3, 3])
        self.assertAlmostEqual(r["posterior"], 0.9)
        b = core.bayes("beta_binomial", successes=8, trials=10)
        self.assertAlmostEqual(b["mean"], 9 / 12)
        self.assertLess(b["credible_interval"][0], b["mean"])
        self.assertGreater(b["credible_interval"][1], b["mean"])
        nb = core.bayes("naive_bayes", training=[
            {"label": "spam", "features": {"word": "free", "len": 10}},
            {"label": "spam", "features": {"word": "free", "len": 12}},
            {"label": "ham", "features": {"word": "meeting", "len": 50}},
            {"label": "ham", "features": {"word": "meeting", "len": 60}},
        ], features={"word": "free", "len": 11})
        self.assertEqual(nb["result"], "spam")
        self.assertGreater(nb["probabilities"]["spam"], 0.8)


class Algebra(unittest.TestCase):
    def test_poly(self):
        self.assertEqual(algebra.algebra("simplify", p="x^2+2x+1")["result"],
                         "x^2 + 2x + 1")
        self.assertEqual(algebra.algebra(
            "multiply", p="x+1", q="x-1")["result"], "x^2 - 1")
        d = algebra.algebra("divide", p="x^2-1", q="x-1")
        self.assertEqual((d["quotient"], d["remainder"]), ("x + 1", "0"))
        self.assertEqual(algebra.algebra("derivative", p="x^3+2x")["result"],
                         "3x^2 + 2")
        self.assertEqual(algebra.algebra("integral", p="3x^2+2")["result"],
                         "x^3 + 2x + C")
        self.assertEqual(algebra.algebra(
            "definite_integral_poly", p="x", a=0, b=2)["exact"], "2")
        self.assertEqual(algebra.algebra(
            "compose", p="x^2+1", q="x+1")["result"], "x^2 + 2x + 2")

    def test_factor_solve(self):
        f = algebra.algebra("factor", p="x^2-5x+6")
        self.assertEqual(sorted(f["rational_roots"]), ["2", "3"])
        s = algebra.algebra("solve", p="x^2-5x+6")
        self.assertEqual([r["exact"] for r in s["result"]], ["2", "3"])
        s2 = algebra.algebra("solve", p="x^2+1")
        self.assertEqual(len(s2["result"]), 2)
        self.assertAlmostEqual(abs(s2["result"][0]["imag"]), 1, places=9)
        s3 = algebra.algebra("solve", p="2x-4")
        self.assertEqual(s3["result"][0]["exact"], "2")

    def test_systems_matrix(self):
        r = algebra.algebra("solve_system", matrix=[[2, 1], [1, 3]],
                            vector=[5, 10])
        self.assertEqual(r["result"], ["1", "3"])
        self.assertEqual(algebra.algebra(
            "determinant", matrix=[[2, 1], [1, 3]])["exact"], "5")
        inv = algebra.algebra("inverse_matrix", matrix=[[2, 0], [0, 4]])
        self.assertEqual(inv["result"], [["1/2", "0"], ["0", "1/4"]])
        self.assertEqual(algebra.algebra(
            "rank", matrix=[[1, 2], [2, 4]])["result"], 1)
        sr = algebra.algebra("simplify_rational", p="x^2-1", q="x-1")
        self.assertEqual(sr["excluded_x"], ["1"])

    def test_numeric_function(self):
        r = algebra.algebra("derivative", expression="x^2", x=3)
        self.assertAlmostEqual(r["result"], 6, places=5)
        i = algebra.algebra("integral", expression="x", a=0, b=2)
        self.assertAlmostEqual(i["result"], 2, places=9)


class Board(unittest.TestCase):
    def test_template(self):
        t = board.board_template("counts_by_status", "default",
                                 project="website")
        self.assertIn("board-query", t["command"])
        self.assertIn("project = 'website'", t["sql"])
        self.assertEqual(board.board_template("done_open")["board"],
                         "default")
        # decisions_by_owner: real column is labels (JSON array), not tags
        d = board.board_template("decisions_by_owner", "default")
        self.assertIn("labels::text like '%decision%'", d["sql"])
        self.assertNotIn("tags", d["sql"])
        with self.assertRaises(core.StatsError):
            board.board_template("counts_by_status", "evil;drop")
        with self.assertRaises(core.StatsError):
            board.board_template("counts_by_status", "default",
                                 project="x'; drop table tasks; --")

    def test_stats_reconcile(self):
        r = board.board_stats(counts={"done": 269, "open": 156}, total=425,
                              yesterday={"done": 260, "open": 165, "total": 425})
        self.assertAlmostEqual(r["percents"]["done"], 269 / 425 * 100)
        self.assertEqual(r["deltas_vs_yesterday"]["done"], 9)
        with self.assertRaises(core.StatsError):
            board.board_stats(counts={"ready": 59, "review": 28}, total=156)
        r2 = board.board_stats(rows=[{"status": "done", "n": 3},
                                     {"status": "ready", "n": 2}])
        self.assertEqual(r2["total"], 5)


class Server(unittest.TestCase):
    def test_rpc(self):
        code, obj = server.handle_rpc({"method": "tools/list", "id": 1})
        names = [t["name"] for t in obj["result"]["tools"]]
        for expected in ("math", "descriptive_statistics", "inferential_statistics", "association_analysis",
                         "board_analysis", "time_analysis",
                         "unsupervised"):
            self.assertIn(expected, names)
        self.assertNotIn("evaluate", names)
        self.assertLessEqual(len(names), 25)
        code, obj = server.handle_rpc({
            "method": "tools/call", "id": 2,
            "params": {"name": "percent_ratio",
                       "arguments": {"op": "percent_of", "a": 269, "b": 425}}})
        result = json.loads(obj["result"]["content"][0]["text"])
        self.assertAlmostEqual(result["result"], 269 / 425 * 100)
        code, obj = server.handle_rpc({
            "method": "tools/call", "id": 3,
            "params": {"name": "evaluate", "arguments": {"expression": "1/0"}}})
        self.assertTrue(obj["result"]["isError"])

    def test_legacy_discovery_profile_keeps_direct_names(self):
        config = server.Config(discovery_profile="legacy")
        code, obj = server.handle_rpc({"method": "tools/list", "id": 1},
                                      config=config)
        names = [tool["name"] for tool in obj["result"]["tools"]]
        for expected in ("evaluate", "regression", "timeseries", "dates",
                         "board_stats", "unsupervised"):
            self.assertIn(expected, names)
        self.assertNotIn("math", names)

    def test_family_tool_dispatch_preserves_original_call_shape(self):
        result = server.call_tool("math", {
            "tool": "arithmetic",
            "arguments": {"op": "add", "a": 2, "b": 3}})
        self.assertEqual(result["result"], 5)
        # Legacy direct names remain callable outside discovery.
        direct = server.call_tool("arithmetic", {"op": "add", "a": 2, "b": 3})
        self.assertEqual(direct["result"], 5)

    def test_tool_worker_round_trip(self):
        result = server.call_tool("evaluate", {"expression": "1+2"})
        self.assertEqual(result["exact"], "3")

    def test_http_rejects_malformed_json_as_bad_request(self):
        config = server.Config(host="127.0.0.1", port=0)
        httpd = server.make_server(config)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port)
            conn.request("POST", "/mcp", body="{", headers={"Content-Length": "1"})
            response = conn.getresponse()
            self.assertEqual(response.status, 400)
            self.assertIn("invalid JSON", response.read().decode())
            conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_docker_copies_all_python_modules(self):
        with open("Dockerfile", encoding="utf-8") as dockerfile:
            self.assertIn("COPY *.py ./", dockerfile.read())

    def test_rpc_invalid_inputs_return_json_rpc_errors(self):
        _, obj = server.handle_rpc([])
        self.assertEqual(obj["error"]["code"], -32600)
        _, obj = server.handle_rpc({"method": "tools/list", "params": []})
        self.assertEqual(obj["error"]["code"], -32602)

    def test_worker_configuration_rejects_non_finite_timeout(self):
        with patch.dict(os.environ, {"STATS_MCP_TIMEOUT_SEC": "nan"}, clear=False):
            with self.assertRaisesRegex(server.ConfigError, "expected a number"):
                server.load_config(os.environ)

    def test_empty_token_file_does_not_disable_auth(self):
        # Close the writer before the server opens the path. Windows does not
        # allow a second handle to this NamedTemporaryFile by default.
        with tempfile.TemporaryDirectory() as directory:
            token_path = os.path.join(directory, "tokens.json")
            with open(token_path, "w", encoding="utf-8") as token_file:
                token_file.write("{}")
            with patch.dict(os.environ, {"STATS_MCP_TOKENS_FILE": token_path}, clear=False):
                with self.assertRaisesRegex(server.ConfigError, "non-empty"):
                    server.load_config(os.environ)


class Formatting(unittest.TestCase):
    def test_rounding_modes(self):
        self.assertEqual(core.fmt(2.5, 0, "half_even"), "2")
        self.assertEqual(core.fmt(2.5, 0, "half_up"), "3")
        self.assertEqual(core.fmt(1234567.891, 2, thousands=True), "1,234,567.89")


if __name__ == "__main__":
    unittest.main()
