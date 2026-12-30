#!/usr/bin/env python3
"""Known-value tests for compare.py. Run from this directory:
python3 -m unittest test_compare -v
Expected values are textbook/table values, not re-derived from the code:
Clopper-Pearson & Wilson intervals, Garwood Poisson limits, Fisher's
tea-tasting table, chi-square table quantiles.
"""
import json
import math
import unittest

import compare
from compare import compare as cmp
from core import StatsError


class Diff(unittest.TestCase):
    def test_basic(self):
        r = cmp("diff", a=80, b=100)
        self.assertEqual(r["difference"], 20)
        self.assertEqual(r["absolute_difference"], 20)
        self.assertEqual(r["relative_percent"], 25.0)
        self.assertAlmostEqual(r["symmetric_percent_difference"],
                               20 / 90 * 100)
        self.assertEqual(r["ratio"], 1.25)
        self.assertEqual(r["fold_change"], 1.25)
        self.assertAlmostEqual(r["log2_fold_change"], math.log2(1.25))
        self.assertIsNone(r["percentage_points"])

    def test_percents_and_down(self):
        r = cmp("diff", a=40, b=30, percents=True)
        self.assertEqual(r["percentage_points"], -10)
        self.assertEqual(r["relative_percent"], -25.0)
        self.assertIn("-10.0 pp", r["formatted"])

    def test_zero_baseline_labelled_undefined(self):
        r = cmp("diff", a=0, b=5)
        self.assertEqual(r["difference"], 5)
        self.assertIsNone(r["ratio"])
        self.assertIn("ratio", r["undefined"])
        self.assertEqual(r["symmetric_percent_difference"], 200.0)

    def test_negative_ratio_no_log2(self):
        r = cmp("diff", a=-2, b=4)
        self.assertEqual(r["ratio"], -2.0)
        self.assertIsNone(r["log2_fold_change"])
        self.assertIn("log2_fold_change", r["undefined"])


class ProportionCI(unittest.TestCase):
    def test_wilson_known(self):  # 40/100, 95% Wilson ~ [0.3094, 0.4980]
        r = cmp("proportion_ci", successes=40, n=100)
        self.assertEqual(r["method"], "wilson")
        self.assertAlmostEqual(r["ci"][0], 0.3094, places=4)
        self.assertAlmostEqual(r["ci"][1], 0.4980, places=4)

    def test_clopper_pearson_known(self):  # 40/100 exact ~ [0.3033, 0.5028]
        r = cmp("proportion_ci", successes=40, n=100,
                method="clopper_pearson")
        self.assertAlmostEqual(r["ci"][0], 0.3033, places=4)
        self.assertAlmostEqual(r["ci"][1], 0.5028, places=4)
        # exact interval is wider than Wilson here
        w = cmp("proportion_ci", successes=40, n=100)
        self.assertLess(r["ci"][0], w["ci"][0])
        self.assertGreater(r["ci"][1], w["ci"][1])

    def test_clopper_pearson_edges(self):
        # 0/10: upper = 1 - 0.025^(1/10) = 0.3085; 10/10 symmetric
        r = cmp("proportion_ci", successes=0, n=10, method="clopper_pearson")
        self.assertEqual(r["ci"][0], 0.0)
        self.assertAlmostEqual(r["ci"][1], 0.3085, places=4)
        r = cmp("proportion_ci", successes=10, n=10, method="clopper_pearson")
        self.assertAlmostEqual(r["ci"][0], 1 - 0.3085, places=4)
        self.assertEqual(r["ci"][1], 1.0)

    def test_trials_alias_and_errors(self):
        self.assertEqual(cmp("proportion_ci", successes=1, trials=4)
                         ["proportion"], 0.25)
        for kw in ({"successes": 5, "n": 4}, {"successes": -1, "n": 4},
                   {"successes": 1.5, "n": 4}, {"successes": 1, "n": 0}):
            with self.assertRaises(StatsError, msg=str(kw)):
                cmp("proportion_ci", **kw)
        with self.assertRaises(StatsError):
            cmp("proportion_ci", successes=1, n=4, method="wald")


class TwoByTwo(unittest.TestCase):
    def test_odds_ratio_tea_tasting(self):
        # Fisher's lady tasting tea: [[3,1],[1,3]], OR=9, two-sided p=34/70
        r = cmp("odds_ratio", a=3, b=1, c=1, d=3)
        self.assertEqual(r["odds_ratio"], 9.0)
        self.assertAlmostEqual(r["fisher_exact_p_two_sided"], 34 / 70,
                               places=10)
        self.assertAlmostEqual(r["ci"][0], 0.3666, places=3)
        self.assertAlmostEqual(r["ci"][1], 220.93, places=1)
        self.assertFalse(r["continuity_correction"])

    def test_risk_ratio_known(self):
        # 20/100 vs 10/100: RR=2, log-method 95% CI ~ [0.987, 4.054]
        r = cmp("risk_ratio", a=20, b=80, c=10, d=90)
        self.assertEqual(r["risk_ratio"], 2.0)
        self.assertAlmostEqual(r["ci"][0], 0.9866, places=3)
        self.assertAlmostEqual(r["ci"][1], 4.0545, places=3)
        self.assertAlmostEqual(r["risk_difference"], 0.10)
        # OR for same table = (20*90)/(80*10) = 2.25
        self.assertEqual(cmp("odds_ratio", a=20, b=80, c=10, d=90)
                         ["odds_ratio"], 2.25)

    def test_nnt_nnh_and_unbounded_intervals(self):
        benefit = cmp("risk_ratio", a=10, b=90, c=20, d=80)
        self.assertEqual(benefit["nnt"], 10)
        self.assertIsNone(benefit["nnh"])
        self.assertIsNotNone(benefit["nnt_ci"])
        self.assertIn("NNT=10", benefit["formatted"])
        harm = cmp("risk_ratio", a=30, b=70, c=10, d=90)
        self.assertEqual(harm["nnh"], 5)
        self.assertIsNone(harm["nnt"])
        crossing = cmp("risk_ratio", a=10, b=90, c=10, d=90)
        self.assertIsNone(crossing["nnt_ci"])
        self.assertIsNone(crossing["nnh_ci"])
        self.assertIn("includes zero", crossing["nnt_nnh_note"])

    def test_fisher_strong_association(self):
        # [[8,2],[1,9]] two-sided Fisher p ~ 0.00548 (standard tables)
        r = cmp("odds_ratio", a=8, b=2, c=1, d=9)
        self.assertAlmostEqual(r["fisher_exact_p_two_sided"], 0.00548,
                               places=4)

    def test_zero_cell_correction_flagged(self):
        r = cmp("odds_ratio", a=0, b=10, c=5, d=10)
        self.assertTrue(r["continuity_correction"])
        self.assertIn("Haldane", r["note"])
        self.assertAlmostEqual(r["odds_ratio"], (0.5 * 10.5) / (10.5 * 5.5))
        r = cmp("risk_ratio", a=0, b=10, c=5, d=10)
        self.assertTrue(r["continuity_correction"])
        self.assertEqual(r["risk_group1"], 0.0)  # raw risk, uncorrected

    def test_table_errors(self):
        for kw in ({"a": 0, "b": 0, "c": 1, "d": 1},     # empty row
                   {"a": 0, "b": 1, "c": 0, "d": 1},     # empty column
                   {"a": -1, "b": 1, "c": 1, "d": 1},
                   {"a": 1.5, "b": 1, "c": 1, "d": 1}):
            with self.assertRaises(StatsError, msg=str(kw)):
                cmp("odds_ratio", **kw)


class RateCI(unittest.TestCase):
    def test_garwood_known(self):
        # 10 events: exact 95% count CI [4.795, 18.390] (Garwood tables)
        r = cmp("rate_ci", events=10, exposure=100)
        self.assertEqual(r["rate"], 0.1)
        self.assertAlmostEqual(r["count_ci"][0], 4.795, places=3)
        self.assertAlmostEqual(r["count_ci"][1], 18.390, places=3)
        self.assertAlmostEqual(r["ci"][0], 0.04795, places=4)
        self.assertAlmostEqual(r["ci"][1], 0.18390, places=4)

    def test_zero_events_and_per(self):
        # 0 events: upper count = -ln(0.025) = 3.689
        r = cmp("rate_ci", events=0, exposure=100, per=1000)
        self.assertEqual(r["ci"][0], 0.0)
        self.assertAlmostEqual(r["ci"][1], 36.889, places=2)

    def test_errors(self):
        for kw in ({"events": -1, "exposure": 10},
                   {"events": 1, "exposure": 0},
                   {"events": 1, "exposure": 10, "per": 0}):
            with self.assertRaises(StatsError, msg=str(kw)):
                cmp("rate_ci", **kw)


class CorrelationCI(unittest.TestCase):
    def test_known(self):
        # r=0.5, n=52: Fisher z 95% CI ~ [0.263, 0.680]
        r = cmp("correlation_ci", r=0.5, n=52)
        self.assertAlmostEqual(r["ci"][0], 0.263, places=3)
        self.assertAlmostEqual(r["ci"][1], 0.680, places=3)

    def test_errors(self):
        for kw in ({"r": 1, "n": 50}, {"r": -1, "n": 50},
                   {"r": 0.5, "n": 3}, {"r": 1.2, "n": 50}):
            with self.assertRaises(StatsError, msg=str(kw)):
                cmp("correlation_ci", **kw)


class MeanDiffCI(unittest.TestCase):
    def test_known_equal_variance(self):
        # means 7 vs 5, both sample var 2.5, n=5+5: diff=2, SE=1, df=8,
        # t crit 2.306 -> CI [-0.306, 4.306], t=2, p~0.0805
        r = cmp("mean_diff_ci", x=[5, 6, 7, 8, 9], y=[3, 4, 5, 6, 7])
        self.assertEqual(r["difference"], 2.0)
        self.assertAlmostEqual(r["se"], 1.0)
        self.assertAlmostEqual(r["df"], 8.0)
        self.assertAlmostEqual(r["ci"][0], -0.306, places=3)
        self.assertAlmostEqual(r["ci"][1], 4.306, places=3)
        self.assertAlmostEqual(r["p_value"], 0.0805, places=3)
        self.assertAlmostEqual(r["cohens_d"], 2 / math.sqrt(2.5))
        pooled = cmp("mean_diff_ci", x=[5, 6, 7, 8, 9], y=[3, 4, 5, 6, 7],
                     method="pooled")
        self.assertAlmostEqual(pooled["ci"][0], r["ci"][0])
        self.assertAlmostEqual(pooled["ci"][1], r["ci"][1])

    def test_errors(self):
        with self.assertRaises(StatsError):
            cmp("mean_diff_ci", x=[1, 1], y=[2, 2])  # zero variance
        with self.assertRaises(StatsError):
            cmp("mean_diff_ci", x=[1, 2], y=[2, 3], method="paired")


class RegressionExtras(unittest.TestCase):
    def test_theil_sen_known(self):
        # pairwise slopes 2, .5, 1, -1, .5, 2 -> median .75;
        # intercepts y-.75x = .25, 1.5, -.25, 1 -> median .625
        r = cmp("theil_sen", x=[1, 2, 3, 4], y=[1, 3, 2, 4])
        self.assertEqual(r["slope"], 0.75)
        self.assertEqual(r["intercept"], 0.625)
        self.assertEqual(r["n_pairs"], 6)

    def test_theil_sen_robust_to_outlier(self):
        r = cmp("theil_sen", x=[1, 2, 3, 4, 5], y=[1, 2, 3, 4, 100])
        self.assertEqual(r["slope"], 1.0)
        self.assertEqual(r["intercept"], 0.0)

    def test_theil_sen_errors(self):
        with self.assertRaises(StatsError):
            cmp("theil_sen", x=[2, 2, 2], y=[1, 2, 3])
        with self.assertRaises(StatsError):
            cmp("theil_sen", x=[1, 2], y=[1])

    def test_weighted_regression_known(self):
        # x=[1,2,3] y=[1,2,4] w=[1,1,2]: slope 4.25/2.75, intercept -8/11,
        # weighted R2 ~ 0.9731 (hand-computed)
        r = cmp("weighted_regression", x=[1, 2, 3], y=[1, 2, 4],
                weights=[1, 1, 2])
        self.assertAlmostEqual(r["slope"], 4.25 / 2.75)
        self.assertAlmostEqual(r["intercept"], -8 / 11)
        self.assertAlmostEqual(r["weighted_r_squared"], 0.9731, places=4)

    def test_weighted_equal_weights_matches_ols(self):
        import core
        x, y = [1, 2, 3, 4, 5], [2, 3, 5, 4, 6]
        wls = cmp("weighted_regression", x=x, y=y, weights=[1] * 5)
        ols = core.regression(x=x, y=y)
        self.assertAlmostEqual(wls["intercept"], ols["coefficients"][0])
        self.assertAlmostEqual(wls["slope"], ols["coefficients"][1])
        self.assertAlmostEqual(wls["weighted_r_squared"], ols["r_squared"])

    def test_weighted_errors(self):
        for kw in ({"x": [1, 2, 3], "y": [1, 2, 3], "weights": [1, -1, 1]},
                   {"x": [1, 2, 3], "y": [1, 2, 3], "weights": [1, 1]},
                   {"x": [2, 2, 2], "y": [1, 2, 3], "weights": [1, 1, 1]},
                   {"x": [1, 2, 3], "y": [1, 2, 3], "weights": [0, 0, 1]}):
            with self.assertRaises(StatsError, msg=str(kw)):
                cmp("weighted_regression", **kw)


class Conventions(unittest.TestCase):
    def test_unknown_op_and_confidence(self):
        with self.assertRaises(StatsError):
            cmp("nope")
        with self.assertRaises(StatsError):
            cmp("rate_ci", events=1, exposure=10, confidence=1.5)

    def test_digits_rounding_and_json(self):
        r = cmp("proportion_ci", successes=40, n=100, digits=3)
        self.assertIn("0.400", r["formatted"])
        self.assertIn("0.309", r["formatted"])
        for op, kw in [
                ("diff", {"a": 1, "b": 2}),
                ("proportion_ci", {"successes": 1, "n": 4}),
                ("odds_ratio", {"a": 3, "b": 1, "c": 1, "d": 3}),
                ("risk_ratio", {"a": 3, "b": 1, "c": 1, "d": 3}),
                ("rate_ci", {"events": 3, "exposure": 10}),
                ("correlation_ci", {"r": 0.5, "n": 20}),
                ("mean_diff_ci", {"x": [1, 2, 3], "y": [2, 3, 4]}),
                ("theil_sen", {"x": [1, 2, 3], "y": [1, 2, 4]}),
                ("weighted_regression",
                 {"x": [1, 2, 3], "y": [1, 2, 4], "weights": [1, 2, 1]})]:
            out = cmp(op, **kw)
            json.dumps(out)  # JSON-serialisable
            self.assertIn("formatted", out, op)
        self.assertEqual(set(compare.OPS),
                         {"diff", "proportion_ci", "odds_ratio", "risk_ratio",
                          "rate_ci", "correlation_ci", "mean_diff_ci",
                          "theil_sen", "weighted_regression"})


if __name__ == "__main__":
    unittest.main()
