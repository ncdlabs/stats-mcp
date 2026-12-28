import math
import unittest

from core import StatsError
from survival import survival


class Survival(unittest.TestCase):
    def test_kaplan_meier_with_censoring_and_median(self):
        result = survival("kaplan_meier", [1, 2, 3, 4], [1, 1, 0, 1])
        self.assertEqual(result["median_survival"], 2.0)
        self.assertEqual([row["survival"] for row in result["curve"]],
                         [0.75, 0.5, 0.0])
        self.assertIsNone(result["curve"][-1]["standard_error"])
        self.assertEqual(result["curve"][-1]["ci"], [0.0, 0.0])
        self.assertLess(result["curve"][0]["ci"][0], 0.75)
        self.assertGreater(result["curve"][0]["ci"][1], 0.75)
        self.assertAlmostEqual(result["curve"][0]["ci"][0],
                               0.12794691759514593)
        self.assertAlmostEqual(result["curve"][0]["ci"][1],
                               0.9605486422850784)
        wider = survival("kaplan_meier", [1, 2, 3, 4], [1, 1, 0, 1],
                         confidence=0.99)
        self.assertLess(wider["curve"][0]["ci"][0],
                        result["curve"][0]["ci"][0])
        self.assertGreater(wider["curve"][0]["ci"][1],
                           result["curve"][0]["ci"][1])
        not_reached = survival("kaplan_meier", [1, 2, 3, 4], [0, 1, 0, 0])
        self.assertIsNone(not_reached["median_survival"])

    def test_logrank_known_and_cox_binary(self):
        times, events, groups = [1, 2, 3, 4], [1, 1, 1, 1], [1, 0, 0, 1]
        result = survival("logrank", times, events, groups)
        self.assertAlmostEqual(result["expected_group1"], 7 / 3)
        self.assertAlmostEqual(result["variance"], 13 / 18)
        self.assertAlmostEqual(result["chi_square"], 2 / 13)
        cox = survival("cox", times, events, groups)
        # Breslow partial-likelihood score gives HR^2 + HR - 1 = 0.
        self.assertAlmostEqual(cox["hazard_ratio_group1_vs_group0"],
                               (math.sqrt(5) - 1) / 2)
        self.assertGreater(cox["ci"][0], 0)
        self.assertGreater(cox["ci"][1], cox["ci"][0])
        order = [3, 0, 2, 1]
        permuted = survival("cox", [times[i] for i in order],
                            [events[i] for i in order],
                            [groups[i] for i in order])
        self.assertAlmostEqual(permuted["hazard_ratio_group1_vs_group0"],
                               cox["hazard_ratio_group1_vs_group0"])

    def test_validation_and_unidentifiable_cases(self):
        with self.assertRaises(StatsError):
            survival("kaplan_meier", [1, -1], [1, 0])
        with self.assertRaises(StatsError):
            survival("kaplan_meier", [1, 2], [1])
        with self.assertRaises(StatsError):
            survival("logrank", [1, 2], [1, 0], [1, 1])
        with self.assertRaises(StatsError):
            survival("logrank", [1, 2], [0, 0], [1, 0])
        with self.assertRaises(StatsError):
            survival("cox", [1, 2], [1, 1], [1, 0])
        with self.assertRaises(StatsError):
            survival("kaplan_meier", [1, 2], [1, 0], confidence=1)


if __name__ == "__main__":
    unittest.main()
