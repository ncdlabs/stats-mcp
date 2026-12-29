import unittest

from core import StatsError
from meta_analysis import meta_analysis


class MetaAnalysisTests(unittest.TestCase):
    def test_fixed_pool_and_random_heterogeneity(self):
        fixed = meta_analysis([1, 2], [1, 1], model="fixed")
        self.assertEqual(fixed["estimate"], 1.5)
        self.assertAlmostEqual(fixed["standard_error"], 2 ** -0.5)
        self.assertEqual(fixed["prediction_interval"], None)
        random = meta_analysis([1, 3], [1, 1])
        self.assertEqual(random["tau_squared"], 1.0)
        self.assertEqual(random["estimate"], 2)
        self.assertEqual(random["i_squared"], 0.5)
        self.assertLess(random["prediction_interval"][0], random["ci"][0])

    def test_validation(self):
        for args in (([1], [1]), ([1, 2], [1]), ([1, 2], [1, 0])):
            with self.assertRaises(StatsError):
                meta_analysis(*args)
        with self.assertRaises(StatsError):
            meta_analysis([1, 2], [1, 1], model="bad")


if __name__ == "__main__":
    unittest.main()
