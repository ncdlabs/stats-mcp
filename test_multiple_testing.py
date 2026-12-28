import unittest

from core import StatsError
from multiple_testing import multiple_testing


class MultipleTesting(unittest.TestCase):
    def test_known_adjustments_preserve_original_order(self):
        p_values = [0.01, 0.04, 0.03, 0.002]
        holm = multiple_testing(p_values, "holm", alpha=0.05)
        self.assertEqual(holm["adjusted_p_values"], [0.03, 0.06, 0.06, 0.008])
        self.assertEqual(holm["reject"], [True, False, False, True])
        bh = multiple_testing(p_values, "bh")
        expected = [0.02, 0.04, 0.04, 0.008]
        for got, want in zip(bh["adjusted_p_values"], expected):
            self.assertAlmostEqual(got, want)
        self.assertEqual(bh["reject"], [True, True, True, True])

    def test_ties_edges_and_validation(self):
        result = multiple_testing([0, 0.5, 1, 0.5], "benjamini_hochberg")
        self.assertEqual(result["adjusted_p_values"], [0, 2 / 3, 1, 2 / 3])
        for args in (([],), ([0, 1.01],), ([0.1], "bogus"), ([0.1], "holm", 0)):
            with self.subTest(args=args), self.assertRaises(StatsError):
                multiple_testing(*args)


if __name__ == "__main__":
    unittest.main()
