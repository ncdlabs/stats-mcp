import unittest

from core import StatsError
from power import power_analysis


class PowerAnalysis(unittest.TestCase):
    def test_required_sample_sizes(self):
        one = power_analysis("one_sample_mean", effect=1, sigma=2,
                             target_power=0.8)
        self.assertEqual(one["required_n"], 32)
        two = power_analysis("two_sample_mean", effect=1, sigma=1,
                             target_power=0.8)
        self.assertEqual(two["required_n_per_group"], 16)
        proportion = power_analysis("one_proportion", p0=0.5, p1=0.7,
                                    target_power=0.8)
        self.assertEqual(proportion["required_n"], 47)
        two_prop = power_analysis("two_proportion", p1=0.5, p2=0.7,
                                  target_power=0.8)
        self.assertEqual(two_prop["required_n_per_group"], 93)

    def test_power_at_n_and_paired(self):
        result = power_analysis("one_sample_mean", effect=1, sigma=2, n=32)
        self.assertGreater(result["power"], 0.8)
        paired = power_analysis("paired_mean", effect=1, sigma=2, n=32)
        self.assertEqual(result["power"], paired["power"])
        self.assertNotIn("n_per_group", paired)

    def test_direction_and_invalid_inputs(self):
        greater = power_analysis("one_proportion", p0=0.5, p1=0.7, n=50,
                                 alternative="greater")
        two_sided = power_analysis("one_proportion", p0=0.5, p1=0.7, n=50)
        self.assertGreater(greater["power"], two_sided["power"])
        for args in (
            {"test": "one_sample_mean", "effect": 1, "sigma": 2},
            {"test": "one_sample_mean", "effect": 0, "sigma": 2, "n": 20},
            {"test": "one_proportion", "p0": 0.5, "p1": 0.5, "n": 20},
            {"test": "two_proportion", "p1": 0.2, "p2": 0.3, "n": 20,
             "target_power": 0.8},
        ):
            with self.assertRaises(StatsError):
                power_analysis(**args)


if __name__ == "__main__":
    unittest.main()
