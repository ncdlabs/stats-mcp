import unittest

from core import StatsError
from diagnostic import diagnostic


class DiagnosticTests(unittest.TestCase):
    def test_table_metrics_and_intervals(self):
        result = diagnostic(tp=90, fp=10, fn=20, tn=80)
        self.assertAlmostEqual(result["sensitivity"], 90 / 110)
        self.assertAlmostEqual(result["specificity"], 80 / 90)
        self.assertAlmostEqual(result["ppv"], 0.9)
        self.assertEqual(len(result["confidence_intervals"]["npv"]), 2)
        self.assertGreater(result["positive_likelihood_ratio"], 1)

    def test_roc_ties_and_perfect_classification(self):
        result = diagnostic("roc", labels=[0, 0, 1, 1], scores=[0.1, 0.4, 0.35, 0.8])
        self.assertAlmostEqual(result["auc"], 0.75)
        perfect = diagnostic("roc", labels=[0, 0, 1, 1], scores=[0.1, 0.2, 0.8, 0.9])
        self.assertEqual(perfect["auc"], 1)
        tied = diagnostic("roc", labels=[0, 1], scores=[0.5, 0.5])
        self.assertEqual(tied["auc"], 0.5)

    def test_validation(self):
        with self.assertRaises(StatsError):
            diagnostic(tp=0, fp=0, fn=2, tn=2)
        with self.assertRaises(StatsError):
            diagnostic("roc", labels=[0, 0], scores=[1, 2])


if __name__ == "__main__":
    unittest.main()
