"""Known-value and validation tests for deterministic PCA/k-means."""
import math
import unittest

import core
from unsupervised import unsupervised


class UnsupervisedTests(unittest.TestCase):
    def test_pca_known_rank_one_values_scores_and_canonical_sign(self):
        result = unsupervised("pca", [[-1, -1], [0, 0], [1, 1]])
        self.assertAlmostEqual(result["eigenvalues"][0], 2.0, delta=1e-12)
        self.assertAlmostEqual(result["eigenvalues"][1], 0.0, delta=1e-12)
        self.assertEqual(result["explained_variance_ratio"], [1.0, 0.0])
        for got, want in zip(result["components"][0], [math.sqrt(.5)] * 2):
            self.assertAlmostEqual(got, want, delta=1e-12)
        for got, want in zip([row[0] for row in result["scores"]],
                             [-math.sqrt(2), 0, math.sqrt(2)]):
            self.assertAlmostEqual(got, want, delta=1e-12)
        self.assertGreaterEqual(result["components"][0][0], 0)
        self.assertIn("PCA:", result["formatted"])

    def test_pca_reduces_components_and_standardizes_using_sample_sd(self):
        result = unsupervised("pca", [[1, 10], [2, 20], [3, 30]],
                              components=1, standardize=True, digits=4)
        self.assertEqual(result["n_components"], 1)
        self.assertEqual(result["scales"], [1.0, 10.0])
        self.assertAlmostEqual(result["eigenvalues"][0], 2.0)
        self.assertAlmostEqual(result["cumulative_explained_variance_ratio"], 1.0)
        self.assertEqual(len(result["scores"][0]), 1)
        self.assertTrue(result["formatted"].endswith("100.0000%"))

    def test_pca_is_deterministic_with_repeated_eigenvalues(self):
        x = [[-1, 0], [1, 0], [0, -1], [0, 1]]
        first = unsupervised("pca", x)
        self.assertEqual(first, unsupervised("pca", x))
        for got in first["eigenvalues"]:
            self.assertAlmostEqual(got, 2 / 3)
        self.assertEqual(first["components"], [[1.0, 0.0], [0.0, 1.0]])

    def test_kmeans_known_partition_and_repeatability(self):
        x = [[0.0], [0.1], [10.0], [10.1]]
        first = unsupervised("kmeans", x, k=2)
        self.assertEqual(first, unsupervised("kmeans", x, k=2))
        self.assertEqual(first["labels"], [0, 0, 1, 1])
        for got, want in zip([row[0] for row in first["centers"]], [.05, 10.05]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(first["cluster_counts"], [2, 2])
        self.assertAlmostEqual(first["inertia"], .01)
        self.assertTrue(first["converged"])
        self.assertIn("deterministic farthest-first", first["initialization"])

    def test_kmeans_standardize_and_iteration_limit_are_reported(self):
        result = unsupervised("kmeans", [[0, 0], [0, 100], [10, 0], [10, 100]],
                              k=2, standardize=True, max_iter=1)
        self.assertTrue(result["standardized"])
        self.assertFalse(result["converged"])
        self.assertEqual(result["iterations"], 1)
        self.assertEqual(sorted(result["cluster_counts"]), [2, 2])

    def test_rejects_malformed_nonfinite_boolean_or_oversized_data(self):
        fixtures = ([], [[1]], [[1, 2], [3]], [[1, float("nan")], [2, 3]],
                    [[True], [1]], [[1e101], [0]])
        for x in fixtures:
            with self.subTest(x=x):
                with self.assertRaises(core.StatsError):
                    unsupervised("pca", x)

    def test_rejects_zero_variance_standardization_and_zero_total_variance(self):
        with self.assertRaisesRegex(core.StatsError, "every feature to vary"):
            unsupervised("pca", [[1, 2], [2, 2], [3, 2]], standardize=True)
        with self.assertRaisesRegex(core.StatsError, "positive total feature variance"):
            unsupervised("pca", [[2, 3], [2, 3]])

    def test_rejects_invalid_operation_specific_options_and_sizes(self):
        cases = [
            ("hierarchical", [[1], [2]], {}, "op must be"),
            ("pca", [[1, 2], [2, 3]], {"components": 3}, "components must"),
            ("kmeans", [[1], [2]], {"k": 3}, "k must"),
            ("kmeans", [[0], [0], [0]], {"k": 2}, "distinct observations"),
            ("kmeans", [[0], [1]], {"k": 1, "max_iter": 0}, "max_iter"),
            ("pca", [[1], [2]], {"k": 1}, "only valid"),
        ]
        for op, x, kwargs, message in cases:
            with self.subTest(op=op, kwargs=kwargs):
                with self.assertRaisesRegex(core.StatsError, message):
                    unsupervised(op, x, **kwargs)

    def test_kmeans_breaks_exact_assignment_ties_by_lowest_cluster_index(self):
        result = unsupervised("kmeans", [[-1], [1], [0]], k=2)
        self.assertEqual(result["labels"][2], 0)


if __name__ == "__main__":
    unittest.main()
