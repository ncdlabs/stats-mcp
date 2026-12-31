import math

import pytest

import core
from unsupervised import unsupervised


def test_pca_known_rank_one_values_scores_and_canonical_sign():
    result = unsupervised("pca", [[-1, -1], [0, 0], [1, 1]])
    assert result["eigenvalues"] == pytest.approx([2.0, 0.0], abs=1e-12)
    assert result["explained_variance_ratio"] == pytest.approx([1.0, 0.0], abs=1e-12)
    assert result["components"][0] == pytest.approx([math.sqrt(0.5)] * 2)
    assert [row[0] for row in result["scores"]] == pytest.approx(
        [-math.sqrt(2), 0, math.sqrt(2)])
    assert result["components"][0][0] >= 0
    assert "PCA:" in result["formatted"]


def test_pca_reduces_components_and_standardizes_using_sample_sd():
    result = unsupervised("pca", [[1, 10], [2, 20], [3, 30]],
                          components=1, standardize=True, digits=4)
    assert result["n_components"] == 1
    assert result["scales"] == pytest.approx([1.0, 10.0])
    assert result["eigenvalues"] == pytest.approx([2.0])
    assert result["cumulative_explained_variance_ratio"] == pytest.approx(1.0)
    assert len(result["scores"][0]) == 1
    assert result["formatted"].endswith("100.0000%")


def test_pca_is_deterministic_with_repeated_eigenvalues():
    x = [[-1, 0], [1, 0], [0, -1], [0, 1]]
    first = unsupervised("pca", x)
    second = unsupervised("pca", x)
    assert first == second
    assert first["eigenvalues"] == pytest.approx([2 / 3, 2 / 3])
    assert first["components"] == [[1.0, 0.0], [0.0, 1.0]]


def test_kmeans_known_partition_and_repeatability():
    x = [[0.0], [0.1], [10.0], [10.1]]
    first = unsupervised("kmeans", x, k=2)
    assert first == unsupervised("kmeans", x, k=2)
    assert first["labels"] == [0, 0, 1, 1]
    assert [row[0] for row in first["centers"]] == pytest.approx([0.05, 10.05])
    assert first["cluster_counts"] == [2, 2]
    assert first["inertia"] == pytest.approx(0.01)
    assert first["converged"] is True
    assert "deterministic farthest-first" in first["initialization"]


def test_kmeans_standardize_and_iteration_limit_are_reported():
    x = [[0, 0], [0, 100], [10, 0], [10, 100]]
    result = unsupervised("kmeans", x, k=2, standardize=True, max_iter=1)
    assert result["standardized"] is True
    assert result["converged"] is False
    assert result["iterations"] == 1
    assert sorted(result["cluster_counts"]) == [2, 2]


@pytest.mark.parametrize("x", [[], [[1]], [[1, 2], [3]], [[1, float("nan")], [2, 3]],
                                [[True], [1]], [[1e101], [0]]])
def test_rejects_malformed_nonfinite_boolean_or_oversized_data(x):
    with pytest.raises(core.StatsError):
        unsupervised("pca", x)


def test_rejects_zero_variance_standardization_and_zero_total_variance():
    with pytest.raises(core.StatsError, match="every feature to vary"):
        unsupervised("pca", [[1, 2], [2, 2], [3, 2]], standardize=True)
    with pytest.raises(core.StatsError, match="positive total feature variance"):
        unsupervised("pca", [[2, 3], [2, 3]])


def test_rejects_invalid_operation_specific_options_and_sizes():
    with pytest.raises(core.StatsError, match="op must be"):
        unsupervised("hierarchical", [[1], [2]])
    with pytest.raises(core.StatsError, match="components must"):
        unsupervised("pca", [[1, 2], [2, 3]], components=3)
    with pytest.raises(core.StatsError, match="k must"):
        unsupervised("kmeans", [[1], [2]], k=3)
    with pytest.raises(core.StatsError, match="distinct observations"):
        unsupervised("kmeans", [[0], [0], [0]], k=2)
    with pytest.raises(core.StatsError, match="max_iter"):
        unsupervised("kmeans", [[0], [1]], k=1, max_iter=0)
    with pytest.raises(core.StatsError, match="only valid"):
        unsupervised("pca", [[1], [2]], k=1)


def test_kmeans_breaks_exact_assignment_ties_by_lowest_cluster_index():
    result = unsupervised("kmeans", [[-1], [1], [0]], k=2)
    assert result["labels"][2] == 0
