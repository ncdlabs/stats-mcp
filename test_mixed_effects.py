import math

import pytest

import core
from mixed_effects import mixed_effects_regression


def _intercept_only(y, groups, **kwargs):
    return mixed_effects_regression([[] for _ in y], y, groups, **kwargs)


def test_balanced_one_way_reml_matches_exact_anova_variance_components():
    # For a balanced one-way random-intercept model, REML equals the ANOVA
    # components: sigma^2=MS_within=1; tau^2=(MS_between-MS_within)/r=47/3.
    y = [1, 2, 3, 5, 6, 7, 9, 10, 11]
    groups = ["A"] * 3 + ["B"] * 3 + ["C"] * 3
    result = _intercept_only(y, groups)
    assert result["method"] == "REML"
    assert result["variance_components"]["residual"] == pytest.approx(1.0, abs=2e-6)
    assert result["variance_components"]["random_intercept"] == pytest.approx(47 / 3, abs=2e-5)
    assert result["intraclass_correlation"] == pytest.approx(47 / 50, abs=2e-6)
    assert result["fixed_effects"][0]["coefficient"] == pytest.approx(6.0)
    assert result["random_effects"][0]["random_intercept"] == pytest.approx(-47 / 12, abs=2e-5)
    assert result["fitted_values"][0] == pytest.approx(6.0)
    assert result["conditional_fitted_values"][0] == pytest.approx(6.0 - 47 / 12, abs=2e-5)
    assert result["converged"] is True


def test_unbalanced_groups_and_fixed_slope_are_deterministic():
    groups = ["z"] * 2 + ["a"] * 4 + ["m"] * 3
    x = [[float(i)] for i in range(9)]
    # Exact population slope 2; group offsets remain after conditioning.
    y = [3 + 2 * i + offset + noise for i, (offset, noise) in enumerate(
        [(4, -0.5), (4, 0.5), (-2, -0.5), (-2, 0.5), (-2, 0.0), (-2, 0.0),
         (1, -0.5), (1, 0.5), (1, 0.0)])]
    first = mixed_effects_regression(x, y, groups, method="ml")
    second = mixed_effects_regression(x, y, groups, method="ml")
    assert first == second
    assert first["method"] == "ML"
    assert first["fixed_effects"][1]["coefficient"] == pytest.approx(2.0, abs=0.5)
    assert [item["group"] for item in first["random_effects"]] == ["z", "a", "m"]
    assert [item["observations"] for item in first["random_effects"]] == [2, 4, 3]
    assert all(math.isfinite(value) for value in first["fitted_values"])
    assert 0 <= first["intraclass_correlation"] <= 1
    assert "no small-sample correction" in first["inference_note"]
    assert all("p_value" not in term for term in first["fixed_effects"])


def test_zero_random_intercept_is_reported_as_boundary():
    y = [0, 1, 2, 2, 1, 0, 0, 1, 2]
    groups = ["A"] * 3 + ["B"] * 3 + ["C"] * 3
    result = _intercept_only(y, groups)
    assert result["boundary_random_intercept"] is True
    assert result["variance_components"]["random_intercept"] == 0.0
    assert result["intraclass_correlation"] == 0.0
    assert "zero boundary" in result["warnings"][0]


def test_group_order_changes_only_output_order_not_estimates():
    y = [1, 2, 3, 5, 6, 7, 9, 10, 11]
    groups = ["A"] * 3 + ["B"] * 3 + ["C"] * 3
    original = _intercept_only(y, groups)
    permutation = [6, 7, 8, 0, 1, 2, 3, 4, 5]
    shuffled = _intercept_only([y[i] for i in permutation], [groups[i] for i in permutation])
    assert shuffled["variance_components"] == pytest.approx(original["variance_components"], rel=1e-7)
    assert shuffled["fixed_effects"] == original["fixed_effects"]


@pytest.mark.parametrize("x,y,groups,match", [
    ([[0], [1], [2]], [1, 2, 3], ["a", "b", "c"], "4..10000 rows"),
    ([[]] * 4, [1, 2, 3, 4], ["a"] * 4, "at least two groups"),
    ([[] for _ in range(4)], [1, 1, 1, 1], ["a", "a", "b", "b"], "zero or non-finite residual variance"),
    ([[1], [1], [1], [1]], [1, 2, 3, 4], ["a", "a", "b", "b"], "predictor must vary"),
    ([[0, 0], [1, 2], [2, 4], [3, 6], [4, 8]], [1, 2, 3, 4, 5], ["a", "a", "b", "b", "c"], "singular or ill-conditioned"),
])
def test_invalid_or_unidentifiable_inputs(x, y, groups, match):
    with pytest.raises(core.StatsError, match=match):
        mixed_effects_regression(x, y, groups)


def test_all_singleton_groups_are_not_identifiable():
    with pytest.raises(core.StatsError, match="repeated observations"):
        mixed_effects_regression([[] for _ in range(4)], [1, 2, 3, 4], ["a", "b", "c", "d"])


def test_rejects_nonfinite_and_bad_options():
    x = [[] for _ in range(6)]
    groups = ["a", "a", "a", "b", "b", "b"]
    with pytest.raises(core.StatsError, match="finite"):
        mixed_effects_regression(x, [1, 2, float("nan"), 4, 5, 6], groups)
    with pytest.raises(core.StatsError, match="method must be"):
        _intercept_only([1, 2, 3, 4, 5, 6], groups, method="gls")
    with pytest.raises(core.StatsError, match="max_iter"):
        _intercept_only([1, 2, 3, 4, 5, 6], groups, max_iter=1)
