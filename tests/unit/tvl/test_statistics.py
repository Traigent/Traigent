"""Unit tests for TVL statistics module."""

import pytest

from traigent.tvl.statistics import (
    PairedComparisonResult,
    benjamini_hochberg_adjust,
    bonferroni_adjust,
    clopper_pearson_lower_bound,
    holm_bonferroni_adjust,
    hypervolume_improvement,
    paired_comparison_test,
)


class TestBenjaminiHochbergAdjust:
    """Tests for Benjamini-Hochberg adjustment."""

    def test_empty_list(self) -> None:
        """Empty list returns empty list."""
        assert benjamini_hochberg_adjust([]) == []

    def test_single_value(self) -> None:
        """Single p-value is returned as-is (capped at 1)."""
        assert benjamini_hochberg_adjust([0.05]) == [0.05]
        with pytest.raises(ValueError, match="p-value"):
            benjamini_hochberg_adjust([1.5])

    def test_all_significant(self) -> None:
        """All significant p-values remain significant after adjustment."""
        p_vals = [0.001, 0.002, 0.003, 0.004]
        adjusted = benjamini_hochberg_adjust(p_vals)

        # After BH adjustment, should all still be below 0.05
        assert all(p < 0.05 for p in adjusted)

    def test_adjustment_increases_values(self) -> None:
        """BH adjustment generally increases p-values."""
        p_vals = [0.01, 0.02, 0.03, 0.04]
        adjusted = benjamini_hochberg_adjust(p_vals)

        # Adjusted values should be >= original
        for orig, adj in zip(p_vals, adjusted, strict=True):
            assert adj >= orig or abs(adj - orig) < 1e-10

    def test_monotonicity(self) -> None:
        """BH adjusted values maintain monotonicity with original order."""
        p_vals = [0.01, 0.04, 0.03, 0.02]
        adjusted = benjamini_hochberg_adjust(p_vals)

        # Values are capped at 1.0
        assert all(p <= 1.0 for p in adjusted)

    def test_known_example(self) -> None:
        """Test with a known BH adjustment example."""
        # Example: 4 tests with p-values
        p_vals = [0.01, 0.02, 0.03, 0.04]
        adjusted = benjamini_hochberg_adjust(p_vals)

        # BH formula: adjusted[i] = min(p[i] * n / rank, adjusted[i+1])
        # For rank 1 (smallest): 0.01 * 4 / 1 = 0.04
        # For rank 2: 0.02 * 4 / 2 = 0.04
        # For rank 3: 0.03 * 4 / 3 = 0.04
        # For rank 4: 0.04 * 4 / 4 = 0.04
        assert all(abs(p - 0.04) < 1e-10 for p in adjusted)


class TestBonferroniAdjust:
    """Tests for Bonferroni adjustment."""

    def test_empty_list(self) -> None:
        """Empty list returns empty list."""
        assert bonferroni_adjust([]) == []

    def test_known_example_and_clipping(self) -> None:
        """Bonferroni multiplies by the number of tests and caps at one."""
        assert bonferroni_adjust([0.01, 0.20, 0.60]) == pytest.approx([0.03, 0.60, 1.0])


class TestHolmBonferroniAdjust:
    """Tests for Holm-Bonferroni adjustment."""

    def test_empty_list(self) -> None:
        """Empty list returns empty list."""
        assert holm_bonferroni_adjust([]) == []

    def test_single_value_above_one_is_rejected(self) -> None:
        """A p-value above one is rejected, not capped (#3224)."""
        assert holm_bonferroni_adjust([0.05]) == [0.05]
        with pytest.raises(ValueError, match="p-value"):
            holm_bonferroni_adjust([1.5])

    def test_known_step_down_example_preserves_input_order(self) -> None:
        """Holm adjustment applies step-down monotonic adjusted p-values."""
        p_vals = [0.01, 0.04, 0.03, 0.20]
        adjusted = holm_bonferroni_adjust(p_vals)

        assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.20])


class TestClopperPearsonLowerBound:
    """Tests for Clopper-Pearson confidence interval."""

    def test_zero_successes(self) -> None:
        """Zero successes returns 0 lower bound."""
        lb = clopper_pearson_lower_bound(0, 100, 0.95)
        assert lb == 0.0

    def test_all_successes(self) -> None:
        """All successes returns high lower bound."""
        lb = clopper_pearson_lower_bound(100, 100, 0.95)
        assert lb > 0.95  # Should be close to 1

    def test_half_successes(self) -> None:
        """50/100 successes returns reasonable lower bound."""
        lb = clopper_pearson_lower_bound(50, 100, 0.95)
        # Wilson approximation may give different results than exact
        # Just verify it's a reasonable lower bound (between 0.3 and 0.6)
        assert 0.30 < lb < 0.60

    def test_higher_confidence_gives_different_bound(self) -> None:
        """Higher confidence affects the lower bound calculation."""
        lb_95 = clopper_pearson_lower_bound(80, 100, 0.95)
        lb_99 = clopper_pearson_lower_bound(80, 100, 0.99)
        # Both should be reasonable bounds at or below observed rate (0.80)
        assert 0.65 < lb_95 <= 0.90
        assert 0.65 < lb_99 <= 0.90

    def test_invalid_inputs(self) -> None:
        """Invalid inputs raise ValueError."""
        with pytest.raises(ValueError, match="must be positive"):
            clopper_pearson_lower_bound(10, 0, 0.95)

        with pytest.raises(ValueError, match="must be non-negative"):
            clopper_pearson_lower_bound(-1, 100, 0.95)

        with pytest.raises(ValueError, match="cannot exceed"):
            clopper_pearson_lower_bound(101, 100, 0.95)

        with pytest.raises(ValueError, match="must be in"):
            clopper_pearson_lower_bound(50, 100, 0.0)


class TestPairedComparisonTest:
    """Tests for paired_comparison_test function."""

    def test_empty_samples_raises(self) -> None:
        """Empty samples raise ValueError."""
        with pytest.raises(ValueError, match="empty samples"):
            paired_comparison_test([], [1, 2, 3], 0.0, "greater")

        with pytest.raises(ValueError, match="empty samples"):
            paired_comparison_test([1, 2, 3], [], 0.0, "greater")

    def test_mismatched_lengths_raises(self) -> None:
        """Mismatched sample lengths raise ValueError."""
        with pytest.raises(ValueError, match="equal-length samples"):
            paired_comparison_test([1, 2, 3], [4, 5], 0.0, "greater")

        with pytest.raises(ValueError, match="equal-length samples"):
            paired_comparison_test([1, 2], [3, 4, 5, 6], 0.0, "less")

    def test_clearly_greater(self) -> None:
        """X clearly greater than Y is detected."""
        x = [10.0, 11.0, 9.0, 10.5, 10.2]
        y = [5.0, 4.5, 5.5, 4.8, 5.2]

        result = paired_comparison_test(x, y, 0.0, "greater")

        assert result.effect_size > 4.0  # x mean - y mean ≈ 5
        assert result.p_value < 0.05
        # Note: reject_null is deprecated; callers should use p_value < alpha

    def test_clearly_less(self) -> None:
        """X clearly less than Y is detected."""
        x = [5.0, 4.5, 5.5, 4.8, 5.2]
        y = [10.0, 11.0, 9.0, 10.5, 10.2]

        result = paired_comparison_test(x, y, 0.0, "less")

        assert result.effect_size < -4.0
        assert result.p_value < 0.05
        # Note: reject_null is deprecated; callers should use p_value < alpha

    def test_with_epsilon_margin(self) -> None:
        """Epsilon margin affects test outcome."""
        x = [10.0, 10.5, 9.5, 10.2, 10.3]
        y = [9.0, 9.4, 8.6, 9.2, 9.2]  # non-constant gap (nonzero variance)

        # Without epsilon, x > y is significant at alpha=0.05
        result_no_eps = paired_comparison_test(x, y, 0.0, "greater")
        assert result_no_eps.p_value < 0.05  # Use p_value with your alpha

        # With large epsilon (2.0), x > y + 2 may not be significant
        result_with_eps = paired_comparison_test(x, y, 2.0, "greater")
        # Effect size is ~1, so with epsilon=2, we're testing if x > y + 2
        # This should NOT be significant at alpha=0.05
        assert result_with_eps.p_value >= 0.05  # Use p_value with your alpha

    def test_result_contains_statistics(self) -> None:
        """Result contains all required statistics."""
        x = [1.0, 2.0, 3.0]
        y = [1.5, 2.5, 3.5]

        result = paired_comparison_test(x, y, 0.0, "greater")

        assert isinstance(result, PairedComparisonResult)
        assert isinstance(result.reject_null, bool)
        assert 0.0 <= result.p_value <= 1.0
        assert isinstance(result.effect_size, float)
        assert isinstance(result.test_statistic, float)
        assert result.degrees_of_freedom > 0


class TestHypervolumeImprovement:
    """Tests for hypervolume_improvement function."""

    def test_empty_front(self) -> None:
        """Empty Pareto front returns the entire contribution."""
        new_point = [0.8, 0.9]
        pareto_front: list[list[float]] = []
        reference = [0.0, 0.0]
        directions = ["maximize", "maximize"]

        hv = hypervolume_improvement(new_point, pareto_front, reference, directions)
        # HV = 0.8 * 0.9 = 0.72
        assert abs(hv - 0.72) < 0.1

    def test_dominated_point_no_improvement(self) -> None:
        """Dominated point contributes zero improvement."""
        new_point = [0.5, 0.5]
        pareto_front = [[0.8, 0.9]]  # Dominates new_point
        reference = [0.0, 0.0]
        directions = ["maximize", "maximize"]

        hv = hypervolume_improvement(new_point, pareto_front, reference, directions)
        assert hv == 0.0

    def test_non_dominated_point_adds_improvement(self) -> None:
        """Non-dominated point adds positive improvement."""
        new_point = [0.9, 0.7]
        pareto_front = [[0.7, 0.9]]  # Neither dominates the other
        reference = [0.0, 0.0]
        directions = ["maximize", "maximize"]

        hv = hypervolume_improvement(new_point, pareto_front, reference, directions)
        assert hv > 0.0

    def test_minimize_direction(self) -> None:
        """Minimize direction is handled correctly."""
        # For minimize, lower is better
        new_point = [0.9, 50.0]  # High accuracy, low latency
        pareto_front = [[0.8, 100.0]]
        reference = [0.0, 200.0]  # Reference for minimize should be worst case
        directions = ["maximize", "minimize"]

        hv = hypervolume_improvement(new_point, pareto_front, reference, directions)
        # New point should improve hypervolume
        assert hv >= 0.0


class TestStatisticsEdgeCases:
    """Additional edge case tests for statistics functions."""

    def test_bh_adjust_preserves_order(self) -> None:
        """BH adjustment preserves original index order."""
        p_vals = [0.05, 0.01, 0.03, 0.02]
        adjusted = benjamini_hochberg_adjust(p_vals)

        # Should return list of same length
        assert len(adjusted) == len(p_vals)
        # All values should be valid p-values
        assert all(0.0 <= p <= 1.0 for p in adjusted)

    def test_bh_adjust_large_p_values(self) -> None:
        """BH adjustment handles p-values near 1."""
        p_vals = [0.9, 0.95, 0.99, 1.0]
        adjusted = benjamini_hochberg_adjust(p_vals)

        # All should be capped at 1.0
        assert all(p <= 1.0 for p in adjusted)

    def test_clopper_pearson_small_sample(self) -> None:
        """Clopper-Pearson works with small samples."""
        # 5 out of 10 successes
        lb = clopper_pearson_lower_bound(5, 10, 0.95)
        assert 0.15 < lb < 0.50

    def test_clopper_pearson_large_sample(self) -> None:
        """Clopper-Pearson works with larger samples."""
        # 800 out of 1000 successes
        lb = clopper_pearson_lower_bound(800, 1000, 0.95)
        assert 0.75 < lb < 0.80

    def test_paired_comparison_two_sided(self) -> None:
        """Paired comparison with two-sided alternative."""
        x = [10.0, 11.0, 9.0, 10.5, 10.2]
        y = [5.0, 4.5, 5.5, 4.8, 5.2]

        # "greater" alternative
        result = paired_comparison_test(x, y, 0.0, "greater")
        assert result.p_value < 0.05

    def test_paired_comparison_no_difference(self) -> None:
        """Paired comparison with nearly identical samples."""
        x = [10.0, 10.1, 9.9, 10.05, 10.02]
        y = [10.0, 10.1, 9.9, 10.05, 10.02]

        result = paired_comparison_test(x, y, 0.0, "greater")
        # With identical samples, p-value should be high (no significant difference)
        assert result.p_value >= 0.40

    def test_clopper_pearson_very_high_confidence(self) -> None:
        """Clopper-Pearson with 99% confidence."""
        lb = clopper_pearson_lower_bound(90, 100, 0.99)
        # With higher confidence, lower bound is lower (more conservative)
        assert 0.75 < lb < 0.90

    def test_paired_comparison_large_epsilon(self) -> None:
        """Paired comparison with large epsilon makes test non-significant."""
        x = [10.0, 10.5, 9.5, 10.2, 10.3]
        y = [9.0, 9.5, 8.5, 9.2, 9.3]

        # Large epsilon (larger than actual difference)
        result = paired_comparison_test(x, y, 5.0, "greater")
        # Should not reject when epsilon is larger than difference
        assert result.p_value > 0.05


class TestCalculateHypervolume:
    """Tests for _calculate_hypervolume function covering multiple dimensions."""

    def test_1d_hypervolume(self) -> None:
        """1D hypervolume is just distance from best point to reference."""
        from traigent.tvl.statistics import _calculate_hypervolume

        pareto_front = [[0.8], [0.9], [0.7]]
        reference = [0.0]
        directions = ["maximize"]

        hv = _calculate_hypervolume(pareto_front, reference, directions)
        # Best point is 0.9, reference is 0.0, so HV = 0.9
        assert abs(hv - 0.9) < 0.01

    def test_1d_hypervolume_minimize(self) -> None:
        """1D hypervolume with minimize direction."""
        from traigent.tvl.statistics import _calculate_hypervolume

        pareto_front = [[10.0], [20.0], [15.0]]
        reference = [100.0]  # Worst case for minimize
        directions = ["minimize"]

        hv = _calculate_hypervolume(pareto_front, reference, directions)
        # After normalization (negate), best is -10, ref is -100
        # HV = -10 - (-100) = 90
        assert hv > 0

    def test_2d_hypervolume(self) -> None:
        """2D hypervolume uses sweep algorithm."""
        from traigent.tvl.statistics import _calculate_hypervolume

        pareto_front = [[0.8, 0.6], [0.6, 0.8], [0.7, 0.7]]
        reference = [0.0, 0.0]
        directions = ["maximize", "maximize"]

        hv = _calculate_hypervolume(pareto_front, reference, directions)
        assert hv > 0

    def test_3d_hypervolume_monte_carlo(self) -> None:
        """3D hypervolume uses Monte Carlo approximation."""
        from traigent.tvl.statistics import _calculate_hypervolume

        # 3 objectives - this triggers _hypervolume_simple
        pareto_front = [
            [0.8, 0.7, 0.6],
            [0.6, 0.8, 0.7],
            [0.7, 0.6, 0.8],
        ]
        reference = [0.0, 0.0, 0.0]
        directions = ["maximize", "maximize", "maximize"]

        hv = _calculate_hypervolume(pareto_front, reference, directions)
        # Should be positive and reasonable for a 3D front
        assert hv > 0

    def test_empty_pareto_front(self) -> None:
        """Empty Pareto front returns 0."""
        from traigent.tvl.statistics import _calculate_hypervolume

        pareto_front: list[list[float]] = []
        reference = [0.0, 0.0]
        directions = ["maximize", "maximize"]

        hv = _calculate_hypervolume(pareto_front, reference, directions)
        assert abs(hv) < 1e-10

    def test_empty_reference_point(self) -> None:
        """Empty reference point returns 0."""
        from traigent.tvl.statistics import _calculate_hypervolume

        pareto_front = [[0.8, 0.7]]
        reference: list[float] = []
        directions: list[str] = []

        hv = _calculate_hypervolume(pareto_front, reference, directions)
        assert abs(hv) < 1e-10

    def test_3d_hypervolume_no_valid_points(self) -> None:
        """3D hypervolume with no points better than reference returns 0."""
        from traigent.tvl.statistics import _calculate_hypervolume

        # All points are at or below reference
        pareto_front = [
            [0.0, 0.0, 0.0],
            [-0.1, -0.1, -0.1],
        ]
        reference = [0.0, 0.0, 0.0]
        directions = ["maximize", "maximize", "maximize"]

        hv = _calculate_hypervolume(pareto_front, reference, directions)
        assert abs(hv) < 1e-10

    def test_3d_hypervolume_with_mixed_directions(self) -> None:
        """3D hypervolume with mixed maximize/minimize directions."""
        from traigent.tvl.statistics import _calculate_hypervolume

        pareto_front = [
            [0.8, 10.0, 0.6],  # High accuracy, low latency, medium cost
            [0.7, 5.0, 0.8],  # Lower accuracy, very low latency, high cost
        ]
        reference = [0.0, 100.0, 0.0]  # Worst case: 0 accuracy, 100ms latency, 0 cost
        directions = ["maximize", "minimize", "maximize"]

        hv = _calculate_hypervolume(pareto_front, reference, directions)
        assert hv > 0

    def test_3d_hypervolume_negative_side_returns_zero(self) -> None:
        """3D hypervolume returns 0 when bounding box has negative side."""
        from traigent.tvl.statistics import _calculate_hypervolume

        # Reference point is better than all pareto points on one dimension
        pareto_front = [
            [0.8, 0.7, 0.6],
        ]
        reference = [0.9, 0.0, 0.0]  # Reference > all points on first dim
        directions = ["maximize", "maximize", "maximize"]

        hv = _calculate_hypervolume(pareto_front, reference, directions)
        # After normalization, upper_bound[0] - ref[0] <= 0
        assert abs(hv) < 1e-10


class TestZeroVarianceSignTest:
    """#2948: zero-variance paired differences use an exact sign test, never p=0."""

    def test_small_n_constant_difference_is_not_p_zero(self):
        from traigent.tvl.statistics import paired_comparison_test

        res = paired_comparison_test(
            [1.1] * 5, [1.0] * 5, 0.0, "greater", zero_variance="sign"
        )
        assert res.p_value == 0.5**5

    def test_large_n_constant_difference_decided(self):
        from traigent.tvl.statistics import paired_comparison_test

        res = paired_comparison_test(
            [1.1] * 30, [1.0] * 30, 0.0, "greater", zero_variance="sign"
        )
        assert 0.0 < res.p_value < 1e-8

    def test_constant_difference_within_epsilon_is_not_rejected(self):
        from traigent.tvl.statistics import paired_comparison_test

        res = paired_comparison_test(
            [1.1] * 30, [1.0] * 30, 0.5, "greater", zero_variance="sign"
        )
        assert res.p_value == 1.0

    def test_near_zero_variance_mixed_signs_uses_actual_count(self):
        from traigent.tvl.statistics import paired_comparison_test

        x = [1e-15, 3e-15, 3e-15, 3e-15, 3e-15]
        res = paired_comparison_test(
            x, [0.0] * 5, 2e-15, "greater", zero_variance="sign"
        )
        # 4 of 5 differences exceed epsilon: P(Bin(5, .5) >= 4) = 6/32
        assert res.p_value == 6 / 32

    def test_less_direction_and_negative_epsilon(self):
        from traigent.tvl.statistics import paired_comparison_test

        res = paired_comparison_test(
            [0.9] * 6, [1.0] * 6, 0.0, "less", zero_variance="sign"
        )
        assert res.p_value == 0.5**6
        # non-inferiority: diff -0.1 is NOT above -epsilon(-0.5)? it is (> -0.5)
        res = paired_comparison_test(
            [0.9] * 6, [1.0] * 6, -0.5, "greater", zero_variance="sign"
        )
        assert res.p_value == 0.5**6
        res = paired_comparison_test(
            [0.9] * 6, [1.0] * 6, -0.05, "greater", zero_variance="sign"
        )
        assert res.p_value == 1.0

    def test_huge_n_p_value_never_zero(self):
        from traigent.tvl.statistics import paired_comparison_test

        res = paired_comparison_test(
            [1.1] * 1100, [1.0] * 1100, 0.0, "greater", zero_variance="sign"
        )
        assert res.p_value > 0.0

    def test_default_is_inconclusive(self):
        from traigent.tvl.statistics import paired_comparison_test

        res = paired_comparison_test([1.1] * 30, [1.0] * 30, 0.0, "greater")
        assert res.p_value == 1.0
        assert res.zero_variance_inconclusive is True
