"""Random range-dict samples keep their precision and stay inside the range (#3216).

Continuous range dicts (the form LogRange / Range(log=True) take) were rounded
to 6 decimals, so bounds below 1e-6 collapsed onto a 1e-6 lattice and even
produced 0.0, below the declared low.
"""

from __future__ import annotations

import pytest

import traigent
from traigent.api.parameter_ranges import LogRange, Range
from traigent.optimizers.random import RandomSearchOptimizer


def _samples(definition: object, n: int = 20, seed: int = 1) -> list[float]:
    opt = RandomSearchOptimizer(
        {"x": definition}, ["accuracy"], max_trials=n, random_seed=seed
    )
    return [opt.suggest_next_trial([])["x"] for _ in range(n)]


@pytest.mark.parametrize(
    ("definition", "low", "high"),
    [
        (LogRange(1e-9, 1e-5).to_config_value(), 1e-9, 1e-5),
        ({"type": "float", "low": 1e-9, "high": 5e-7}, 1e-9, 5e-7),
    ],
)
def test_small_bounds_stay_in_range_and_distinct(
    definition: object, low: float, high: float
) -> None:
    values = _samples(definition)
    assert all(low <= v <= high for v in values), values
    assert len(set(values)) == len(values)


def test_values_keep_twelve_significant_digits() -> None:
    values = _samples({"type": "float", "low": 1e-9, "high": 5e-7})
    for value in values:
        assert value == float(f"{value:.12g}")
        assert value != round(value, 6)
    # More precision than a 6-significant-digit rounding would keep.
    assert any(value != float(f"{value:.6g}") for value in values)


def test_narrow_span_with_large_bounds_stays_distinct() -> None:
    values = _samples({"type": "float", "low": 0.5, "high": 0.5001}, n=200)
    assert all(0.5 <= value <= 0.5001 for value in values)
    assert len(set(values)) == len(values)


def test_degenerate_range_returns_its_bound() -> None:
    assert _samples({"type": "float", "low": 2.5e-8, "high": 2.5e-8}, n=1) == [2.5e-8]


@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("low", [1e4, 1e6, 1e9, 1e12])
def test_narrow_span_far_from_zero_stays_distinct(low: float, log: bool) -> None:
    """Twelve significant digits are not enough when the bounds are large."""
    high = low + 0.005
    definition = {"type": "float", "low": low, "high": high, "log": log}
    values = _samples(definition, n=300)
    assert all(low <= value <= high for value in values)
    # A float near 1e12 has a spacing of 1.2e-4, so only about 40 values exist.
    assert len(set(values)) >= (30 if low == 1e12 else 295)


def test_ordinary_ranges_draw_the_released_values_for_a_seed() -> None:
    """The first draws of seed 1 on 0.37.2; a seeded run must not change."""
    unit = _samples({"type": "float", "low": 0.0, "high": 1.0}, n=3)
    assert unit == [0.134364, 0.847434, 0.763775]
    large = _samples({"type": "float", "low": 1e6, "high": 2e6}, n=3)
    assert large == [round(1e6 + 1e6 * raw, 6) for raw in _raw_draws(3)]


@pytest.mark.parametrize(("low", "high"), [(0.1, 0.11), (0.7, 0.71), (1.0, 1.01)])
def test_a_range_written_as_a_hundredth_wide_keeps_six_decimals(low, high) -> None:
    values = _samples({"type": "float", "low": low, "high": high})
    assert values == [round(value, 6) for value in values]


def _raw_draws(n: int) -> list[float]:
    import random

    rng = random.Random(1)
    return [rng.random() for _ in range(n)]


def test_a_run_over_a_narrow_range_tries_different_values(monkeypatch) -> None:
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "true")

    @traigent.optimize(
        eval_dataset=[{"input": {"q": "a"}, "output": "x"}],
        objectives=["accuracy"],
        configuration_space={"x": Range(1e9, 1e9 + 0.005)},
        algorithm="random",
        max_trials=8,
        offline=True,
    )
    def agent(q, x=1e9):
        return "x"

    result = agent.optimize_sync()
    assert len({trial.config["x"] for trial in result.trials}) == 8
