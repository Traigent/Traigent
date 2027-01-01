"""Progress callbacks must announce the trials grid search runs (#2954)."""

from __future__ import annotations

import pytest

from traigent.optimizers.grid import GridSearchOptimizer
from traigent.utils.callbacks import DetailedProgressCallback, SimpleProgressCallback

SPACE = {"p": [1, 1, 2], "q": ["a", "b", "a"]}


@pytest.mark.parametrize(
    "callback",
    [SimpleProgressCallback(output=lambda _message: None), DetailedProgressCallback()],
)
def test_total_counts_repeated_values_once_like_grid(callback) -> None:
    callback.on_optimization_start(SPACE, ["accuracy"], "grid")

    grid = GridSearchOptimizer(SPACE, ["accuracy"])
    assert callback.total_trials == grid.total_combinations == 4
