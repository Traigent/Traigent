"""``max_trials`` and ``timeout`` through the public API: what runs, what is refused."""

from __future__ import annotations

import math

import numpy as np
import pytest

import traigent

_ROWS = [{"input": {"q": "a"}, "output": "x"}]


def _agent(**options):
    @traigent.optimize(
        **{
            "eval_dataset": _ROWS,
            "objectives": ["accuracy"],
            "configuration_space": {"x": [1, 2, 3]},
            "algorithm": "grid",
            "offline": True,
            **options,
        }
    )
    def agent(q, x=1):
        return "x"

    return agent


@pytest.mark.parametrize("scalar", [np.int64, np.int32, np.uint8])
@pytest.mark.parametrize("algorithm", ["grid", "random"])
def test_numpy_integer_max_trials_runs(scalar, algorithm) -> None:
    """The decorator, ``optimize()`` and ``optimize_sync()`` all accept it (#2894)."""
    at_call = _agent().optimize_sync(max_trials=scalar(2), algorithm=algorithm)
    decorated = _agent(max_trials=scalar(2), algorithm=algorithm)
    assert type(decorated.max_trials) is int
    assert len(at_call.trials) == len(decorated.optimize_sync().trials) == 2


def test_orchestrator_built_directly_accepts_a_numpy_integer() -> None:
    from traigent.core.orchestrator import OptimizationOrchestrator
    from traigent.evaluators.local import LocalEvaluator
    from traigent.optimizers.registry import get_optimizer

    orchestrator = OptimizationOrchestrator(
        optimizer=get_optimizer("grid", {"x": [1, 2, 3]}, ["accuracy"]),
        evaluator=LocalEvaluator(metrics=["accuracy"]),
        max_trials=np.int64(2),
    )
    assert type(orchestrator.max_trials) is int


async def test_numpy_integer_max_trials_runs_async() -> None:
    result = await _agent().optimize(max_trials=np.int64(2), timeout=np.float32(60))
    assert len(result.trials) == 2


@pytest.mark.parametrize("value", [5.0, 2.5, math.inf, math.nan, np.float32(2), 0, -1])
def test_a_number_that_is_not_a_positive_integer_is_a_value_error(value) -> None:
    """``5.0`` and infinity raised ``ValueError`` in 0.37.2; handlers rely on it."""
    with pytest.raises(ValueError, match="max_trials must be a positive integer"):
        _agent().optimize_sync(max_trials=value)
    with pytest.raises(ValueError, match="max_trials must be a positive integer"):
        _agent(max_trials=value)


@pytest.mark.parametrize("value", [True, "3"])
def test_a_max_trials_of_the_wrong_type_is_a_type_error(value) -> None:
    with pytest.raises(TypeError, match="max_trials must be a positive integer"):
        _agent().optimize_sync(max_trials=value)


@pytest.mark.parametrize("value", [math.inf, math.nan, -1])
def test_timeout_message_says_how_to_run_without_a_limit(value) -> None:
    with pytest.raises(ValueError, match="timeout=None"):
        _agent().optimize_sync(timeout=value)


def test_timeout_none_runs_without_a_limit() -> None:
    result = _agent().optimize_sync(timeout=None)
    assert len(result.trials) == 3 and result.stop_reason != "timeout"
