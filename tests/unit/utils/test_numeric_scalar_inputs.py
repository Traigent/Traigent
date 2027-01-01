"""Numpy scalars are accepted wherever plain numbers are; bool/NaN/inf stay rejected.

Regression tests for the run-limit validators (#2894): they used ``isinstance(value, int | float)``, which rejected
``numpy.int64`` and ``numpy.float32`` values that the rest of the SDK accepts.
"""

from __future__ import annotations

import numpy as np
import pytest

from traigent.utils.validation import validate_max_trials_value, validate_timeout_value


@pytest.mark.parametrize("value", [np.int64(5), np.int32(1)])
def test_max_trials_accepts_numpy_integers(value: object) -> None:
    assert type(validate_max_trials_value(value)) is int


def test_max_trials_still_rejects_bool_and_float() -> None:
    with pytest.raises(TypeError):
        validate_max_trials_value(True)
    with pytest.raises(ValueError):
        validate_max_trials_value(2.5)


def test_max_trials_numpy_zero_is_rejected_as_non_positive() -> None:
    with pytest.raises(ValueError, match="max_trials"):
        validate_max_trials_value(np.int64(0))


@pytest.mark.parametrize("value", [np.int64(3), np.float32(1.5), np.float64(0.0)])
def test_timeout_accepts_numpy_real_numbers(value: object) -> None:
    validate_timeout_value(value)


@pytest.mark.parametrize("value", [np.float64("nan"), np.float32("inf"), True])
def test_timeout_still_rejects_nan_inf_and_bool(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        validate_timeout_value(value)
