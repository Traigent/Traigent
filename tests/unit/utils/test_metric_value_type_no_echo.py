"""Rejected metric values never reach error text, __cause__ or __context__."""

from __future__ import annotations

import pytest

from traigent.cloud.dtos import ExampleMeasure
from traigent.cloud.validators import validate_measure_results
from traigent.core.metadata_helpers import _validate_metric_entry

CANARY = "SECRET_CANARY_TYPE"


def _bad_value() -> object:
    return type(CANARY, (), {})()


def _check(excinfo: pytest.ExceptionInfo[BaseException]) -> None:
    err = excinfo.value
    assert CANARY not in str(err)
    assert CANARY not in repr(err)
    assert err.__cause__ is None
    assert err.__context__ is None


def test_example_measure_value_error_is_fixed_text() -> None:
    with pytest.raises(ValueError) as ei:
        ExampleMeasure({"example_id": "e", "metrics": {"m": _bad_value()}})
    _check(ei)


def test_example_measure_key_error_is_fixed_text() -> None:
    with pytest.raises(ValueError) as ei:
        ExampleMeasure({"example_id": "e", "metrics": {_bad_value(): 1}})
    _check(ei)


def test_metadata_helpers_entry_error_is_fixed_text() -> None:
    with pytest.raises(ValueError) as ei:
        _validate_metric_entry("m", _bad_value(), 0)
    _check(ei)


def test_cloud_validator_entry_error_is_fixed_text() -> None:
    with pytest.raises(ValueError) as ei:
        validate_measure_results({"example_id": "e", "metrics": {"m": _bad_value()}})
    _check(ei)
