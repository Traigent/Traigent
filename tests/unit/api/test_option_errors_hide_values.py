"""A rejected option names the field, never the value the caller passed.

Options carry an auth header and a service address, and a misspelled option
name can hold either, so error text must not quote what was supplied.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

import traigent
from traigent.api.decorators import (
    EvaluationOptions,
    ExecutionOptions,
    ExternalServiceEvaluator,
    HybridAPIOptions,
    InjectionOptions,
)
from traigent.core.optimized_function import OptimizedFunction
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.tvl.options import TVLOptions

_VALUE = "dummy" + "Value"  # short enough to be quoted whole
_WRONG_TYPES = [[_VALUE], {"a": _VALUE}, b"\xff" + _VALUE.encode()]


def _agent(q: str) -> str:
    return "a"


def _common() -> dict[str, Any]:
    example = EvaluationExample(input_data={"q": "1"}, expected_output="a")
    return {
        "eval_dataset": Dataset(examples=[example], name="rows"),
        "objectives": ["accuracy"],
        "configuration_space": {"x": [1, 2]},
    }


def _constructor(field: str, value: Any) -> Any:
    flat = {f"hybrid_api_{field}": value}
    return OptimizedFunction(_agent, execution_mode="hybrid_api", **_common(), **flat)


def _decorator_flat(field: str, value: Any) -> Any:
    flat = {f"hybrid_api_{field}": value}
    return traigent.optimize(execution_mode="hybrid_api", **_common(), **flat)(_agent)


def _decorator_execution(field: str, value: Any) -> Any:
    execution = {"execution_mode": "hybrid_api", f"hybrid_api_{field}": value}
    return traigent.optimize(execution=execution, **_common())(_agent)


def _decorator_evaluator(field: str, value: Any) -> Any:
    evaluator = {"kind": "hybrid_api", "hybrid_api": {field: value}}
    return traigent.optimize(execution={"evaluator": evaluator}, **_common())(_agent)


def _options(field: str, value: Any) -> Any:
    return HybridAPIOptions(**{field: value})


def _error_text(call: Callable[[], Any]) -> tuple[str, str]:
    """The message, and everything a printed traceback would show."""
    with pytest.raises(ValidationError) as caught:
        call()
    return str(caught.value), "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("value", _WRONG_TYPES, ids=["list", "dict", "bytes"])
@pytest.mark.parametrize("field", ["auth_header", "endpoint"])
@pytest.mark.parametrize(
    "route",
    [
        _constructor,
        _decorator_flat,
        _decorator_execution,
        _decorator_evaluator,
        _options,
    ],
)
def test_wrong_type_names_the_field_only(
    route: Callable[[str, Any], Any], field: str, value: Any
) -> None:
    message, shown = _error_text(lambda: route(field, value))

    assert field in message
    assert "valid string" in message
    assert _VALUE not in shown


@pytest.mark.parametrize(
    "options",
    [
        EvaluationOptions,
        ExecutionOptions,
        ExternalServiceEvaluator,
        HybridAPIOptions,
        InjectionOptions,
        TVLOptions,
    ],
)
def test_misspelled_option_names_the_option_only(options: Any) -> None:
    message, shown = _error_text(lambda: options(auth_headr=_VALUE))

    assert "auth_headr" in message
    assert "not permitted" in message
    assert _VALUE not in shown


def test_assigned_evaluator_names_the_field_only() -> None:
    options = ExecutionOptions()
    message, shown = _error_text(lambda: setattr(options, "evaluator", _VALUE))

    assert "evaluator" in message
    assert _VALUE not in shown
