"""max_trials and timeout reject NaN, bool and non-numeric values by name."""

from __future__ import annotations

import pytest

import traigent
from traigent.core.orchestrator_helpers import validate_constructor_arguments

NAN = float("nan")
INF = float("inf")

# --- max_trials / timeout ----------------------------------------------------


def _decorate(**kw):
    @traigent.optimize(
        eval_dataset=[{"input": {"q": "a"}, "output": "a"}],
        configuration_space={"x": [1, 2]},
        objectives=["accuracy"],
        **kw,
    )
    def fn(q):
        return q

    return fn


@pytest.mark.parametrize("bad", [NAN, INF, True, 2.5, "5", 0, -1])
def test_decorator_rejects_bad_max_trials(bad):
    with pytest.raises((ValueError, TypeError), match="max_trials"):
        _decorate(max_trials=bad)


@pytest.mark.parametrize("bad", [NAN, True, 2.5, "5", 0, -1])
def test_optimize_inputs_reject_bad_max_trials(bad):
    with pytest.raises((ValueError, TypeError), match="max_trials"):
        _call_helper(max_trials=bad)


@pytest.mark.parametrize("bad", [NAN, INF, True, "3", -1])
def test_optimize_inputs_reject_bad_timeout(bad):
    with pytest.raises((ValueError, TypeError), match="timeout"):
        _call_helper(timeout=bad)


def _call_helper(**kw):
    from unittest.mock import MagicMock

    from traigent.evaluators.base import BaseEvaluator
    from traigent.optimizers.base import BaseOptimizer

    return validate_constructor_arguments(
        MagicMock(spec=BaseOptimizer), MagicMock(spec=BaseEvaluator), **kw
    )


def test_valid_max_trials_and_timeout_still_accepted():
    _decorate(max_trials=3)
    _call_helper(timeout=0, max_trials=2)
    _call_helper(timeout=1.5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kw",
    [
        {"max_trials": NAN},
        {"max_trials": True},
        {"max_trials": 2.5},
        {"timeout": NAN},
        {"timeout": True},
        {"timeout": "3"},
    ],
)
async def test_call_time_overrides_validated_with_field_name(kw):
    fn = _decorate(max_trials=2)
    with pytest.raises((ValueError, TypeError), match=next(iter(kw))):
        await fn.optimize(algorithm="random", **kw)


CANARY_DIGITS = "987654321"


@pytest.mark.parametrize("huge", [10**400, 10**5000], ids=["e400", "e5000"])
def test_huge_timeout_is_rejected_with_fixed_text(huge) -> None:
    """Not representable as a float: fixed-text ValueError, no OverflowError."""
    from traigent.utils.validation import validate_timeout_value

    with pytest.raises(ValueError, match="timeout") as ei:
        validate_timeout_value(huge)
    assert not isinstance(ei.value, OverflowError)
    assert "maximum supported value" in str(ei.value)
    with pytest.raises(ValueError, match="timeout") as ei:
        validate_timeout_value(-huge - 987654321)
    assert CANARY_DIGITS not in str(ei.value)


def test_validate_number_huge_int_no_overflow_and_no_echo() -> None:
    from traigent.utils.validation import Validators

    result = Validators.validate_number(10**5000, "x")
    assert not result.is_valid
    assert "maximum supported value" in result.errors[0].message
    # caller-supplied limits are never interpolated
    assert CANARY_DIGITS not in str(
        Validators.validate_number(1, "x", min_value=987654321).errors
    )
    assert CANARY_DIGITS not in str(
        Validators.validate_number(10**10, "x", max_value=987654321).errors
    )


def test_negative_timeout_message_never_contains_the_value() -> None:
    from traigent.utils.validation import validate_timeout_value

    with pytest.raises(ValueError) as ei:
        validate_timeout_value(-987654321)
    assert CANARY_DIGITS not in str(ei.value)


async def _decorator_or_call_time(name, value):
    """max_trials is a decorator argument; timeout is a call-time argument."""
    if name == "max_trials":
        _decorate(max_trials=value)
    else:
        await _decorate(max_trials=2).optimize(algorithm="random", timeout=value)


@pytest.mark.parametrize("name", ["max_trials", "timeout"])
async def test_non_numeric_instance_type_name_is_not_echoed(name) -> None:
    from traigent.utils.validation import Validators

    canary = type("PrivateCustomerId", (), {})()
    with pytest.raises(TypeError) as ei:
        await _decorator_or_call_time(name, canary)
    assert "PrivateCustomerId" not in str(ei.value)
    assert name in str(ei.value)
    result = Validators.validate_number(canary, "x")
    assert not result.is_valid
    assert "PrivateCustomerId" not in str(result.errors)


@pytest.mark.parametrize("name", ["max_trials", "timeout"])
async def test_huge_budget_at_public_entry_is_fixed_text_rejection(name) -> None:
    with pytest.raises(ValueError, match=name) as ei:
        await _decorator_or_call_time(name, 10**400 + 987654321)
    assert not isinstance(ei.value, OverflowError)
    assert CANARY_DIGITS not in str(ei.value)
    assert ei.value.__context__ is None


@pytest.mark.parametrize("name", ["max_trials", "timeout"])
def test_huge_budget_at_override_config_is_fixed_text_rejection(name) -> None:
    with pytest.raises(ValueError, match=name) as ei:
        traigent.override_config(**{name: 10**400 + 987654321})
    assert not isinstance(ei.value, OverflowError)
    assert CANARY_DIGITS not in str(ei.value)


@pytest.mark.parametrize(
    "kw",
    [
        {"max_trials": True},
        {"timeout": True},
        {"timeout": NAN},
        {"timeout": INF},
        {"max_trials": NAN},
        {"max_trials": 2.5},
        {"timeout": "3"},
    ],
)
def test_override_config_rejects_bad_budgets(kw) -> None:
    with pytest.raises((ValueError, TypeError), match=next(iter(kw))):
        traigent.override_config(**kw)


def test_override_config_bool_and_nan_together_rejected() -> None:
    with pytest.raises((ValueError, TypeError)):
        traigent.override_config(max_trials=True, timeout=float("nan"))


def test_override_config_valid_budgets_still_accepted() -> None:
    assert traigent.override_config(max_trials=5, timeout=1.5)["max_trials"] == 5
