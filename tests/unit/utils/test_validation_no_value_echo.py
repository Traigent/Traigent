"""Numeric validation errors never echo the rejected value; large ints compare exactly."""

from __future__ import annotations

from fractions import Fraction

import pytest

from traigent.hooks.config import CostConstraints
from traigent.utils.validation import (
    Validators,
    validate_max_trials_value,
    validate_timeout_value,
)

CANARY_STR = "CANARY_ALICE_HAS_DIABETES"
CANARY_NUM = 987654321


def _absent(canary: object, err: BaseException) -> bool:
    found = str(canary) in str(err)
    return not found


@pytest.mark.parametrize("fn", [validate_max_trials_value, validate_timeout_value])
@pytest.mark.parametrize("bad", [CANARY_STR, [CANARY_STR]])
def test_value_validators_type_errors_omit_value(fn, bad) -> None:
    with pytest.raises(TypeError) as ei:
        fn(bad)
    assert _absent(CANARY_STR, ei.value)


def test_max_trials_range_error_omits_value() -> None:
    with pytest.raises(ValueError) as ei:
        validate_max_trials_value(-CANARY_NUM)
    assert _absent(CANARY_NUM, ei.value)


def test_timeout_range_error_omits_value() -> None:
    with pytest.raises(ValueError) as ei:
        validate_timeout_value(-CANARY_NUM)
    assert _absent(CANARY_NUM, ei.value)


def test_validate_number_errors_omit_value() -> None:
    res = Validators.validate_number(float("inf"), "x")
    assert not res.is_valid
    res_hi = Validators.validate_number(CANARY_NUM, "x", max_value=1)
    res_lo = Validators.validate_number(-CANARY_NUM, "x", min_value=1)
    for res in (res_hi, res_lo):
        assert not res.is_valid
        text = str(res.errors)
        found = str(CANARY_NUM) in text
        assert not found


def test_cost_constraints_error_omits_value() -> None:
    with pytest.raises(ValueError) as ei:
        CostConstraints(max_cost_per_query=CANARY_STR)  # type: ignore[arg-type]
    assert _absent(CANARY_STR, ei.value)


# --- exact comparison (no float rounding) ------------------------------------


def test_validate_number_rejects_int_above_max_beyond_float_precision() -> None:
    assert not Validators.validate_number(2**53 + 1, "x", max_value=2**53).is_valid
    assert Validators.validate_number(2**53, "x", max_value=2**53).is_valid


def test_validate_number_rejects_int_below_min_beyond_float_precision() -> None:
    assert not Validators.validate_number(
        -(2**53) - 1, "x", min_value=-(2**53)
    ).is_valid
    assert Validators.validate_number(-(2**53), "x", min_value=-(2**53)).is_valid


def test_validate_number_fraction_compares_exactly() -> None:
    assert not Validators.validate_number(Fraction(1, 3), "x", min_value=0.34).is_valid
    assert Validators.validate_number(Fraction(1, 2), "x", 0.0, 1.0).is_valid


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf")])
def test_validate_number_still_rejects_bool_nan_inf(bad) -> None:
    assert not Validators.validate_number(bad, "x").is_valid


def test_validate_number_huge_int_is_rejected_with_fixed_text() -> None:
    for huge in (10**400, -(10**400)):
        result = Validators.validate_number(huge, "x")
        assert not result.is_valid
        assert "400" not in str(result.errors)
    assert Validators.validate_number(10**300, "x").is_valid
    assert not Validators.validate_number(10**300, "x", max_value=10**299).is_valid
    assert not Validators.validate_number(True, "x").is_valid
    assert not Validators.validate_number(float("inf"), "x").is_valid
    assert not Validators.validate_number(float("nan"), "x").is_valid


def test_cost_constraints_rejects_huge_int_with_fixed_text() -> None:
    for field in ("max_cost_per_query", "max_monthly_budget"):
        with pytest.raises(ValueError, match="maximum supported value") as ei:
            CostConstraints(**{field: 10**400})
        assert "400" not in str(ei.value)
        assert not isinstance(ei.value, OverflowError)
    CostConstraints(max_monthly_budget=10**9)
    with pytest.raises(ValueError, match="maximum supported value"):
        CostConstraints(max_monthly_budget=10**300)


class PrivateName:
    """Instance whose type name must never reach an error message."""


def test_validate_positive_int_type_error_omits_type_name() -> None:
    result = Validators.validate_positive_int(PrivateName(), "x")
    assert not result.is_valid
    assert "PrivateName" not in str(result.errors)
    assert "Expected integer" in str(result.errors)


def test_validate_positive_int_module_function_omits_type_name() -> None:
    from traigent.utils.validation import validate_positive_int

    with pytest.raises(Exception) as ei:  # noqa: B017 - any error type is checked below
        validate_positive_int(PrivateName(), "x")  # type: ignore[arg-type]
    assert "PrivateName" not in str(ei.value)
