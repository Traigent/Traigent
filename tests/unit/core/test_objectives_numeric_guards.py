"""Objective bounds: explicit zero is honoured; NaN/inf/bool bounds rejected."""

from __future__ import annotations

import pytest

from traigent.core.objectives import ObjectiveDefinition, ObjectiveSchema


def _schema(bounds=(1.0, 10.0), orientation="minimize") -> ObjectiveSchema:
    return ObjectiveSchema.from_objectives(
        [
            ObjectiveDefinition(
                name="cost", orientation=orientation, weight=1.0, bounds=bounds
            )
        ]
    )


@pytest.mark.parametrize("bounds", [False, 0, "", [], True, "ab", {}])
def test_from_dict_rejects_non_pair_bounds_instead_of_dropping(bounds) -> None:
    with pytest.raises(ValueError, match="bounds must be a"):
        ObjectiveDefinition.from_dict(
            {"name": "acc", "orientation": "maximize", "weight": 1.0, "bounds": bounds}
        )


def test_from_dict_missing_or_null_bounds_still_means_no_bounds() -> None:
    base = {"name": "acc", "orientation": "maximize", "weight": 1.0}
    assert ObjectiveDefinition.from_dict(base).bounds is None
    assert ObjectiveDefinition.from_dict({**base, "bounds": None}).bounds is None


def test_from_dict_huge_bounds_fixed_text_no_overflow() -> None:
    with pytest.raises(ValueError, match="maximum supported value") as ei:
        ObjectiveDefinition.from_dict(
            {
                "name": "acc",
                "orientation": "maximize",
                "weight": 1.0,
                "bounds": [0, 10**400 + 987654321],
            }
        )
    assert "987654321" not in str(ei.value)
    assert not isinstance(ei.value, OverflowError)


@pytest.mark.parametrize(
    "kw",
    [
        {"min_val": float("nan"), "max_val": 10.0},
        {"min_val": 0.0, "max_val": float("nan")},
        {"min_val": float("-inf"), "max_val": 10.0},
        {"min_val": True, "max_val": 10.0},
        {"min_val": 0.0, "max_val": False},
        {"min_val": "0", "max_val": 10.0},
        {"min_val": 0, "max_val": 10**400 + 987654321},
        {"min_val": -(10**400) - 987654321, "max_val": 10},
    ],
)
def test_normalize_value_rejects_bad_explicit_bounds(kw) -> None:
    with pytest.raises((ValueError, TypeError)) as ei:
        _schema().normalize_value("cost", 5.0, **kw)
    assert "987654321" not in str(ei.value)
    assert not isinstance(ei.value, OverflowError)
    assert ei.value.__context__ is None


def test_normalize_value_errors_never_echo_the_objective_name() -> None:
    schema = ObjectiveSchema.from_objectives(
        [
            ObjectiveDefinition(
                name="PrivateCustomerObjective", orientation="maximize", weight=1.0
            )
        ]
    )
    with pytest.raises(ValueError) as ei:
        schema.normalize_value("PrivateCustomerObjective", 1.0)
    assert "PrivateCustomerObjective" not in str(ei.value)
    with pytest.raises(ValueError) as ei:
        schema.normalize_value("OtherPrivateName", 1.0)
    assert "OtherPrivateName" not in str(ei.value)


def test_explicit_zero_min_val_not_replaced_by_schema_bound() -> None:
    s = _schema()
    assert s.normalize_value("cost", 5.0, 0.0, 10.0) == pytest.approx(0.5)
    assert s.normalize_value("cost", 5.0, min_val=0.0) == pytest.approx(0.5)


def test_explicit_zero_max_val_not_replaced_by_schema_bound() -> None:
    s = _schema(bounds=(-10.0, -1.0), orientation="maximize")
    # max_val=0.0 explicit: (-5 - -10) / (0 - -10) = 0.5
    assert s.normalize_value("cost", -5.0, max_val=0.0) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "bounds",
    [
        (float("nan"), 1.0),
        (0.0, float("nan")),
        (0.0, float("inf")),
        (float("-inf"), 1.0),
        (float("-inf"), float("inf")),
        (True, 2.0),
    ],
)
def test_non_finite_or_bool_bounds_rejected(bounds) -> None:
    with pytest.raises((TypeError, ValueError), match="[Bb]ounds"):
        ObjectiveDefinition(
            name="acc", orientation="maximize", weight=1.0, bounds=bounds
        )


def test_from_dict_rejects_nan_bounds() -> None:
    with pytest.raises(ValueError, match="[Bb]ounds"):
        ObjectiveDefinition.from_dict(
            {
                "name": "acc",
                "orientation": "maximize",
                "weight": 1.0,
                "bounds": [float("nan"), 1.0],
            }
        )


def test_huge_int_bounds_do_not_overflow() -> None:
    """math.isfinite(10**400) would raise OverflowError; a fixed ValueError instead."""
    with pytest.raises(ValueError, match="maximum supported value") as ei:
        ObjectiveDefinition(
            name="cost", orientation="minimize", weight=1.0, bounds=(0, 10**400)
        )
    assert not isinstance(ei.value, OverflowError)


def test_huge_int_bounds_still_ordered() -> None:
    with pytest.raises(ValueError):
        ObjectiveDefinition(
            name="cost", orientation="minimize", weight=1.0, bounds=(10**400, 0)
        )


def test_out_of_order_bounds_error_never_echoes_the_values() -> None:
    with pytest.raises(ValueError, match="min must be less than max") as ei:
        ObjectiveDefinition(
            name="acc", orientation="maximize", weight=1.0, bounds=(987654321, 0)
        )
    assert "987654321" not in str(ei.value)


def test_huge_int_bounds_are_rejected_with_fixed_text() -> None:
    """Out of float range: rejected at validation, never an OverflowError later."""
    for bounds in [(-(10**400), 10**400), (0, 10**400), (10**400, -(10**400))]:
        with pytest.raises(ValueError, match="maximum supported value") as ei:
            ObjectiveDefinition(
                name="acc", orientation="maximize", weight=1.0, bounds=bounds
            )
        assert "400" not in str(ei.value)
        assert not isinstance(ei.value, OverflowError)
        assert ei.value.__context__ is None


def test_large_in_range_int_bounds_are_accepted_and_normalize() -> None:
    big = 10**15  # the objective-bound cap itself
    ok = ObjectiveDefinition(
        name="acc", orientation="maximize", weight=1.0, bounds=(0, big)
    )
    assert ok.bounds == (0, big)
    schema = ObjectiveSchema.from_objectives([ok])
    assert schema.normalize_value("acc", big // 2) == pytest.approx(0.5)


class PrivateName:
    """Instance whose type name must never reach an error message."""


@pytest.mark.parametrize(
    "bad",
    [10**400 + 987654321, float("nan"), True, "x", PrivateName()],
)
def test_normalize_value_rejects_bad_value(bad) -> None:
    with pytest.raises((ValueError, TypeError)) as ei:
        _schema().normalize_value("cost", bad, min_val=0.0, max_val=10.0)
    assert ei.value.__context__ is None
    assert ei.value.__cause__ is None
    assert not isinstance(ei.value, OverflowError)
    assert "987654321" not in str(ei.value)
    assert "PrivateName" not in str(ei.value)
    assert "value" in str(ei.value)
