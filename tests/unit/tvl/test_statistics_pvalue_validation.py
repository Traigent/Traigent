"""Multiple-testing adjusters reject invalid p-values loudly."""

from __future__ import annotations

import pytest

from traigent.tvl.statistics import (
    benjamini_hochberg_adjust,
    bonferroni_adjust,
    holm_bonferroni_adjust,
)

ADJ = [benjamini_hochberg_adjust, bonferroni_adjust, holm_bonferroni_adjust]

# Every invalid class: above range, below range, NaN, +inf, -inf, bool True/False.
INVALID_P_VALUES = [
    1.5,
    -0.1,
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    False,
]

# Distinctive values for the no-echo check; their repr must never appear in the
# error text (p-value inputs can be customer-derived, #3224).
ECHO_P_VALUES = [
    1.2345,
    -0.98765,
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    False,
]


@pytest.mark.parametrize("fn", ADJ)
@pytest.mark.parametrize("bad", INVALID_P_VALUES, ids=repr)
def test_invalid_p_value_raises(fn, bad) -> None:
    with pytest.raises(ValueError, match="p-value"):
        fn([bad, 0.01])
    with pytest.raises(ValueError, match="p-value"):
        fn([bad])


@pytest.mark.parametrize("fn", ADJ)
def test_valid_inputs_unchanged(fn) -> None:
    assert fn([]) == []
    assert fn([0.0, 1.0, 0.5]) is not None


@pytest.mark.parametrize("fn", ADJ)
def test_p_bounds_zero_and_one_are_accepted(fn) -> None:
    assert fn([0.0]) == [0.0]
    assert fn([1.0]) == [1.0]


# Input shapes for the no-echo check: single item, two items with the bad value
# second, and two items with the bad value first.
ECHO_SHAPES = [
    pytest.param(lambda bad: [bad], id="single"),
    pytest.param(lambda bad: [bad, 0.01], id="bad-first"),
    pytest.param(lambda bad: [0.01, bad], id="bad-second"),
]


@pytest.mark.parametrize("fn", ADJ)
@pytest.mark.parametrize("make_input", ECHO_SHAPES)
@pytest.mark.parametrize("bad", ECHO_P_VALUES, ids=repr)
def test_invalid_p_value_error_never_echoes_value(fn, make_input, bad) -> None:
    with pytest.raises(ValueError) as excinfo:
        fn(make_input(bad))
    message = str(excinfo.value)
    found = repr(bad) in message
    assert not found
    assert "[0, 1]" in message


def test_bh_known_values() -> None:
    out = benjamini_hochberg_adjust([0.01, 0.04, 0.03, 0.005, 0.5, 0.5])
    assert out == pytest.approx([0.03, 0.06, 0.06, 0.03, 0.5, 0.5])
