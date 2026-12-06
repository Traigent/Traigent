"""NaN timeouts and NaN cost/coverage limits must be rejected, not ignored."""

from __future__ import annotations

import pytest

from traigent.cloud.validators import validate_comparability_metadata
from traigent.hooks.config import CostConstraints, HooksConfig
from traigent.invokers.batch import BatchInvoker
from traigent.invokers.local import LocalInvoker
from traigent.invokers.streaming import StreamingInvoker
from traigent.utils.exceptions import InvocationError

NAN = float("nan")


def test_local_invoker_rejects_nan_timeout() -> None:
    with pytest.raises(InvocationError):
        LocalInvoker(timeout=NAN)


def test_batch_invoker_rejects_nan_batch_timeout() -> None:
    with pytest.raises(InvocationError):
        BatchInvoker(batch_timeout=NAN)


def test_streaming_invoker_rejects_nan_chunk_timeout() -> None:
    with pytest.raises(InvocationError):
        StreamingInvoker(chunk_timeout=NAN)


def test_comparability_coverage_ratio_nan_rejected() -> None:
    with pytest.raises(ValueError, match="coverage_ratio"):
        validate_comparability_metadata({"coverage_ratio": NAN})


def test_hooks_cost_constraint_nan_rejected() -> None:
    with pytest.raises(ValueError, match="max_cost_per_query"):
        CostConstraints(max_cost_per_query=NAN)
    with pytest.raises(ValueError, match="max_cost_per_query"):
        HooksConfig.from_dict({"constraints": {"cost": {"max_cost_per_query": NAN}}})


def test_hooks_cost_constraint_accepts_numpy_scalars() -> None:
    """numpy scalars are real numbers; only bool, NaN and inf are rejected."""
    np = pytest.importorskip("numpy")

    c = CostConstraints(
        max_cost_per_query=np.float32(0.1), max_monthly_budget=np.int64(50)
    )
    assert float(c.max_cost_per_query) == pytest.approx(0.1)
    with pytest.raises(ValueError, match="max_cost_per_query"):
        CostConstraints(max_cost_per_query=np.float64("nan"))
    with pytest.raises(ValueError, match="max_cost_per_query"):
        CostConstraints(max_cost_per_query=True)


@pytest.mark.parametrize(
    "build",
    [
        lambda v: LocalInvoker(timeout=v),
        lambda v: BatchInvoker(batch_timeout=v),
        lambda v: StreamingInvoker(chunk_timeout=v),
    ],
    ids=["timeout", "batch_timeout", "chunk_timeout"],
)
def test_invoker_timeouts_accept_numpy_and_reject_bool(build) -> None:
    np = pytest.importorskip("numpy")
    build(np.int64(2))
    build(np.float32(1.5))
    with pytest.raises(InvocationError):
        build(True)


def test_validate_number_accepts_numpy_scalars() -> None:
    np = pytest.importorskip("numpy")
    from traigent.utils.validation import Validators

    assert Validators.validate_number(np.float32(0.5), "x", 0, 1).is_valid
    assert Validators.validate_number(np.int64(3), "x", 0, 5).is_valid
    assert not Validators.validate_number(np.float64("nan"), "x").is_valid
    assert not Validators.validate_number(True, "x").is_valid


def test_validate_number_huge_int_is_an_error_result_not_an_exception() -> None:
    """math.isfinite(10**400) raises OverflowError; the validator must report."""
    from traigent.utils.validation import Validators

    result = Validators.validate_number(10**400, "x", 0, 1)
    assert not result.is_valid


SECRET = 987654321.5
HUGE = 10**400


@pytest.mark.parametrize(
    "build",
    [
        lambda v: LocalInvoker(timeout=v),
        lambda v: BatchInvoker(batch_timeout=v),
        lambda v: StreamingInvoker(chunk_timeout=v),
    ],
)
def test_over_maximum_timeout_error_never_echoes_the_value(build) -> None:
    with pytest.raises(InvocationError) as ei:
        build(SECRET)
    assert "987654321" not in str(ei.value)
    assert "exceeds maximum" in str(ei.value)


@pytest.mark.parametrize(
    "build",
    [
        lambda v: LocalInvoker(timeout=v),
        lambda v: BatchInvoker(batch_timeout=v),
        lambda v: StreamingInvoker(chunk_timeout=v),
    ],
)
def test_timeout_just_over_one_hour_is_rejected_exactly(build) -> None:
    """Fraction(3600) + 1e-15 rounds to 3600.0 as a float; compare exactly."""
    from fractions import Fraction

    with pytest.raises(InvocationError, match="exceeds maximum"):
        build(Fraction(3600) + Fraction(1, 10**15))
    build(Fraction(3600))


@pytest.mark.parametrize(
    "build",
    [
        lambda v: LocalInvoker(timeout=v),
        lambda v: BatchInvoker(batch_timeout=v),
        lambda v: StreamingInvoker(chunk_timeout=v),
    ],
)
@pytest.mark.parametrize("value", [HUGE, -HUGE])
def test_huge_int_timeout_is_rejected_with_fixed_text(build, value) -> None:
    """float(10**400) overflows; it must be a fixed-text InvocationError."""
    # distinctive digits appended so a leak of the value cannot hide
    canary = value + (987654321 if value > 0 else -987654321)
    with pytest.raises(InvocationError) as ei:
        build(canary)
    assert "987654321" not in str(ei.value)
    assert not isinstance(ei.value.__context__, OverflowError)
