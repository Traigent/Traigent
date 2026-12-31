"""SE-friendly parameter range definitions for Traigent configuration spaces.

This module provides intuitive constructors for defining parameter search spaces
that "speak the language" of software engineers while maintaining full backward
compatibility with tuple/list syntax.

These classes are TVL (Tuned Variable Language) first-class citizens, supporting:
- Domain specification (range, choices, log-scale)
- Optional naming and units for TVL integration
- Constraint builder methods for expressing structural constraints

Example::

    from traigent import Range, IntRange, Choices, LogRange, implies

    # Basic usage
    @traigent.optimize(
        temperature=Range(0.0, 2.0),
        max_tokens=IntRange(100, 4096),
        model=Choices(["gpt-5.6-sol", "gpt-5.6-terra"]),
        learning_rate=LogRange(1e-5, 1e-1),
    )
    def my_func(query): ...

    # With TVL features (constraints, units)
    temp = Range(0.0, 2.0, unit="ratio")
    model = Choices(["gpt-5.6-sol", "gpt-3.5"])
    constraints = [
        implies(model.equals("gpt-5.6-sol"), temp.lte(0.7)),
    ]
"""

from __future__ import annotations

import copy
import logging
import math
import numbers
import os
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import InitVar, dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NotRequired,
    TypedDict,
    TypeGuard,
    TypeVar,
    overload,
)

if TYPE_CHECKING:
    from traigent.api.config_space import ConfigSpace

from traigent.api.constraint_builders import (
    CategoricalConstraintBuilderMixin,
    NumericConstraintBuilderMixin,
)
from traigent.utils.discrete_domains import float_step_divides_span

logger = logging.getLogger(__name__)

T = TypeVar("T")


class FloatRangeConfigDict(TypedDict):
    """Dictionary form emitted for float ranges with advanced options."""

    type: Literal["float"]
    low: float
    high: float
    step: NotRequired[float]
    log: NotRequired[bool]


class IntRangeConfigDict(TypedDict):
    """Dictionary form emitted for integer ranges with advanced options."""

    type: Literal["int"]
    low: int
    high: int
    step: NotRequired[int]
    log: NotRequired[bool]


type FloatRangeTuple = tuple[float, float]
type IntRangeTuple = tuple[int, int]
type ChoicesConfigValue[T] = list[T]
type FloatRangeConfigValue = FloatRangeTuple | FloatRangeConfigDict
type IntRangeConfigValue = IntRangeTuple | IntRangeConfigDict
# ParameterRange itself is not generic, so the categorical branch erases the
# element type at the aggregate alias and is recovered on concrete overloads.
type ParameterRangeConfigValue = (
    FloatRangeConfigValue | IntRangeConfigValue | ChoicesConfigValue[Any]
)


def _require_finite(owner: str, field_name: str, value: Any) -> None:
    """Reject NaN/inf numeric values with an error that names the field (#2822)."""
    if (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and not math.isfinite(value)
    ):
        raise ValueError(f"{owner} {field_name} must be finite, got {value!r}")


def _is_real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _require_real(owner: str, field_name: str, value: Any) -> None:
    """Reject non-numbers (None/str/bool/list/...) naming the field (#3196).

    Only the type name is reported, never the value.
    """
    if not _is_real(value):
        raise TypeError(
            f"{owner} {field_name} must be a real number, got {type(value).__name__}"
        )


def _require_real_bounds(owner: str, low: Any, high: Any) -> None:
    if not (_is_real(low) and _is_real(high)):
        raise TypeError(
            f"{owner} bounds must be real numbers, got "
            f"low={type(low).__name__}, high={type(high).__name__}"
        )


def _validate_float_range_args(owner: str, range_def: Any) -> None:
    """Type-check then finite-check the numeric fields of a float range."""
    _require_real_bounds(owner, range_def.low, range_def.high)
    for field_name in ("step", "default"):
        value = getattr(range_def, field_name, None)
        if value is not None:
            _require_real(owner, field_name, value)
    for field_name in ("low", "high", "step", "default"):
        _require_finite(owner, field_name, getattr(range_def, field_name, None))


class ParameterRange(ABC):
    """Base class for all parameter range types.

    All range classes inherit from this to enable isinstance() checks
    and provide a common interface for normalization.

    Default Value Precedence:
        When multiple defaults are specified, they are resolved in this order
        (highest precedence first):

        1. Explicit ``default_config`` dict values in ``@traigent.optimize()``
        2. ``ParameterRange.default`` values (e.g., ``Range(0.0, 1.0, default=0.7)``)
        3. Optimizer-suggested defaults (e.g., Optuna's suggest_* midpoint)

    Auto-Naming:
        When a ParameterRange is used as a decorator kwarg without an explicit
        ``name`` attribute, the kwarg key is automatically assigned as the name.
        This enables constraint building and TVL spec generation.

        Example::

            @traigent.optimize(
                temperature=Range(0.0, 1.0),  # name auto-assigned as "temperature"
            )
    """

    # Name attribute - set by subclasses or assigned from decorator kwarg
    name: str | None

    @abstractmethod
    def to_config_value(self) -> ParameterRangeConfigValue:
        """Convert to the internal configuration space format.

        Returns:
            - tuple (low, high) for simple numeric ranges
            - list of values for categorical choices
            - dict with type info for ranges with log/step options
        """
        ...

    @abstractmethod
    def get_default(self) -> Any | None:
        """Return the default value if set, otherwise None."""
        ...


@dataclass(frozen=True, slots=True)
class Range(NumericConstraintBuilderMixin, ParameterRange):
    """Continuous float range for optimization.

    Args:
        low: Lower bound (inclusive)
        high: Upper bound (inclusive)
        step: Optional step size for discretization
        log: Whether to use log-scale sampling (default: False).
             Note: Cannot be combined with step (Optuna limitation).
        default: Optional default value (populates default_config)
        name: Optional TVAR name (auto-assigned from decorator kwarg if not set)
        unit: Optional unit of measurement (e.g., "ratio", "seconds", "USD")
        agent: Optional agent identifier for multi-agent experiments.
            When set, this parameter will be grouped with other parameters
            belonging to the same agent in the UI.

    Example:
        >>> temperature = Range(0.0, 2.0)
        >>> temperature_fine = Range(0.0, 1.0, step=0.1)
        >>> learning_rate = Range(1e-5, 1e-1, log=True)
        >>> # With TVL features
        >>> temp = Range(0.0, 2.0, unit="ratio")
        >>> # Multi-agent: assign to specific agent
        >>> financial_temp = Range(0.0, 1.0, agent="financial")

    Raises:
        ValueError: If low >= high, step <= 0, log with non-positive low,
                    or log combined with step
    """

    low: float
    high: float
    step: float | None = None
    log: bool = False
    default: float | None = None
    # TVL fields
    name: str | None = None
    unit: str | None = None
    # Multi-agent support
    agent: str | None = None

    def __post_init__(self) -> None:
        _validate_float_range_args("Range", self)
        if self.low >= self.high:
            raise ValueError(
                f"Range low ({self.low}) must be less than high ({self.high})"
            )
        if self.step is not None and self.step <= 0:
            raise ValueError(f"Range step must be positive, got {self.step}")
        if self.step is not None and self.step > (self.high - self.low) * (1 + 1e-9):
            raise ValueError(
                f"Range step ({self.step}) is larger than the span "
                f"[{self.low}, {self.high}]"
            )
        if self.log and self.low <= 0:
            raise ValueError(f"log=True requires positive bounds, got low={self.low}")
        if self.log and self.step is not None:
            raise ValueError(
                "Cannot use log=True with step (Optuna limitation). "
                "Use either log-scale OR discrete steps, not both."
            )
        if self.default is not None and not (self.low <= self.default <= self.high):
            raise ValueError(
                f"default {self.default} is outside range [{self.low}, {self.high}]"
            )
        # stacklevel=3 attributes the warning to the caller: frame 1 is this
        # method, frame 2 the dataclass-generated __init__.
        if self.step is not None and not float_step_divides_span(
            float(self.low), float(self.high), float(self.step)
        ):
            warnings.warn(
                f"Range step {self.step} does not evenly divide span "
                f"[{self.low}, {self.high}]; upper bound {self.high} will be "
                "included as an extra discrete point with uneven spacing.",
                UserWarning,
                stacklevel=3,
            )

    def to_config_value(self) -> FloatRangeConfigValue:
        """Convert to internal format.

        Always returns the typed dict form. A bare ``(low, high)`` tuple with
        integer-valued bounds (``Range(0, 1)``) is indistinguishable from an
        integer range and would be sampled as integers (#3211).
        """
        result: FloatRangeConfigDict = {
            "type": "float",
            "low": self.low,
            "high": self.high,
        }
        if self.step is not None:
            result["step"] = self.step
        if self.log:
            result["log"] = True
        return result

    def get_default(self) -> float | None:
        """Return the default value if set."""
        return self.default

    def to_tuple(self) -> tuple[float, float]:
        """Return as simple (low, high) tuple for backward compatibility.

        Lossy: a bare tuple is not typed. Do not use it as a configuration
        space entry; ``to_config_value()`` keeps the float type. A bare
        user-supplied ``(int, int)`` tuple is still sampled as integers.
        """
        return (self.low, self.high)

    # Constraint builder methods (equals, not_equals, gt, gte, lt, lte,
    # in_range, is_in, not_in) are provided by NumericConstraintBuilderMixin

    # =========================================================================
    # Factory Methods - Domain Presets
    # =========================================================================

    @classmethod
    def temperature(
        cls,
        *,
        conservative: bool = False,
        creative: bool = False,
    ) -> Range:
        """Pre-configured temperature for LLM optimization.

        Args:
            conservative: Use narrow range [0.0, 0.5] for factual tasks
            creative: Use higher range [0.7, 1.5] for creative tasks

        Returns:
            Range configured for the specified temperature profile

        Example:
            >>> temp = Range.temperature()  # Default: [0.0, 1.0]
            >>> temp_factual = Range.temperature(conservative=True)  # [0.0, 0.5]
            >>> temp_creative = Range.temperature(creative=True)  # [0.7, 1.5]
        """
        if conservative and creative:
            raise ValueError("Cannot specify both conservative=True and creative=True")
        if conservative:
            return cls(0.0, 0.5, default=0.2, name="temperature")
        elif creative:
            return cls(0.7, 1.5, default=1.0, name="temperature")
        return cls(0.0, 1.0, default=0.7, name="temperature")

    @classmethod
    def top_p(cls) -> Range:
        """Pre-configured top_p (nucleus sampling) parameter.

        Returns:
            Range [0.1, 1.0] with default 0.9

        Example:
            >>> top_p = Range.top_p()
        """
        return cls(0.1, 1.0, default=0.9, name="top_p")

    @classmethod
    def frequency_penalty(cls) -> Range:
        """Pre-configured frequency penalty parameter.

        Returns:
            Range [0.0, 2.0] with default 0.0

        Example:
            >>> freq_pen = Range.frequency_penalty()
        """
        return cls(0.0, 2.0, default=0.0, name="frequency_penalty")

    @classmethod
    def presence_penalty(cls) -> Range:
        """Pre-configured presence penalty parameter.

        Returns:
            Range [0.0, 2.0] with default 0.0

        Example:
            >>> pres_pen = Range.presence_penalty()
        """
        return cls(0.0, 2.0, default=0.0, name="presence_penalty")

    @classmethod
    def similarity_threshold(cls) -> Range:
        """Pre-configured similarity threshold for RAG retrieval.

        Returns:
            Range [0.0, 1.0] with default 0.5

        Example:
            >>> threshold = Range.similarity_threshold()
        """
        return cls(0.0, 1.0, default=0.5, name="similarity_threshold")

    @classmethod
    def mmr_lambda(cls) -> Range:
        """Pre-configured MMR (Maximal Marginal Relevance) lambda parameter.

        Lambda controls the trade-off between relevance and diversity.
        Higher values favor relevance, lower values favor diversity.

        Returns:
            Range [0.0, 1.0] with default 0.5

        Example:
            >>> mmr = Range.mmr_lambda()
        """
        return cls(0.0, 1.0, default=0.5, name="mmr_lambda")

    @classmethod
    def chunk_overlap_ratio(cls) -> Range:
        """Pre-configured chunk overlap ratio for RAG document splitting.

        Returns:
            Range [0.0, 0.5] with default 0.1

        Example:
            >>> overlap = Range.chunk_overlap_ratio()
        """
        return cls(0.0, 0.5, default=0.1, name="chunk_overlap_ratio")


@dataclass(frozen=True, slots=True)
class IntRange(NumericConstraintBuilderMixin, ParameterRange):
    """Integer range for optimization.

    Args:
        low: Lower bound (inclusive)
        high: Upper bound (inclusive)
        step: Optional step size (default: 1). When the step does not evenly
            divide the span, the upper bound is still included as an extra
            discrete point with uneven spacing, and a ``UserWarning`` is
            emitted (same as ``Range``).
        log: Whether to use log-scale sampling (default: False).
             Note: Cannot be combined with step (Optuna limitation).
        default: Optional default value (populates default_config)
        name: Optional TVAR name (auto-assigned from decorator kwarg if not set)
        unit: Optional unit of measurement (e.g., "count", "tokens")
        agent: Optional agent identifier for multi-agent experiments.
            When set, this parameter will be grouped with other parameters
            belonging to the same agent in the UI.

    Example:
        >>> max_tokens = IntRange(100, 4096)
        >>> batch_size = IntRange(16, 256, step=16)
        >>> # With TVL features
        >>> tokens = IntRange(100, 4096, unit="tokens")
        >>> # Multi-agent: assign to specific agent
        >>> financial_tokens = IntRange(100, 4096, agent="financial")

    Raises:
        TypeError: If low/high are not integers
        ValueError: If low >= high, step <= 0, or invalid log/step combination
    """

    low: int
    high: int
    step: int | None = None
    log: bool = False
    default: int | None = None
    # TVL fields
    name: str | None = None
    unit: str | None = None
    # Multi-agent support
    agent: str | None = None
    # Private: lets a built-in preset with a known uneven step skip the warning.
    # InitVar keeps it out of the dataclass fields, repr, equality and asdict().
    _suppress_step_warning: InitVar[bool] = False

    def __post_init__(self, _suppress_step_warning: bool) -> None:
        self._validate_bounds()
        self._validate_step()
        self._validate_default_type()
        if self.step is not None:
            # numpy scalars pass the checks above but fail config validation.
            object.__setattr__(self, "step", int(self.step))
        self._validate_log_and_default_range()
        # stacklevel=3 attributes the warning to the caller: frame 1 is this
        # method, frame 2 the dataclass-generated __init__.
        if (
            self.step is not None
            and (self.high - self.low) % self.step != 0
            and not _suppress_step_warning
        ):
            warnings.warn(
                f"IntRange step {self.step} does not evenly divide span "
                f"[{self.low}, {self.high}]; upper bound {self.high} will be "
                "included as an extra discrete point with uneven spacing.",
                UserWarning,
                stacklevel=3,
            )

    def _validate_bounds(self) -> None:
        if (
            not isinstance(self.low, int)
            or not isinstance(self.high, int)
            or isinstance(self.low, bool)
            or isinstance(self.high, bool)
        ):
            raise TypeError(
                f"IntRange bounds must be integers, got low={type(self.low).__name__}, "
                f"high={type(self.high).__name__}"
            )
        if self.low >= self.high:
            raise ValueError(
                f"IntRange low ({self.low}) must be less than high ({self.high})"
            )

    def _validate_step(self) -> None:
        if self.step is None:
            return
        if not isinstance(self.step, (bool, str, numbers.Real)):
            raise TypeError(
                f"IntRange step must be an integer, got {type(self.step).__name__}"
            )
        if (
            isinstance(self.step, bool)
            or not isinstance(self.step, numbers.Real)
            or not math.isfinite(self.step)
            or self.step != int(self.step)
        ):
            raise ValueError(
                f"IntRange step must be a positive integer, got {self.step!r}"
            )
        if self.step <= 0:
            raise ValueError(f"IntRange step must be positive, got {self.step}")
        if self.step > (self.high - self.low) * (1 + 1e-9):
            raise ValueError(
                f"IntRange step ({self.step}) is larger than the span "
                f"[{self.low}, {self.high}]"
            )

    def _validate_default_type(self) -> None:
        if self.default is not None and (
            isinstance(self.default, bool)
            or not isinstance(self.default, numbers.Integral)
        ):
            raise TypeError(
                f"IntRange default must be an integer, got "
                f"{type(self.default).__name__}"
            )

    def _validate_log_and_default_range(self) -> None:
        if self.log and self.low <= 0:
            raise ValueError(f"log=True requires positive bounds, got low={self.low}")
        if self.log and self.step is not None:
            raise ValueError(
                "Cannot use log=True with step (Optuna limitation). "
                "Use either log-scale OR discrete steps, not both."
            )
        if self.default is not None and not (self.low <= self.default <= self.high):
            raise ValueError(
                f"default {self.default} is outside range [{self.low}, {self.high}]"
            )

    def to_config_value(self) -> IntRangeConfigValue:
        """Convert to internal format.

        Always returns the dict form. An integer range without an explicit
        step is discrete with step 1: the bare ``(low, high)`` tuple is
        indistinguishable from a float ``Range`` with integer bounds and would
        be treated as continuous (no dedup, no exhaustion).
        """
        result: IntRangeConfigDict = {
            "type": "int",
            "low": self.low,
            "high": self.high,
        }
        if not self.log:
            result["step"] = self.step if self.step is not None else 1
        if self.log:
            result["log"] = True
        return result

    def get_default(self) -> int | None:
        """Return the default value if set."""
        return self.default

    def to_tuple(self) -> tuple[int, int]:
        """Return as simple (low, high) tuple."""
        return (self.low, self.high)

    # Constraint builder methods (equals, not_equals, gt, gte, lt, lte,
    # in_range, is_in, not_in) are provided by NumericConstraintBuilderMixin

    # =========================================================================
    # Factory Methods - Domain Presets
    # =========================================================================

    @classmethod
    def max_tokens(
        cls,
        *,
        task: Literal["short", "medium", "long"] = "medium",
    ) -> IntRange:
        """Pre-configured max_tokens by task type.

        Args:
            task: Type of task - "short" (50-256), "medium" (256-1024),
                  or "long" (1024-4096)

        Returns:
            IntRange configured for the specified task type

        Example:
            >>> tokens = IntRange.max_tokens()  # medium: [256, 1024]
            >>> tokens_short = IntRange.max_tokens(task="short")  # [50, 256]
            >>> tokens_long = IntRange.max_tokens(task="long")  # [1024, 4096]
        """
        ranges: dict[str, tuple[int, int, int]] = {
            "short": (50, 256, 128),
            "medium": (256, 1024, 512),
            "long": (1024, 4096, 2048),
        }
        if task not in ranges:
            raise ValueError(f"task must be 'short', 'medium', or 'long', got '{task}'")
        low, high, default = ranges[task]
        # The presets keep their documented endpoints, so the step of 64 does
        # not always divide the span by design; the warning is for user-built
        # ranges only.
        return cls(
            low,
            high,
            step=64,
            default=default,
            name="max_tokens",
            _suppress_step_warning=True,
        )

    @classmethod
    def k_retrieval(cls, *, max_k: int = 10) -> IntRange:
        """Number of documents to retrieve in RAG.

        Args:
            max_k: Maximum k value (default: 10)

        Returns:
            IntRange [1, max_k] with default min(3, max_k)

        Raises:
            ValueError: If ``max_k`` is less than 2 (the range needs at least
                two values).

        Example:
            >>> k = IntRange.k_retrieval()  # [1, 10]
            >>> k_large = IntRange.k_retrieval(max_k=20)  # [1, 20]
        """
        if max_k < 2:
            raise ValueError(f"max_k must be at least 2, got {max_k}")
        return cls(1, max_k, default=min(3, max_k), name="k")

    @classmethod
    def chunk_size(cls) -> IntRange:
        """Document chunk size for RAG document splitting.

        Returns:
            IntRange [100, 1000] with step 100 and default 500

        Example:
            >>> chunk = IntRange.chunk_size()
        """
        return cls(100, 1000, step=100, default=500, name="chunk_size")

    @classmethod
    def chunk_overlap(cls) -> IntRange:
        """Document chunk overlap for RAG document splitting.

        Returns:
            IntRange [0, 200] with step 25 and default 50

        Example:
            >>> overlap = IntRange.chunk_overlap()
        """
        return cls(0, 200, step=25, default=50, name="chunk_overlap")

    @classmethod
    def few_shot_count(cls, *, max_examples: int = 10) -> IntRange:
        """Number of few-shot examples to include in prompt.

        Args:
            max_examples: Maximum number of examples (default: 10)

        Returns:
            IntRange [0, max_examples] with default min(3, max_examples)

        Raises:
            ValueError: If ``max_examples`` is less than 1 (the range needs at
                least two values).

        Example:
            >>> few_shot = IntRange.few_shot_count()  # [0, 10]
            >>> few_shot_limited = IntRange.few_shot_count(max_examples=5)  # [0, 5]
        """
        if max_examples < 1:
            raise ValueError(f"max_examples must be at least 1, got {max_examples}")
        return cls(0, max_examples, default=min(3, max_examples), name="few_shot_count")

    @classmethod
    def batch_size(
        cls,
        *,
        min_size: int = 1,
        max_size: int = 64,
        default: int | None = None,
    ) -> IntRange:
        """Batch size for parallel processing.

        Args:
            min_size: Minimum batch size (default: 1)
            max_size: Maximum batch size (default: 64)
            default: Default batch size. When omitted it is 16, clamped into
                ``[min_size, max_size]``. An explicit value outside the range
                raises ``ValueError``.

        Returns:
            IntRange configured for batch processing

        Example:
            >>> batch = IntRange.batch_size()  # [1, 64]
            >>> batch_large = IntRange.batch_size(max_size=128)  # [1, 128]
        """
        if default is None:
            default = max(min_size, min(16, max_size))
        return cls(min_size, max_size, default=default, name="batch_size")


@dataclass(frozen=True, slots=True)
class LogRange(NumericConstraintBuilderMixin, ParameterRange):
    """Log-scale float range for optimization.

    Convenience class for Range(low, high, log=True). Useful for parameters
    that vary over orders of magnitude like learning rates and regularization.

    Args:
        low: Lower bound (must be positive)
        high: Upper bound (must be positive)
        default: Optional default value (populates default_config)
        name: Optional TVAR name (auto-assigned from decorator kwarg if not set)
        unit: Optional unit of measurement
        agent: Optional agent identifier for multi-agent experiments.
            When set, this parameter will be grouped with other parameters
            belonging to the same agent in the UI.

    Example:
        >>> learning_rate = LogRange(1e-5, 1e-1)
        >>> regularization = LogRange(0.001, 10.0)
        >>> # Multi-agent: assign to specific agent
        >>> financial_lr = LogRange(1e-5, 1e-1, agent="financial")

    Raises:
        ValueError: If bounds are not positive or low >= high
    """

    low: float
    high: float
    default: float | None = None
    # TVL fields
    name: str | None = None
    unit: str | None = None
    # Multi-agent support
    agent: str | None = None

    def __post_init__(self) -> None:
        _validate_float_range_args("LogRange", self)
        if self.low <= 0 or self.high <= 0:
            raise ValueError(
                f"LogRange requires positive bounds, got ({self.low}, {self.high})"
            )
        if self.low >= self.high:
            raise ValueError(
                f"LogRange low ({self.low}) must be less than high ({self.high})"
            )
        if self.default is not None and not (self.low <= self.default <= self.high):
            raise ValueError(
                f"default {self.default} is outside range [{self.low}, {self.high}]"
            )

    def to_config_value(self) -> FloatRangeConfigDict:
        """Convert to internal format with log=True."""
        return {
            "type": "float",
            "low": self.low,
            "high": self.high,
            "log": True,
        }

    def get_default(self) -> float | None:
        """Return the default value if set."""
        return self.default

    def to_tuple(self) -> tuple[float, float]:
        """Return as simple (low, high) tuple (loses log information)."""
        return (self.low, self.high)

    # Constraint builder methods (equals, not_equals, gt, gte, lt, lte,
    # in_range, is_in, not_in) are provided by NumericConstraintBuilderMixin


def _require_provider_str(provider: object) -> None:
    """Reject a non-string provider with the same ValueError as an unknown one."""
    if provider is not None and not isinstance(provider, str):
        raise ValueError(
            f"provider must be a string such as 'openai', got {provider!r} "
            f"({type(provider).__name__})"
        )


@dataclass(frozen=True, slots=True)
class Choices[T](CategoricalConstraintBuilderMixin, ParameterRange):
    """Categorical choices for optimization.

    Args:
        values: Sequence of allowed values (list or tuple, NOT str/bytes)
        default: Optional default value (must be in values, populates default_config)
        name: Optional TVAR name (auto-assigned from decorator kwarg if not set)
        unit: Optional unit of measurement (rarely needed for categorical)
        agent: Optional agent identifier for multi-agent experiments.
            When set, this parameter will be grouped with other parameters
            belonging to the same agent in the UI.
        enforce_type: If True (default), validates all values have the same type.
            Set to False to allow mixed types (e.g., [None, "default", 1]).

    Example:
        >>> model = Choices(["gpt-5.6-sol", "gpt-5.6-terra", "claude-haiku-4-5-20251001"])
        >>> use_cache = Choices([True, False], default=True)
        >>> temperature = Choices([0.0, 0.3, 0.7, 1.0])
        >>> # Multi-agent: assign to specific agent
        >>> financial_model = Choices(["gpt-5.6-sol", "gpt-3.5"], agent="financial")

    Raises:
        TypeError: If values is a string or bytes, or if enforce_type=True and
            values contain mixed types
        ValueError: If values is empty or default is not in values
    """

    values: Sequence[T]
    default: T | None = None
    # TVL fields
    name: str | None = None
    unit: str | None = None
    # Multi-agent support
    agent: str | None = None
    # Type enforcement (D-2 fix)
    enforce_type: bool = True

    def __post_init__(self) -> None:
        # Reject str/bytes which are technically sequences but not valid choices
        if isinstance(self.values, (str, bytes)):
            raise TypeError(
                "Choices values must be a list or tuple, not str/bytes. "
                f"Did you mean Choices([{self.values!r}])?"
            )
        if isinstance(self.values, Mapping) or not isinstance(self.values, Iterable):
            raise TypeError(
                "Choices values must be a list or tuple, got "
                f"{type(self.values).__name__}"
            )
        # Convert to tuple for immutability (frozen dataclass)
        object.__setattr__(self, "values", tuple(self.values))
        if not self.values:
            raise ValueError("Choices must have at least one value")
        for value in self.values:
            _require_finite("Choices", "value", value)
        _require_finite("Choices", "default", self.default)
        if self.default is not None and self.default not in self.values:
            raise ValueError(
                f"default {self.default!r} is not in choices {list(self.values)}"
            )
        # Type enforcement: validate all values have the same type
        if self.enforce_type and len(self.values) > 1:
            self._validate_type_consistency()

    def _validate_type_consistency(self) -> None:
        """Validate all values have consistent types.

        Handles special cases:
        - bool and int are treated as distinct types (bool is subclass of int)
        - None values are allowed alongside any type
        - Numbers (int, float) are allowed together
        """
        # Filter out None values for type checking
        non_none_values = [v for v in self.values if v is not None]
        if len(non_none_values) <= 1:
            return  # Single type or all None

        # Get types, treating bool specially (before int check since bool is subclass)
        def _get_type_category(v: object) -> str:
            if isinstance(v, bool):
                return "bool"
            if isinstance(v, int):
                return "int"
            if isinstance(v, float):
                return "float"
            return type(v).__name__

        type_categories = {_get_type_category(v) for v in non_none_values}

        # Allow int and float to coexist (both are numbers)
        numeric_types = {"int", "float"}
        if type_categories <= numeric_types:
            return  # All numeric, OK

        # Check for type consistency
        if len(type_categories) > 1:
            # Get actual types for error message
            types_found = sorted(type_categories)
            raise TypeError(
                f"Choices values must have consistent types. "
                f"Found mixed types: {types_found}. "
                f"Values: {list(self.values)[:5]}{'...' if len(self.values) > 5 else ''}. "
                f"Set enforce_type=False to allow mixed types."
            )

    def to_config_value(self) -> ChoicesConfigValue[T]:
        """Convert to internal list format."""
        return list(self.values)

    def get_default(self) -> T | None:
        """Return the default value if set."""
        return self.default

    def to_list(self) -> list[T]:
        """Return as list for backward compatibility."""
        return list(self.values)

    def __iter__(self) -> Iterator[T]:
        """Allow iteration over choices."""
        return iter(self.values)

    def __len__(self) -> int:
        """Return number of choices."""
        return len(self.values)

    def __contains__(self, item: object) -> bool:
        """Check if item is in choices."""
        return item in self.values

    # Constraint builder methods (equals, not_equals, is_in, not_in)
    # are provided by CategoricalConstraintBuilderMixin

    # =========================================================================
    # Factory Methods - Domain Presets
    # =========================================================================

    @classmethod
    def model(
        cls,
        *,
        provider: str | None = None,
        tier: Literal["fast", "balanced", "quality"] = "balanced",
    ) -> Choices[str]:
        """Pre-configured model selection using provider registry.

        Uses environment variable TRAIGENT_MODELS_{PROVIDER}_{TIER} if set,
        otherwise falls back to sensible defaults.

        Args:
            provider: Provider name (e.g., "openai", "anthropic"). If None,
                     returns models from all providers.
            tier: Performance tier - "fast", "balanced", or "quality"

        Returns:
            Choices instance with model names

        Raises:
            ValueError: If no default exists for the provider/tier (unknown
                providers never fall back to an OpenAI model).

        Example:
            >>> model = Choices.model()  # Default balanced models
            >>> model_fast = Choices.model(provider="openai", tier="fast")
            >>> model_quality = Choices.model(provider="anthropic", tier="quality")
        """
        # Check for environment-based model list
        _require_provider_str(provider)
        if not isinstance(tier, str):
            raise ValueError(
                f"tier must be a string such as 'fast', got {tier!r} "
                f"({type(tier).__name__})"
            )
        env_key = f"TRAIGENT_MODELS_{('DEFAULT' if provider is None else provider).upper()}_{tier.upper()}"
        env_models = os.environ.get(env_key)
        if env_models:
            models = [m.strip() for m in env_models.split(",") if m.strip()]
            if models:
                return Choices(models, name="model")

        # Provider names are case-insensitive; "google" is the canonical name
        # for the registry key "gemini" (#2650).
        provider_key = None if provider is None else provider.lower()
        if provider_key == "google":
            provider_key = "gemini"

        # Fallback defaults
        fallbacks: dict[tuple[str | None, str], list[str]] = {
            ("openai", "fast"): ["gpt-4o-mini"],
            ("openai", "balanced"): ["gpt-4o-mini", "gpt-4o"],
            # o1-preview is retired and 404s on every real call; use the
            # current OpenAI flagship quality model instead (see #1932).
            ("openai", "quality"): ["gpt-4o", "gpt-5.2"],
            ("anthropic", "fast"): ["claude-haiku-4-5-20251001"],
            ("anthropic", "balanced"): ["claude-sonnet-4-6"],
            ("anthropic", "quality"): ["claude-opus-4-8"],
            # gemini-2.0-flash was shut down 2026-06-01 (#2650).
            ("gemini", "fast"): ["gemini-3.5-flash-lite"],
            ("gemini", "balanced"): ["gemini-3.8-flash"],
            ("gemini", "quality"): ["gemini-3.8-flash"],
            (None, "fast"): ["gpt-4o-mini", "claude-haiku-4-5-20251001"],
            (None, "balanced"): ["gpt-4o-mini", "gpt-4o", "claude-sonnet-4-6"],
            (None, "quality"): ["gpt-4o", "claude-opus-4-8"],
        }

        # Never substitute an OpenAI model for an unknown provider or tier
        # (#2650); the caller must choose explicitly. The empty string is not
        # None: only None selects the cross-provider default set.
        fallback_keys = list(fallbacks)
        known_providers = sorted({p for p, _ in fallback_keys if p})
        known_tiers = sorted({t for _, t in fallback_keys})
        if provider_key not in {p for p, _ in fallback_keys}:
            override = (
                f" Set {env_key!r} to provide an explicit model list."
                if provider
                else " Pass provider=None for the cross-provider defaults."
            )
            raise ValueError(
                f"Unknown provider {provider!r}. "
                f"Supported providers: {', '.join(known_providers)} ('google' is "
                f"an alias for 'gemini').{override}"
            )
        models_found = fallbacks.get((provider_key, tier))
        if not models_found:
            raise ValueError(
                f"Unknown tier {tier!r}. Valid tiers: {', '.join(known_tiers)}. "
                f"Set {env_key!r} to provide an explicit model list."
            )

        return Choices(models_found, name="model")

    @classmethod
    def prompting_strategy(cls) -> Choices[str]:
        """Pre-configured prompting strategies.

        Returns:
            Choices with common prompting strategy options

        Example:
            >>> strategy = Choices.prompting_strategy()
        """
        return Choices(
            ["direct", "chain_of_thought", "react", "self_consistency"],
            default="direct",
            name="prompting_strategy",
        )

    @classmethod
    def context_format(cls) -> Choices[str]:
        """Pre-configured context formatting options for RAG.

        Returns:
            Choices with common context format options

        Example:
            >>> fmt = Choices.context_format()
        """
        return Choices(
            ["bullet", "numbered", "xml", "markdown", "json"],
            default="bullet",
            name="context_format",
        )

    @classmethod
    def retriever_type(cls) -> Choices[str]:
        """Pre-configured retriever types for RAG.

        Returns:
            Choices with common retriever type options

        Example:
            >>> retriever = Choices.retriever_type()
        """
        return Choices(
            ["similarity", "mmr", "bm25", "hybrid"],
            default="similarity",
            name="retriever",
        )

    @classmethod
    def embedding_model(
        cls,
        *,
        provider: str | None = None,
    ) -> Choices[str]:
        """Pre-configured embedding model selection.

        Args:
            provider: Provider name (e.g., "openai"). If None,
                     returns models from common providers.

        Returns:
            Choices with embedding model names

        Raises:
            ValueError: If ``provider`` has no built-in embedding models. An
                unknown provider never falls back to OpenAI embedding models
                (#2650).

        Example:
            >>> embedding = Choices.embedding_model()
            >>> embedding_openai = Choices.embedding_model(provider="openai")
        """
        fallbacks: dict[str | None, list[str]] = {
            "openai": [
                "text-embedding-3-small",
                "text-embedding-3-large",
                "text-embedding-ada-002",
            ],
            None: [
                "text-embedding-3-small",
                "text-embedding-3-large",
            ],
        }

        _require_provider_str(provider)
        provider_key = None if provider is None else provider.lower()
        models = fallbacks.get(provider_key)
        if not models:
            known = sorted(k for k in fallbacks if k)
            raise ValueError(
                f"No built-in embedding models for provider {provider!r}. "
                f"Supported providers: {', '.join(known)}. "
                "Pass explicit model names with Choices([...], name='embedding_model')."
            )
        return Choices(models, name="embedding_model")

    @classmethod
    def reranker_model(cls) -> Choices[str]:
        """Pre-configured reranker models for RAG.

        Returns:
            Choices with common reranker model options

        Example:
            >>> reranker = Choices.reranker_model()
        """
        return Choices(
            [
                "none",
                "cohere-rerank-v3",
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
                "llm-rerank",
            ],
            default="none",
            name="reranker",
        )


class TextDocument(Choices[str]):
    """Single trainable text document parameter for skill training.

    ``train_skill`` and friends recognize a text-document parameter by
    ``isinstance(value, TextDocument)`` (see ``optimized_function.py`` and
    ``decorators.py``); there is no separate flag to keep in sync with that.
    """

    def __init__(self, initial_text: str, name: str | None = None) -> None:
        """Create a text-document parameter seeded with its initial text.

        Args:
            initial_text: The single starting document value; it is the only
                choice until training proposes alternatives. It does not set
                ``default``, which stays ``None``.
            name: Optional parameter name.
        """
        super().__init__((initial_text,), name=name)


# =============================================================================
# Utility Functions
# =============================================================================


def is_parameter_range(value: Any) -> bool:
    """Check if a value is a ParameterRange instance.

    Useful for validation code that needs to detect the new range types.
    """
    return isinstance(value, ParameterRange)


def is_float_range_config_dict(
    value: FloatRangeConfigValue,
) -> TypeGuard[FloatRangeConfigDict]:
    """Narrow a float range config value to its dict form."""
    return isinstance(value, dict)


def is_int_range_config_dict(
    value: IntRangeConfigValue,
) -> TypeGuard[IntRangeConfigDict]:
    """Narrow an int range config value to its dict form."""
    return isinstance(value, dict)


def is_parameter_range_config_dict(
    value: ParameterRangeConfigValue,
) -> TypeGuard[FloatRangeConfigDict | IntRangeConfigDict]:
    """Narrow a parameter config value to an advanced numeric dict form."""
    return isinstance(value, dict)


def is_inline_param_definition(value: Any) -> bool:
    """Check if a value looks like an inline parameter definition.

    Recognizes:
    - ParameterRange instances (Range, IntRange, LogRange, Choices)
    - Tuples with exactly 2 numeric elements (legacy range syntax)

    Note: Lists are NOT recognized as inline param definitions to catch typos.
    Users who want inline list syntax should use Choices() instead.

    Args:
        value: The value to check

    Returns:
        True if value appears to be a parameter definition
    """
    if is_parameter_range(value):
        return True
    if isinstance(value, tuple) and len(value) == 2:
        return all(isinstance(v, (int, float)) for v in value)
    # Lists are NOT treated as inline params to catch typos like `objectivs=[...]`
    # Users should use Choices([...]) for categorical parameters
    return False


@overload
def normalize_config_value(value: Range) -> FloatRangeConfigValue: ...


@overload
def normalize_config_value(value: IntRange) -> IntRangeConfigValue: ...


@overload
def normalize_config_value(value: LogRange) -> FloatRangeConfigDict: ...


@overload
def normalize_config_value[T](value: Choices[T]) -> ChoicesConfigValue[T]: ...


@overload
def normalize_config_value(value: tuple[Any, ...]) -> tuple[Any, ...]: ...


@overload
def normalize_config_value[T](value: list[T]) -> list[T]: ...


@overload
def normalize_config_value(value: dict[str, Any]) -> dict[str, Any]: ...


@overload
def normalize_config_value(
    value: ParameterRange | tuple[Any, ...] | list[Any] | dict[str, Any],
) -> ParameterRangeConfigValue | tuple[Any, ...] | list[Any] | dict[str, Any]: ...


def normalize_config_value(
    value: ParameterRange | tuple[Any, ...] | list[Any] | dict[str, Any],
) -> ParameterRangeConfigValue | tuple[Any, ...] | list[Any] | dict[str, Any]:
    """Convert a ParameterRange to its primitive format.

    If value is already a primitive (tuple/list/dict), returns it unchanged.

    Args:
        value: A ParameterRange instance or primitive value

    Returns:
        The primitive configuration format
    """
    if isinstance(value, ParameterRange):
        return value.to_config_value()
    return value  # type: ignore[return-value]


@overload
def normalize_parameter_value(value: Range) -> FloatRangeConfigValue: ...


@overload
def normalize_parameter_value(value: IntRange) -> IntRangeConfigValue: ...


@overload
def normalize_parameter_value(value: LogRange) -> FloatRangeConfigDict: ...


@overload
def normalize_parameter_value[T](value: Choices[T]) -> ChoicesConfigValue[T]: ...


@overload
def normalize_parameter_value(value: tuple[Any, ...]) -> tuple[Any, ...]: ...


@overload
def normalize_parameter_value[T](value: list[T]) -> list[T]: ...


@overload
def normalize_parameter_value(value: dict[str, Any]) -> dict[str, Any]: ...


@overload
def normalize_parameter_value(
    value: ParameterRange | tuple[Any, ...] | list[Any] | dict[str, Any],
) -> ParameterRangeConfigValue | tuple[Any, ...] | list[Any] | dict[str, Any]: ...


def normalize_parameter_value(
    value: ParameterRange | tuple[Any, ...] | list[Any] | dict[str, Any],
) -> ParameterRangeConfigValue | tuple[Any, ...] | list[Any] | dict[str, Any]:
    """Normalize a ParameterRange or primitive configuration value.

    Alias for normalize_config_value to match API naming expectations.
    """
    return normalize_config_value(value)


def _process_param_entry(
    key: str,
    value: Any,
    result: dict[str, Any],
    defaults: dict[str, Any],
) -> ParameterRange | None:
    """Process a single parameter entry, updating result and defaults dicts.

    Args:
        key: The parameter name from the decorator kwarg
        value: The parameter definition (ParameterRange or primitive)
        result: Dict to update with normalized config values
        defaults: Dict to update with default values

    Returns:
        The ParameterRange with name auto-assigned if applicable, None otherwise.
        This allows callers to use the named parameter for constraint building.
    """
    if isinstance(value, ParameterRange):
        # D-1: Auto-assign name from decorator kwarg if not already set
        param = value
        if param.name is None:
            if isinstance(param, TextDocument):
                param = TextDocument(param.values[0], name=key)
            else:
                try:
                    # Copy and set the name without re-running __post_init__:
                    # the range was validated (and warned about) when the user
                    # built it, so replace() would warn a second time.
                    renamed = copy.copy(param)
                    object.__setattr__(renamed, "name", key)
                    param = renamed
                except (TypeError, AttributeError):
                    # Fallback if the copy cannot be renamed (not expected here)
                    logger.debug(
                        f"Could not auto-assign name '{key}' to {type(value).__name__}"
                    )
        result[key] = param.to_config_value()
        default_val = param.get_default()
        if default_val is not None:
            defaults[key] = default_val
        return param
    else:
        result[key] = normalize_config_value(value)
        return None


def normalize_configuration_space(
    config_space: dict[str, Any] | ConfigSpace | None,
    inline_params: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normalize a configuration space and extract defaults.

    Merges inline decorator kwargs with an explicit configuration_space dict,
    normalizing all ParameterRange instances to their primitive formats.

    Precedence: inline_params override config_space entries.

    Args:
        config_space: Explicit configuration_space dict, or a ConfigSpace object
            (may contain Range/Choices)
        inline_params: Inline kwargs from decorator that are param definitions

    Returns:
        Tuple of (normalized_config_space, defaults_dict)
        - normalized_config_space: All values converted to primitives
        - defaults_dict: Extracted default values from Range/Choices
    """
    result: dict[str, Any] = {}
    defaults: dict[str, Any] = {}

    # Start with explicit config_space (lower precedence)
    if config_space:
        normalized_config_space: Mapping[str, Any]
        # Handle ConfigSpace objects by extracting their tvars
        if hasattr(config_space, "tvars") and hasattr(config_space, "constraints"):
            # It's a ConfigSpace object - extract the tvars mapping
            normalized_config_space = config_space.tvars
        elif isinstance(config_space, Mapping):
            normalized_config_space = config_space
        else:
            from traigent.utils.exceptions import ValidationError

            raise ValidationError(
                f"Expected dictionary for configuration_space, got {type(config_space).__name__}"
            )
        for key, value in normalized_config_space.items():
            _process_param_entry(key, value, result, defaults)

    # Add/override with inline parameters (higher precedence)
    if inline_params:
        for key, value in inline_params.items():
            _process_param_entry(key, value, result, defaults)

    return result, defaults


__all__ = [
    "ParameterRange",
    "FloatRangeConfigDict",
    "IntRangeConfigDict",
    "FloatRangeTuple",
    "IntRangeTuple",
    "ChoicesConfigValue",
    "FloatRangeConfigValue",
    "IntRangeConfigValue",
    "ParameterRangeConfigValue",
    "Range",
    "IntRange",
    "LogRange",
    "Choices",
    "TextDocument",
    "is_parameter_range",
    "is_float_range_config_dict",
    "is_int_range_config_dict",
    "is_parameter_range_config_dict",
    "is_inline_param_definition",
    "normalize_config_value",
    "normalize_parameter_value",
    "normalize_configuration_space",
]
