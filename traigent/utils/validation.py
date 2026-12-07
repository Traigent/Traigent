"""Consolidated validation utilities for Traigent SDK.

This module combines the best features from the three existing validation systems:
- validation.py: Simple validation functions
- enhanced_validation.py: User-friendly error messages
- common_validators.py: Structured validation with error codes

The goal is to provide a single, comprehensive validation system that is both
developer-friendly and user-friendly.
"""

# Traceability: CONC-Layer-Infra CONC-Quality-Maintainability CONC-Quality-Reliability FUNC-INVOKERS REQ-INJ-002 SYNC-OptimizationFlow

from __future__ import annotations

import functools
import inspect
import json
import math
import numbers
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from fractions import Fraction
from pathlib import Path
from typing import Any, TypeGuard

from traigent.utils.exceptions import ConfigurationError
from traigent.utils.exceptions import ValidationError as ValidationException
from traigent.utils.logging import get_logger
from traigent.utils.secure_path import safe_open

logger = get_logger(__name__)

# Dataset content validation inspects EVERY row (issue #2022): a sample must
# never be mistakable for a guarantee. Only the number of individually
# *reported* row errors is bounded, so a badly broken file does not produce a
# thousand-line message; the summary error still states the true totals.
MAX_REPORTED_DATASET_ROW_ERRORS = 20

# Shared message for relative dataset paths with no base directory.
_DATASET_BASE_REQUIRED_MSG = "Dataset base directory is required for a relative path"


@dataclass
class ValidationError:
    """Structured validation error with helpful context."""

    field: str
    message: str
    error_code: str = "VALIDATION_ERROR"
    severity: str = "error"  # error, warning, info
    suggestions: list[str] = dataclass_field(default_factory=list)
    context: dict[str, Any] = dataclass_field(default_factory=dict)

    def to_exception(self) -> ValidationException:
        """Convert to exception for backward compatibility."""
        full_message = f"{self.field}: {self.message}"
        if self.suggestions:
            full_message += "\nSuggestions:\n" + "\n".join(
                f"  - {s}" for s in self.suggestions
            )
        return ValidationException(full_message)


@dataclass
class ValidationResult:
    """Result of validation containing errors, warnings, and suggestions."""

    errors: list[ValidationError] = dataclass_field(default_factory=list)
    warnings: list[ValidationError] = dataclass_field(default_factory=list)
    suggestions: list[str] = dataclass_field(default_factory=list)
    metadata: dict[str, Any] = dataclass_field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """Check if validation passed (no errors)."""
        return len(self.errors) == 0

    @property
    def has_warnings(self) -> bool:
        """Check if there are any warnings."""
        return len(self.warnings) > 0

    def add_error(self, field: str, message: str, **kwargs) -> None:
        """Add an error to the result."""
        self.errors.append(
            ValidationError(field=field, message=message, severity="error", **kwargs)
        )

    def add_warning(self, field: str, message: str, **kwargs) -> None:
        """Add a warning to the result."""
        self.warnings.append(
            ValidationError(field=field, message=message, severity="warning", **kwargs)
        )

    def raise_if_invalid(self) -> None:
        """Raise exception if validation failed."""
        if not self.is_valid:
            # Combine all error messages
            error_messages = [f"{e.field}: {e.message}" for e in self.errors]
            full_message = "Validation failed:\n" + "\n".join(error_messages)

            # Add suggestions if any
            all_suggestions = []
            for error in self.errors:
                all_suggestions.extend(error.suggestions)
            if all_suggestions:
                full_message += "\n\nSuggestions:\n" + "\n".join(
                    f"  - {s}" for s in all_suggestions
                )

            raise ValidationException(full_message)

    @staticmethod
    def _format_issue_lines(issues: list[ValidationError]) -> list[str]:
        lines: list[str] = []
        for issue in issues:
            lines.append(f"  • {issue.field}: {issue.message}")
            if issue.suggestions:
                lines.extend(f"    💡 {suggestion}" for suggestion in issue.suggestions)
        return lines

    def get_feedback(self, include_warnings: bool = True) -> str:
        """Get user-friendly feedback message."""
        lines: list[str] = []

        # Add errors
        if self.errors:
            lines.append("❌ Validation Errors:")
            lines.extend(self._format_issue_lines(self.errors))

        # Add warnings
        if include_warnings and self.warnings:
            if lines:
                lines.append("")
            lines.append("⚠️  Warnings:")
            lines.extend(self._format_issue_lines(self.warnings))

        # Add general suggestions
        if self.suggestions:
            if lines:
                lines.append("")
            lines.append("💡 Suggestions:")
            lines.extend(f"  • {suggestion}" for suggestion in self.suggestions)

        # Add success message if valid
        if self.is_valid and not self.warnings:
            lines.append("✅ Validation passed!")

        return "\n".join(lines)


def _non_finite_numbers(values: Any) -> list[Any]:
    """NaN/inf entries among the numeric ``values`` (bool is not numeric here)."""
    return [
        v
        for v in values
        if isinstance(v, numbers.Real)
        and not isinstance(v, bool)
        and not math.isfinite(v)
    ]


def _non_finite_in_definition(definition: Any) -> list[Any]:
    """Non-finite numbers in one config-space definition (tuple/list/dict form)."""
    if isinstance(definition, (tuple, list)):
        return _non_finite_numbers(definition)
    bad: list[Any] = []
    if isinstance(definition, dict):
        for field_name in ("low", "high", "min", "max", "step", "default"):
            bad.extend(_non_finite_numbers([definition.get(field_name)]))
        for field_name in ("values", "choices"):
            seq = definition.get(field_name)
            if isinstance(seq, (tuple, list)):
                bad.extend(_non_finite_numbers(seq))
    return bad


def ensure_finite_config_space(config_space: Any) -> None:
    """Raise ValueError when a raw config space holds NaN/inf (#2822).

    Covers the forms an optimizer receives directly: ``(low, high)`` tuples,
    lists of values, and range/choice dicts (``low``/``high``/``min``/``max``/
    ``step``/``default``/``values``/``choices``). Non-numeric values are ignored.
    """
    if not isinstance(config_space, dict):
        return
    for name, definition in config_space.items():
        bad = _non_finite_in_definition(definition)
        if bad:
            raise ValueError(
                f"Configuration space parameter {name!r} must be finite, got {bad[0]!r}"
            )


def _exact_less(left: Any, right: Any) -> bool:
    """``left < right`` without rounding ints/Fractions/Decimals to float.

    Python compares int/float, int/Fraction and float/Fraction exactly. Types
    that cannot be compared directly (numpy scalars against a Fraction bound,
    Decimal against float) fall back to an exact ``Fraction`` conversion.
    """
    try:
        return bool(left < right)
    except TypeError:
        return Fraction(left) < Fraction(right)


def exceeds_float_range(value: Any) -> bool:
    """True when a finite real number cannot be represented as a float.

    Callers check finiteness first. Huge ints/Decimals/Fractions that overflow
    ``float`` are reported as ``True`` (so they are rejected at validation)
    instead of raising ``OverflowError`` downstream.
    """
    try:
        return math.isinf(float(value))
    except OverflowError:
        return True


# Per-field caps for caller-supplied numbers, in ONE table. A value above its
# cap is rejected with fixed text, so no accepted value can overflow float
# arithmetic (cost preflight, normalisation, wall-clock maths) later on.
NUMERIC_CAPS: dict[str, int | float] = {
    "max_trials": 1_000_000,
    "timeout_seconds": 86_400,
    "cost_limit_usd": 1e9,
    "objective_bound": 1e15,
    "max_total_examples": 10_000_000,
}


def exceeds_cap(value: Any, cap: int | float) -> bool:
    """Exact ``abs(value) > cap`` without rounding the value through float."""
    return _exact_less(cap, value) or _exact_less(value, -cap)


def coerce_capped_real(
    value: Any,
    cap: int | float,
    *,
    type_msg: str,
    finite_msg: str,
    cap_msg: str,
    allow_negative: bool = True,
) -> int | float:
    """Validate a real number against ``cap`` and return a plain Python number.

    Rejects bool, non-reals (str, caller-defined classes), NaN, infinities,
    negatives (when not allowed) and magnitudes above ``cap`` with the fixed
    messages supplied by the caller (never the value, name or type). Ints are
    compared exactly, so a huge int is a clean rejection, never an
    ``OverflowError``. numpy scalars come back as built-in ``int``/``float``
    so they survive JSON serialisation.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(type_msg)
    # ints and Fractions are always finite (math.isfinite overflows on a huge
    # int); only float-like values can be NaN or infinite.
    if not isinstance(value, numbers.Rational) and not math.isfinite(value):
        raise ValueError(finite_msg)
    if not allow_negative and _exact_less(value, 0):
        raise ValueError(finite_msg)
    if exceeds_cap(value, cap):
        raise ValueError(cap_msg)
    if isinstance(value, numbers.Integral):
        return int(value)
    return float(value)


def validate_max_trials_value(value: Any) -> int | None:
    """Reject a ``max_trials`` that is not ``None`` or a positive integer.

    bool (``True`` would silently become a 1-trial run), float/NaN/inf and
    non-numbers are rejected with a message naming ``max_trials``. Values above
    ``NUMERIC_CAPS["max_trials"]`` are rejected. Returns a built-in ``int``.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError("max_trials must be a positive integer")
    if value <= 0:
        raise ValueError("max_trials must be a positive integer")
    if exceeds_cap(value, NUMERIC_CAPS["max_trials"]):
        raise ValueError("max_trials exceeds the maximum supported value")
    return int(value)


def validate_timeout_value(value: Any) -> int | float | None:
    """Reject a ``timeout`` that is not ``None`` or a finite number >= 0.

    NaN would silently disable the wall-clock cap and bool would become a
    1-second limit, so both are rejected with a message naming ``timeout``.
    ``0`` stays valid (it cancels the run before the first trial). Values above
    ``NUMERIC_CAPS["timeout_seconds"]`` are rejected.
    """
    if value is None:
        return None
    return coerce_capped_real(
        value,
        NUMERIC_CAPS["timeout_seconds"],
        type_msg="timeout must be a non-negative number of seconds",
        finite_msg="timeout must be non-negative and finite (seconds)",
        cap_msg="timeout exceeds the maximum supported value",
        allow_negative=False,
    )


def validate_cost_limit_value(value: Any, field_name: str) -> int | float | None:
    """Validate a USD cost limit (``None`` allowed); ``field_name`` is internal."""
    if value is None:
        return None
    try:
        return coerce_capped_real(
            value,
            NUMERIC_CAPS["cost_limit_usd"],
            type_msg=f"constraints.cost.{field_name} must be a finite number",
            finite_msg=f"constraints.cost.{field_name} must be a finite number",
            cap_msg=f"constraints.cost.{field_name} exceeds the maximum supported value",
            allow_negative=False,
        )
    except TypeError as exc:
        # Cost limits have always raised ValueError for every bad input.
        raise ValueError(str(exc)) from None


class Validators:
    """Core validation functions with consistent interface."""

    # ===== Type Validators =====

    @staticmethod
    def validate_type(
        value: Any, expected_type: type, field_name: str
    ) -> ValidationResult:
        """Validate that value is of expected type."""
        result = ValidationResult()

        if not isinstance(value, expected_type):
            result.add_error(
                field_name,
                f"Expected {expected_type.__name__}, got {type(value).__name__}",
                error_code="TYPE_ERROR",
                suggestions=[
                    f"Ensure {field_name} is of type {expected_type.__name__}"
                ],
            )

        return result

    @staticmethod
    def validate_string(
        value: Any,
        field_name: str,
        min_length: int | None = None,
        max_length: int | None = None,
        pattern: str | None = None,
    ) -> ValidationResult:
        """Validate string value with optional constraints."""
        result = ValidationResult()

        # Type check
        if not isinstance(value, str):
            result.add_error(
                field_name,
                f"Expected string, got {type(value).__name__}",
                error_code="TYPE_ERROR",
            )
            return result

        # Length checks
        if min_length is not None and len(value) < min_length:
            result.add_error(
                field_name,
                f"String too short (minimum {min_length} characters)",
                error_code="LENGTH_ERROR",
                suggestions=[f"Provide at least {min_length} characters"],
            )

        if max_length is not None and len(value) > max_length:
            result.add_error(
                field_name,
                f"String too long (maximum {max_length} characters)",
                error_code="LENGTH_ERROR",
                suggestions=[f"Limit to {max_length} characters"],
            )

        # Pattern check
        if pattern and not re.match(pattern, value):
            result.add_error(
                field_name,
                "String does not match required pattern",
                error_code="PATTERN_ERROR",
                suggestions=[f"String should match pattern: {pattern}"],
            )

        return result

    @staticmethod
    def validate_string_non_empty(value: Any, field_name: str) -> ValidationResult:
        """Validate that a string is not empty."""
        return Validators.validate_string(value, field_name, min_length=1)

    @staticmethod
    def validate_choices(
        value: Any, field_name: str, choices: list[Any]
    ) -> ValidationResult:
        """Validate value is in allowed choices."""
        result = ValidationResult()

        if value not in choices:
            result.add_error(
                field_name,
                f"Invalid choice: {value}",
                error_code="INVALID_CHOICE",
                suggestions=[f"Choose from: {', '.join(map(str, choices))}"],
            )

        return result

    # ===== Numeric Validators =====

    @staticmethod
    def validate_number(
        value: Any,
        field_name: str,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> ValidationResult:
        """Validate numeric value with optional range."""
        result = ValidationResult()

        # bool is an int subclass (True would pass as 1) and NaN fails every
        # comparison below, so both must be rejected explicitly.
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            result.add_error(
                field_name,
                "Expected a number",
                error_code="TYPE_ERROR",
            )
            return result

        # ints and Fractions are always finite (and math.isfinite overflows on
        # huge ints); only float-like values can be NaN or infinite.
        finite = isinstance(value, numbers.Rational) or math.isfinite(value)
        if not finite:
            result.add_error(
                field_name,
                "Expected a finite number (not NaN or infinity)",
                error_code="RANGE_ERROR",
                suggestions=["Use a finite number (not NaN or infinity)"],
            )
            return result

        # Without an explicit maximum a value too large for float would overflow
        # later arithmetic; with one, the exact comparison below decides.
        if max_value is None and exceeds_float_range(value):
            result.add_error(
                field_name,
                "Value exceeds the maximum supported value",
                error_code="RANGE_ERROR",
                suggestions=["Use a smaller number"],
            )
            return result

        # Compare exactly: ints/Fractions/Decimals must not be rounded through
        # float (2**53 + 1 would otherwise compare equal to 2**53).
        if min_value is not None and _exact_less(value, min_value):
            result.add_error(
                field_name,
                "Value must be at least the configured minimum",
                error_code="RANGE_ERROR",
                suggestions=["Use a value at or above the configured minimum"],
            )

        if max_value is not None and _exact_less(max_value, value):
            result.add_error(
                field_name,
                "Value must be at most the configured maximum",
                error_code="RANGE_ERROR",
                suggestions=["Use a value at or below the configured maximum"],
            )

        return result

    @staticmethod
    def validate_positive_int(value: Any, field_name: str) -> ValidationResult:
        """Validate positive integer."""
        result = ValidationResult()

        if isinstance(value, bool) or not isinstance(value, int):
            result.add_error(
                field_name,
                "Expected integer",
                error_code="TYPE_ERROR",
            )
            return result

        if value <= 0:
            result.add_error(
                field_name,
                "Value must be positive",
                error_code="RANGE_ERROR",
                suggestions=["Use a positive integer value"],
            )

        return result

    @staticmethod
    def validate_probability(value: Any, field_name: str) -> ValidationResult:
        """Validate probability value (0.0 to 1.0)."""
        result = Validators.validate_number(value, field_name, 0.0, 1.0)
        if result.is_valid:
            result.metadata["is_probability"] = True
        return result

    # ===== Collection Validators =====

    @staticmethod
    def validate_list(
        value: Any,
        field_name: str,
        min_length: int | None = None,
        max_length: int | None = None,
        item_validator: Callable[..., Any] | None = None,
    ) -> ValidationResult:
        """Validate list with optional constraints."""
        result = ValidationResult()

        if not isinstance(value, list):
            result.add_error(
                field_name,
                f"Expected list, got {type(value).__name__}",
                error_code="TYPE_ERROR",
            )
            return result

        # Length checks
        if min_length is not None and len(value) < min_length:
            result.add_error(
                field_name,
                f"List too short (minimum {min_length} items)",
                error_code="LENGTH_ERROR",
            )

        if max_length is not None and len(value) > max_length:
            result.add_error(
                field_name,
                f"List too long (maximum {max_length} items)",
                error_code="LENGTH_ERROR",
            )

        # Validate individual items
        if item_validator:
            for i, item in enumerate(value):
                item_result = item_validator(item, f"{field_name}[{i}]")
                result.errors.extend(item_result.errors)
                result.warnings.extend(item_result.warnings)

        return result

    @staticmethod
    def validate_dict(
        value: Any,
        field_name: str,
        required_keys: set[str] | None = None,
        allowed_keys: set[str] | None = None,
    ) -> ValidationResult:
        """Validate dictionary with key constraints."""
        result = ValidationResult()

        if not isinstance(value, dict):
            result.add_error(
                field_name,
                f"Expected dictionary, got {type(value).__name__}",
                error_code="TYPE_ERROR",
            )
            return result

        # Check required keys
        if required_keys:
            missing = required_keys - set(value.keys())
            if missing:
                result.add_error(
                    field_name,
                    f"Missing required keys: {', '.join(missing)}",
                    error_code="MISSING_KEY",
                    suggestions=[f"Add the missing keys: {', '.join(missing)}"],
                )

        # Check allowed keys
        if allowed_keys:
            extra = set(value.keys()) - allowed_keys
            if extra:
                result.add_warning(
                    field_name,
                    f"Unknown keys will be ignored: {', '.join(extra)}",
                    error_code="UNKNOWN_KEY",
                )

        return result

    # ===== Path and File Validators =====

    @staticmethod
    def validate_path(
        value: Any,
        field_name: str,
        must_exist: bool = False,
        must_be_file: bool = False,
        must_be_dir: bool = False,
        allowed_extensions: list[str] | None = None,
        allowed_base_dirs: list[str | Path] | None = None,
    ) -> ValidationResult:
        """Validate file system path with security checks."""
        result = ValidationResult()

        if not isinstance(value, (str, Path)):
            result.add_error(
                field_name,
                f"Expected path string, got {type(value).__name__}",
                error_code="TYPE_ERROR",
            )
            return result

        try:
            path = Path(value)
            resolved_path = path.resolve()

            allowed_bases = Validators._resolve_allowed_bases(allowed_base_dirs)
            if not any(
                Validators._is_relative_to(resolved_path, base)
                for base in allowed_bases
            ):
                result.add_error(
                    field_name,
                    "Path escapes the allowed directories",
                    error_code="SECURITY_ERROR",
                    suggestions=[
                        "Provide a path located within the project workspace "
                        f"({', '.join(str(b) for b in allowed_bases)})"
                    ],
                )
                return result

            # Security: Check for system directories
            path_str = str(resolved_path)
            if path_str.startswith("/etc") or path_str.startswith("/sys"):
                result.add_error(
                    field_name,
                    "Path targets restricted system directories",
                    error_code="SECURITY_ERROR",
                    suggestions=["Use a path within the project workspace"],
                )
                return result

            # Existence check
            if must_exist and not resolved_path.exists():
                result.add_error(
                    field_name,
                    "Path does not exist",
                    error_code="NOT_FOUND",
                    suggestions=["Check the file path and ensure the file exists"],
                )

            # Type checks
            if must_be_file and resolved_path.exists() and not resolved_path.is_file():
                result.add_error(
                    field_name, "Path is not a file", error_code="WRONG_TYPE"
                )

            if must_be_dir and resolved_path.exists() and not resolved_path.is_dir():
                result.add_error(
                    field_name,
                    "Path is not a directory",
                    error_code="WRONG_TYPE",
                )

            # Extension check
            if (
                allowed_extensions
                and resolved_path.exists()
                and resolved_path.is_file()
                and resolved_path.suffix not in allowed_extensions
            ):
                result.add_error(
                    field_name,
                    f"File extension {resolved_path.suffix} not allowed",
                    error_code="INVALID_EXTENSION",
                    suggestions=[f"Use one of: {', '.join(allowed_extensions)}"],
                )

        except Exception as e:
            result.add_error(
                field_name, f"Invalid path: {str(e)}", error_code="INVALID_PATH"
            )

        return result

    @staticmethod
    def _resolve_allowed_bases(
        allowed_base_dirs: list[str | Path] | None,
    ) -> list[Path]:
        bases: list[Path] = []
        candidates: list[str | Path] = list(allowed_base_dirs or [])

        if not candidates:
            candidates.append(Path.cwd())

        for candidate in candidates:
            try:
                bases.append(Path(candidate).resolve())
            except Exception:
                logger.debug("Failed to resolve allowed base directory %s", candidate)

        if not bases:
            bases.append(Path.cwd().resolve())

        return bases

    @staticmethod
    def _is_relative_to(path: Path, base: Path) -> bool:
        try:
            path.relative_to(base)
            return True
        except ValueError:
            return False

    # ===== Traigent-specific Validators =====

    _VALID_PARAM_TYPES: set[str] = {
        "float",
        "double",
        "loguniform",
        "qloguniform",
        "int",
        "integer",
        "categorical",
        "choice",
        "fixed",
        "constant",
    }

    _NUMERIC_TYPES: set[str] = {
        "float",
        "double",
        "loguniform",
        "qloguniform",
        "int",
        "integer",
    }

    _TYPED_KEYS: set[str] = {
        "type",
        "low",
        "high",
        "min",
        "max",
        "values",
        "choices",
        "value",
        "step",
        "log",
    }

    @staticmethod
    def _validate_list_param(
        result: ValidationResult, param_name: str, param_values: list[Any]
    ) -> None:
        """Validate a list parameter value."""
        if not param_values:
            result.add_error(
                f"configuration_space.{param_name}",
                "Parameter list cannot be empty",
                error_code="EMPTY_LIST",
            )
        elif _non_finite_numbers(param_values):
            result.add_error(
                f"configuration_space.{param_name}",
                "Parameter values must be finite numbers (found NaN or inf)",
                error_code="INVALID_RANGE",
            )
        elif len(param_values) == 1:
            result.add_warning(
                f"configuration_space.{param_name}",
                "Single value in list - no optimization possible",
                suggestions=["Add more values or remove this parameter"],
            )

    @staticmethod
    def _validate_tuple_param(
        result: ValidationResult, param_name: str, param_values: tuple[Any, ...]
    ) -> None:
        """Validate a tuple (range) parameter value."""
        if len(param_values) != 2:
            return
        min_val, max_val = param_values
        if not all(isinstance(v, (int, float)) for v in param_values):
            result.add_error(
                f"configuration_space.{param_name}",
                "Range values must be numeric",
                error_code="INVALID_RANGE",
            )
        elif _non_finite_numbers(param_values):
            result.add_error(
                f"configuration_space.{param_name}",
                f"Range bounds must be finite, got ({min_val}, {max_val})",
                error_code="INVALID_RANGE",
            )
        elif min_val >= max_val:
            result.add_error(
                f"configuration_space.{param_name}",
                f"Invalid range: min ({min_val}) >= max ({max_val})",
                error_code="INVALID_RANGE",
            )

    @staticmethod
    def _validate_numeric_type_param(
        result: ValidationResult,
        param_name: str,
        param_type: str,
        param_values: dict[str, Any],
    ) -> None:
        """Validate a numeric type parameter (float, int, etc.)."""
        low = param_values.get("low", param_values.get("min"))
        high = param_values.get("high", param_values.get("max"))
        if low is None or high is None:
            result.add_error(
                f"configuration_space.{param_name}",
                f"{param_type} parameter requires bounds (low/high or min/max)",
                error_code="MISSING_BOUNDS",
            )
            return
        if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
            result.add_error(
                f"configuration_space.{param_name}",
                "Range bounds must be numeric",
                error_code="INVALID_RANGE",
            )
            return
        if _non_finite_numbers((low, high)):
            result.add_error(
                f"configuration_space.{param_name}",
                f"Range bounds must be finite, got low={low}, high={high}",
                error_code="INVALID_RANGE",
            )
            return
        if low >= high:
            result.add_error(
                f"configuration_space.{param_name}",
                f"Invalid range: low ({low}) >= high ({high})",
                error_code="INVALID_RANGE",
            )
            return

        step = param_values.get("step")
        if step is not None:
            if (
                not isinstance(step, (int, float))
                or isinstance(step, bool)
                or not math.isfinite(step)
                or step <= 0
            ):
                result.add_error(
                    f"configuration_space.{param_name}",
                    f"Step must be a positive number, got {step!r}",
                    error_code="INVALID_RANGE",
                )
            if param_values.get("log"):
                result.add_error(
                    f"configuration_space.{param_name}",
                    "log=True cannot be combined with step",
                    error_code="INVALID_RANGE",
                )
        if param_values.get("log") and low <= 0:
            result.add_error(
                f"configuration_space.{param_name}",
                "log=True requires positive bounds",
                error_code="INVALID_RANGE",
            )

    @staticmethod
    def _validate_categorical_type_param(
        result: ValidationResult, param_name: str, param_values: dict[str, Any]
    ) -> None:
        """Validate a categorical/choice type parameter."""
        choices = param_values.get("choices") or param_values.get("values")
        if not choices:
            result.add_error(
                f"configuration_space.{param_name}",
                "Categorical parameter requires 'choices' or 'values'",
                error_code="INVALID_PARAM_TYPE",
            )
        elif isinstance(choices, (str, bytes)):
            result.add_error(
                f"configuration_space.{param_name}",
                "Categorical choices must be a list or tuple",
                error_code="INVALID_PARAM_TYPE",
            )

    @staticmethod
    def _validate_fixed_type_param(
        result: ValidationResult, param_name: str, param_values: dict[str, Any]
    ) -> None:
        """Validate a fixed/constant type parameter."""
        if "value" not in param_values:
            result.add_error(
                f"configuration_space.{param_name}",
                "Fixed parameters require a 'value'",
                error_code="INVALID_PARAM_TYPE",
            )

    @classmethod
    def _infer_param_type(cls, param_values: dict[str, Any]) -> str:
        """Infer parameter type from param_values dict."""
        param_type = (param_values.get("type") or "").lower()
        if param_type:
            return param_type
        if "choices" in param_values or "values" in param_values:
            return "categorical"
        if {"low", "high", "min", "max"} & param_values.keys():
            return "float"
        return "categorical"

    @classmethod
    def _validate_typed_dict_param(
        cls, result: ValidationResult, param_name: str, param_values: dict[str, Any]
    ) -> None:
        """Validate a typed dictionary parameter."""
        param_type = cls._infer_param_type(param_values)

        if param_type not in cls._VALID_PARAM_TYPES:
            result.add_error(
                f"configuration_space.{param_name}",
                f"Unknown parameter type: {param_type!r}",
                error_code="INVALID_PARAM_TYPE",
                suggestions=[
                    f"Valid types: {', '.join(sorted(cls._VALID_PARAM_TYPES))}"
                ],
            )
            return

        if param_type in cls._NUMERIC_TYPES:
            cls._validate_numeric_type_param(
                result, param_name, param_type, param_values
            )
        elif param_type in {"categorical", "choice"}:
            cls._validate_categorical_type_param(result, param_name, param_values)
        elif param_type in {"fixed", "constant"}:
            cls._validate_fixed_type_param(result, param_name, param_values)

    @classmethod
    def validate_configuration_space(cls, config_space: Any) -> ValidationResult:
        """Validate Traigent configuration space."""
        result = ValidationResult()

        # Type check
        if not isinstance(config_space, dict):
            result.add_error(
                "configuration_space",
                f"Expected dictionary, got {type(config_space).__name__}",
                error_code="TYPE_ERROR",
            )
            return result

        if not config_space:
            result.add_error(
                "configuration_space",
                "Configuration space cannot be empty",
                error_code="EMPTY_CONFIG",
                suggestions=["Add at least one parameter to optimize"],
            )
            return result

        from traigent.api.parameter_ranges import ParameterRange

        # Validate each parameter
        for param_name, param_values in config_space.items():
            if not isinstance(param_name, str):
                result.add_error(
                    f"configuration_space.{param_name}",
                    "Parameter name must be a string",
                    error_code="INVALID_PARAM_NAME",
                )
                continue

            # Convert ParameterRange to config value
            if isinstance(param_values, ParameterRange):
                param_values = param_values.to_config_value()

            cls._validate_single_param(result, param_name, param_values)

        # Add suggestions for common parameters
        if "model" not in config_space:
            result.suggestions.append(
                "Consider adding 'model' parameter for LLM selection"
            )
        if "temperature" not in config_space:
            result.suggestions.append(
                "Consider adding 'temperature' parameter for output randomness"
            )

        return result

    @classmethod
    def _validate_single_param(
        cls, result: ValidationResult, param_name: str, param_values: Any
    ) -> None:
        """Validate a single configuration space parameter."""
        if isinstance(param_values, list):
            cls._validate_list_param(result, param_name, param_values)
        elif isinstance(param_values, tuple) and len(param_values) == 2:
            cls._validate_tuple_param(result, param_name, param_values)
        elif isinstance(param_values, dict):
            cls._validate_dict_param(result, param_name, param_values)
        else:
            result.add_error(
                f"configuration_space.{param_name}",
                "Parameter must be a list of values or a (min, max) tuple",
                error_code="INVALID_PARAM_TYPE",
                suggestions=[
                    "Use a list for categorical values: ['option1', 'option2']",
                    "Use a tuple for numeric ranges: (0.0, 1.0)",
                ],
            )

    @classmethod
    def _validate_dict_param(
        cls, result: ValidationResult, param_name: str, param_values: dict[str, Any]
    ) -> None:
        """Validate a dictionary parameter value."""
        if len(param_values) == 0:
            result.add_error(
                f"configuration_space.{param_name}",
                "Parameter dict cannot be empty",
                error_code="EMPTY_CONFIG",
            )
            return

        # Check if this is a typed parameter definition
        if cls._TYPED_KEYS.intersection(param_values):
            cls._validate_typed_dict_param(result, param_name, param_values)
        # Otherwise accept as nested configuration (no validation needed)

    @staticmethod
    def validate_objectives(objectives: Any) -> ValidationResult:
        """Validate optimization objectives."""
        result = ValidationResult()

        # Type check
        if not isinstance(objectives, list):
            result.add_error(
                "objectives",
                f"Expected list, got {type(objectives).__name__}",
                error_code="TYPE_ERROR",
            )
            return result

        if not objectives:
            result.add_error(
                "objectives",
                "Objectives list cannot be empty",
                error_code="EMPTY_LIST",
                suggestions=[
                    "Add at least one objective like 'accuracy', 'cost', or 'latency'"
                ],
            )
            return result

        # Validate each objective. Custom metric names are allowed: like
        # ObjectiveSchema, no restriction is placed on the name's characters
        # or length, only that it is a string.
        seen: set[str] = set()
        for i, obj in enumerate(objectives):
            if not isinstance(obj, str):
                result.add_error(
                    f"objectives[{i}]",
                    f"Objective must be string, got {type(obj).__name__}",
                    error_code="TYPE_ERROR",
                )
            elif obj in seen:
                result.add_warning(
                    f"objectives[{i}]",
                    f"Duplicate objective '{obj}'",
                )
            else:
                seen.add(obj)

        # Check for conflicting objectives
        if "cost" in objectives and "quality" in objectives:
            result.add_warning(
                "objectives",
                "Optimizing for both 'cost' and 'quality' may lead to trade-offs",
                suggestions=["Consider using multi-objective optimization or weights"],
            )

        return result

    @staticmethod
    def validate_dataset(
        dataset_path: Any,
        *,
        base_dir: str | Path | None = None,
    ) -> ValidationResult:
        """Validate a dataset file or path.

        Relative paths are resolved within ``base_dir`` (or the invoking
        process's current working directory when omitted). Absolute paths keep
        their existing compatibility behavior and are not constrained by that
        relative-path boundary.

        Content validation reads every row of a single dataset file, so the
        result agrees with the runtime loader (``Dataset.from_jsonl``) about
        whether the file is acceptable. ``result.metadata`` reports
        ``dataset_rows_inspected`` and ``dataset_invalid_rows``.
        """
        result = ValidationResult()

        from traigent.evaluators.base import Dataset

        if isinstance(dataset_path, Dataset):
            return result

        if isinstance(dataset_path, list):
            _validate_dataset_list(result, dataset_path, base_dir)
        elif isinstance(dataset_path, (str, Path)):
            _validate_single_dataset(result, dataset_path, base_dir)
        else:
            result.add_error(
                "dataset",
                f"Expected dataset path, inline example list, or Dataset object, got {type(dataset_path).__name__}",
                error_code="TYPE_ERROR",
            )

        return result


# ===== Dataset validation helpers =====

_DATASET_PATH_NUL_MSG = "Dataset path contains a null byte"
_DATASET_BASE_NUL_MSG = "Dataset base directory contains a null byte"
_DATASET_PATH_UNRESOLVED_MSG = "Dataset path cannot be resolved"
_DATASET_BASE_UNRESOLVED_MSG = "Dataset base directory cannot be resolved"


def _contains_nul(value: Any) -> bool:
    """Return True when a path-like value has a NUL byte (checked pre-resolution)."""
    try:
        text = os.fspath(value)
    except TypeError:
        return False
    if isinstance(text, bytes):
        return b"\x00" in text
    return "\x00" in text


def _reject_nul_inputs(
    result: ValidationResult,
    paths: list[Any],
    base_dir: str | Path | None,
) -> bool:
    """Record fixed-text errors for NUL bytes; True when any was found.

    Runs before any Path resolution so platform-specific normalization
    (e.g. Windows ``..`` collapsing) cannot hide the NUL byte.
    """
    found = False
    if any(_contains_nul(p) for p in paths):
        result.add_error("dataset", _DATASET_PATH_NUL_MSG, error_code="SECURITY_ERROR")
        found = True
    if base_dir is not None and _contains_nul(base_dir):
        result.add_error("dataset", _DATASET_BASE_NUL_MSG, error_code="SECURITY_ERROR")
        found = True
    return found


def _resolve_dataset_base(
    result: ValidationResult, base_dir: str | Path | None
) -> Path | None:
    """Resolve the base directory for relative dataset paths.

    Records a ``SECURITY_ERROR`` and returns ``None`` when it cannot be used.
    """
    if base_dir is not None and _contains_nul(base_dir):
        result.add_error("dataset", _DATASET_BASE_NUL_MSG, error_code="SECURITY_ERROR")
        return None
    dataset_base: Path | None = None
    try:
        dataset_base = (
            Path(Path.cwd() if base_dir is None else base_dir)
            .expanduser()
            .resolve(strict=True)
        )
    except (OSError, RuntimeError, ValueError):
        dataset_base = None
    if dataset_base is None:
        result.add_error(
            "dataset",
            _DATASET_BASE_UNRESOLVED_MSG,
            error_code="SECURITY_ERROR",
        )
        return None

    if not dataset_base.is_dir():
        result.add_error(
            "dataset",
            f"Dataset base path is not a directory: {dataset_base}",
            error_code="SECURITY_ERROR",
        )
        return None
    return dataset_base


def _resolve_dataset_path(
    result: ValidationResult, raw_path: Path, dataset_base: Path | None
) -> Path | None:
    if _contains_nul(raw_path):
        result.add_error("dataset", _DATASET_PATH_NUL_MSG, error_code="SECURITY_ERROR")
        return None
    if raw_path.is_absolute():
        candidate = raw_path
    else:
        if dataset_base is None:
            result.add_error(
                "dataset",
                _DATASET_BASE_REQUIRED_MSG,
                error_code="SECURITY_ERROR",
            )
            return None
        candidate = dataset_base / raw_path

    resolved: Path | None = None
    try:
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            # Keep the public validator's established NOT_FOUND result for a
            # missing in-base target while strictly resolving existing paths.
            resolved = candidate.resolve()
    except (OSError, RuntimeError, ValueError):
        resolved = None
    if resolved is None:
        # Fixed text, raised outside the except block: the interpreter's
        # message and exception context can carry the supplied path.
        result.add_error(
            "dataset",
            _DATASET_PATH_UNRESOLVED_MSG,
            error_code="SECURITY_ERROR",
        )
        return None
    return resolved


def _validate_dataset_file(
    result: ValidationResult,
    raw_path: Path,
    dataset_base: Path | None,
    field_name: str,
) -> tuple[Path, ValidationResult] | None:
    """Resolve one dataset path and merge its path-validation findings.

    Returns ``None`` when the path could not be resolved (error already
    recorded), otherwise the resolved path and its path-validation result.
    """
    # Keep the original sequence of is_absolute() calls on the path object:
    # one before resolution, one inside resolution, one after.
    allowed_base: Path | None = None
    if not raw_path.is_absolute():
        if dataset_base is None:
            result.add_error(
                "dataset",
                _DATASET_BASE_REQUIRED_MSG,
                error_code="SECURITY_ERROR",
            )
            return None
        allowed_base = dataset_base
    resolved = _resolve_dataset_path(result, raw_path, dataset_base)
    if resolved is None:
        return None
    if raw_path.is_absolute():
        allowed_base = resolved.parent
    assert allowed_base is not None
    path_result = Validators.validate_path(
        resolved,
        field_name,
        must_exist=True,
        must_be_file=True,
        allowed_extensions=[".json", ".jsonl"],
        allowed_base_dirs=[allowed_base],
    )
    result.errors.extend(path_result.errors)
    result.warnings.extend(path_result.warnings)
    return resolved, path_result


def _validate_inline_examples(result: ValidationResult, examples: list[Any]) -> None:
    from traigent.evaluators.base import load_inline_dataset

    try:
        load_inline_dataset(examples)
    except ValidationException as exc:
        result.add_error(
            "dataset",
            str(exc),
            error_code="INVALID_FORMAT",
        )


def _validate_dataset_list(
    result: ValidationResult,
    dataset_path: list[Any],
    base_dir: str | Path | None,
) -> None:
    from traigent.evaluators.base import EvaluationExample

    if all(isinstance(item, (dict, EvaluationExample)) for item in dataset_path):
        _validate_inline_examples(result, dataset_path)
        return

    if not all(isinstance(item, (str, Path)) for item in dataset_path):
        result.add_error(
            "dataset",
            "Dataset list entries must all be file paths or inline example objects",
            error_code="TYPE_ERROR",
        )
        return

    if _reject_nul_inputs(result, dataset_path, base_dir):
        return

    dataset_base: Path | None = None
    relative_paths = [path for path in dataset_path if not Path(path).is_absolute()]
    if relative_paths:
        dataset_base = _resolve_dataset_base(result, base_dir)
        if dataset_base is None:
            return

    # Multiple datasets
    for i, path in enumerate(dataset_path):
        if (
            _validate_dataset_file(result, Path(path), dataset_base, f"dataset[{i}]")
            is None
        ):
            return


def _validate_single_dataset(
    result: ValidationResult,
    dataset_path: str | Path,
    base_dir: str | Path | None,
) -> None:
    if _reject_nul_inputs(result, [dataset_path], base_dir):
        return

    raw_dataset_path = Path(dataset_path)
    dataset_base: Path | None = None
    if not raw_dataset_path.is_absolute():
        dataset_base = _resolve_dataset_base(result, base_dir)
        if dataset_base is None:
            return

    validated = _validate_dataset_file(
        result, raw_dataset_path, dataset_base, "dataset"
    )
    if validated is None:
        return
    resolved_dataset_path, path_result = validated

    # Try to validate content if path is valid
    if path_result.is_valid:
        _validate_dataset_content(result, resolved_dataset_path)


def _validate_dataset_content(result: ValidationResult, dataset_file: Path) -> None:
    try:
        # Use the RESOLVED absolute path (and its parent as base_dir)
        # so safe_open's containment guard does not re-join a relative
        # path onto its own parent (which doubled nested segments and
        # produced a spurious READ_ERROR for relative dataset paths).
        with safe_open(
            dataset_file,
            dataset_file.parent,
            mode="r",
            encoding="utf-8-sig",
        ) as f:
            if dataset_file.suffix.lower() == ".json":
                row_count, invalid_rows = _scan_json_dataset(result, f)
            else:
                row_count, invalid_rows = _scan_dataset_rows(result, f)

            result.metadata["dataset_rows_inspected"] = row_count
            result.metadata["dataset_invalid_rows"] = invalid_rows

            if invalid_rows > MAX_REPORTED_DATASET_ROW_ERRORS:
                result.add_error(
                    "dataset",
                    f"{invalid_rows} of {row_count} rows are invalid "
                    f"(all rows were inspected; only the first "
                    f"{MAX_REPORTED_DATASET_ROW_ERRORS} are listed above)",
                    error_code="INVALID_FORMAT",
                )

            if row_count == 0:
                result.add_error(
                    "dataset",
                    "Dataset file is empty",
                    error_code="EMPTY_FILE",
                )

    except Exception as e:
        result.add_error(
            "dataset",
            f"Could not read dataset: {str(e)}",
            error_code="READ_ERROR",
        )


def _row_object_problem(data: Any) -> tuple[str, str] | None:
    if not isinstance(data, dict):
        return f"Expected a JSON object, got {type(data).__name__}", "INVALID_FORMAT"
    if "input" not in data and "input_data" not in data:
        return "Missing 'input' or 'input_data' field", "INVALID_FORMAT"
    return None


def _json_row_example_problem(
    item: Any, index: Any, seen_ids: dict[Any, int]
) -> tuple[str, str] | None:
    """Same coercion and id-uniqueness rules as Dataset construction."""
    from traigent.evaluators.base import (
        EvaluationExample,
        _coerce_dataset_example_mapping,
        _example_correlation_key,
    )

    try:
        input_data, expected, meta = _coerce_dataset_example_mapping(
            item, source="dataset", location=f"example {index}"
        )
        key = _example_correlation_key(
            EvaluationExample(input_data, expected, meta), index
        )
        previous = seen_ids.get(key)
        if previous is not None:
            return (
                f"Duplicate example_id (also at example {previous})",
                "INVALID_FORMAT",
            )
        seen_ids[key] = index
    except TypeError:
        return ("example_id must be hashable", "INVALID_FORMAT")
    except Exception as exc:
        return (str(exc), "INVALID_FORMAT")
    return None


def _scan_json_dataset(result: ValidationResult, handle: Any) -> tuple[int, int]:
    """Validate a ``.json`` dataset with the loader's layout rules (#3232).

    ``Dataset.from_jsonl`` parses ``.json`` as one document (array, ``{"examples":
    [...]}`` envelope or a single example object), so the validator must too
    rather than treat each physical line as a JSONL row. One ``json.load`` pass,
    no per-line re-parse.
    """
    # Imported lazily: evaluators.base imports from this package.
    from traigent.evaluators.base import _json_dataset_layout

    try:
        data = json.load(handle)
    except json.JSONDecodeError as exc:
        result.add_error("dataset", f"Invalid JSON: {exc}", error_code="JSON_ERROR")
        return 1, 1
    try:
        iterable, _, _, _ = _json_dataset_layout(data, "dataset")
    except Exception as exc:
        result.add_error("dataset", str(exc), error_code="INVALID_FORMAT")
        return 1, 1

    row_count = 0
    invalid_rows = 0
    seen_ids: dict[Any, int] = {}
    for index, item in iterable:
        row_count += 1
        problem = _row_object_problem(item)
        if problem is None:
            problem = _json_row_example_problem(item, index, seen_ids)
        if problem is None:
            continue
        invalid_rows += 1
        if invalid_rows <= MAX_REPORTED_DATASET_ROW_ERRORS:
            message, error_code = problem
            result.add_error(f"dataset:example{index}", message, error_code=error_code)
    return row_count, invalid_rows


def _dataset_row_problem(text: str) -> tuple[str, str] | None:
    """Return ``(message, error_code)`` for an invalid row, else ``None``."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        # ``exc.msg`` is the parser's fixed reason text; the row's content is
        # customer data and is never echoed.
        return f"Invalid JSON: {exc.msg} (column {exc.colno})", "JSON_ERROR"

    if not isinstance(data, dict):
        return f"Expected a JSON object, got {type(data).__name__}", "INVALID_FORMAT"

    if "input" not in data and "input_data" not in data:
        return "Missing 'input' or 'input_data' field", "INVALID_FORMAT"
    return None


def _scan_dataset_rows(result: ValidationResult, lines: Any) -> tuple[int, int]:
    """Inspect every row; list at most the first N row errors.

    Returns ``(row_count, invalid_rows)``.
    """
    row_count = 0
    invalid_rows = 0
    for line_num, line in enumerate(lines, 1):
        text = line.strip()
        if not text:
            # Blank lines are skipped by Dataset.from_jsonl;
            # validation must agree with the runtime loader.
            continue
        row_count += 1

        problem = _dataset_row_problem(text)
        if problem is None:
            continue
        invalid_rows += 1
        if invalid_rows <= MAX_REPORTED_DATASET_ROW_ERRORS:
            message, error_code = problem
            result.add_error(
                f"dataset:line{line_num}",
                message,
                error_code=error_code,
            )
    return row_count, invalid_rows


# ===== Metric Validation Functions =====


def validate_numeric_metric(
    value: Any,
    field_name: str,
    trial_id: str | None = None,
    example_id: str | None = None,
) -> float:
    """Validate and convert metric to float with strict checks.

    This function NEVER returns a default value (like 0.0) on failure.
    Instead, it raises MetricExtractionError to prevent silent data corruption
    that could invalidate optimization results.

    Args:
        value: The value to validate and convert
        field_name: Name of the metric field
        trial_id: Optional trial identifier for error context
        example_id: Optional example identifier for error context

    Returns:
        The validated value as a float

    Raises:
        MetricExtractionError: If value is None, NaN, Inf, or cannot be converted

    Example:
        >>> validate_numeric_metric(0.95, "accuracy")
        0.95
        >>> validate_numeric_metric("0.95", "accuracy")
        0.95
        >>> validate_numeric_metric(None, "accuracy")
        MetricExtractionError: Metric 'accuracy' is None
        >>> validate_numeric_metric(float('nan'), "accuracy")
        MetricExtractionError: Metric 'accuracy' is NaN or Inf
        >>> validate_numeric_metric("invalid", "accuracy")
        MetricExtractionError: Cannot convert metric 'accuracy' to numeric
    """
    import math

    from traigent.utils.exceptions import MetricExtractionError

    if value is None:
        raise MetricExtractionError(
            f"Metric '{field_name}' is None",
            field=field_name,
            value=value,
            trial_id=trial_id,
            example_id=example_id,
        )

    if isinstance(value, (int, float)):
        if math.isnan(value) or math.isinf(value):
            raise MetricExtractionError(
                f"Metric '{field_name}' is NaN or Inf",
                field=field_name,
                value=value,
                trial_id=trial_id,
                example_id=example_id,
            )
        return float(value)

    try:
        converted = float(value)
        if math.isnan(converted) or math.isinf(converted):
            raise ValueError("Converted to NaN or Inf")
        return converted
    except (TypeError, ValueError) as e:
        raise MetricExtractionError(
            f"Cannot convert metric '{field_name}' to numeric: {value!r}",
            field=field_name,
            value=value,
            trial_id=trial_id,
            example_id=example_id,
            original_error=e,
        ) from e


# ===== Convenience Functions (Backward Compatibility) =====


def _type_name(value: Any) -> str:
    return type(value).__name__


def _raise_default_config_domain_error(
    param_name: str,
    value: Any,
    detail: str,
) -> None:
    raise ConfigurationError(
        f"default_config[{param_name!r}] value {value!r} "
        f"(type {_type_name(value)}) {detail}"
    )


def _strict_choice_match(value: Any, choices: list[Any] | tuple[Any, ...]) -> bool:
    return any(type(value) is type(choice) and value == choice for choice in choices)


def _validate_default_choice(
    param_name: str,
    value: Any,
    choices: list[Any] | tuple[Any, ...],
) -> None:
    if _strict_choice_match(value, choices):
        return

    for choice in choices:
        if value == choice:
            _raise_default_config_domain_error(
                param_name,
                value,
                f"matches configuration_space[{param_name!r}] choice {choice!r} "
                f"but does not match declared type {_type_name(choice)}",
            )

    _warn_default_outside_space(param_name, value, "the choices")


def _warn_default_outside_space(param_name: str, value: Any, domain: str) -> None:
    """Warn that a default_config value lies outside its search space (#1797).

    Allowed on purpose (a baseline may sit outside the tuned set), but the
    default runs as trial 1, so the run reports a config not in the space.
    Content-free by design: the value can be customer content (e.g. a prompt),
    so only the parameter name, the value's type and the domain are logged.
    """
    logger.warning(
        "default_config[%r] (type %s) is outside %s of configuration_space[%r]; "
        "it will run as trial 1 and the reported configs will include a "
        "value that is not in the search space.",
        param_name,
        _type_name(value),
        domain,
        param_name,
    )


def _numeric_bounds_domain(
    param_name: str,
    value: Any,
    low: Any,
    high: Any,
    *,
    integer: bool = False,
    step: Any = None,
) -> None:
    def _is_num(x: Any) -> TypeGuard[int | float]:
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    if not (_is_num(low) and _is_num(high)):
        return
    domain = f"the numeric range [{low}, {high}]"
    if not _is_num(value) or not low <= value <= high:
        _warn_default_outside_space(param_name, value, domain)
        return
    if integer and value != int(value):
        _warn_default_outside_space(
            param_name, value, f"the integer values of {domain}"
        )
        return
    if _is_num(step) and step > 0 and value != high:
        intervals = (value - low) / step
        tolerance = 1e-9 * max(1.0, abs(intervals))
        if abs(intervals - round(intervals)) > tolerance:
            _warn_default_outside_space(
                param_name, value, f"the step-{step} grid of {domain}"
            )


def _validate_default_dict_domain(
    param_name: str,
    value: Any,
    param_values: dict[str, Any],
) -> None:
    """Check a default against a dict-style domain (choices or numeric bounds)."""
    param_type = Validators._infer_param_type(param_values)
    if param_type in {"categorical", "choice"}:
        choices = param_values.get("choices") or param_values.get("values")
        if isinstance(choices, (list, tuple)):
            _validate_default_choice(param_name, value, choices)
        return

    if param_type in Validators._NUMERIC_TYPES:
        low = param_values.get("low", param_values.get("min"))
        high = param_values.get("high", param_values.get("max"))
        _numeric_bounds_domain(
            param_name,
            value,
            low,
            high,
            integer=param_type in {"int", "integer"},
            step=None if param_values.get("log") else param_values.get("step"),
        )


def _validate_default_config_value(
    param_name: str,
    value: Any,
    param_values: Any,
) -> None:
    from traigent.api.parameter_ranges import ParameterRange

    if isinstance(param_values, ParameterRange):
        param_values = param_values.to_config_value()

    if isinstance(param_values, list):
        _validate_default_choice(param_name, value, param_values)
        return

    if isinstance(param_values, tuple) and len(param_values) == 2:
        _numeric_bounds_domain(param_name, value, *param_values)
        return

    if isinstance(param_values, dict):
        _validate_default_dict_domain(param_name, value, param_values)


def _validate_default_config_against_config_space(
    config_space: dict[str, Any],
    default_config: dict[str, Any] | None,
) -> None:
    if not isinstance(default_config, dict):
        return

    for param_name, value in default_config.items():
        if param_name not in config_space:
            continue
        _validate_default_config_value(param_name, value, config_space[param_name])


def validate_config_space(
    config_space: dict[str, Any],
    default_config: dict[str, Any] | None = None,
) -> None:
    """Validate configuration space (raises exception on error)."""
    result = Validators.validate_configuration_space(config_space)
    result.raise_if_invalid()
    _validate_default_config_against_config_space(config_space, default_config)


def validate_objectives(objectives: list[str]) -> None:
    """Validate objectives list (raises exception on error)."""
    result = Validators.validate_objectives(objectives)
    result.raise_if_invalid()


def validate_dataset_path(dataset_path: str | list[str]) -> None:
    """Validate dataset path (raises exception on error)."""
    result = Validators.validate_dataset(dataset_path)
    result.raise_if_invalid()


def validate_positive_int(value: int, name: str) -> None:
    """Validate positive integer (raises exception on error)."""
    result = Validators.validate_positive_int(value, name)
    result.raise_if_invalid()


def validate_probability(value: float, name: str) -> None:
    """Validate probability value (raises exception on error)."""
    result = Validators.validate_probability(value, name)
    result.raise_if_invalid()


def _raise_api_value_error(result: ValidationResult) -> None:
    """Raise the ValueError that API functions expect for a failed result."""
    if not result.errors:
        raise ValueError("Validation failed")
    msg = result.errors[0].message
    if "positive" in msg.lower():
        raise ValueError("Must be positive") from None
    if "invalid choice" in msg.lower():
        raise ValueError("Must be one of")
    if "expected dict" in msg.lower():
        raise ValueError(f"Expected dict, got {msg.split('got ')[-1]}")
    raise ValueError(msg)


def validate_or_raise(result: ValidationResult) -> None:
    """Raise exception if validation failed (common_validators compatibility)."""
    if result.is_valid:
        return
    # Check if we need ValueError for backward compatibility (API functions)
    import inspect

    frame = inspect.currentframe()
    if (
        frame
        and frame.f_back
        and frame.f_back.f_code.co_filename.endswith("api/functions.py")
    ):
        # API functions expect ValueError for backward compatibility
        _raise_api_value_error(result)
    else:
        # Normal case - use ValidationError
        result.raise_if_invalid()


# ===== High-Level Validators =====


class OptimizationValidator:
    """Comprehensive validator for optimization configurations."""

    @classmethod
    def validate_optimization_config(
        cls,
        config_space: dict[str, Any],
        objectives: list[str],
        dataset: str | list[str] | None = None,
        strategy: str | None = None,
    ) -> ValidationResult:
        """Validate optimization configuration (class method for backward compatibility).

        ``strategy`` carries the config file's ``"algorithm"`` value on the
        ``traigent validate-config`` route. It is otherwise unused, which meant
        a config naming a retired strategy preset was reported as valid and
        only failed at run time as an unknown optimizer. The retired names are
        refused here by name; no other algorithm-name checking is performed,
        because none exists on this route to build on.
        """
        validator = cls()
        result = validator.validate(
            config_space=config_space, objectives=objectives, dataset=dataset
        )

        from traigent.core.optimized_function import (
            _REMOVED_STRATEGY_PRESETS,
            _removed_strategy_preset_message,
        )

        if isinstance(strategy, str) and strategy in _REMOVED_STRATEGY_PRESETS:
            result.add_error(
                "algorithm",
                _removed_strategy_preset_message(strategy, "algorithm"),
            )
        return result

    def validate(
        self,
        config_space: dict[str, Any] | None = None,
        objectives: list[str] | None = None,
        dataset: str | list[str] | None = None,
        constraints: list[Callable[..., Any]] | None = None,
    ) -> ValidationResult:
        """Validate complete optimization setup."""
        result = ValidationResult()

        # Validate configuration space
        if config_space is not None:
            config_result = Validators.validate_configuration_space(config_space)
            result.errors.extend(config_result.errors)
            result.warnings.extend(config_result.warnings)
            result.suggestions.extend(config_result.suggestions)

        # Validate objectives
        if objectives is not None:
            obj_result = Validators.validate_objectives(objectives)
            result.errors.extend(obj_result.errors)
            result.warnings.extend(obj_result.warnings)
            result.suggestions.extend(obj_result.suggestions)

        # Validate dataset
        if dataset is not None:
            dataset_result = Validators.validate_dataset(dataset)
            result.errors.extend(dataset_result.errors)
            result.warnings.extend(dataset_result.warnings)

        # Validate constraints
        if constraints is not None:
            if not isinstance(constraints, list):
                result.add_error(
                    "constraints",
                    "Constraints must be a list of functions",
                    error_code="TYPE_ERROR",
                )
            else:
                for i, constraint in enumerate(constraints):
                    if not callable(constraint):
                        result.add_error(
                            f"constraints[{i}]",
                            "Constraint must be callable",
                            error_code="TYPE_ERROR",
                        )

        return result


def validate_and_suggest(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator to validate optimization parameters with helpful suggestions.

    The wrapper keeps the wrapped function's name, docstring and signature, and
    stays a coroutine function when the wrapped one is.
    """

    def _check(kwargs: dict[str, Any]) -> None:
        # Extract parameters
        config_space = kwargs.get("configuration_space")
        objectives = kwargs.get("objectives")
        dataset = kwargs.get("eval_dataset")

        # Validate
        validator = OptimizationValidator()
        result = validator.validate(
            config_space=config_space, objectives=objectives, dataset=dataset
        )

        # Show feedback if invalid
        if not result.is_valid:
            logger.error(result.get_feedback())
            result.raise_if_invalid()

        # Show warnings if any
        if result.has_warnings:
            logger.warning(result.get_feedback(include_warnings=True))

    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            _check(kwargs)
            return await func(*args, **kwargs)

        return async_wrapper

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        _check(kwargs)
        return func(*args, **kwargs)

    return wrapper


# Export commonly used names for backward compatibility
CoreValidators = Validators
ConfigurationValidator = OptimizationValidator
DatasetValidator = OptimizationValidator  # They share the same validation logic
