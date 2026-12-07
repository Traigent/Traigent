"""Objective definitions and validation for multi-objective optimization.

This module provides data structures and validation for objectives with
explicit orientation (maximize/minimize), weight normalization, and
banded objectives (TVL 0.9 support).

Concept: CONC-TVLSpec
Implements: FUNC-TVLSPEC
Sync: SYNC-OptimizationFlow
"""

from __future__ import annotations

import json
import logging
import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

from traigent.core.objective_directions import (
    CANONICAL_OBJECTIVE_ORIENTATIONS,
    resolve_objective_orientation,
)
from traigent.utils.validation import NUMERIC_CAPS, coerce_capped_real

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from traigent.tvl.models import BandTarget

# In a multi-objective schema, no single objective may exceed this fraction
# of the total normalized weight. 0.99 means the smallest objective must
# contribute at least ~1%; ratios beyond 99:1 are rejected as degenerate.
MAX_SINGLE_OBJECTIVE_WEIGHT = 0.99


class AggregationMode(Enum):
    """Aggregation mode for combining multiple objective scores.

    Different modes provide different trade-off characteristics:
    - WEIGHTED_SUM: Simple weighted sum (default). Linear trade-offs.
    - HARMONIC: Harmonic mean of weighted scores. Penalizes extreme imbalances.
    - CHEBYSHEV: Minimax approach. Optimizes worst-case objective performance.
    """

    WEIGHTED_SUM = "sum"
    HARMONIC = "harmonic"
    CHEBYSHEV = "chebyshev"


def _check_dict_bounds(raw_bounds: Any, path: str) -> None:
    # Only an absent/None bound means "no bounds"; False, 0, "" and [] are
    # malformed, not silently dropped.
    if raw_bounds is not None and (
        not isinstance(raw_bounds, (list, tuple))
        or len(raw_bounds) != 2
        or any(
            isinstance(b, bool) or not isinstance(b, (int, float)) for b in raw_bounds
        )
    ):
        raise ValueError(f"{path}.bounds must be a [low, high] pair of numbers")


def _check_explicit_bound(bound: Any, field_name: str) -> Any:
    """Reject a caller-supplied normalization bound that is not a usable number.

    Fixed messages: the rejected value is never echoed. Returns a built-in
    ``int``/``float`` (numpy scalars are converted so they survive JSON), or
    ``None`` when ``bound`` is ``None``.
    """
    if bound is None:
        return None
    return coerce_capped_real(
        bound,
        NUMERIC_CAPS["objective_bound"],
        type_msg=f"{field_name} must be a real number",
        finite_msg=f"{field_name} must be finite",
        cap_msg=f"{field_name} exceeds the maximum supported value",
    )


def _check_dict_orientation_and_weight(data: dict[str, Any], path: str) -> None:
    orientation = data.get("orientation")
    if orientation is not None and orientation not in (
        "maximize",
        "minimize",
        "band",
    ):
        raise ValueError(f"{path}.orientation must be 'maximize', 'minimize' or 'band'")
    weight = data.get("weight")
    if weight is not None and (
        isinstance(weight, bool) or not isinstance(weight, (int, float))
    ):
        raise ValueError(f"{path}.weight must be a number")


def _check_dict_band(band: Any, path: str) -> None:
    if band is not None and not isinstance(band, dict):
        raise ValueError(f"{path}.band must be a mapping")
    if isinstance(band, dict) and "alpha" in band:
        alpha = band["alpha"]
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise ValueError(f"{path}.band.alpha must be a number")


@dataclass
class ObjectiveDefinition:
    """Definition of a single optimization objective.

    Supports both standard objectives (maximize/minimize) and banded objectives
    (TVL 0.9) where the goal is to fall within a target band.

    Attributes:
        name: Name of the objective (e.g., "accuracy", "cost")
        orientation: Whether to maximize or minimize this objective.
            For banded objectives, this is set to "band".
        weight: Positive weight for this objective
        normalization: Normalization strategy (default: "min_max")
        bounds: Optional bounds for the objective values
        unit: Optional unit of measurement (e.g., "USD", "percentage")
        band: Optional band target for banded objectives (TVL 0.9).
            When set, orientation should be "band".
        band_test: Statistical test for banded objectives ("TOST").
        band_alpha: Significance level for banded objective test.
    """

    name: str
    orientation: Literal["maximize", "minimize", "band"]
    weight: float
    normalization: str = "min_max"
    bounds: tuple[float, float] | None = None
    unit: str | None = None
    # Banded objective fields (TVL 0.9)
    band: BandTarget | None = None
    band_test: Literal["TOST"] = "TOST"
    band_alpha: float = 0.05

    def __post_init__(self) -> None:
        """Validate objective definition after initialization."""
        self._validate_field_types()
        self._validate_weight_and_orientation()
        self._validate_band_configuration()
        self._validate_bounds()
        self._validate_normalization()

        # Validate band_alpha
        if not 0 < self.band_alpha < 1:
            raise ValueError(f"band_alpha must be in (0, 1), got {self.band_alpha}")
        object.__setattr__(self, "_bounds_ready", True)

    def _validate_field_types(self) -> None:
        # Type checks first: fixed messages that name the field and never echo
        # the supplied value (#3196).
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)):
            raise TypeError("weight must be a real number (not bool or str)")
        if self.bounds is not None:
            if not isinstance(self.bounds, (tuple, list)):
                raise ValueError("bounds must be a (min, max) pair of numbers")
            if len(self.bounds) == 2 and any(
                isinstance(b, bool) or not isinstance(b, numbers.Real)
                for b in self.bounds
            ):
                raise TypeError("bounds must contain only real numbers (no None/str)")

    def _validate_weight_and_orientation(self) -> None:
        # Validate weight
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError(
                f"Weight must be a finite positive number, "
                f"got {self.weight} for objective '{self.name}'"
            )

        # Validate orientation
        if self.orientation not in ["maximize", "minimize", "band"]:
            raise ValueError(
                f"Orientation must be 'maximize', 'minimize', or 'band', "
                f"got '{self.orientation}' for objective '{self.name}'"
            )

    def _validate_band_configuration(self) -> None:
        # Validate banded objective configuration
        if self.orientation == "band":
            if self.band is None:
                raise ValueError(
                    f"Banded objective '{self.name}' requires a band target"
                )
        elif self.band is not None:
            # If band is provided but orientation is not "band", auto-set it
            object.__setattr__(self, "orientation", "band")

    def _validate_bounds(self) -> None:
        # Validate bounds if provided
        if self.bounds is not None:
            object.__setattr__(self, "bounds", self._checked_bounds(self.bounds))

    @staticmethod
    def _checked_bounds(bounds: Any) -> tuple[Any, Any]:
        """Full bounds validation; returns a tuple of built-in numbers.

        Used by ``__post_init__`` and by every later assignment to ``bounds``.
        """
        if not isinstance(bounds, (tuple, list)):
            raise ValueError("bounds must be a (min, max) pair of numbers")
        if len(bounds) != 2:
            raise ValueError("Bounds must be a tuple of (min, max)")
        if any(isinstance(b, bool) or not isinstance(b, numbers.Real) for b in bounds):
            raise TypeError("bounds must contain only real numbers (no None/str)")
        checked = tuple(
            coerce_capped_real(
                bound,
                NUMERIC_CAPS["objective_bound"],
                type_msg="bounds must contain only real numbers (no None/str)",
                finite_msg="Bounds must be finite numbers",
                cap_msg="Bounds exceed the maximum supported value",
            )
            for bound in bounds
        )
        if not checked[0] < checked[1]:
            raise ValueError("Invalid bounds: min must be less than max")
        return (checked[0], checked[1])

    def __setattr__(self, name: str, value: Any) -> None:
        # Assignment after construction goes through the same checks as the
        # constructor; ``_bounds_ready`` is set once ``__post_init__`` finished.
        if (
            name == "bounds"
            and self.__dict__.get("_bounds_ready")
            and value is not None
        ):
            value = self._checked_bounds(value)
        object.__setattr__(self, name, value)

    def _validate_normalization(self) -> None:
        # Validate normalization — only "min_max" is implemented.
        # "z_score" and "robust" are reserved and will be supported in a future
        # version; accepting them silently would produce incorrect results.
        if self.normalization in ("z_score", "robust"):
            raise NotImplementedError(
                f"normalization='{self.normalization}' is not implemented; "
                f"only 'min_max' is available in this version. "
                f"Remove the normalization argument or set normalization='min_max'."
            )
        if self.normalization != "min_max":
            raise ValueError(
                f"normalization='{self.normalization}' is not a recognised strategy "
                f"for objective '{self.name}'. Only 'min_max' is supported."
            )

    @property
    def is_banded(self) -> bool:
        """Check if this is a banded objective."""
        return self.band is not None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        result: dict[str, Any] = {
            "name": self.name,
            "orientation": self.orientation,
            "weight": self.weight,
            "normalization": self.normalization,
            "bounds": list(self.bounds) if self.bounds else None,
            "unit": self.unit,
        }

        # Add banded objective fields if present.
        #
        # The wire shape is the canonical BandTarget: {target: [lower, upper], test, alpha}
        # and nothing else -- objective_definition_schema.json declares
        # additionalProperties: false on it. center/tol is an SDK INPUT convenience, not a
        # second wire format, so it is translated here rather than forwarded.
        #
        # The translation itself already happened: BandTarget.__post_init__ sets
        # low = center - tol and high = center + tol at construction, so low/high are always
        # populated by the time we serialize. Emitting center/tol as well -- which this used
        # to do whenever the caller supplied them -- produced a payload that FAILS schema
        # validation, while the identical band expressed as low/high passed (#304).
        if self.band is not None:
            band_dict: dict[str, Any] = {}
            if self.band.low is not None and self.band.high is not None:
                band_dict["target"] = [self.band.low, self.band.high]
            band_dict["test"] = self.band_test
            band_dict["alpha"] = self.band_alpha
            result["band"] = band_dict

        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObjectiveDefinition:
        """Create from dictionary representation.

        Raises:
            ValueError: A fixed message naming the missing or mistyped key.
                Supplied values are never echoed.
        """
        return cls._from_dict_checked(data, "objective")

    @classmethod
    def _from_dict_checked(cls, data: Any, path: str) -> ObjectiveDefinition:
        if not isinstance(data, dict):
            raise ValueError(f"{path} must be a mapping")
        if "name" not in data:
            raise ValueError(f"{path}.name is required")
        name = data["name"]
        if not isinstance(name, str) or not name:
            raise ValueError(f"{path}.name must be a non-empty string")
        _check_dict_bounds(data.get("bounds"), path)
        _check_dict_orientation_and_weight(data, path)
        _check_dict_band(data.get("band"), path)
        try:
            return cls._from_dict_unchecked(data)
        except (KeyError, TypeError, AttributeError):
            raise ValueError(f"{path} is malformed") from None

    @classmethod
    def _from_dict_unchecked(cls, data: dict[str, Any]) -> ObjectiveDefinition:
        bounds = tuple(data["bounds"]) if data.get("bounds") is not None else None

        # Handle banded objective
        band = None
        band_test: Literal["TOST"] = "TOST"
        band_alpha = 0.05

        if "band" in data:
            # Import here to avoid circular imports
            from traigent.tvl.models import BandTarget

            band_data = data["band"]
            if isinstance(band_data, dict):
                band = BandTarget.from_dict(band_data.get("target", band_data))
                band_test = band_data.get("test", "TOST")
                band_alpha = float(band_data.get("alpha", 0.05))

        # A target band is non-directional. Scalar objectives must either carry
        # an explicit direction or use an exact SDK-owned metric default.
        orientation: Literal["maximize", "minimize", "band"] = (
            "band"
            if band is not None
            else resolve_objective_orientation(
                str(data["name"]), data.get("orientation")
            )
        )

        return cls(
            name=data["name"],
            orientation=orientation,
            weight=float(data["weight"]) if data.get("weight") is not None else 1.0,
            normalization=data.get("normalization", "min_max"),
            bounds=bounds,
            unit=data.get("unit"),
            band=band,
            band_test=band_test,
            band_alpha=band_alpha,
        )


def _normalize_band_value(
    obj: ObjectiveDefinition, objective_name: str, value: float
) -> float:
    if obj.band is None or obj.band.low is None or obj.band.high is None:
        raise ValueError("Banded objective requires a complete target band")
    low = _check_explicit_bound(obj.band.low, "band low")
    high = _check_explicit_bound(obj.band.high, "band high")
    if low <= value <= high:
        return 1.0
    distance = float(min(abs(value - low), abs(value - high)))
    return 1.0 / (1.0 + distance)


@dataclass
class ObjectiveSchema:
    """Complete schema for multi-objective optimization.

    Behavior is governed by TraigentSchema's
    ``optimization/multi_objective_semantics_schema.json`` meta-contract
    (zero-span fallback 0.5, zero-span epsilon 1e-9, sum-to-one weight
    rescaling, dominance-guard cap 0.99 with sdk-only validation scope).
    Those constants are not wire-format fields; this class hard-codes them.

    Attributes:
        objectives: List of objective definitions
        weights_sum: Sum of all objective weights
        weights_normalized: Normalized weights (sum to 1.0)
        schema_version: Version of the objective schema
    """

    objectives: list[ObjectiveDefinition]
    weights_sum: float
    weights_normalized: dict[str, float]
    schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        """Validate schema after initialization."""
        if not self.objectives:
            raise ValueError("At least one objective must be defined")

        # Check for duplicate objective names
        names = [obj.name for obj in self.objectives]
        if len(names) != len(set(names)):
            duplicates = [n for n in names if names.count(n) > 1]
            raise ValueError(f"Duplicate objective names found: {set(duplicates)}")

        # Validate weights_sum matches actual sum
        actual_sum = math.fsum(obj.weight for obj in self.objectives)
        if abs(self.weights_sum - actual_sum) > 1e-10:
            raise ValueError(
                f"weights_sum ({self.weights_sum}) doesn't match "
                f"actual sum of weights ({actual_sum})"
            )

        # Validate normalized weights
        if self.weights_sum > 0:
            for obj in self.objectives:
                expected_normalized = obj.weight / self.weights_sum
                actual_normalized = self.weights_normalized.get(obj.name, 0)
                if abs(expected_normalized - actual_normalized) > 1e-10:
                    raise ValueError(
                        f"Normalized weight for '{obj.name}' is incorrect. "
                        f"Expected {expected_normalized}, got {actual_normalized}"
                    )

        # Multi-objective dominance guard: no single objective may dominate
        if len(self.objectives) > 1:
            for obj in self.objectives:
                nw = self.weights_normalized.get(obj.name, 0)
                if nw > MAX_SINGLE_OBJECTIVE_WEIGHT:
                    raise ValueError(
                        f"In a multi-objective schema, no single objective "
                        f"can exceed {MAX_SINGLE_OBJECTIVE_WEIGHT:.0%} of "
                        f"the total weight. Objective '{obj.name}' has "
                        f"normalized weight {nw:.4f} ({nw:.0%}). Ensure the "
                        f"smallest objective contributes at least "
                        f"{1 - MAX_SINGLE_OBJECTIVE_WEIGHT:.0%}."
                    )

    @classmethod
    def from_objectives(
        cls, objectives: list[ObjectiveDefinition], schema_version: str = "1.0.0"
    ) -> ObjectiveSchema:
        """Create schema from list of objectives with automatic weight normalization.

        Args:
            objectives: List of objective definitions
            schema_version: Version of the schema

        Returns:
            ObjectiveSchema with normalized weights
        """
        if not objectives:
            raise ValueError("At least one objective must be provided")

        # Calculate weights sum
        weights_sum = math.fsum(obj.weight for obj in objectives)

        if weights_sum <= 0:
            raise ValueError(f"Sum of weights must be positive, got {weights_sum}")

        # Calculate normalized weights
        weights_normalized = {obj.name: obj.weight / weights_sum for obj in objectives}

        # Log when weights are re-scaled
        if abs(weights_sum - 1.0) > 1e-9:
            orig = ", ".join(f"{o.name}={o.weight}" for o in objectives)
            normed = ", ".join(
                f"{o.name}={o.weight / weights_sum:.4f}" for o in objectives
            )
            logger.debug(
                "Objective weights [%s] normalized to [%s] (sum=%.4f -> 1.0)",
                orig,
                normed,
                weights_sum,
            )

        return cls(
            objectives=objectives,
            weights_sum=weights_sum,
            weights_normalized=weights_normalized,
            schema_version=schema_version,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation for JSON serialization."""
        return {
            "objectives": [obj.to_dict() for obj in self.objectives],
            "weights_sum": self.weights_sum,
            "weights_normalized": self.weights_normalized,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObjectiveSchema:
        """Create from dictionary representation.

        Raises:
            ValueError: A fixed message naming the missing or mistyped key.
                Supplied values are never echoed.
        """
        if not isinstance(data, dict):
            raise ValueError("objective schema must be a mapping")
        if "objectives" not in data:
            raise ValueError("objectives is required")
        raw = data["objectives"]
        if not isinstance(raw, (list, tuple)) or not raw:
            raise ValueError("objectives must be a non-empty list")
        objectives = [
            ObjectiveDefinition._from_dict_checked(obj_data, f"objectives[{i}]")
            for i, obj_data in enumerate(raw)
        ]
        if "weights_sum" not in data:
            raise ValueError("weights_sum is required")
        weights_sum = data["weights_sum"]
        if isinstance(weights_sum, bool) or not isinstance(weights_sum, (int, float)):
            raise ValueError("weights_sum must be a number")
        if "weights_normalized" not in data:
            raise ValueError("weights_normalized is required")
        weights_normalized = data["weights_normalized"]
        if not isinstance(weights_normalized, dict) or any(
            isinstance(v, bool) or not isinstance(v, (int, float))
            for v in weights_normalized.values()
        ):
            raise ValueError("weights_normalized must be a mapping of numbers")
        version = data.get("schema_version", "1.0.0")
        if not isinstance(version, str):
            raise ValueError("schema_version must be a string")
        return cls(
            objectives=objectives,
            weights_sum=weights_sum,
            weights_normalized=weights_normalized,
            schema_version=version,
        )

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> ObjectiveSchema:
        """Create from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)

    def get_objective(self, name: str) -> ObjectiveDefinition | None:
        """Get objective by name.

        Args:
            name: Name of the objective

        Returns:
            ObjectiveDefinition if found, None otherwise
        """
        for obj in self.objectives:
            if obj.name == name:
                return obj
        return None

    def get_orientation(self, name: str) -> str | None:
        """Get orientation for an objective.

        Args:
            name: Name of the objective

        Returns:
            "maximize" or "minimize" if found, None otherwise
        """
        obj = self.get_objective(name)
        return obj.orientation if obj else None

    def get_normalized_weight(self, name: str) -> float:
        """Get normalized weight for an objective.

        Args:
            name: Name of the objective

        Returns:
            Normalized weight (0.0 if not found)
        """
        return self.weights_normalized.get(name, 0.0)

    def normalize_value(
        self,
        objective_name: str,
        value: float,
        min_val: float | None = None,
        max_val: float | None = None,
        epsilon: float = 1e-9,
    ) -> float:
        """Normalize a value based on objective orientation.

        Args:
            objective_name: Name of the objective
            value: Value to normalize
            min_val: Minimum value (if None, uses bounds if available)
            max_val: Maximum value (if None, uses bounds if available)
            epsilon: Zero-span tolerance. Default 1e-9 matches the normative
                value pinned in TraigentSchema's
                multi_objective_semantics_schema.json.

        Returns:
            Normalized value in [0, 1] range. When |max - min| < epsilon,
            returns 0.5 (zero-span fallback per the schema meta-contract).
        """
        obj = self.get_objective(objective_name)
        if obj is None:
            raise ValueError("Objective not found")

        # Same rules as the explicit bounds: a huge int or NaN must be rejected
        # here, not overflow inside the arithmetic below.
        if value is None:
            raise TypeError("value must be a real number")
        value = _check_explicit_bound(value, "value")
        # Explicit bounds are validated on EVERY path, band included.
        min_val = _check_explicit_bound(min_val, "min_val")
        max_val = _check_explicit_bound(max_val, "max_val")

        if obj.orientation == "band":
            return _normalize_band_value(obj, objective_name, value)

        # Use provided bounds or objective's bounds
        if min_val is None or max_val is None:
            if obj.bounds:
                # ``is None`` per argument: an explicit 0.0 is a real bound.
                # Re-checked at use: ``bounds`` may have been mutated in place.
                if min_val is None:
                    min_val = _check_explicit_bound(obj.bounds[0], "bounds")
                if max_val is None:
                    max_val = _check_explicit_bound(obj.bounds[1], "bounds")
            else:
                raise ValueError("No bounds provided for normalization")

        # Handle zero-range case
        if abs(max_val - min_val) < epsilon:
            return 0.5  # Return middle value for constant objectives

        # Normalize based on orientation
        if obj.orientation == "maximize":
            # For maximize: 0 = worst (min), 1 = best (max)
            normalized = (value - min_val) / (max_val - min_val)
        else:  # minimize
            # For minimize: 0 = worst (max), 1 = best (min)
            normalized = (max_val - value) / (max_val - min_val)

        # Clip to [0, 1] range to handle values outside bounds
        return max(0.0, min(1.0, normalized))

    def normalize_metrics(
        self,
        metrics: dict[str, float],
        ranges: dict[str, tuple[float, float]] | None = None,
        epsilon: float = 1e-9,
    ) -> dict[str, float]:
        """Normalize all metrics based on their orientations.

        Args:
            metrics: Dictionary of metric values
            ranges: Optional dictionary of (min, max) ranges for each metric
            epsilon: Small value to handle zero-range cases

        Returns:
            Dictionary of normalized values
        """
        normalized = {}

        for obj in self.objectives:
            if obj.name not in metrics:
                continue

            value = metrics[obj.name]
            if value is None:
                continue

            # Get range for this objective
            if ranges and obj.name in ranges:
                min_val, max_val = ranges[obj.name]
            elif obj.bounds:
                min_val, max_val = obj.bounds
            else:
                # Skip if no range available
                continue

            normalized[obj.name] = self.normalize_value(
                obj.name, value, min_val, max_val, epsilon
            )

        return normalized

    def validate_metrics(self, metrics: dict[str, float]) -> list[str]:
        """Validate that metrics match defined objectives.

        Args:
            metrics: Dictionary of metric values

        Returns:
            List of validation errors (empty if valid)
        """
        errors = []

        # Check for missing objectives
        objective_names = {obj.name for obj in self.objectives}
        for name in objective_names:
            if name not in metrics:
                errors.append(f"Missing metric for objective '{name}'")

        # Check for extra metrics
        for name in metrics:
            if name not in objective_names:
                errors.append(f"Metric '{name}' is not a defined objective")

        # Check bounds if defined
        for obj in self.objectives:
            if obj.name in metrics and obj.bounds:
                value = metrics[obj.name]
                min_val, max_val = obj.bounds
                if value < min_val or value > max_val:
                    errors.append(
                        f"Metric '{obj.name}' value {value} is outside bounds [{min_val}, {max_val}]"
                    )

        return errors

    def has_meaningful_weights(self) -> bool:
        """True when >1 objective carries non-uniform normalized weights.

        Uniform weights — including the all-default ``weight=1.0`` case — are
        indistinguishable from an unweighted schema after normalization, so
        callers gating weighted selection on this predicate keep the legacy
        primary-objective behavior for those schemas (issue #1682).
        """
        if len(self.objectives) <= 1:
            return False
        values = [self.weights_normalized.get(obj.name, 0.0) for obj in self.objectives]
        first = values[0]
        return any(abs(value - first) > 1e-9 for value in values)

    def compute_weighted_score(
        self,
        metrics: dict[str, float],
        ranges: dict[str, tuple[float, float]] | None = None,
    ) -> float | None:
        """Compute a single weighted score from multiple objectives.

        For maximize objectives, higher values contribute positively.
        For minimize objectives, lower values contribute positively (inverted).

        This is the single source of truth for weighted scoring (issue #1682):
        live selection (orchestrator incumbent tracking and
        ``result_selection.select_best_configuration``) calls it without
        ``ranges``; post-hoc analysis (``OptimizationResult`` scoring) passes
        the observed min/max ``ranges`` for range-based normalization.

        Args:
            metrics: Dictionary of metric values
            ranges: Optional observed (min, max) per objective. When provided,
                values are normalized via :meth:`normalize_metrics` (min-max,
                orientation-aware); when omitted, the range-free aggregation
                normalization is used.

        Returns:
            Weighted score (higher is better), or None if required metrics missing
        """
        return self.compute_aggregated_score(
            metrics, AggregationMode.WEIGHTED_SUM, ranges=ranges
        )

    def compute_aggregated_score(
        self,
        metrics: dict[str, float],
        mode: AggregationMode = AggregationMode.WEIGHTED_SUM,
        reference_point: dict[str, float] | None = None,
        ranges: dict[str, tuple[float, float]] | None = None,
    ) -> float | None:
        """Compute an aggregated score using the specified aggregation mode.

        This method supports multiple aggregation strategies for multi-objective
        optimization, matching capabilities found in frameworks like NeMo Optimizer.

        Args:
            metrics: Dictionary of metric values
            mode: Aggregation mode (WEIGHTED_SUM, HARMONIC, or CHEBYSHEV)
            reference_point: Reference/ideal point for Chebyshev (optional).
                            If not provided, uses 1.0 for maximize, 0.0 for minimize.
            ranges: Optional observed (min, max) per objective. When provided,
                normalization uses :meth:`normalize_metrics` (min-max over the
                observed range) instead of the range-free aggregation
                normalization. Objectives absent from the normalized map are
                skipped, matching post-hoc analysis semantics.

        Returns:
            Aggregated score (higher is better), or None if required metrics missing

        Examples::

            schema = ObjectiveSchema.from_objectives([...])
            metrics = {"accuracy": 0.9, "cost": 0.05}

            # Weighted sum (default, linear trade-offs)
            schema.compute_aggregated_score(metrics, AggregationMode.WEIGHTED_SUM)

            # Harmonic mean (penalizes imbalanced solutions)
            schema.compute_aggregated_score(metrics, AggregationMode.HARMONIC)

            # Chebyshev/minimax (optimizes worst-case performance)
            schema.compute_aggregated_score(metrics, AggregationMode.CHEBYSHEV)
        """
        if not metrics:
            return None

        # Collect normalized values for each objective
        # (name, normalized_value (higher is better), weight)
        if ranges is not None:
            normalized_values = self._collect_ranged_values(metrics, ranges)
        else:
            normalized_values = self._collect_aggregation_values(
                metrics, reference_point
            )

        if not normalized_values:
            return None

        if mode == AggregationMode.WEIGHTED_SUM:
            return self._compute_weighted_sum(normalized_values)
        elif mode == AggregationMode.HARMONIC:
            return self._compute_harmonic(normalized_values)
        elif mode == AggregationMode.CHEBYSHEV:
            return self._compute_chebyshev(normalized_values, metrics, reference_point)
        else:
            raise ValueError(f"Unknown aggregation mode: {mode}")

    def _collect_ranged_values(
        self,
        metrics: dict[str, float],
        ranges: dict[str, tuple[float, float]],
    ) -> list[tuple[str, float, float]]:
        """Range-based mode (post-hoc analysis parity): normalize exactly
        the way normalize_metrics does, so the weighted score matches
        the per-objective normalized map surfaced to users.
        """
        values: list[tuple[str, float, float]] = []
        normalized_map = self.normalize_metrics(metrics, ranges)
        for obj in self.objectives:
            if obj.name not in normalized_map:
                continue
            weight = self.weights_normalized.get(obj.name, 0.0)
            if weight <= 0:
                continue
            values.append((obj.name, float(normalized_map[obj.name]), weight))
        return values

    def _collect_aggregation_values(
        self,
        metrics: dict[str, float],
        reference_point: dict[str, float] | None,
    ) -> list[tuple[str, float, float]]:
        values: list[tuple[str, float, float]] = []
        for obj in self.objectives:
            if obj.name not in metrics:
                continue

            value = metrics[obj.name]
            if value is None or not math.isfinite(value):
                continue

            weight = self.weights_normalized.get(obj.name, 0.0)
            if weight <= 0:
                continue

            normalized = self._normalize_value_for_aggregation(
                obj, value, reference_point
            )
            if normalized is None:
                continue

            values.append((obj.name, normalized, weight))
        return values

    def _compute_weighted_sum(
        self, normalized_values: list[tuple[str, float, float]]
    ) -> float:
        """Compute weighted sum aggregation.

        Simple linear combination of weighted objectives.

        Args:
            normalized_values: List of (name, normalized_value, weight) tuples

        Returns:
            Weighted sum score
        """
        return sum(value * weight for _, value, weight in normalized_values)

    def _compute_harmonic(
        self, normalized_values: list[tuple[str, float, float]]
    ) -> float:
        """Compute weighted harmonic mean aggregation.

        Harmonic mean penalizes solutions where one objective is very poor.
        This encourages balanced trade-offs between objectives.

        Formula: n / sum(1/x_i) for unweighted, or sum(w_i) / sum(w_i/x_i) for weighted

        Args:
            normalized_values: List of (name, normalized_value, weight) tuples

        Returns:
            Harmonic mean score (returns 0.0 if any value is zero or negative)
        """
        positive_values = []
        for name, value, weight in normalized_values:
            if value <= 0:
                return 0.0  # Harmonic mean undefined for non-positive values
            positive_values.append((name, value, weight))

        weight_sum = sum(w for _, _, w in positive_values)
        if weight_sum <= 0:
            return 0.0

        weighted_reciprocal_sum = sum(
            weight / value for _, value, weight in positive_values
        )

        if weighted_reciprocal_sum <= 0:
            return 0.0

        return weight_sum / weighted_reciprocal_sum

    def _compute_chebyshev(
        self,
        normalized_values: list[tuple[str, float, float]],
        metrics: dict[str, float],
        reference_point: dict[str, float] | None = None,
    ) -> float:
        """Compute Chebyshev (minimax) aggregation.

        Minimizes the maximum weighted distance from the reference point.
        This optimizes the worst-performing objective.

        Formula: -max(w_i * |x_i - ref_i|) (negated so higher is better)

        Args:
            normalized_values: List of (name, normalized_value, weight) tuples
            metrics: Original metrics (for reference point calculation)
            reference_point: Ideal point for each objective. If not provided,
                            uses 1.0 for maximize objectives, 0.0 for minimize.

        Returns:
            Negative max weighted distance (higher/less negative is better)
        """
        max_weighted_distance = 0.0

        for name, normalized_value, weight in normalized_values:
            obj = self.get_objective(name)
            if obj is None:
                continue

            # Determine reference point for this objective
            if reference_point and name in reference_point:
                raw_ref = reference_point[name]
                normalized_ref = self._normalize_value_for_aggregation(
                    obj, raw_ref, reference_point
                )
                if normalized_ref is None:
                    ref = 1.0
                else:
                    ref = normalized_ref
            else:
                # Default ideal in normalized space: 1.0 represents "best"
                ref = 1.0

            # Compute weighted distance from reference
            distance = abs(normalized_value - ref)
            weighted_distance = weight * distance

            max_weighted_distance = max(max_weighted_distance, weighted_distance)

        # Return negative so that smaller distances (better) give higher scores
        return -max_weighted_distance

    def _normalize_value_for_aggregation(
        self,
        obj: ObjectiveDefinition,
        value: float,
        reference_point: dict[str, float] | None,
    ) -> float | None:
        """Normalize raw metric value so higher is always better and stays positive."""
        if not math.isfinite(value):
            return None

        if obj.orientation == "maximize":
            return max(value, 0.0)

        if obj.orientation == "band":
            if obj.band is None or obj.band.low is None or obj.band.high is None:
                raise ValueError(
                    f"Banded objective '{obj.name}' requires a complete target band"
                )
            if obj.band.low <= value <= obj.band.high:
                return 1.0
            distance = min(abs(value - obj.band.low), abs(value - obj.band.high))
            return 1.0 / (1.0 + distance)

        # Minimize objectives -> map smaller values to higher normalized scores
        ref_value = None
        if reference_point and obj.name in reference_point:
            ref_value = reference_point[obj.name]

        baseline = None
        if ref_value is not None and math.isfinite(ref_value) and ref_value > 0:
            baseline = max(ref_value, 1e-9)

        if baseline is None:
            # Default: inverse scaling to keep values in (0, 1]
            return 1.0 / (1.0 + max(value, 0.0))

        return baseline / (baseline + max(value, 0.0))


# Backward-compatible export. The immutable mapping is defined in the
# low-dependency policy module so every ranking surface uses one resolver.
DEFAULT_OBJECTIVE_ORIENTATIONS = CANONICAL_OBJECTIVE_ORIENTATIONS


def create_default_objectives(
    objective_names: list[str],
    orientations: dict[str, str] | None = None,
    weights: dict[str, float] | None = None,
) -> ObjectiveSchema:
    """Create an objective schema with defaults.

    Args:
        objective_names: List of objective names
        orientations: Optional explicit directions. Unknown names require one.
        weights: Optional dict of weights (defaults to equal weights)

    Returns:
        ObjectiveSchema with the specified objectives
    """
    if not objective_names:
        raise ValueError("At least one objective name must be provided")

    # Build objectives
    objectives = []
    for name in objective_names:
        explicit = (
            orientations.get(name) if orientations and name in orientations else None
        )
        orientation = resolve_objective_orientation(name, explicit)

        # Get weight
        if weights and name in weights:
            weight = weights[name]
        else:
            weight = 1.0  # Equal weights by default

        objectives.append(
            ObjectiveDefinition(name=name, orientation=orientation, weight=weight)
        )

    return ObjectiveSchema.from_objectives(objectives)


def normalize_objectives(
    objectives: list[str] | ObjectiveSchema | Sequence[str] | None,
) -> ObjectiveSchema | None:
    """Convert objectives input to an ObjectiveSchema.

    This function normalizes various objective input formats into a consistent
    ObjectiveSchema for use throughout the optimization process.

    Args:
        objectives: Objectives in one of the following formats:
            - list[str]: List of objective names (creates default schema)
            - ObjectiveSchema: Returns as-is
            - None: Returns None

    Returns:
        ObjectiveSchema if objectives were provided, None otherwise
    """
    if objectives is None:
        return None

    if isinstance(objectives, ObjectiveSchema):
        return objectives

    if isinstance(objectives, list):
        if not objectives:
            return None
        # Convert list of strings to ObjectiveSchema with defaults
        return create_default_objectives(objectives)

    raise TypeError(
        f"objectives must be list[str], ObjectiveSchema, or None, "
        f"got {type(objectives).__name__}"
    )


def schema_to_objective_names(schema: ObjectiveSchema | None) -> list[str]:
    """Extract objective names from an ObjectiveSchema.

    Args:
        schema: ObjectiveSchema to extract names from, or None

    Returns:
        List of objective names (empty list if schema is None)
    """
    if schema is None:
        return []

    return [obj.name for obj in schema.objectives]
