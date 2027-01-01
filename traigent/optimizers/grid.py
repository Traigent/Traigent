"""Grid search optimization algorithm."""

# Traceability: CONC-Layer-Core CONC-Quality-Performance CONC-Quality-Reliability FUNC-OPT-ALGORITHMS REQ-OPT-ALG-004 SYNC-OptimizationFlow

from __future__ import annotations

import copy
import itertools
from collections.abc import Mapping, Sequence
from typing import Any

from traigent.api.types import TrialResult
from traigent.optimizers.base import BaseOptimizer
from traigent.security.redaction import redact_mapping_for_log
from traigent.utils.discrete_domains import (
    discrete_values_for_config_param,
    distinct_values,
)
from traigent.utils.exceptions import OptimizationError
from traigent.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_MAX_GRID_COMBINATIONS = 100_000


class _Unfreezable(Exception):
    """A value has no hashable form that preserves ``==`` semantics."""


def _freeze(value: Any, *, top: bool = True) -> Any:
    """Hashable stand-in for ``value`` that is equal exactly when ``==`` is.

    Containers are tagged by kind so ``[1]`` never matches ``(1,)``. A
    top-level NaN gets a fresh sentinel because ``nan != nan`` always held in
    the grid scan this index replaces.
    """
    if isinstance(value, float) and value != value:
        return object() if top else value
    if isinstance(value, (list, tuple)):
        tag = "tuple" if isinstance(value, tuple) else "list"
        return (tag, tuple(_freeze(v, top=False) for v in value))
    if isinstance(value, Mapping):
        return (
            "dict",
            frozenset((k, _freeze(v, top=False)) for k, v in value.items()),
        )
    if isinstance(value, (set, frozenset)):
        return ("set", frozenset(value))
    try:
        hash(value)
    except TypeError:
        raise _Unfreezable from None
    return value


class GridSearchOptimizer(BaseOptimizer):
    """Grid search optimization algorithm.

    Systematically evaluates all combinations of parameters in the configuration
    space. Best for small parameter spaces where exhaustive search is feasible.

    Parameter Iteration Order:
        By default, parameters are sorted alphabetically, except 'model' which is
        placed last (rightmost) so it varies fastest. This allows quick comparison
        of different models with limited trial budgets.

        Use ``parameter_order`` to customize which parameters vary fastest/slowest.
        In ``itertools.product``, the **rightmost** parameter varies **fastest**.

        - Lower priority number → earlier position (leftmost) → varies **slowest**
        - Higher priority number → later position (rightmost) → varies **fastest**
        - Parameters without explicit priority default to infinity (sorted last)

    Example:
        Basic usage:

        >>> config_space = {
        ...     "model": ["gpt-4o-mini", "gpt-4o"],
        ...     "temperature": [0.0, 0.5, 1.0]
        ... }
        >>> optimizer = GridSearchOptimizer(config_space, ["accuracy"])
        >>> config = optimizer.suggest_next_trial([])

        Custom parameter order (temperature varies fastest):

        >>> optimizer = GridSearchOptimizer(
        ...     config_space,
        ...     ["accuracy"],
        ...     parameter_order={"model": 0, "temperature": 1}
        ... )
        >>> # Trial 1: model=gpt-4o-mini, temp=0.0
        >>> # Trial 2: model=gpt-4o-mini, temp=0.5
        >>> # Trial 3: model=gpt-4o-mini, temp=1.0
        >>> # Trial 4: model=gpt-4o, temp=0.0  (model changes after all temps)

        Via optimize() call:

        >>> result = await func.optimize(
        ...     algorithm="grid",
        ...     parameter_order={"model": 0, "strategy": 1, "temperature": 2}
        ... )
    """

    def __init__(
        self,
        config_space: dict[str, Any],
        objectives: list[str],
        context=None,
        objective_weights: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize grid search optimizer.

        Args:
            config_space: Dictionary defining parameter search space.
                Values must be lists (categorical) or single values (fixed).
                Continuous ranges (tuples) are not supported.
            objectives: List of objective names to optimize
            context: Optional TraigentConfig for accessing global configuration
            objective_weights: Optional weights for each objective
            **kwargs: Additional configuration options:

                parameter_order (dict[str, int | float], optional):
                    Control which parameters vary fastest during grid enumeration.
                    Maps parameter names to numeric priorities. Lower priority
                    means the parameter appears earlier (leftmost) in iteration
                    order and thus varies **slowest**. Higher priority means
                    the parameter appears later (rightmost) and varies **fastest**.

                    Example: ``{"model": 0, "temperature": 1}`` makes model vary
                    slowest and temperature vary fastest.

                order (dict[str, int | float], optional):
                    Alias for ``parameter_order``.
        """
        order_spec = kwargs.get("parameter_order")
        if order_spec is None:
            order_spec = kwargs.get("order")
        self._max_grid_combinations = int(
            kwargs.get("max_grid_combinations", DEFAULT_MAX_GRID_COMBINATIONS)
        )

        super().__init__(config_space, objectives, context, objective_weights, **kwargs)

        self._parameter_order = self._normalize_parameter_order(order_spec)
        self._ordered_param_names = self._resolve_parameter_names()
        self._guard_grid_cardinality()

        # Generate all parameter combinations
        self._pending_resume_marks: list[dict[str, Any]] = []
        self._pending_slow_marks: list[dict[str, Any]] = []
        self._grid_points = self._generate_grid()
        self._current_index = 0

        logger.info(f"Generated grid with {len(self._grid_points)} combinations")

    @staticmethod
    def _discrete_values_for(param_name: str, param_def: Any) -> Sequence[Any]:
        """Return the enumerable values of one parameter definition."""
        if isinstance(param_def, list):
            # Categorical parameter; repeated values would run repeated
            # trials, so they are enumerated once (#2954).
            return distinct_values(param_def)
        if isinstance(param_def, dict):
            values = discrete_values_for_config_param(param_def)
            if values is None:
                raise OptimizationError(
                    f"Grid search cannot optimize continuous parameter '{param_name}' "
                    f"with range {param_def}. Grid search requires discrete values "
                    "to enumerate. Options: (1) provide a step for the range, "
                    "(2) use a list of discrete values, (3) use 'random' optimizer "
                    "instead for continuous ranges"
                )
            return values
        if isinstance(param_def, tuple) and len(param_def) == 2:
            # Continuous parameter - not directly supported in basic grid search
            low, high = param_def
            # Suggest discrete values based on the range
            if isinstance(low, int) and isinstance(high, int):
                suggestion = f"[{low}, {(low + high) // 2}, {high}]"
            else:
                mid = (low + high) / 2
                suggestion = f"[{low}, {mid:.2f}, {high}]"
            raise OptimizationError(
                f"Grid search cannot optimize continuous parameter '{param_name}' "
                f"with range {param_def}. Grid search requires discrete values to enumerate. "
                f"Options: "
                f"(1) Use a list of discrete values: {suggestion}, "
                f"(2) Use 'random' optimizer instead for continuous ranges"
            )
        # Single value (fixed parameter)
        return [param_def]

    def _generate_grid(self) -> list[dict[str, Any]]:
        """Generate all possible parameter combinations.

        Returns:
            List of dictionaries, each representing a parameter combination

        Raises:
            OptimizationError: If configuration space is invalid for grid search
        """
        if not self.config_space:
            raise OptimizationError("No valid parameter combinations found")

        param_names = self._ordered_param_names.copy()
        param_values: list[Sequence[Any]] = [
            self._discrete_values_for(param_name, self.config_space[param_name])
            for param_name in param_names
        ]

        # Convert cartesian product to dictionaries without materializing a second
        # list of raw tuples.
        grid_points = []
        for combination in itertools.product(*param_values):
            config = dict(zip(param_names, combination, strict=False))
            grid_points.append(config)

        if not grid_points:
            raise OptimizationError("No valid parameter combinations found")

        return grid_points

    def _guard_grid_cardinality(self) -> None:
        """Fail fast before constructing an unsafe grid."""

        if self._max_grid_combinations <= 0:
            raise OptimizationError(
                "max_grid_combinations must be a positive integer for grid search"
            )

        cardinality = self.config_space_cardinality
        if cardinality is None or cardinality <= self._max_grid_combinations:
            return

        raise OptimizationError(
            "Grid search would enumerate "
            f"{cardinality} combinations, exceeding the safety cap of "
            f"{self._max_grid_combinations}. Reduce the configuration space or "
            "use algorithm='random' with max_trials for large discrete spaces."
        )

    def _normalize_parameter_order(
        self, order_spec: Mapping[str, Any] | None
    ) -> dict[str, float]:
        """Validate and normalize optional parameter order specification."""
        if order_spec is None:
            return {}

        if not isinstance(order_spec, Mapping):
            raise OptimizationError(
                "parameter_order must be a mapping of parameter names to numeric priorities"
            )

        normalized: dict[str, float] = {}
        for name, priority in order_spec.items():
            if not isinstance(name, str):
                raise OptimizationError("parameter_order keys must be strings")
            if not isinstance(priority, (int, float)):
                raise OptimizationError(
                    f"parameter_order for '{name}' must be numeric, got {type(priority).__name__}"
                )
            normalized[name] = float(priority)

        if not normalized:
            return {}

        known_params = set(self.config_space.keys())
        unknown = sorted(set(normalized) - known_params)
        if unknown:
            logger.warning(
                "Ignoring parameter_order entries for unknown parameters: %s",
                ", ".join(unknown),
            )
            for name in unknown:
                normalized.pop(name, None)

        return normalized

    def _resolve_parameter_names(self) -> list[str]:
        """Determine parameter iteration order respecting optional overrides.

        Note: In itertools.product, the rightmost parameter varies fastest.
        Putting 'model' last means it will cycle through all models early,
        allowing quick comparison of different models with the same other parameters.
        """
        sorted_names = sorted(self.config_space.keys())
        if not sorted_names:
            return []

        if self._parameter_order:
            position_lookup = {name: idx for idx, name in enumerate(sorted_names)}

            def sort_key(param_name: str) -> tuple[float, int]:
                priority = self._parameter_order.get(param_name, float("inf"))
                fallback = position_lookup[param_name]
                return (priority, fallback)

            return sorted(sorted_names, key=sort_key)

        if "model" in sorted_names:
            remaining = [name for name in sorted_names if name != "model"]
            return [*remaining, "model"]

        return sorted_names

    def _generate_configurations(self) -> list[dict[str, Any]]:
        """Generate all configurations for testing compatibility.

        Returns:
            List of all possible parameter combinations
        """
        return self._grid_points.copy()

    # NOTE(#1682): the former _calculate_composite_score override was dead
    # code — grid trial selection is owned by the orchestrator/result_selection
    # layer, which ranks weighted schemas via the single shared scorer
    # ObjectiveSchema.compute_weighted_score.

    def suggest_next_trial(self, history: list[TrialResult]) -> dict[str, Any]:
        """Suggest next configuration to evaluate.

        Args:
            history: List of previous trials (used to track progress)

        Returns:
            Next configuration to evaluate

        Raises:
            OptimizationError: If all combinations have been evaluated
        """
        if self._current_index >= len(self._grid_points):
            raise OptimizationError("All grid combinations have been evaluated")

        config = self._grid_points[self._current_index]
        self._current_index += 1
        self._trial_count += 1

        logger.debug(
            f"Suggesting trial {self._trial_count}/{len(self._grid_points)}: {redact_mapping_for_log(config)}"  # no-echo-ok: local log; credentials masked
        )

        return config

    @property
    def _grid_points(self) -> list[dict[str, Any]]:
        """Not-yet-suggested grid, with any pending resume marks applied."""
        if self._pending_resume_marks or self._pending_slow_marks:
            self._apply_pending_resume_marks()
        return self._grid_store

    @_grid_points.setter
    def _grid_points(self, value: list[dict[str, Any]]) -> None:
        self._grid_store = value
        self._pending_resume_marks = []
        self._pending_slow_marks = []

    def __getstate__(self) -> dict[str, Any]:
        _ = self._grid_points  # never serialize half-applied marks
        return self.__dict__.copy()

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        if "_grid_points" in state:  # pickled before the lazy-mark store existed
            state["_grid_store"] = state.pop("_grid_points")
        state.setdefault("_pending_resume_marks", [])
        state.setdefault("_pending_slow_marks", [])
        self.__dict__.update(state)

    def __copy__(self) -> GridSearchOptimizer:
        _ = self._grid_points  # copies must not share pending marks
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        clone._grid_store = list(self._grid_store)
        clone._pending_resume_marks = []
        clone._pending_slow_marks = []
        return clone

    def mark_config_evaluated(self, config: dict[str, Any]) -> None:
        """Drop an already-evaluated point from the not-yet-suggested grid (#1697).

        Marks are O(1): a snapshot is recorded and all pending marks are
        applied in one hashed pass the next time the grid is read, so resuming
        R reused trials over a G-point grid costs O(R + G) instead of O(R * G)
        (#3271). The snapshot is taken now, so later mutation of ``config``
        cannot undo the mark.
        """
        super().mark_config_evaluated(config)
        try:
            self._pending_resume_marks.append(
                {k: _freeze(v) for k, v in config.items()}
            )
        except _Unfreezable:
            try:
                snapshot = copy.deepcopy(config)
            except Exception:  # noqa: BLE001 - fall back to a shallow snapshot
                snapshot = dict(config)
            self._pending_slow_marks.append(snapshot)

    def _apply_pending_resume_marks(self) -> None:
        """Remove marked points at or after the cursor in one pass."""
        marks = self._pending_resume_marks
        slow_marks = self._pending_slow_marks
        self._pending_resume_marks = []
        self._pending_slow_marks = []
        keysets: dict[tuple[str, ...], set[tuple[Any, ...]]] = {}

        def keys_for(names: tuple[str, ...]) -> set[tuple[Any, ...]]:
            cached = keysets.get(names)
            if cached is None:
                cached = {
                    tuple(m[n] for n in names)
                    for m in marks
                    if all(n in m for n in names)
                }
                keysets[names] = cached
            return cached

        def linear(point: dict[str, Any]) -> bool:
            return any(
                all(k in m and not (m[k] != v) for k, v in point.items())
                for m in slow_marks
            )

        def matches(point: dict[str, Any]) -> bool:
            try:
                key = tuple(_freeze(v) for v in point.values())
            except _Unfreezable:
                return bool(slow_marks) and linear(point)
            if key in keys_for(tuple(point)):
                return True
            return bool(slow_marks) and linear(point)

        grid = self._grid_store
        keep = grid[: self._current_index]
        keep.extend(p for p in grid[self._current_index :] if not matches(p))
        self._grid_store = keep

    def should_stop(self, history: list[TrialResult]) -> bool:
        """Determine if optimization should stop.

        Grid search stops when all combinations have been evaluated.

        Args:
            history: List of previous trials

        Returns:
            True if all combinations evaluated, False otherwise
        """
        return self._current_index >= len(self._grid_points)

    def reset(self) -> None:
        """Reset optimizer state for new optimization run."""
        super().reset()
        _ = self._grid_points  # apply pending resume marks at the old cursor
        self._current_index = 0

    @property
    def total_combinations(self) -> int:
        """Get total number of parameter combinations."""
        return len(self._grid_points)

    @property
    def progress(self) -> float:
        """Get optimization progress as a fraction (0.0 to 1.0)."""
        if not self._grid_points:
            return 0.0
        return min(self._current_index / len(self._grid_points), 1.0)

    def get_remaining_combinations(self) -> list[dict[str, Any]]:
        """Get list of remaining parameter combinations.

        Returns:
            List of configurations not yet evaluated
        """
        return self._grid_points[self._current_index :]

    def get_algorithm_info(self) -> dict[str, Any]:
        """Get information about this optimization algorithm."""
        info = super().get_algorithm_info()
        info.update(
            {
                "total_combinations": self.total_combinations,
                "progress": self.progress,
                "supports_continuous": False,
                "supports_categorical": True,
                "deterministic": True,
            }
        )
        return info
