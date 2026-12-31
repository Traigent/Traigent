"""Base classes for optimization algorithms."""

# Traceability: CONC-Layer-Core CONC-Quality-Maintainability CONC-Quality-Performance FUNC-OPT-ALGORITHMS REQ-OPT-ALG-004 SYNC-OptimizationFlow

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from traigent.api.types import TrialResult
from traigent.config.types import TraigentConfig
from traigent.core.objective_directions import resolve_objective_orientation
from traigent.utils.discrete_domains import discrete_cardinality_for_config_param
from traigent.utils.logging import get_logger
from traigent.utils.objectives import (
    coerce_finite_objective_score,
)
from traigent.utils.removed_params import reject_removed_mock_parameters
from traigent.utils.validation import ensure_finite_config_space, validate_objectives

logger = get_logger(__name__)


class BaseOptimizer(ABC):
    """Base class for all optimization algorithms.

    This class defines the interface that all optimization algorithms must implement.
    It follows the Strategy pattern to allow different algorithms to be used
    interchangeably.
    """

    # Subclasses that derive a reproducible sequence from ``seed`` set this True;
    # otherwise a supplied ``seed`` triggers a "has no effect" warning.
    _honours_seed: bool = False

    def __init__(
        self,
        config_space: dict[str, Any],
        objectives: list[str],
        context: TraigentConfig | None = None,
        objective_weights: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize optimizer with configuration space and objectives.

        Args:
            config_space: Dictionary defining parameter search space
            objectives: List of objective names to optimize
            context: Optional TraigentConfig for accessing global configuration
            objective_weights: Optional weights for each objective
            **kwargs: Algorithm-specific configuration
        """
        reject_removed_mock_parameters(kwargs)
        ensure_finite_config_space(config_space)
        self.config_space = config_space
        if isinstance(objectives, (list, tuple, set)):
            normalized_objectives = list(objectives)
        elif objectives is None:
            normalized_objectives = []
        else:
            normalized_objectives = [objectives]
        if normalized_objectives:
            validate_objectives(normalized_objectives)
            self.objectives = list(normalized_objectives)
        else:
            get_logger(__name__).debug(
                "Initializing %s without objectives; weighted scoring disabled",
                self.__class__.__name__,
            )
            self.objectives = []
        self.context = context
        objective_schema = kwargs.pop("objective_schema", None)
        self.objective_schema = objective_schema
        declared_orientations = kwargs.pop("objective_orientations", None) or {}
        if objective_schema is not None:
            declared_orientations = {
                definition.name: str(definition.orientation)
                for definition in objective_schema.objectives
            }
        self.algorithm_config = kwargs
        if kwargs.get("seed") is not None and not self._honours_seed:
            self._warn_seed_ignored()

        # Handle objective weights - support both parameter and kwargs
        weights = objective_weights or kwargs.get("objective_weights", {})

        BaseOptimizer._initialize_objective_weights(self, weights)

        self.objective_orientations: dict[str, str] = {}
        for obj in self.objectives:
            declared = declared_orientations.get(obj)
            self.objective_orientations[obj] = (
                "band"
                if declared == "band"
                else resolve_objective_orientation(obj, declared)
            )
        self._minimize_objectives: list[str] = [
            obj
            for obj, orientation in self.objective_orientations.items()
            if orientation == "minimize"
        ]

        # Initialize internal state
        self._trial_count = 0
        self._best_score: float | None = None
        self._best_band_distance: float | None = None
        self._best_config: dict[str, Any] | None = None
        self._tried_config_hashes: set[str] = set()
        self._config_space_cardinality: int | None = self._compute_cardinality()

    def _warn_seed_ignored(self, message: str | None = None) -> None:
        """Warn that a supplied ``seed`` does not (fully) influence this optimizer."""
        seed = self.algorithm_config.get("seed")
        name = self.__class__.__name__
        if message is None:
            get_logger(__name__).warning(
                "seed=%r has no effect for %s: this optimizer does not use a "
                "random seed.",
                seed,
                name,
            )
        else:
            get_logger(__name__).warning("seed=%r %s", seed, message)

    def _initialize_objective_weights(self, weights: dict[str, float]) -> None:
        # Initialize objective weights with proper handling
        if not self.objectives:
            self.objective_weights = {}
        elif not weights:
            # Default to equal weights for all objectives
            self.objective_weights = dict.fromkeys(self.objectives, 1.0)
        else:
            # Start with provided weights
            self.objective_weights = {}
            for obj in self.objectives:
                if obj in weights:
                    self.objective_weights[obj] = weights[obj]
                else:
                    # Use default weight for missing objectives
                    self.objective_weights[obj] = 1.0

            # Only keep weights for objectives that are specified
            self.objective_weights = {
                obj: weight
                for obj, weight in self.objective_weights.items()
                if obj in self.objectives
            }

    @abstractmethod
    def suggest_next_trial(self, history: list[TrialResult]) -> dict[str, Any]:
        """Suggest next configuration to evaluate.

        Args:
            history: List of previous trials with results

        Returns:
            Dictionary containing suggested parameter values

        Raises:
            OptimizationError: If unable to suggest next trial
        """
        pass

    async def suggest_next_trial_async(
        self, history: list[TrialResult], remote_context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Async version of suggest_next_trial for remote service support.

        Args:
            history: List of previous trials with results
            remote_context: Optional context from remote optimization service

        Returns:
            Dictionary containing suggested parameter values

        Raises:
            OptimizationError: If unable to suggest next trial
        """
        # Default implementation calls synchronous version
        # Remote optimizers can override this for true async behavior
        return self.suggest_next_trial(history)

    @abstractmethod
    def should_stop(self, history: list[TrialResult]) -> bool:
        """Determine if optimization should stop.

        Args:
            history: List of previous trials with results

        Returns:
            True if optimization should stop, False otherwise
        """
        pass

    async def should_stop_async(
        self, history: list[TrialResult], remote_context: dict[str, Any] | None = None
    ) -> bool:
        """Async version of should_stop for remote service support.

        Args:
            history: List of previous trials with results
            remote_context: Optional context from remote optimization service

        Returns:
            True if optimization should stop, False otherwise
        """
        # Default implementation calls synchronous version
        # Remote optimizers can override this for true async behavior
        return self.should_stop(history)

    def generate_candidates(self, max_candidates: int) -> list[dict[str, Any]]:
        """Generate multiple candidate configurations.

        Args:
            max_candidates: Maximum number of candidates to generate

        Returns:
            List of candidate configurations
        """
        candidates = []
        history: list[TrialResult] = []  # Empty history for generation

        for _ in range(max_candidates):
            if self.should_stop(history):
                break
            try:
                candidate = self.suggest_next_trial(history)
                candidates.append(candidate)
            except Exception as e:
                # If we can't generate more candidates, break
                logger.debug(
                    f"Candidate generation stopped after {len(candidates)} candidates: {e}"
                )
                break

        return candidates

    async def generate_candidates_async(
        self, max_candidates: int, remote_context: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Async version of generate_candidates for remote service support.

        Args:
            max_candidates: Maximum number of candidates to generate
            remote_context: Optional context from remote optimization service

        Returns:
            List of candidate configurations
        """
        candidates = []
        history: list[TrialResult] = []  # Empty history for generation

        for _ in range(max_candidates):
            if await self.should_stop_async(history, remote_context):
                break
            try:
                candidate = await self.suggest_next_trial_async(history, remote_context)
                candidates.append(candidate)
            except Exception as e:
                # If we can't generate more candidates, break
                logger.debug(
                    f"Async candidate generation stopped after {len(candidates)} candidates: {e}"
                )
                break

        return candidates

    def update_best(self, trial: TrialResult) -> None:
        """Update best trial information.

        Args:
            trial: Latest trial result
        """
        if not trial.is_successful:
            return

        # Get primary objective score. When the optimizer was created without
        # objectives (weighted scoring disabled), there is no primary objective
        # to rank trials by, so leave best tracking untouched.
        if not self.objectives:
            return
        primary_objective = self.objectives[0]
        score = coerce_finite_objective_score(trial.get_metric(primary_objective))
        if score is None:
            return

        orientation = self.objective_orientations[primary_objective]
        if orientation == "band":
            distance = self._band_distance(primary_objective, score)
            if self._best_band_distance is None or distance < self._best_band_distance:
                self._best_band_distance = distance
                self._best_score = score
                self._best_config = trial.config.copy()
            return

        best_score = coerce_finite_objective_score(self._best_score)
        if best_score is None:
            self._best_score = score
            self._best_config = trial.config.copy()
            return

        minimization = orientation == "minimize"
        is_better = score < best_score if minimization else score > best_score
        if is_better:
            self._best_score = score
            self._best_config = trial.config.copy()

    def _band_distance(self, objective_name: str, score: float) -> float:
        if self.objective_schema is None:
            raise ValueError(
                f"Banded objective {objective_name!r} requires its ObjectiveSchema"
            )
        definition = next(
            (
                item
                for item in self.objective_schema.objectives
                if item.name == objective_name
            ),
            None,
        )
        band = getattr(definition, "band", None)
        if band is None or band.low is None or band.high is None:
            raise ValueError(
                f"Banded objective {objective_name!r} requires a complete target band"
            )
        if band.low <= score <= band.high:
            return 0.0
        return float(min(abs(score - band.low), abs(score - band.high)))

    @property
    def best_score(self) -> float | None:
        """Get best score achieved so far."""
        return self._best_score

    @property
    def best_config(self) -> dict[str, Any] | None:
        """Get best configuration found so far."""
        return self._best_config

    @property
    def trial_count(self) -> int:
        """Get number of trials suggested so far."""
        return self._trial_count

    def reset(self) -> None:
        """Reset optimizer state for new optimization run."""
        self._trial_count = 0
        self._best_score = None
        self._best_config = None
        self._best_band_distance = None
        self._tried_config_hashes.clear()

    def _get_dict_param_cardinality(self, definition: dict[str, Any]) -> int | None:
        """Get cardinality for a dict-style parameter definition.

        Returns:
            Cardinality count, 0 for empty, or None for continuous types.
        """
        return discrete_cardinality_for_config_param(definition)

    def _get_param_cardinality(self, definition: Any) -> int | None:
        """Get cardinality for a single parameter definition.

        Returns:
            Cardinality count, 0 for empty, or None for continuous types.
        """
        if isinstance(definition, list):
            # Distinct values only: a repeated list entry is the same
            # configuration, not another one to try (#2954).
            return discrete_cardinality_for_config_param(definition)

        if isinstance(definition, tuple) and len(definition) == 2:
            return None  # Continuous range

        if isinstance(definition, dict):
            return self._get_dict_param_cardinality(definition)

        return 1  # Single fixed value

    def _compute_cardinality(self) -> int | None:
        """Compute the total number of unique configurations in the config space.

        Returns:
            The cardinality for fully discrete spaces, or None if the space
            contains continuous parameters (infinite cardinality).
        """
        if not self.config_space:
            return 0

        cardinality = 1
        for definition in self.config_space.values():
            param_card = self._get_param_cardinality(definition)
            if param_card is None:
                return None
            if param_card == 0:
                return 0
            cardinality *= param_card

        return cardinality

    def _hash_config(self, config: dict[str, Any]) -> str:
        """Create a deterministic hash of a configuration for deduplication.

        Args:
            config: Configuration dictionary to hash

        Returns:
            A string hash of the configuration
        """
        import json

        # Sort keys for deterministic ordering
        sorted_items = sorted(config.items())
        return json.dumps(sorted_items, sort_keys=True, default=str)

    def register_tried_config(self, config: dict[str, Any]) -> bool:
        """Register a configuration as tried and check if it's new.

        Args:
            config: Configuration that was tried

        Returns:
            True if this is a new configuration, False if already tried
        """
        config_hash = self._hash_config(config)
        if config_hash in self._tried_config_hashes:
            return False
        self._tried_config_hashes.add(config_hash)
        return True

    def mark_config_evaluated(self, config: dict[str, Any]) -> None:
        """Record a configuration as already evaluated by a resumed run (#1697).

        The optimizer will not propose it again. It is not a suggestion, so no
        trial count is consumed. Subclasses that enumerate their own candidates
        override this.
        """
        keys = set(self.config_space)
        filtered = {k: v for k, v in config.items() if not keys or k in keys}
        self.register_tried_config(filtered)
        if not hasattr(self, "_resume_marked_hashes"):
            self._resume_marked_hashes: set[str] = set()
        self._resume_marked_hashes.add(self._hash_config(filtered))

    def is_config_space_exhausted(self) -> bool:
        """Check if all unique configurations have been tried.

        Returns:
            True if the config space is discrete and fully exhausted,
            False otherwise (including for continuous spaces).
        """
        if self._config_space_cardinality is None:
            # Continuous space - never exhausted by discrete counting
            return False
        if self._config_space_cardinality == 0:
            # Empty space - immediately exhausted
            return True
        return len(self._tried_config_hashes) >= self._config_space_cardinality

    @property
    def config_space_cardinality(self) -> int | None:
        """Get the total number of unique configurations possible.

        Returns:
            The cardinality for discrete spaces, None for continuous spaces.
        """
        return self._config_space_cardinality

    @property
    def unique_configs_tried(self) -> int:
        """Get the number of unique configurations tried so far."""
        return len(self._tried_config_hashes)

    def get_algorithm_info(self) -> dict[str, Any]:
        """Get information about this optimization algorithm.

        Returns:
            Dictionary with algorithm name, description, and parameters
        """
        return {
            "name": self.__class__.__name__,
            "description": self.__doc__ or "No description available",
            "config": self.algorithm_config,
            "objectives": self.objectives,
            "config_space": self.config_space,
            "supports_async": True,
            "supports_remote": hasattr(self, "remote_service"),
            "context_aware": self.context is not None,
        }
