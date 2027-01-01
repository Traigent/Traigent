"""Multi-objective optimization utilities for Traigent."""

# Traceability: CONC-Layer-Core CONC-Quality-Performance CONC-Quality-Maintainability FUNC-ORCH-LIFECYCLE REQ-ORCH-003 SYNC-OptimizationFlow

from __future__ import annotations

import math
import numbers
import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..api.types import TrialResult, TrialStatus
from ..core.objective_directions import resolve_objective_orientation
from ..core.objectives import ObjectiveSchema
from .trial_costs import is_cost_unranked

# Metric names that carry a trial's cost (mirrors evaluators.base.MEASURED_ONLY_METRICS).
_COST_OBJECTIVE_NAMES = frozenset(
    {
        "cost",
        "input_cost",
        "output_cost",
        "total_cost",
        "cost_per_example_mean",
        "cost_per_1k",
    }
)

_COMPLETED_STATUS_TOKENS = {
    TrialStatus.COMPLETED.value.lower(),
}
_COMPLETED_STATUS_TOKENS.add(getattr(TrialStatus.COMPLETED, "name", "").lower())


def _is_completed_status(status: Any) -> bool:
    """Return True if a trial status represents completion."""
    if isinstance(status, TrialStatus):
        normalized = status.value
    else:
        normalized = status

    if isinstance(normalized, str):
        return normalized.lower() in _COMPLETED_STATUS_TOKENS

    return False


def _should_maximize(name: str, declared: dict[str, bool]) -> bool:
    if name in declared:
        return bool(declared[name])
    return resolve_objective_orientation(name) == "maximize"


@dataclass
class ParetoPoint:
    """Represents a point on the Pareto front."""

    config: dict[str, Any]
    objectives: dict[str, float]
    trial: TrialResult

    def dominates(
        self,
        other: ParetoPoint,
        maximize: dict[str, bool],
        epsilon: float = 1e-10,
        objectives: Iterable[str] | None = None,
    ) -> bool:
        """Check if this point dominates another point with epsilon tolerance.

        Args:
            other: Other Pareto point
            maximize: Dictionary indicating whether to maximize each objective
            epsilon: Tolerance for numerical comparison
            objectives: The CONFIGURED objective set the optimization declared.
                Domination is decided over exactly these objectives. When
                omitted, falls back to the union of the two points' *observed*
                keys (backward compatible), but callers with the configured
                list should pass it: otherwise an objective that is
                systematically missing from every point (e.g. an unreported
                ``cost``) drops out of the comparison entirely, letting a
                metric-incomplete trial dominate on the surviving objectives
                (#1941).

        Returns:
            True if this point dominates the other
        """
        # Treat a missing objective as *non-comparable* (#1941). If either
        # point lacks any objective in the requested set, the pair is
        # incomparable — deciding domination on the shared subset alone lets a
        # metric-incomplete trial evict a fully-measured one from the front.
        # The requested set is the CONFIGURED objectives when supplied (so a
        # universally-missing objective still makes the pair incomparable)
        # rather than only what happens to be observed on these two points.
        if objectives is not None:
            requested = set(objectives)
        else:
            requested = set(self.objectives) | set(other.objectives)
        if any(
            obj_name not in self.objectives or obj_name not in other.objectives
            for obj_name in requested
        ):
            return False

        better_in_at_least_one = False

        for obj_name in requested:
            obj_value = self.objectives[obj_name]
            other_value = other.objectives[obj_name]
            should_maximize = _should_maximize(obj_name, maximize)

            # Use epsilon for near-equality check
            diff = obj_value - other_value

            if should_maximize:
                if diff < -epsilon:  # obj_value significantly less than other_value
                    return False  # Other is better in this objective
                elif diff > epsilon:  # obj_value significantly greater than other_value
                    better_in_at_least_one = True
            elif diff > epsilon:  # obj_value significantly greater than other_value
                return False  # Other is better in this objective
            elif diff < -epsilon:  # obj_value significantly less than other_value
                better_in_at_least_one = True

        return better_in_at_least_one


def _is_exact_float_like(value: Any) -> bool:
    """True for float, bool, or an int that converts to float without loss."""
    if type(value) is float:
        return True
    return type(value) in (int, bool) and abs(value) <= 2**53


def _count_prefix(xs: list[float], x_p: float, inclusive: bool, epsilon: float) -> int:
    # xs[a] - x_p is monotone in xs[a], so the matching a form a prefix.
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        diff = xs[mid] - x_p
        if (diff <= epsilon) if inclusive else (diff < -epsilon):
            lo = mid + 1
        else:
            hi = mid
    return lo


class ParetoFrontCalculator:
    """Calculates Pareto fronts for multi-objective optimization."""

    def __init__(
        self,
        maximize: dict[str, bool] | None = None,
        objective_schema: ObjectiveSchema | None = None,
        *,
        random_seed: int | None = 0,
        monte_carlo_samples: int = 10000,
    ) -> None:
        """Initialize Pareto front calculator.

        Args:
            maximize: Dictionary indicating whether to maximize each objective.
                     Defaults to maximizing all objectives.
            objective_schema: ObjectiveSchema with orientations (overrides maximize).
            random_seed: Seed for Monte Carlo calculations. None for non-deterministic.
            monte_carlo_samples: Number of samples for Monte Carlo hypervolume.
        """
        if objective_schema is not None:
            # Extract orientations from schema
            self.maximize: dict[str, Any] = {}
            for obj_def in objective_schema.objectives:
                self.maximize[obj_def.name] = obj_def.orientation == "maximize"
        else:
            self.maximize = maximize or {}

        self.num_samples = max(1, monte_carlo_samples)
        self._rng = (
            random.Random(random_seed) if random_seed is not None else random.Random()
        )

    def calculate_pareto_front(
        self, trials: list[TrialResult], objectives: list[str]
    ) -> list[ParetoPoint]:
        """Calculate the Pareto front from a set of trials.

        Args:
            trials: List of completed trials
            objectives: List of objective names to consider

        Returns:
            List of Pareto-optimal points
        """
        # Convert trials to Pareto points
        points = []
        for trial in trials:
            if _is_completed_status(getattr(trial, "status", None)) and trial.metrics:
                point = self._trial_to_pareto_point(trial, objectives)
                if point is not None:
                    points.append(point)

        if not points:
            return []

        # Find non-dominated points
        fast = self._non_dominated_2d(points, objectives)
        if fast is not None:
            return fast
        return [
            point
            for i, point in enumerate(points)
            if not any(
                i != j
                and other_point.dominates(point, self.maximize, objectives=objectives)
                for j, other_point in enumerate(points)
            )
        ]

    def _non_dominated_2d(
        self,
        points: list[ParetoPoint],
        objectives: list[str],
        epsilon: float = 1e-10,
    ) -> list[ParetoPoint] | None:
        """O(n log n) front for exactly two objectives, or None to fall back.

        Reproduces ``ParetoPoint.dominates`` (epsilon tolerance included) over
        two objectives. With both axes oriented to "smaller is better"
        (x, y), a dominates p iff x_a - x_p <= eps and y_a - y_p <= eps and
        (x_a - x_p < -eps or y_a - y_p < -eps). Sorted by x, that splits into
        two prefix-minimum-of-y queries (#3273):
          (i)  some a with x_a - x_p < -eps and y_a - y_p <= eps;
          (ii) some a with x_a - x_p <= eps and y_a - y_p < -eps.
        The prefix boundaries use the very same float subtractions as
        ``dominates`` (monotone in x_a), and p can never satisfy (i) or (ii)
        against itself. Non-finite values make ``dominates`` compare as NaN, so
        those inputs, and any other objective count, use the quadratic scan.
        """
        names = sorted(set(objectives))
        if len(names) != 2:
            return None
        coords = self._smaller_is_better_coords(points, names)
        if coords is None:
            return None

        order = sorted(range(len(points)), key=lambda i: coords[i][0])
        xs = [coords[i][0] for i in order]
        prefix_min = []
        running = math.inf
        for i in order:
            running = min(running, coords[i][1])
            prefix_min.append(running)

        front: list[ParetoPoint] = []
        for idx, point in enumerate(points):
            x_p, y_p = coords[idx]
            n_strict = _count_prefix(xs, x_p, False, epsilon)
            n_loose = _count_prefix(xs, x_p, True, epsilon)
            dominated = (
                n_strict > 0 and prefix_min[n_strict - 1] - y_p <= epsilon
            ) or (n_loose > 0 and prefix_min[n_loose - 1] - y_p < -epsilon)
            if not dominated:
                front.append(point)
        return front

    def _smaller_is_better_coords(
        self, points: list[ParetoPoint], names: list[str]
    ) -> list[tuple[float, float]] | None:
        """Per-point (x, y) with both axes "smaller is better", or None to fall back."""
        signs = [-1.0 if _should_maximize(n, self.maximize) else 1.0 for n in names]
        coords: list[tuple[float, float]] = []
        for point in points:
            raw: list[float] = []
            for n in names:
                value = point.objectives.get(n)
                if value is None:
                    return None
                raw.append(value)
            # Only plain floats and ints exactly representable as floats keep
            # the subtraction bit-identical to ``dominates``; anything else
            # (numpy scalars, huge ints, non-numbers) takes the exact scan.
            if not all(_is_exact_float_like(v) for v in raw):
                return None
            xy = tuple(sg * float(v) for sg, v in zip(signs, raw, strict=True))
            if not all(math.isfinite(v) for v in xy):
                return None
            coords.append((xy[0], xy[1]))
        return coords

    @staticmethod
    def _trial_to_pareto_point(
        trial: TrialResult, objectives: list[str]
    ) -> ParetoPoint | None:
        """Pareto point of a completed trial, or None when it cannot be ranked."""
        # Extract objective values
        point_objectives = {}
        cost_flagged = is_cost_unranked(trial.metrics)
        for obj in objectives:
            if cost_flagged and obj in _COST_OBJECTIVE_NAMES:
                # Flagged unmeasured: a number next to the flag is a
                # floor or a stray zero, never a ranking value (#2517).
                continue
            value = trial.metrics.get(obj)
            if value is None:
                continue
            if isinstance(value, numbers.Real) and not math.isfinite(value):
                # NaN compares as "equal" in dominates(), and +/-inf beats
                # every real value: either lets an unmeasurable point evict
                # valid ones, so it is treated as missing (#2949).
                continue
            point_objectives[obj] = value

        # A trial missing any configured objective (an unmeasured cost
        # is the common case) cannot be placed on the front: being
        # incomparable would leave it undominated, so it would sit on
        # the front on the strength of a measurement it does not have
        # (Traigent#2446).
        if point_objectives and len(point_objectives) == len(set(objectives)):
            return ParetoPoint(
                config=trial.config,
                objectives=point_objectives,
                trial=trial,
            )
        return None

    def calculate_hypervolume(
        self,
        pareto_front: list[ParetoPoint],
        reference_point: dict[str, float] | None = None,
        objectives: Iterable[str] | None = None,
    ) -> float:
        """Calculate hypervolume indicator for Pareto front.

        Args:
            pareto_front: List of Pareto-optimal points
            reference_point: Reference point for hypervolume calculation
            objectives: The CONFIGURED objective set. Dimensionality and
                completeness are decided over exactly these objectives. When
                omitted, the declared set falls back to the calculator's own
                configured directions (``self.maximize`` — from the ``maximize``
                dict or ``objective_schema`` it was built with), so a public
                no-arg call still detects an objective that is missing from
                *every* point (it stays a declared dimension → the front is
                incomplete → zero/non-comparable, never a spurious lower-
                dimensional positive volume). Only a calculator built with no
                configured directions at all falls back to the union of the
                points' observed keys (#1941).

        Returns:
            Hypervolume value
        """
        if not pareto_front:
            return 0.0

        # Dimensionality and completeness are defined over the CONFIGURED
        # objective space, NOT whichever keys happen to be observed. With ragged
        # metric sets, complete and partial points legitimately coexist on the
        # front (they are non-comparable), but the hypervolume is over the full
        # declared space: a point missing any declared objective is not complete
        # and contributes zero volume, and if NO point is complete the volume is
        # zero (never re-inferred at a lower dimensionality from the surviving
        # keys). The declared set is resolved from, in order: the explicit
        # ``objectives`` arg (internal callers thread the run's objective list);
        # else the calculator's own ``self.maximize`` directions (so the public
        # no-arg export still knows a systematically-missing objective is a
        # declared dimension); else — only when the calculator carries no
        # configured directions at all — the union of the points' observed keys.
        if objectives is not None:
            declared: set[str] = set(objectives)
        elif self.maximize:
            declared = set(self.maximize)
        else:
            declared = set()
            for point in pareto_front:
                declared.update(point.objectives)
        if not declared:
            return 0.0
        complete_points = [p for p in pareto_front if declared <= set(p.objectives)]
        if not complete_points:
            return 0.0

        # Freeze a deterministic objective ordering for the helpers so they
        # operate on exactly the declared space rather than re-deriving it from
        # a point's observed keys (which may carry extra, non-declared metrics).
        declared_objectives = sorted(declared)

        if len(declared) == 1:
            # A genuinely 1-D front previously fell into the 2-D helper's
            # ``len(objectives) != 2`` guard and returned 0.0 silently.
            return self._hypervolume_1d(
                complete_points, declared_objectives[0], reference_point
            )

        if len(declared) > 2:
            # For > 2D, use approximation
            return self._approximate_hypervolume(
                complete_points, reference_point, declared_objectives
            )

        return self._exact_hypervolume_2d(
            complete_points, reference_point, declared_objectives
        )

    def _hypervolume_1d(
        self,
        pareto_front: list[ParetoPoint],
        objective: str,
        reference_point: dict[str, float] | None,
    ) -> float:
        """Exact 1-D hypervolume: oriented distance from reference to the best.

        For a single objective the dominated "volume" is the interval between
        the reference and the best point on the front — ``best - ref`` for a
        maximize objective, ``ref - best`` for minimize — clamped at zero when
        every point is on the wrong (worse) side of the reference. The auto
        reference is the orientation-aware nadir (min-1 / max+1), matching the
        2-D and Monte-Carlo paths (#1940/#1945).
        """
        maximize = _should_maximize(objective, self.maximize)
        values = [p.objectives[objective] for p in pareto_front]

        if reference_point is not None and objective in reference_point:
            ref = reference_point[objective]
        else:
            ref = (min(values) - 1) if maximize else (max(values) + 1)

        best = max(values) if maximize else min(values)
        length = (best - ref) if maximize else (ref - best)
        return max(0.0, length)

    def _exact_hypervolume_2d(
        self,
        pareto_front: list[ParetoPoint],
        reference_point: dict[str, float] | None,
        objectives: list[str] | None = None,
    ) -> float:
        """Calculate exact hypervolume for 2D case.

        ``objectives`` is the declared 2-objective space. When omitted it falls
        back to the first point's observed keys (backward compatible), but the
        caller passes the declared list so an extra, non-declared metric on a
        point cannot silently swap which two objectives are measured.
        """
        if len(pareto_front) == 0:
            return 0.0

        if objectives is None:
            objectives = list(pareto_front[0].objectives.keys())
        if len(objectives) != 2:
            return 0.0

        obj1, obj2 = objectives
        max1 = _should_maximize(obj1, self.maximize)
        max2 = _should_maximize(obj2, self.maximize)

        # Set reference point. The auto reference is the *nadir* (worse than
        # every point) and must be orientation-aware (#1940): min-1 for a
        # maximize objective, max+1 for a minimize objective. Using min-1 for a
        # minimize objective would place the reference on the wrong (better)
        # side and measure the complement region.
        if reference_point is None:
            ref1 = (
                (min(p.objectives[obj1] for p in pareto_front) - 1)
                if max1
                else (max(p.objectives[obj1] for p in pareto_front) + 1)
            )
            ref2 = (
                (min(p.objectives[obj2] for p in pareto_front) - 1)
                if max2
                else (max(p.objectives[obj2] for p in pareto_front) + 1)
            )
        else:
            ref1 = reference_point.get(obj1, 0)
            ref2 = reference_point.get(obj2, 0)

        # Sort so we iterate obj1 from best to worst (descending for maximize,
        # ascending for minimize). On a Pareto front obj2 then moves
        # monotonically from worst (nadir side) to best, which makes the
        # staircase decomposition below exact.
        sorted_points = sorted(
            pareto_front,
            key=lambda p: p.objectives[obj1],
            reverse=max1,
        )

        # Decomposition consistent with the sort (#1940): full width to the
        # reference on obj1 (``abs(curr_obj1 - ref1)``) times the *incremental*
        # slab height on obj2 (``abs(curr_obj2 - prev_obj2)``, prev seeded at
        # ``ref2``). The previous code mixed an incremental width with a full
        # height under a descending sort, double-counting the first slab.
        hypervolume = 0.0
        prev_obj2 = ref2

        for point in sorted_points:
            curr_obj1 = point.objectives[obj1]
            curr_obj2 = point.objectives[obj2]

            width = abs(curr_obj1 - ref1)
            height = abs(curr_obj2 - prev_obj2)

            hypervolume += width * height
            prev_obj2 = curr_obj2

        return hypervolume

    def _approximate_hypervolume(
        self,
        pareto_front: list[ParetoPoint],
        reference_point: dict[str, float] | None,
        objectives: list[str] | None = None,
    ) -> float:
        """Calculate approximate hypervolume for high-dimensional case using Monte Carlo.

        ``objectives`` is the declared objective space; when omitted it falls
        back to the first point's observed keys (backward compatible).
        """
        if not pareto_front:
            return 0.0

        if objectives is None:
            objectives = list(pareto_front[0].objectives.keys())

        # Build the sampling box per-objective from orientation (#1945). The box
        # spans from the *nadir* (reference / worst) to the *ideal* (best +
        # margin) on each objective. A blind ``max + 1`` upper bound inverts the
        # range for a minimize objective whose nadir reference is *larger* than
        # every point (e.g. a user cost/latency reference), so ``uniform(ref,
        # max+1)`` samples a thin sliver and ``abs()`` silently hides it.
        lower_bounds: dict[str, float] = {}
        upper_bounds: dict[str, float] = {}
        for obj in objectives:
            values = [point.objectives[obj] for point in pareto_front]
            maximize = _should_maximize(obj, self.maximize)

            if reference_point is not None and obj in reference_point:
                nadir = reference_point[obj]
            else:
                nadir = (min(values) - 1) if maximize else (max(values) + 1)

            ideal = (max(values) + 1) if maximize else (min(values) - 1)

            # For maximize the ideal is the high end; for minimize it is the low
            # end. Order the bounds so the draw is always over a valid range.
            lower_bounds[obj], upper_bounds[obj] = (
                (nadir, ideal) if maximize else (ideal, nadir)
            )

        dominated_count = ParetoFrontCalculator._count_dominated_samples(
            self, pareto_front, objectives, lower_bounds, upper_bounds
        )

        # Calculate volume of search space
        total_volume = 1.0
        for obj in objectives:
            total_volume *= abs(upper_bounds[obj] - lower_bounds[obj])

        # Approximate hypervolume
        hypervolume = (dominated_count / self.num_samples) * total_volume
        return hypervolume

    def _count_dominated_samples(
        self,
        pareto_front: list[ParetoPoint],
        objectives: list[str],
        lower_bounds: dict[str, float],
        upper_bounds: dict[str, float],
    ) -> int:
        dominated_count = 0
        for _ in range(self.num_samples):
            sample_point = {
                obj: self._rng.uniform(lower_bounds[obj], upper_bounds[obj])
                for obj in objectives
            }
            for pareto_point in pareto_front:
                if self._point_dominates_sample(pareto_point, sample_point):
                    dominated_count += 1
                    break
        return dominated_count

    def _point_dominates_sample(
        self, pareto_point: ParetoPoint, sample_point: dict[str, float]
    ) -> bool:
        """Check if a Pareto point dominates a sample point."""
        for obj, value in pareto_point.objectives.items():
            if obj in sample_point:
                sample_value = sample_point[obj]
                should_maximize = _should_maximize(obj, self.maximize)

                if should_maximize:
                    if value < sample_value:
                        return False
                elif value > sample_value:
                    return False

        return True


class MultiObjectiveMetrics:
    """Calculates various multi-objective optimization metrics."""

    @staticmethod
    def calculate_diversity_metric(pareto_front: list[ParetoPoint]) -> float:
        """Calculate diversity metric for Pareto front.

        Args:
            pareto_front: List of Pareto-optimal points

        Returns:
            Diversity metric (higher is better)
        """
        if len(pareto_front) < 2:
            return 0.0

        objectives = list(pareto_front[0].objectives.keys())

        # Calculate distances between all pairs of points
        distances = []
        for i in range(len(pareto_front)):
            for j in range(i + 1, len(pareto_front)):
                point1 = pareto_front[i]
                point2 = pareto_front[j]

                # Euclidean distance in objective space
                distance = 0.0
                for obj in objectives:
                    if obj in point1.objectives and obj in point2.objectives:
                        diff = point1.objectives[obj] - point2.objectives[obj]
                        distance += diff * diff

                distances.append(math.sqrt(distance))

        if not distances:
            return 0.0

        # Return average distance as diversity metric
        return sum(distances) / len(distances)

    @staticmethod
    def calculate_convergence_metric(
        pareto_front: list[ParetoPoint],
        true_pareto_front: list[ParetoPoint] | None = None,
    ) -> float:
        """Calculate convergence metric for Pareto front.

        Args:
            pareto_front: Calculated Pareto front
            true_pareto_front: True Pareto front (if known)

        Returns:
            Convergence metric (lower is better)
        """
        if true_pareto_front is None:
            # Without true front, use approximation based on front spread
            if len(pareto_front) < 2:
                return float("inf")

            objectives = list(pareto_front[0].objectives.keys())

            # Calculate range in each objective
            total_range = 0.0
            for obj in objectives:
                values = [
                    point.objectives[obj]
                    for point in pareto_front
                    if obj in point.objectives
                ]
                if len(values) > 1:
                    total_range += max(values) - min(values)

            # Smaller ranges indicate better convergence
            return 1.0 / (total_range + 1e-10)

        # Calculate average distance from calculated front to true front
        total_distance = 0.0

        for calc_point in pareto_front:
            min_distance = float("inf")

            for true_point in true_pareto_front:
                distance = 0.0
                common_objectives = set(calc_point.objectives.keys()) & set(
                    true_point.objectives.keys()
                )

                for obj in common_objectives:
                    diff = calc_point.objectives[obj] - true_point.objectives[obj]
                    distance += diff * diff

                distance = math.sqrt(distance)
                min_distance = min(min_distance, distance)

            total_distance += min_distance

        return total_distance / len(pareto_front) if pareto_front else float("inf")


def _declare_schema_objective(
    obj_def: Any,
    objectives: dict[str, float],
    declared_values: dict[str, float],
    weights: dict[str, float],
    minimize_objectives: list[str],
) -> None:
    """Fold one schema objective into the declared values, weights and minimize list."""
    weights[obj_def.name] = obj_def.weight
    if obj_def.name not in objectives:
        return
    value = objectives[obj_def.name]
    if obj_def.orientation == "band":
        band = obj_def.band
        if band is None or band.low is None or band.high is None:
            raise ValueError(
                f"Banded objective {obj_def.name!r} requires a complete target band"
            )
        if band.low <= value <= band.high:
            declared_values[obj_def.name] = 0.0
        else:
            declared_values[obj_def.name] = -float(
                min(abs(value - band.low), abs(value - band.high))
            )
        return
    declared_values[obj_def.name] = value
    if obj_def.orientation == "minimize":
        minimize_objectives.append(obj_def.name)


def _resolve_schema_objectives(
    objectives: dict[str, float], objective_schema: ObjectiveSchema
) -> tuple[dict[str, float], dict[str, float], list[str]]:
    """Return ``(objectives, weights, minimize_objectives)`` from a schema."""
    declared_values: dict[str, float] = {}
    weights: dict[str, float] = {}
    minimize_objectives: list[str] = []

    for obj_def in objective_schema.objectives:
        _declare_schema_objective(
            obj_def, objectives, declared_values, weights, minimize_objectives
        )
    return declared_values, weights, minimize_objectives


def _weighted_totals(
    objectives: dict[str, float],
    weights: dict[str, float],
    minimize_objectives: list[str],
) -> tuple[float, float]:
    """Accumulate ``(total_score, total_weight)`` over the non-None objectives."""
    total_score = 0.0
    total_weight = 0.0

    for obj_name, obj_value in objectives.items():
        # Skip None values
        if obj_value is None:
            continue

        weight = weights.get(obj_name, 1.0)

        # For minimization objectives, we invert the value by using (1 - obj_value)
        # assuming objectives are normalized between 0 and 1, or use negative weight
        if obj_name in minimize_objectives:
            # Use negative objective value for minimization
            total_score += weight * (-obj_value)
        else:
            # Normal maximization
            total_score += weight * obj_value

        total_weight += weight
    return total_score, total_weight


def _equal_weight_mean(
    objectives: dict[str, float], minimize_objectives: list[str]
) -> float:
    """Mean over the non-None objectives with equal weights."""
    valid_objectives = {k: v for k, v in objectives.items() if v is not None}
    if not valid_objectives:
        return 0.0

    # Apply minimization logic for equal weights too
    total_value = 0.0
    for obj_name, obj_value in valid_objectives.items():
        if obj_name in minimize_objectives:
            total_value += -obj_value
        else:
            total_value += obj_value

    return total_value / len(valid_objectives)


def scalarize_objectives(
    objectives: dict[str, float],
    weights: dict[str, float],
    minimize_objectives: list[str] | None = None,
    objective_schema: ObjectiveSchema | None = None,
) -> float:
    """Scalarize multiple objectives using weighted sum.

    Args:
        objectives: Dictionary of objective values
        weights: Dictionary of objective weights
        minimize_objectives: Explicit list of objectives to minimize. An empty
            list deliberately declares all objectives as maximize. When None,
            exact SDK-owned defaults are resolved and unknown names raise.
        objective_schema: ObjectiveSchema with orientations and weights (overrides other params).

    Returns:
        Scalarized objective value
    """
    if not objectives:
        return 0.0

    # Use ObjectiveSchema if provided (overrides other params)
    if objective_schema is not None:
        objectives, weights, minimize_objectives = _resolve_schema_objectives(
            objectives, objective_schema
        )

    # No explicit list: resolve exact SDK-owned defaults. An explicitly empty
    # list remains the deliberate all-maximize declaration.
    elif minimize_objectives is None:
        minimize_objectives = [
            name
            for name in objectives
            if resolve_objective_orientation(name) == "minimize"
        ]

    total_score, total_weight = _weighted_totals(
        objectives, weights, minimize_objectives
    )

    # Handle case where total weight is zero (use equal weights)
    if total_weight == 0:
        return _equal_weight_mean(objectives, minimize_objectives)

    return total_score / total_weight


def normalize_objectives(
    trials: list[TrialResult], objectives: list[str]
) -> dict[str, tuple[float, float]]:
    """Calculate normalization ranges for objectives.

    Args:
        trials: List of trials
        objectives: List of objective names

    Returns:
        Dictionary mapping objective names to (min, max) tuples
    """
    ranges = {}

    for obj in objectives:
        values = []
        for trial in trials:
            if (
                _is_completed_status(getattr(trial, "status", None))
                and trial.metrics
                and obj in trial.metrics
            ):
                values.append(trial.metrics[obj])

        if values:
            min_value = min(values)
            max_value = max(values)

            if math.isclose(min_value, max_value, rel_tol=0.0, abs_tol=1e-12):
                padding = max(1e-9, abs(min_value) * 1e-6)
                ranges[obj] = (min_value - padding, max_value + padding)
            else:
                ranges[obj] = (min_value, max_value)
        else:
            ranges[obj] = (0.0, 1.0)

    return ranges
