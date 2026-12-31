"""TVL 0.9 data models for the Traigent SDK.

This module provides typed data models aligned with the TVL 0.9 specification,
including TVAR declarations, domain specifications, banded objectives,
and promotion policies.

Concept: CONC-TVLSpec
Implements: FUNC-TVLSPEC
Sync: SYNC-OptimizationFlow
"""

from __future__ import annotations

import decimal
import math
import reprlib
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast, runtime_checkable

# Type aliases for TVL type system
TVarType = Literal["bool", "int", "float", "enum", "tuple", "callable"]
DomainKind = Literal["enum", "range", "set", "registry"]
AdjustMethod = Literal["none", "BH", "holm", "bonferroni"]
SUPPORTED_ADJUST_METHODS: tuple[AdjustMethod, ...] = (
    "none",
    "BH",
    "holm",
    "bonferroni",
)
TieBreaker = Literal["min_abs_deviation", "custom"]


def _short(text: Any, limit: int = 80) -> str:
    """Truncate a spec-supplied value echoed into an error message.

    Control characters (NUL, newlines, ...) are escaped repr-style so a value
    cannot reach the message raw.
    """
    shown: str = text if isinstance(text, str) else str(text)
    clipped = len(shown) > limit
    shown = shown[:limit]
    if not shown.isprintable():
        shown = "".join(
            ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii")
            for ch in shown
        )
    return shown + "..." if clipped else shown


_VALUE_REPR = reprlib.Repr()
_VALUE_REPR.maxlevel = 4
_VALUE_REPR.maxlist = _VALUE_REPR.maxtuple = _VALUE_REPR.maxset = 16
_VALUE_REPR.maxdict = 8
_VALUE_REPR.maxstring = _VALUE_REPR.maxother = 80
_VALUE_REPR.maxlong = 40


def _vr(value: Any) -> str:
    """Repr of a spec-supplied value for error text, bounded in size AND work.

    ``repr`` walks the whole unfolded tree, so an aliased value would cost
    exponential time and memory just to format a message.
    """
    try:
        return _short(_VALUE_REPR.repr(value), 200)
    except Exception:  # noqa: BLE001 - formatting must never mask the real error
        return f"<{type(value).__name__}>"


def validate_adjust_method(adjust: Any) -> AdjustMethod:
    """Validate and normalize a promotion-policy adjustment method."""
    if not isinstance(adjust, str) or adjust not in SUPPORTED_ADJUST_METHODS:
        allowed = ", ".join(SUPPORTED_ADJUST_METHODS)
        raise ValueError(  # no-echo-ok: own list of allowed methods
            f"Unsupported promotion_policy.adjust; expected one of: {allowed}"
        )
    return cast(AdjustMethod, adjust)


@dataclass(slots=True)
class DomainSpec:
    """Domain specification for a TVAR.

    Supports four domain kinds from TVL 0.9:
    - enum: Finite set of literal values
    - range: Numeric interval with optional resolution
    - set: Explicit set wrapper
    - registry: External registry reference

    Attributes:
        kind: The type of domain specification.
        values: List of allowed values (for enum/set kinds).
        range: Tuple of (min, max) bounds (for range kind).
        resolution: Optional discretization step for ranges.
        registry: Registry identifier (for registry kind).
        filter: Optional filter expression for registry lookups.
        version: Optional version constraint for registry lookups.
    """

    kind: DomainKind
    values: list[Any] | None = None
    range: tuple[int, int] | tuple[float, float] | None = None
    resolution: float | None = None
    registry: str | None = None
    filter: str | None = None
    version: str | None = None

    def __post_init__(self) -> None:
        """Validate domain specification."""
        if self.kind in ("enum", "set") and not self.values:
            raise ValueError(f"Domain kind '{self.kind}' requires non-empty values")
        if self.kind == "range" and self.range is None:
            raise ValueError("Domain kind 'range' requires a range tuple")
        if self.kind == "registry" and not self.registry:
            raise ValueError("Domain kind 'registry' requires a registry identifier")

    def to_configuration_space_entry(
        self,
    ) -> list[Any] | tuple[int, int] | tuple[float, float] | dict[str, Any]:
        """Convert to Traigent configuration space format.

        Returns:
            List of values for categorical types, or (min, max) tuple for
            numeric. A float range that declares ``resolution`` returns the
            discrete grid ``min, min+resolution, ...`` (never above ``max``).
            An int range with a ``resolution`` above 1 returns the lazy grid
            ``{"type": "int", "low", "high", "step"}`` (``high`` is the last
            grid point), which the optimizers enumerate without building it.
            Without ``resolution`` it stays the continuous ``(min, max)``.
        """
        if self.kind in ("enum", "set"):
            return self.values or []
        if self.kind == "range":
            return self._range_configuration_space_entry()
        if self.kind == "registry":
            raise ValueError(
                "Registry domains must be resolved into concrete values via a "
                "RegistryResolver during spec loading."
            )
        return []

    def _range_configuration_space_entry(
        self,
    ) -> list[Any] | tuple[int, int] | tuple[float, float] | dict[str, Any]:
        """Range-kind half of :meth:`to_configuration_space_entry`."""
        if self.range is None:
            raise ValueError("Range domain has no range defined")
        lo, hi = self.range
        if self.resolution is None:
            return self.range
        if _is_plain_int(lo) and _is_plain_int(hi):
            int_step = _integral_step(self.resolution)
            if int_step is None or int_step <= 0:
                raise ValueError(
                    "Int range domain resolution must be a positive integer"
                )
            # A step of 1 enumerates exactly the integers of the continuous
            # range, so it keeps the (min, max) form it always had.
            if int_step > 1:
                return _int_grid_entry(int(lo), int(hi), int_step)
            return self.range
        if isinstance(lo, float) and isinstance(hi, float):
            step = float(self.resolution)
            if not math.isfinite(step) or step <= 0 or hi < lo:
                raise ValueError("Range domain has invalid resolution or bounds")
            return _float_grid(lo, hi, step, "Range domain")
        return self.range


@dataclass(slots=True)
class TVarDecl:
    """TVAR (Tuned Variable) declaration from TVL 0.9.

    Attributes:
        name: Unique identifier for the TVAR.
        type: Normalized type (bool, int, float, enum, tuple, callable).
        raw_type: Original type string from spec (e.g., "enum[str]").
        domain: Domain specification defining valid values.
        default: Optional default value.
        unit: Optional unit of measurement.
        agent: Optional agent identifier for multi-agent experiments.
    """

    name: str
    type: TVarType
    raw_type: str
    domain: DomainSpec
    default: Any | None = None
    unit: str | None = None
    agent: str | None = None

    def to_configuration_space_entry(
        self,
    ) -> tuple[str, list[Any] | tuple[int, int] | tuple[float, float] | dict[str, Any]]:
        """Convert to Traigent configuration space format.

        Returns:
            Tuple of (name, domain_spec) for configuration space.
        """
        return (self.name, self.domain.to_configuration_space_entry())


@dataclass(slots=True)
class BandTarget:
    """Target band for banded objectives.

    Can be specified either as:
    - An interval [low, high]
    - A center with tolerance (center +/- tol)

    Attributes:
        low: Lower bound of the band.
        high: Upper bound of the band.
        center: Center of the band (alternative to low/high).
        tol: Tolerance around the center (alternative to low/high).
    """

    low: float | None = None
    high: float | None = None
    center: float | None = None
    tol: float | None = None

    def __post_init__(self) -> None:
        """Validate and normalize band target."""
        has_interval = self.low is not None and self.high is not None
        has_center_tol = self.center is not None and self.tol is not None

        if not has_interval and not has_center_tol:
            raise ValueError("BandTarget requires either (low, high) or (center, tol)")

        # Convert center/tol to low/high if needed
        if has_center_tol and not has_interval:
            if self.center is None or self.tol is None:
                raise ValueError(
                    "center and tol must be set when using center/tol mode"
                )
            self.low = self.center - self.tol
            self.high = self.center + self.tol

        # Validate bounds
        if self.low is not None and self.high is not None:
            if self.low >= self.high:
                raise ValueError(
                    f"Band low ({self.low}) must be less than high ({self.high})"
                )

    def contains(self, value: float) -> bool:
        """Check if a value falls within the band.

        Args:
            value: The value to check.

        Returns:
            True if value is within [low, high], False otherwise.
        """
        if self.low is None or self.high is None:
            return False
        return self.low <= value <= self.high

    def deviation(self, value: float) -> float:
        """Calculate the deviation from the band.

        Args:
            value: The value to measure deviation from.

        Returns:
            0 if inside band, positive distance to nearest bound otherwise.
        """
        if self.low is None or self.high is None:
            return float("inf")

        if value < self.low:
            return self.low - value
        if value > self.high:
            return value - self.high
        return 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | list[float]) -> BandTarget:
        """Create BandTarget from dict or list representation.

        Args:
            data: Either [low, high] list or {center, tol}/{low, high} dict.

        Returns:
            BandTarget instance.
        """
        if isinstance(data, list):
            if len(data) != 2:
                raise ValueError("Band target list must have exactly 2 elements")
            return cls(low=float(data[0]), high=float(data[1]))

        if "center" in data and "tol" in data:
            return cls(center=float(data["center"]), tol=float(data["tol"]))

        if "low" in data and "high" in data:
            return cls(low=float(data["low"]), high=float(data["high"]))

        raise ValueError(
            "Band target dict must have either (center, tol) or (low, high)"
        )


CTX_EXT_KEYS = frozenset(
    {"stage_versions", "model_versions", "budget_assumptions", "cost_assumptions"}
)


@dataclass(slots=True)
class RequireCalibration:
    """TVL 1.1 strict evidence mode (RFC 0001 §3.5).

    The mandatory freshness-context core is implicit and immutable;
    ``hash_covered_context`` selects EXTENSION keys only — naming a core key
    here is an error by construction.
    """

    enabled: bool = False
    hash_covered_context: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        invalid = [k for k in self.hash_covered_context if k not in CTX_EXT_KEYS]
        if invalid:
            raise ValueError(
                f"hash_covered_context keys {_short(repr(invalid), 200)} are not extension keys; "  # no-echo-ok: key names from the caller's own spec
                "the mandatory core is not module-configurable"
            )
        if len(self.hash_covered_context) != len(set(self.hash_covered_context)):
            raise ValueError("hash_covered_context keys must be unique")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RequireCalibration:
        enabled = data.get("enabled")
        if not isinstance(enabled, bool):
            raise ValueError("require_calibration.enabled must be a boolean")
        context = data.get("hash_covered_context", [])
        if not isinstance(context, list):
            raise ValueError("hash_covered_context must be a list")
        return cls(enabled=enabled, hash_covered_context=list(context))


@dataclass(slots=True)
class ChanceConstraint:
    """Chance constraint for promotion policy.

    Enforces probabilistic constraints on metrics during promotion.

    Attributes:
        name: Metric identifier to constrain.
        threshold: Allowed violation rate in [0, 1]; the promotion gate passes
            the constraint when the upper confidence bound on the observed
            violation rate is at or below it. ``from_dict`` (the spec and
            discovery path) enforces the range; direct construction does not
            (see ``SafetyConstraint.to_chance_constraint``).
        confidence: Confidence level for the constraint (0 < confidence <= 1).
    """

    name: str
    threshold: float
    confidence: float

    def __post_init__(self) -> None:
        """Validate chance constraint."""
        if not 0 < self.confidence <= 1:
            raise ValueError(f"Confidence must be in (0, 1], got {self.confidence}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChanceConstraint:
        """Create ChanceConstraint from dict representation.

        Traigent#1616: a TVL spec's ``chance_constraints[].threshold`` is a
        probability (``promotion_gate`` compares a Clopper-Pearson bound against
        it), so a spec value outside [0, 1] is rejected here, mirroring the
        canonical TVL lint ``invalid_chance_threshold``. The check covers every
        dict that is parsed here, which means TVL specs and ``promotion_policy``
        dicts returned by hybrid discovery. It is not in ``__post_init__``,
        because ``SafetyConstraint.to_chance_constraint`` builds instances
        directly from metric thresholds that are not bounded to [0, 1] (see
        #2204), and that conversion is out of this fix's scope.
        """
        threshold = float(data["threshold"])
        if not 0 <= threshold <= 1:
            raise ValueError(
                f"chance constraint threshold must be in [0, 1], got {threshold}"
            )
        return cls(
            name=data["name"],
            threshold=threshold,
            confidence=float(data["confidence"]),
        )


@dataclass(slots=True)
class PromotionPolicy:
    """Promotion policy configuration for epsilon-Pareto dominance.

    Controls how candidates are promoted based on statistical testing
    with configurable error rates and effect sizes.

    Attributes:
        dominance: Dominance relation (TVL 0.9 mandates "epsilon_pareto").
        alpha: Family-wise error rate budget (0 < alpha < 1, default 0.05).
        min_effect: Per-objective epsilon tolerances for dominance comparison.
        adjust: Multiple testing adjustment ("none", "BH", "holm", or
            "bonferroni"). Defaults to "holm", matching the canonical
            epsilon-Pareto gate (tvl/python/tvl/promotion.py:200).
        chance_constraints: Hard constraints with confidence thresholds.
        tie_breakers: Secondary ordering rules for ties.
    """

    dominance: Literal["epsilon_pareto"] = "epsilon_pareto"
    alpha: float = 0.05
    min_effect: dict[str, float] = field(default_factory=dict)
    adjust: AdjustMethod = "holm"
    chance_constraints: list[ChanceConstraint] = field(default_factory=list)
    tie_breakers: dict[str, TieBreaker] = field(default_factory=dict)
    require_calibration: RequireCalibration | None = None  # TVL 1.1 strict mode

    def __post_init__(self) -> None:
        """Validate promotion policy."""
        if not 0 < self.alpha < 1:
            raise ValueError(f"Alpha must be in (0, 1), got {self.alpha}")

        self.adjust = validate_adjust_method(self.adjust)

        for name, epsilon in self.min_effect.items():
            if epsilon < 0:
                raise ValueError(
                    f"min_effect for '{_short(name)}' must be non-negative, got {epsilon}"  # no-echo-ok: objective name and a number from the caller's spec
                )

    def get_epsilon(self, objective_name: str, default: float | None = None) -> float:
        """Get the epsilon tolerance for an objective.

        A missing entry is never treated as ``0.0`` (a zero tolerance would let
        the gate promote on any noise-level difference; Traigent#2658).

        Args:
            objective_name: Name of the objective.
            default: Explicit fallback epsilon; when omitted a missing
                objective raises.

        Returns:
            The epsilon tolerance for the objective.

        Raises:
            ValueError: If the objective has no ``min_effect`` entry and no
                explicit ``default`` was given.
        """
        if objective_name in self.min_effect:
            return self.min_effect[objective_name]
        if default is not None:
            return default
        raise ValueError(
            f"PromotionPolicy.min_effect has no entry for objective "
            f"'{_short(objective_name)}' (present keys: "  # no-echo-ok: objective names from the caller's spec
            f"{_short(sorted(self.min_effect), 200)}). "
            "Every objective needs an explicit min_effect; a missing one is "
            "not treated as 0.0."
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PromotionPolicy:
        """Create PromotionPolicy from dict representation."""
        chance_constraints = [
            ChanceConstraint.from_dict(cc) for cc in data.get("chance_constraints", [])
        ]
        require_calibration = None
        if "require_calibration" in data:
            raw = data["require_calibration"]
            if not isinstance(raw, dict):
                raise ValueError("require_calibration must be a mapping")
            require_calibration = RequireCalibration.from_dict(raw)

        return cls(
            dominance=data.get("dominance", "epsilon_pareto"),
            alpha=_real_number(data.get("alpha", 0.05), "alpha"),
            min_effect=data.get("min_effect", {}),
            adjust=data.get("adjust", "holm"),
            chance_constraints=chance_constraints,
            tie_breakers=data.get("tie_breakers", {}),
            require_calibration=require_calibration,
        )


@dataclass(slots=True)
class StructuralConstraint:
    """Structural constraint from TVL 0.9.

    Represents either a standalone expression or a when/then implication.

    Attributes:
        expr: Standalone constraint expression.
        when: Guard/antecedent for conditional constraint.
        then: Consequent for conditional constraint.
        index: Position in the constraints array (for diagnostics).
    """

    expr: str | None = None
    when: str | None = None
    then: str | None = None
    index: int = 0

    def __post_init__(self) -> None:
        """Validate structural constraint."""
        has_expr = self.expr is not None
        has_implication = self.when is not None and self.then is not None

        if not has_expr and not has_implication:
            raise ValueError(
                "StructuralConstraint requires either 'expr' or both 'when' and 'then'"
            )

        if has_expr and has_implication:
            raise ValueError(
                "StructuralConstraint cannot have both 'expr' and 'when/then'"
            )

    def to_rule_expression(self) -> str:
        """Convert to a single rule expression.

        Implications are converted to: not(when) or then

        Returns:
            The constraint as a single expression string.
        """
        if self.expr is not None:
            return self.expr

        # Convert when/then implication to expression
        # when -> then is equivalent to: not(when) or then
        if self.when is None or self.then is None:
            raise ValueError("when and then must be set for implication constraints")
        return f"not ({self.when}) or ({self.then})"

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> StructuralConstraint:
        """Create StructuralConstraint from dict representation."""
        return cls(
            expr=data.get("expr"),
            when=data.get("when"),
            then=data.get("then"),
            index=index,
        )


@dataclass(slots=True)
class DerivedConstraint:
    """Derived constraint from TVL 0.9.

    Derived constraints are linear arithmetic expressions over environment
    symbols (e.g., prices, quotas) that are evaluated at runtime when the
    environment snapshot is known. They compile to decidable SMT fragments
    (QF_LIA/LRA).

    Note: These constraints are stored as data only in Traigent. Actual
    SMT compilation and solving is handled by TVL tools, not the SDK.

    Attributes:
        require: The linear arithmetic expression to satisfy.
        index: Position in the constraints array (for diagnostics).
        description: Optional human-readable description.
    """

    require: str
    index: int = 0
    description: str | None = None

    def __post_init__(self) -> None:
        """Validate derived constraint."""
        if not self.require or not self.require.strip():
            raise ValueError("DerivedConstraint 'require' expression cannot be empty")

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> DerivedConstraint:
        """Create DerivedConstraint from dict representation."""
        require = data.get("require")
        if not isinstance(require, str):
            raise ValueError(
                f"Derived constraint at index {index} requires a 'require' string"
            )
        return cls(
            require=require,
            index=index,
            description=data.get("description"),
        )


@dataclass(slots=True)
class TVLHeader:
    """TVL module header containing metadata.

    Attributes:
        module: Fully-qualified module identifier (e.g., 'corp.product.spec').
        validation: Optional validation configuration for tooling.
    """

    module: str
    skip_budget_checks: bool = False
    skip_cost_estimation: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TVLHeader:
        """Create TVLHeader from dict representation."""
        module = data.get("module")
        if not isinstance(module, str):
            raise ValueError("TVL header requires a 'module' string")

        validation = data.get("validation", {})
        return cls(
            module=module,
            skip_budget_checks=validation.get("skip_budget_checks", False),
            skip_cost_estimation=validation.get("skip_cost_estimation", False),
        )


@dataclass(slots=True)
class EnvironmentSnapshot:
    """Environment snapshot from TVL 0.9.

    The environment snapshot (E_τ) provides symbols used to specialise domains
    and evaluate derived constraints at a specific point in time.

    Attributes:
        snapshot_id: RFC3339 timestamp labeling the environment snapshot.
        components: Implementation-defined map of environment components.
    """

    snapshot_id: str
    components: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnvironmentSnapshot:
        """Create EnvironmentSnapshot from dict representation."""
        snapshot_id = data.get("snapshot_id")
        if not isinstance(snapshot_id, str):
            raise ValueError("Environment requires a 'snapshot_id' string")

        return cls(
            snapshot_id=snapshot_id,
            components=data.get("components", {}),
        )


def _optional_plain_int(data: dict[str, Any], key: str) -> int | None:
    # Only an ABSENT key means "not given"; a present null is a wrong-typed value.
    # The message is fixed on purpose: it must never echo the value or the key.
    if key not in data:
        return None
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "EvaluationSet holdout or evaluation_set integer field must be an integer"
        )
    return value


@dataclass(slots=True)
class EvaluationSetHoldout:
    """Holdout block of an evaluation_set (TVL 1.8). Read and kept, not acted on.

    Attributes:
        dataset: Identifier of the holdout dataset.
        seed: Optional deterministic seed.
        digest: Optional content digest of the holdout dataset.
        examples: Optional number of holdout examples.
        sealed: Optional flag marking the holdout as sealed.
    """

    dataset: str
    seed: int | None = None
    digest: str | None = None
    examples: int | None = None
    sealed: bool | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationSetHoldout:
        """Create EvaluationSetHoldout from dict representation."""
        dataset = data.get("dataset")
        if not isinstance(dataset, str):
            raise ValueError("EvaluationSet 'holdout' requires a 'dataset' string")
        digest: str | None = None
        if "digest" in data:
            digest = data["digest"]
            if not isinstance(digest, str):
                raise ValueError("EvaluationSet holdout 'digest' must be a string")
        sealed: bool | None = None
        if "sealed" in data:
            sealed = data["sealed"]
            if not isinstance(sealed, bool):
                raise ValueError("EvaluationSet holdout 'sealed' must be a boolean")
        return cls(
            dataset=dataset,
            seed=_optional_plain_int(data, "seed"),
            digest=digest,
            examples=_optional_plain_int(data, "examples"),
            sealed=sealed,
        )


@dataclass(slots=True)
class EvaluationSet:
    """Evaluation set definition from TVL 0.9.

    Anchors the dataset and optional randomness seed used in validation runs.

    Attributes:
        dataset: Canonical identifier or URI for the evaluation dataset.
        seed: Optional deterministic seed for stochastic evaluation sets.
        version: Optional dataset version (TVL 1.8), kept as declared.
        examples: Optional number of examples (TVL 1.8), kept as declared.
        holdout: Optional holdout block (TVL 1.8), kept as declared.
    """

    dataset: str
    seed: int | None = None
    version: int | None = None
    examples: int | None = None
    holdout: EvaluationSetHoldout | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationSet:
        """Create EvaluationSet from dict representation."""
        dataset = data.get("dataset")
        if not isinstance(dataset, str):
            raise ValueError("EvaluationSet requires a 'dataset' string")

        seed = data.get("seed")
        if seed is not None and not isinstance(seed, int):
            raise ValueError("EvaluationSet 'seed' must be an integer")

        holdout = None
        if "holdout" in data:
            holdout_data = data["holdout"]
            if not isinstance(holdout_data, dict):
                raise ValueError("EvaluationSet 'holdout' must be a mapping")
            holdout = EvaluationSetHoldout.from_dict(holdout_data)

        return cls(
            dataset=dataset,
            seed=seed,
            version=_optional_plain_int(data, "version"),
            examples=_optional_plain_int(data, "examples"),
            holdout=holdout,
        )


@dataclass(slots=True)
class ConvergenceCriteria:
    """Convergence criteria for exploration from TVL 0.9.

    Attributes:
        metric: Convergence signal monitored (hypervolume_improvement or none).
        window: Sliding window size for convergence metric aggregation.
        threshold: Minimum improvement required to continue exploration.
    """

    metric: str = "hypervolume_improvement"
    window: int = 5
    threshold: float = 0.01

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConvergenceCriteria:
        """Create ConvergenceCriteria from dict representation."""
        return cls(
            metric=data.get("metric", "hypervolume_improvement"),
            window=int(data.get("window", 5)),
            threshold=float(data.get("threshold", 0.01)),
        )


def _optional_budget_int(data: dict[str, Any], key: str) -> int | None:
    """Read an integer budget field without truncating a fraction.

    ``tvl.schema.json`` types ``max_trials`` and ``max_wallclock_s`` as
    integers. ``int()`` alone would turn 1.9 into 1 and report 0.5 as 0, and
    it raises ``OverflowError`` on infinity. Integral floats such as 3.0 are
    accepted, as JSON Schema does.
    """
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(  # no-echo-ok: budget field name and a bool or float
            f"exploration.budgets.{key} must be an integer, got {_short(repr(value))}"
        )
    return int(value)


@dataclass(slots=True)
class ExplorationBudgets:
    """Limits on exploration from TVL 0.9.

    Attributes:
        max_trials: Maximum number of trials permitted.
        max_spend_usd: Planned spend limit in USD; actual spend can exceed it.
        max_wallclock_s: Wall-clock limit in seconds. It sets the run's default
            timeout; an explicit runtime timeout overrides it.
    """

    max_trials: int | None = None
    max_spend_usd: float | None = None
    max_wallclock_s: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExplorationBudgets:
        """Create ExplorationBudgets from dict representation."""
        max_spend = data.get("max_spend_usd")

        return cls(
            max_trials=_optional_budget_int(data, "max_trials"),
            max_spend_usd=float(max_spend) if max_spend is not None else None,
            max_wallclock_s=_optional_budget_int(data, "max_wallclock_s"),
        )

    def __post_init__(self) -> None:
        """Reject budgets the canonical TVL schema rejects.

        Traigent#1616: mirrors ``tvl.schema.json`` ``exploration.budgets``
        minimums (``max_trials >= 1``, ``max_spend_usd >= 0``,
        ``max_wallclock_s >= 1``). A ``max_trials: 0`` budget can never run, so it
        must fail at load time instead of flowing into the runtime overrides.
        """
        if self.max_trials is not None and self.max_trials < 1:
            raise ValueError(
                f"exploration.budgets.max_trials must be >= 1, got {self.max_trials}"
            )
        # ``not >=`` rather than ``<`` so NaN is rejected too.
        if self.max_spend_usd is not None and not self.max_spend_usd >= 0:
            raise ValueError(
                "exploration.budgets.max_spend_usd must be >= 0, "
                f"got {self.max_spend_usd}"
            )
        if self.max_wallclock_s is not None and self.max_wallclock_s < 1:
            raise ValueError(
                "exploration.budgets.max_wallclock_s must be >= 1, "
                f"got {self.max_wallclock_s}"
            )


# Type alias for objectives that can be either standard or banded
ObjectiveType = Literal["standard", "banded"]


def normalize_tvar_type(raw_type: str) -> TVarType | None:
    """Normalize a raw type string to a TVarType.

    Args:
        raw_type: Original type string (e.g., "enum[str]", "float").

    Returns:
        Normalized TVarType, or None if unsupported.
    """
    lowered = raw_type.strip().lower()

    if lowered.startswith("enum"):
        return "enum"
    if lowered.startswith("tuple"):
        return "tuple"
    if lowered.startswith("callable"):
        return "callable"
    if lowered in ("bool", "boolean"):
        return "bool"
    if lowered in ("int", "integer"):
        return "int"
    if lowered in ("float", "number", "continuous"):
        return "float"

    return None


def _coerce_int_bound(tvar_name: str, value: Any, which: str) -> int:
    """Coerce a value to an integer for range bounds.

    Args:
        tvar_name: Name of the TVAR (for error messages).
        value: The value to coerce.
        which: Which bound ("min" or "max") for error messages.

    Returns:
        The coerced integer value.

    Raises:
        ValueError: If the value cannot be coerced to an integer.
        TypeError: If the value is not a valid numeric type.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(  # no-echo-ok: TVAR name, bound name and type name
            f"TVAR '{_short(tvar_name)}' int range bounds must be integers, "
            f"got {type(value).__name__} for {which}"
        )
    if isinstance(value, int):
        return value
    if not isinstance(value, float):
        raise TypeError(
            f"Expected int or float for {which}, got {type(value).__name__}"
        )
    if value.is_integer():
        return int(value)
    raise ValueError(  # no-echo-ok: TVAR name, bound name and a float
        f"TVAR '{_short(tvar_name)}' int range bounds must be integers "
        f"(no truncation), got {which}={_short(repr(value))}"
    )


def _parse_bool_domain(domain_data: Any) -> DomainSpec:
    """Parse domain for boolean type."""
    if domain_data is None:
        return DomainSpec(kind="enum", values=[True, False])
    if isinstance(domain_data, list):
        values = [
            v if isinstance(v, bool) else str(v).lower() == "true" for v in domain_data
        ]
        return DomainSpec(kind="enum", values=values)
    return DomainSpec(kind="enum", values=[True, False])


def _parse_range_domain(
    tvar_name: str, tvar_type: TVarType, domain_data: dict[str, Any]
) -> DomainSpec:
    """Parse range domain specification."""
    range_val = domain_data["range"]
    if not (isinstance(range_val, list) and len(range_val) == 2):
        raise ValueError(  # no-echo-ok: TVAR name from the caller's spec
            f"TVAR '{_short(tvar_name)}' range must be [min, max]"
        )

    range_tuple: tuple[int, int] | tuple[float, float]
    if tvar_type == "int":
        range_tuple = (
            _coerce_int_bound(tvar_name, range_val[0], "min"),
            _coerce_int_bound(tvar_name, range_val[1], "max"),
        )
    else:
        try:
            lo, hi = float(range_val[0]), float(range_val[1])
        except (TypeError, ValueError, OverflowError):
            lo = hi = math.nan
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(  # no-echo-ok: TVAR name from the caller's spec
                f"TVAR '{_short(tvar_name)}' range bounds must be finite numbers"
            )
        range_tuple = (lo, hi)

    return DomainSpec(
        kind="range",
        range=range_tuple,
        resolution=domain_data.get("resolution"),
    )


_MAX_TUPLE_PRODUCT = 10_000  # guard against combinatorial explosion


def _real_number(value: object, field_name: str) -> float:
    """Return ``value`` as a float, rejecting strings and booleans.

    A quoted number such as ``"0.05"`` is a spec error, not a value to coerce.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(  # no-echo-ok: field_name is a code-owned literal ("alpha"); the value is not echoed
            f"{field_name} must be a real number"
        )
    return float(value)


def _is_plain_int(value: object) -> bool:
    """True for an int that is not a bool (bool is an int subclass in Python)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _integral_step(value: object) -> int | None:
    """``value`` as an int step: an int, or an integral float such as ``2.0``.

    JSON Schema reads ``2.0`` as an integer, so a spec that writes it that way
    keeps loading. ``None`` for bool, NaN, inf, fractions and non-numbers.
    """
    if _is_plain_int(value):
        return cast(int, value)
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _int_grid_entry(lo: int, hi: int, step: int) -> dict[str, Any]:
    """Lazy form of the int grid ``lo, lo+step, ... <= hi`` (#3241).

    Materialising the grid is unbounded in the span, so the entry stays a
    ``{"type", "low", "high", "step"}`` dict. ``high`` is rewritten to the last
    grid point: the optimizers append ``high`` when it is off the grid, which
    would add a point the list form never had.
    """
    if hi < lo:
        raise ValueError("Range domain range min must not exceed max")
    last = lo + ((hi - lo) // step) * step
    return {"type": "int", "low": lo, "high": last, "step": step}


def _float_grid(lo: float, hi: float, step: float, label: str) -> list[float]:
    """Enumerate ``lo, lo+step, ...`` up to ``hi`` (never exceeding it).

    The upper bound is emitted only when it lies on the grid. Points are
    computed in exact decimal arithmetic from the shortest repr of the bounds
    and the step, so the first value is ``lo`` exactly, every value lies in
    ``[lo, hi]``, spacing is even at any scale (no fixed rounding precision),
    and ``0.1``-type steps give clean values. A step too fine for float
    precision at ``lo`` would collapse distinct points, so it fails closed.
    """
    with decimal.localcontext() as ctx:
        # Enough digits to add any two finite doubles exactly.
        ctx.prec = 800
        d_lo, d_hi, d_step = (decimal.Decimal(repr(float(v))) for v in (lo, hi, step))
        n_steps = int((d_hi - d_lo) // d_step)
        if n_steps + 1 > _MAX_TUPLE_PRODUCT:
            raise ValueError(f"{label} range enumerates too many grid points")
        values = [float(d_lo + i * d_step) for i in range(n_steps + 1)]
    if len(set(values)) != len(values):
        raise ValueError(f"{label} resolution is finer than float precision allows")
    return values


def _validated_range_bounds(label: str, rng: Any) -> tuple[Any, Any]:
    if not (isinstance(rng, list) and len(rng) == 2):
        raise ValueError(f"{label} range must be [min, max]")
    lo_raw, hi_raw = rng
    if any(isinstance(b, bool) or not isinstance(b, (int, float)) for b in rng):
        raise ValueError(f"{label} range bounds must be numbers")
    if not all(math.isfinite(b) for b in rng):
        raise ValueError(f"{label} range bounds must be finite")
    return lo_raw, hi_raw


def _is_valid_resolution(resolution: Any) -> bool:
    return not (
        isinstance(resolution, bool)
        or not isinstance(resolution, (int, float))
        or not math.isfinite(resolution)
        or resolution <= 0
    )


def _resolution_grid_values(
    label: str, lo_raw: Any, hi_raw: Any, resolution: Any
) -> list[Any]:
    if not _is_valid_resolution(resolution):
        raise ValueError(f"{label} resolution must be a positive number")
    if hi_raw < lo_raw:
        raise ValueError(f"{label} range min must not exceed max")
    vals = _float_grid(float(lo_raw), float(hi_raw), float(resolution), label)
    if (
        isinstance(lo_raw, int)
        and isinstance(hi_raw, int)
        and (isinstance(resolution, int) or float(resolution).is_integer())
    ):
        return [int(v) for v in vals]
    return vals


def _integer_range_values(label: str, lo_raw: Any, hi_raw: Any) -> list[Any]:
    if isinstance(lo_raw, float) or isinstance(hi_raw, float):
        raise ValueError(
            f"{label} has a float range but no 'resolution'; add a "
            "resolution to enumerate grid points"
        )
    if hi_raw < lo_raw:
        raise ValueError(f"{label} range min must not exceed max")
    if hi_raw - lo_raw + 1 > _MAX_TUPLE_PRODUCT:
        raise ValueError(f"{label} range enumerates too many grid points")
    return list(range(int(lo_raw), int(hi_raw) + 1))


def _range_component_values(label: str, comp: dict[str, Any]) -> list[Any]:
    lo_raw, hi_raw = _validated_range_bounds(label, comp["range"])
    resolution = comp.get("resolution")
    if resolution is not None:
        return _resolution_grid_values(label, lo_raw, hi_raw, resolution)
    return _integer_range_values(label, lo_raw, hi_raw)


def _tuple_component_values(name: str, idx: int, comp: Any) -> list[Any]:
    """Resolve one canonical tuple component into its finite domain values."""
    label = f"TVAR '{_short(name)}' tuple component {idx}"
    if isinstance(comp, list):
        return list(comp)
    if not isinstance(comp, dict):
        raise ValueError(f"{label} must be a list or a domain mapping")
    if "values" in comp:
        return list(comp["values"])
    if "set" in comp:
        return list(comp["set"])
    if "components" in comp:
        return _enumerate_tuple_components(name, comp["components"])
    if "registry" in comp:
        raise ValueError(
            f"{label} uses a registry domain, which is not supported inside "
            "tuple components"
        )
    if "range" in comp:
        return _range_component_values(label, comp)
    raise ValueError(f"{label} must define one of values, set, range, or components")


def _enumerate_tuple_components(name: str, components: Any) -> list[Any]:
    """Cartesian product of canonical TVL ``components`` domains (as tuples)."""
    if not isinstance(components, list) or not components:
        raise ValueError(
            f"TVAR '{_short(name)}' tuple domain must define a non-empty "  # no-echo-ok: TVAR name from the caller's spec
            "'components' list"
        )
    import itertools

    axes: list[list[Any]] = []
    size = 1
    for idx, comp in enumerate(components):
        vals = _tuple_component_values(name, idx, comp)
        if not vals:
            raise ValueError(  # no-echo-ok: TVAR name and component index
                f"TVAR '{_short(name)}' tuple component {idx} has empty domain"
            )
        axes.append(vals)
        size *= len(vals)
        if size > _MAX_TUPLE_PRODUCT:
            raise ValueError(
                f"TVAR '{_short(name)}' tuple product size exceeds limit "  # no-echo-ok: TVAR name and own limit
                f"{_MAX_TUPLE_PRODUCT}; reduce component domains"
            )
    return [tuple(combo) for combo in itertools.product(*axes)]


def _parse_dict_domain(
    tvar_name: str, tvar_type: TVarType, domain_data: dict[str, Any]
) -> DomainSpec | None:
    """Parse dict-style domain specification.

    Returns None if the dict format is not recognized.
    """
    if "range" in domain_data:
        return _parse_range_domain(tvar_name, tvar_type, domain_data)
    if "set" in domain_data:
        return DomainSpec(kind="set", values=domain_data["set"])
    if "components" in domain_data and tvar_type == "tuple":
        return DomainSpec(
            kind="enum",
            values=_enumerate_tuple_components(tvar_name, domain_data["components"]),
        )
    if "registry" in domain_data:
        return DomainSpec(
            kind="registry",
            registry=domain_data["registry"],
            filter=domain_data.get("filter"),
            version=domain_data.get("version"),
        )
    return None


def parse_domain_spec(
    tvar_name: str,
    tvar_type: TVarType,
    domain_data: Any,
) -> DomainSpec:
    """Parse domain specification from TVL spec data.

    Args:
        tvar_name: Name of the TVAR (for error messages).
        tvar_type: Normalized type of the TVAR.
        domain_data: Raw domain specification from YAML.

    Returns:
        DomainSpec instance.

    Raises:
        ValueError: If domain specification is invalid.
    """
    # Boolean type has implicit domain
    if tvar_type == "bool":
        return _parse_bool_domain(domain_data)

    # Handle list/array domains (enum values)
    if isinstance(domain_data, list):
        return DomainSpec(kind="enum", values=domain_data)

    # Handle dict domains
    if isinstance(domain_data, dict):
        result = _parse_dict_domain(tvar_name, tvar_type, domain_data)
        if result is not None:
            return result

    raise ValueError(  # no-echo-ok: TVAR name from the caller's spec
        f"TVAR '{_short(tvar_name)}' has invalid domain specification"
    )


@runtime_checkable
class RegistryResolver(Protocol):
    """Protocol for resolving registry domain values.

    Registry domains in TVL 0.9 allow TVARs to reference external registries
    (e.g., model catalogs, scorer registries). This protocol defines the
    interface for resolving those references at runtime.

    Implementers should provide concrete resolution logic for their specific
    registry systems. The resolver is called during spec loading when a
    TVAR has a registry domain.

    Example implementation:
        ```python
        class ModelCatalogResolver:
            def __init__(self, catalog: ModelCatalog):
                self.catalog = catalog

            def resolve(
                self,
                registry_id: str,
                filter_expr: str | None = None,
                version: str | None = None,
            ) -> list[Any]:
                models = self.catalog.list_models()
                if filter_expr:
                    models = [m for m in models if self._matches(m, filter_expr)]
                if version:
                    models = [m for m in models if m.version == version]
                return [m.id for m in models]

            def _matches(self, model, filter_expr: str) -> bool:
                # Parse and evaluate filter expression
                ...
        ```

    Note: Registry resolution is opt-in. If a TVL spec includes a registry
    domain and no resolver is provided to the spec loader, the SDK fails fast.
    """

    def resolve(
        self,
        registry_id: str,
        filter_expr: str | None = None,
        version: str | None = None,
    ) -> list[Any]:
        """Resolve a registry reference to concrete values.

        Args:
            registry_id: Identifier of the registry to query (e.g., "scorers",
                "models", "embeddings").
            filter_expr: Optional filter expression in the TVL filter syntax
                (e.g., "version >= 2", "provider = 'openai'").
            version: Optional version constraint for the registry lookup.

        Returns:
            List of resolved values that can be used as the domain for a TVAR.
            Returns an empty list if the registry is not found or no values
            match the filter.

        Raises:
            ValueError: If the registry_id is invalid or the filter_expr
                contains unsupported syntax.
        """
        ...
