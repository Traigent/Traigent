"""Load and normalize TVL specifications for the Traigent SDK."""

# Traceability: CONC-Layer-Core CONC-Quality-Reliability FUNC-TVLSPEC REQ-TVLSPEC-012 SYNC-OptimizationFlow

from __future__ import annotations

import ast
import copy
import math
import operator
import re
import types
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from traigent.core.objective_directions import resolve_objective_orientation
from traigent.core.objectives import ObjectiveDefinition, ObjectiveSchema
from traigent.utils.exceptions import TVLValidationError
from traigent.utils.logging import get_logger
from traigent.utils.numeric_validation import validate_positive_int

from .models import (
    _MAX_TUPLE_PRODUCT,
    ConvergenceCriteria,
    DerivedConstraint,
    DomainSpec,
    EnvironmentSnapshot,
    EvaluationSet,
    ExplorationBudgets,
    PromotionPolicy,
    RegistryResolver,
    StructuralConstraint,
    TVarDecl,
    TVarType,
    TVLHeader,
    _real_number,
    _short,
    _vr,
    normalize_tvar_type,
    parse_domain_spec,
)

logger = get_logger(__name__)

# Constant for metrics reference detection in constraint expressions
_METRICS_PREFIX = "metrics."
_MISSING = object()


@dataclass(frozen=True, slots=True)
class _TVLSchemaIssue:
    message: str
    severity: Literal["error", "warning"] = "error"


@dataclass(frozen=True, slots=True)
class _AssignmentDomain:
    raw_type: str | None
    domain: Any
    legacy_parameter: bool = False


@dataclass(slots=True)
class TVLBudget:
    """Structured representation of the optimization budget in a TVL spec."""

    max_trials: int | None = None
    parallel_trials: int | None = None
    timeout_seconds: float | None = None
    max_total_examples: int | None = None
    samples_include_pruned: bool | None = None


@dataclass(slots=True)
class CompiledConstraint:
    """Internal representation of a TVL constraint."""

    identifier: str
    description: str
    requires_metrics: bool
    evaluator: Callable[[dict[str, Any], dict[str, Any] | None], bool]
    constraint_type: str

    def to_callable(self) -> Callable[[dict[str, Any], dict[str, Any] | None], bool]:
        """Expose a decorator-compatible callable with metadata attached."""

        def _constraint(
            config: dict[str, Any], metrics: dict[str, Any] | None = None
        ) -> bool:
            return self.evaluator(config, metrics)

        _constraint.__name__ = f"tvl_constraint_{self.identifier}"
        _constraint.__tvl_constraint__ = {  # type: ignore[attr-defined]
            "id": self.identifier,
            "message": self.description,
            "requires_metrics": self.requires_metrics,
            "type": self.constraint_type,
        }
        return _constraint


@dataclass(slots=True)
class TVLSpecArtifact:
    """Normalized view of a TVL spec ready for the decorator/runtime.

    TVL 0.9 compatible artifact containing all parsed spec components.
    """

    path: Path
    configuration_space: dict[str, Any]
    objective_schema: ObjectiveSchema | None
    constraints: list[Callable[[dict[str, Any], dict[str, Any] | None], bool]]
    default_config: dict[str, Any]
    metadata: dict[str, Any]
    budget: TVLBudget
    algorithm: str | None
    promotion_policy: PromotionPolicy | None = None
    tvars: list[TVarDecl] | None = None
    derived_constraints: list[DerivedConstraint] | None = None
    # TVL 0.9 additions
    tvl_header: TVLHeader | None = None
    environment_snapshot: EnvironmentSnapshot | None = None
    # TVL 1.1 additions (RFC 0001) — raw declarations; typed knob bindings
    # are constructed by the traigent.knobs surface, not the loader
    cvars: list[dict[str, Any]] | None = None
    policies: list[dict[str, Any]] | None = None
    evaluation_set: EvaluationSet | None = None
    tvl_version: str | None = None
    convergence: ConvergenceCriteria | None = None
    exploration_budgets: ExplorationBudgets | None = None
    exploration_parallelism: int | None = None
    # Multi-agent support: parameter name -> agent ID mappings
    parameter_agents: dict[str, str] | None = None

    def _apply_legacy_budget_overrides(self, overrides: dict[str, Any]) -> None:
        """Apply legacy budget fields to overrides."""
        if self.algorithm:
            overrides.setdefault("algorithm", self.algorithm)
        if self.budget.max_trials is not None:
            overrides.setdefault("max_trials", self.budget.max_trials)
        if self.budget.timeout_seconds is not None:
            overrides.setdefault("timeout", self.budget.timeout_seconds)
        if self.budget.parallel_trials is not None:
            overrides.setdefault("parallel_trials", self.budget.parallel_trials)
        if self.budget.max_total_examples is not None:
            overrides.setdefault("max_total_examples", self.budget.max_total_examples)
        if self.budget.samples_include_pruned is not None:
            overrides.setdefault(
                "samples_include_pruned", self.budget.samples_include_pruned
            )

    def _apply_exploration_budget_overrides(self, overrides: dict[str, Any]) -> None:
        """Apply TVL 0.9 exploration_budgets to overrides."""
        if self.exploration_budgets is None:
            return
        if self.exploration_budgets.max_trials is not None:
            overrides.setdefault("max_trials", self.exploration_budgets.max_trials)
        if self.exploration_budgets.max_spend_usd is not None:
            overrides.setdefault("cost_limit", self.exploration_budgets.max_spend_usd)
        if self.exploration_budgets.max_wallclock_s is not None:
            overrides.setdefault("timeout", self.exploration_budgets.max_wallclock_s)

    def _convert_parallel_trials_to_config(self, overrides: dict[str, Any]) -> None:
        """Convert parallel_trials to parallel_config structure."""
        if "parallel_trials" not in overrides:
            return
        parallel_trials_value = overrides.get("parallel_trials")
        if "parallel_config" not in overrides:
            if isinstance(parallel_trials_value, int) and parallel_trials_value > 0:
                from traigent.config.parallel import ParallelConfig

                overrides["parallel_config"] = ParallelConfig.from_legacy(
                    parallel_trials=parallel_trials_value
                )
        overrides.pop("parallel_trials", None)

    def runtime_overrides(self) -> dict[str, Any]:
        """Return decorator/runtime overrides derived from the spec."""
        overrides: dict[str, Any] = {}

        # Legacy budget fields first (they take precedence if set)
        self._apply_legacy_budget_overrides(overrides)

        # TVL 0.9 exploration_budgets (only set if not already set by legacy)
        self._apply_exploration_budget_overrides(overrides)

        # TVL 0.9 exploration parallelism
        if self.exploration_parallelism is not None:
            overrides.setdefault("parallel_trials", self.exploration_parallelism)

        # TVL 0.9 convergence criteria
        if self.convergence is not None:
            overrides["convergence_metric"] = self.convergence.metric
            overrides["convergence_window"] = self.convergence.window
            overrides["convergence_threshold"] = self.convergence.threshold

        # TVL 0.9 promotion policy: tie_breakers
        if self.promotion_policy is not None and self.promotion_policy.tie_breakers:
            overrides["tie_breakers"] = self.promotion_policy.tie_breakers

        # Multi-agent: pass TVL parameter_agents for agent configuration
        if self.parameter_agents:
            overrides["tvl_parameter_agents"] = self.parameter_agents

        # Convert parallel_trials to unified parallel_config structure
        self._convert_parallel_trials_to_config(overrides)

        return overrides


def _load_and_parse_yaml(path: Path) -> dict:
    """Load and parse YAML file, returning the raw dictionary."""
    if not path.is_file():
        raise TVLValidationError(f"TVL spec not found: {path}")

    try:
        raw_data = _safe_load_yaml(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise TVLValidationError(  # no-echo-ok: byte offset in the caller's local file only
            f"TVL spec is not valid UTF-8 (undecodable byte at offset {exc.start})"
        ) from exc
    except yaml.YAMLError as exc:  # pragma: no cover - defensive guard
        raise TVLValidationError(
            f"Failed to parse TVL spec: {_exc_text(exc)}"
        ) from exc  # no-echo-ok: YAML problem and position; it can name an alias or tag

    if not isinstance(raw_data, dict):
        raise TVLValidationError("TVL specification must be a mapping")
    return raw_data


# ===== T-5: Early Schema Validation =====

# Known TVL 0.9 section names
_KNOWN_TVL_SECTIONS = frozenset(
    {
        "tvl",
        "tvl_version",
        "tvars",
        "exploration",
        "objectives",
        "constraints",
        "defaults",
        "metadata",
        "environment",  # Environment snapshot (single env)
        "env_snapshot",
        "evaluation_set",
        "promotion_policy",
        "extends",  # Spec-level inheritance
        "safety_constraints",  # Safety constraint definitions
        "cvars",  # TVL 1.1 (RFC 0001): calibrated variables — governed, NOT searched
        "policies",  # TVL 1.1 (RFC 0001): operational policy declarations
        "datasets",  # Dataset references for evaluation
        "evaluators",  # Evaluator definitions
        "composites",  # TVL 1.2+: composite declarations (read, not acted on)
        "requirements",  # TVL 1.3+: runtime requirements (read, not acted on)
        "monitors",  # TVL 1.3+: monitors (read, not acted on)
        "responses",  # TVL 1.3+: responses (read, not acted on)
        "realizations",  # TVL 1.8: realizations (read, not acted on)
        # Extension/metadata sections tolerated by existing SDK TVL fixtures.
        "spec",
        "units",
        "evaluation",
        "promotion",
        "triagent",
        "dvl",
        # Legacy sections (deprecated but still valid)
        "configuration_space",
        "optimization",
    }
)

# Required types for top-level sections
_SECTION_TYPES: dict[str, type | tuple[type, ...]] = {
    "tvl": dict,
    "tvl_version": (str, int, float),
    "tvars": (list, dict),  # TVL 0.9 array or legacy dict format
    "exploration": dict,
    "objectives": (list, dict),
    "constraints": (list, dict),
    "defaults": dict,
    "metadata": dict,
    "environment": dict,  # Environment snapshot
    "env_snapshot": dict,
    "evaluation_set": dict,
    "promotion_policy": dict,
    "extends": str,  # Path to base spec (spec-level inheritance)
    "safety_constraints": list,  # Safety constraint definitions
    "datasets": dict,  # Dataset references for evaluation
    "evaluators": dict,  # Evaluator definitions
    "spec": dict,
    "units": dict,
    "evaluation": dict,
    "promotion": dict,
    "triagent": dict,
    "dvl": dict,
    "configuration_space": dict,
    "optimization": dict,
    "cvars": list,
    "policies": list,
    "composites": list,
    "requirements": list,
    "monitors": list,
    "responses": list,
    "realizations": list,
}


def _check_section_types(data: dict[str, Any]) -> list[str]:
    """Check that known sections have the expected types."""
    issues: list[str] = []
    for section, expected_type in _SECTION_TYPES.items():
        if section not in data:
            continue
        value = data[section]
        if isinstance(value, expected_type):
            continue
        type_names = (
            expected_type.__name__
            if isinstance(expected_type, type)
            else " or ".join(t.__name__ for t in expected_type)
        )
        issues.append(
            f"Section '{section}' should be {type_names}, got {type(value).__name__}"
        )
    return issues


def _schema_messages(
    issues: list[_TVLSchemaIssue], severity: Literal["error", "warning"]
) -> list[str]:
    return [issue.message for issue in issues if issue.severity == severity]


def _format_schema_validation_error(
    errors: list[str], *, path_name: str | None = None
) -> str:
    location = f" in {path_name}" if path_name else ""
    return "TVL schema validation failed" + location + ":\n  - " + "\n  - ".join(errors)


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int_like(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and value.is_integer()


def _default_type_issues(name: str, raw_type: str | None, default: Any) -> list[str]:
    if raw_type is None:
        return []
    normalized_type = normalize_tvar_type(raw_type)
    if normalized_type == "bool" and not isinstance(default, bool):
        return [f"TVAR '{_short(name)}' default {_vr(default)} must be boolean"]
    if normalized_type == "int" and not _is_int_like(default):
        return [f"TVAR '{_short(name)}' default {_vr(default)} must be an integer"]
    if normalized_type == "float" and not _is_numeric(default):
        return [f"TVAR '{_short(name)}' default {_vr(default)} must be numeric"]
    return []


def _validate_choice_membership(
    name: str,
    values: Any,
    default: Any,
    raw_type: str | None,
) -> list[str]:
    issues: list[str] = []
    if not isinstance(values, (list, tuple)):
        return [
            f"TVAR '{_short(name)}' declared domain values must be a list, "
            f"got {type(values).__name__}"
        ]

    normalized_type = normalize_tvar_type(raw_type) if raw_type else None
    if not values and normalized_type != "callable":
        issues.append(f"TVAR '{_short(name)}' declared domain values must be non-empty")

    # A repeated value is a duplicate configuration in grid search. Compare by
    # type and value so that 1 and True stay distinct; quadratic is fine for
    # the handful of values a domain declares.
    seen_values: list[Any] = []
    reported: list[Any] = []
    for value in values:
        key = (type(value), value)
        if key in seen_values:
            if key not in reported:
                issues.append(
                    f"TVAR '{_short(name)}' declared domain repeats {_vr(value)}"
                )
                reported.append(key)
        else:
            seen_values.append(key)

    if default is not _MISSING:
        issues.extend(_default_type_issues(name, raw_type, default))
    if default is not _MISSING and default not in values:
        issues.append(
            f"TVAR '{_short(name)}' default {_vr(default)} is outside declared domain "
            f"{_vr(list(values))}"
        )

    return issues


def _range_bounds_from_domain(domain: dict[str, Any]) -> tuple[Any, Any] | None:
    if "range" in domain:
        range_value = domain["range"]
        if isinstance(range_value, (list, tuple)) and len(range_value) == 2:
            return range_value[0], range_value[1]
        return None
    if "low" in domain and "high" in domain:
        return domain["low"], domain["high"]
    if "min" in domain and "max" in domain:
        return domain["min"], domain["max"]
    if "start" in domain and "end" in domain:
        return domain["start"], domain["end"]
    return None


def _validate_range_membership(
    name: str,
    domain: dict[str, Any],
    default: Any,
    raw_type: str | None,
) -> list[str]:
    issues: list[str] = []
    bounds = _range_bounds_from_domain(domain)
    if bounds is None:
        return [f"TVAR '{_short(name)}' range domain must define two bounds"]

    lower, upper = bounds
    if not _is_numeric(lower) or not _is_numeric(upper):
        return [
            f"TVAR '{_short(name)}' range bounds must be numeric, got {_vr(lower)} and {_vr(upper)}"
        ]

    if lower > upper:
        issues.append(
            f"TVAR '{_short(name)}' range lower bound {_vr(lower)} must be <= "
            f"upper bound {_vr(upper)}"
        )

    resolution = domain.get("resolution")
    if resolution is not None and (
        not _is_numeric(resolution) or cast(float, resolution) <= 0
    ):
        issues.append(
            f"TVAR '{_short(name)}' range resolution must be a positive number"
        )
    elif (
        resolution is not None
        and raw_type is not None
        and normalize_tvar_type(raw_type) == "int"
        and isinstance(resolution, float)
        and not resolution.is_integer()
    ):
        issues.append(
            f"TVAR '{_short(name)}' int range resolution must be a positive integer, "
            f"got {_vr(resolution)}"
        )

    if default is _MISSING:
        return issues

    issues.extend(_default_type_issues(name, raw_type, default))
    if not _is_numeric(default):
        issues.append(
            f"TVAR '{_short(name)}' default {_vr(default)} must be numeric for range domain"
        )
        return issues
    if default < lower or default > upper:
        issues.append(
            f"TVAR '{_short(name)}' default {_vr(default)} is outside declared domain "
            f"[{_vr(lower)}, {_vr(upper)}]"
        )

    return issues


def _validate_tuple_components(
    name: str, domain: dict[str, Any], default: Any
) -> list[str]:
    """Validate a canonical tuple ``components`` domain and default membership."""
    from traigent.tvl.models import _enumerate_tuple_components

    try:
        values = _enumerate_tuple_components(name, domain["components"])
    except ValueError as exc:
        return [str(exc)]
    if default is _MISSING:
        return []
    candidate = tuple(default) if isinstance(default, list) else default
    if candidate not in values:
        return [
            f"TVAR '{_short(name)}' default {_vr(default)} is outside declared tuple domain"
        ]
    return []


def _validate_domain_structure(
    name: str,
    domain: Any,
    *,
    raw_type: str | None = None,
    default: Any = _MISSING,
) -> list[str]:
    """Validate a domain spec structure and optional default membership."""
    normalized_type = normalize_tvar_type(raw_type) if raw_type else None
    if domain is None:
        if normalized_type == "bool":
            if default is _MISSING:
                return []
            return _default_type_issues(name, raw_type, default)
        return [f"TVAR '{_short(name)}' missing required 'domain' field"]

    if isinstance(domain, (list, tuple)):
        return _validate_choice_membership(name, domain, default, raw_type)

    if isinstance(domain, dict):
        return _validate_dict_domain(
            name, domain, normalized_type, raw_type=raw_type, default=default
        )

    return [
        f"TVAR '{_short(name)}' domain should be dict, list, or tuple, "
        f"got {type(domain).__name__}"
    ]


def _validate_dict_domain(
    name: str,
    domain: dict[str, Any],
    normalized_type: str | None,
    *,
    raw_type: str | None,
    default: Any,
) -> list[str]:
    issues: list[str] = []
    valid_types = {"range", "choices", "registry"}
    domain_type = domain.get("type")
    if domain_type is not None and domain_type not in valid_types:
        issues.append(
            f"TVAR '{_short(name)}' has invalid domain type '{_short(domain_type)}'. "
            f"Valid: {valid_types}"
        )

    if "range" in domain or domain_type == "range":
        issues.extend(_validate_range_membership(name, domain, default, raw_type))
        return issues
    if "set" in domain:
        issues.extend(
            _validate_choice_membership(name, domain["set"], default, raw_type)
        )
        return issues
    if "values" in domain or domain_type == "choices":
        issues.extend(
            _validate_choice_membership(name, domain.get("values"), default, raw_type)
        )
        return issues
    if "registry" in domain or domain_type == "registry":
        return issues
    if "components" in domain and normalized_type == "tuple":
        return _validate_tuple_components(name, domain, default)

    issues.append(
        f"TVAR '{_short(name)}' domain must define one of range, set, values, "
        "registry, or (tuple types) components"
    )
    return issues


def _legacy_parameter_type(definition: dict[str, Any]) -> str | None:
    parameter_type = definition.get("type")
    if isinstance(parameter_type, str) and parameter_type:
        return parameter_type.lower()
    if "values" in definition:
        return "categorical"
    if "range" in definition:
        return "continuous"
    return None


def _validate_legacy_parameter_default(
    name: str, definition: dict[str, Any], default: Any
) -> list[str]:
    parameter_type = _legacy_parameter_type(definition)
    if parameter_type in {"categorical", "discrete"}:
        return _validate_choice_membership(
            name, definition.get("values"), default, "enum"
        )
    if parameter_type in {"continuous", "float"}:
        return _validate_range_membership(name, definition, default, "float")
    if parameter_type in {"integer", "int"}:
        return _validate_range_membership(name, definition, default, "int")
    if parameter_type in {"boolean", "bool"}:
        return _default_type_issues(name, "bool", default)
    return []


def _parameter_domain_issues(name: Any, definition: Any) -> list[str]:
    if not isinstance(name, str):
        return [
            f"Configuration parameter name must be string, got {type(name).__name__}"
        ]
    if not isinstance(definition, dict):
        return [f"Parameter '{_short(name)}' must be defined as a mapping"]

    parameter_type = _legacy_parameter_type(definition)
    if parameter_type is None:
        return [f"Parameter '{_short(name)}' must define 'type', 'values', or 'range'"]
    if parameter_type in {"categorical", "discrete"}:
        return _validate_choice_membership(
            name,
            definition.get("values"),
            definition.get("default", _MISSING),
            "enum",
        )
    if parameter_type in {"continuous", "float"}:
        return _validate_range_membership(
            name, definition, definition.get("default", _MISSING), "float"
        )
    if parameter_type in {"integer", "int"}:
        return _validate_range_membership(
            name, definition, definition.get("default", _MISSING), "int"
        )
    if parameter_type in {"boolean", "bool"}:
        if "default" in definition:
            return _default_type_issues(name, "bool", definition["default"])
        return []
    return [
        f"Unsupported parameter type '{_short(parameter_type)}' for '{_short(name)}'"
    ]


def _validate_configuration_space_domains(
    config_space: dict[str, Any],
) -> list[str]:
    issues: list[str] = []
    for name, definition in config_space.items():
        issues.extend(_parameter_domain_issues(name, definition))
    return issues


def _tvar_assignment_domain(tvar_def: dict[str, Any]) -> _AssignmentDomain:
    raw_type = tvar_def.get("type")
    return _AssignmentDomain(
        raw_type=raw_type if isinstance(raw_type, str) else None,
        domain=tvar_def.get("domain"),
    )


def _collect_list_tvar_domains(
    tvars: list[Any], domains: dict[str, _AssignmentDomain]
) -> None:
    for tvar_def in tvars:
        if not isinstance(tvar_def, dict):
            continue
        name = tvar_def.get("name")
        if isinstance(name, str) and name:
            domains[name] = _tvar_assignment_domain(tvar_def)


def _collect_tvar_domains(tvars: Any, domains: dict[str, _AssignmentDomain]) -> None:
    if isinstance(tvars, dict):
        for name, tvar_def in tvars.items():
            if isinstance(name, str) and isinstance(tvar_def, dict):
                domains[name] = _tvar_assignment_domain(tvar_def)
    elif isinstance(tvars, list):
        _collect_list_tvar_domains(tvars, domains)


def _collect_legacy_parameter_domains(
    config_space: Any, domains: dict[str, _AssignmentDomain]
) -> None:
    if not isinstance(config_space, dict):
        return
    for name, definition in config_space.items():
        if isinstance(name, str) and isinstance(definition, dict):
            domains[name] = _AssignmentDomain(
                raw_type=_legacy_parameter_type(definition),
                domain=definition,
                legacy_parameter=True,
            )


def _collect_assignment_domains(data: dict[str, Any]) -> dict[str, _AssignmentDomain]:
    domains: dict[str, _AssignmentDomain] = {}
    _collect_tvar_domains(data.get("tvars"), domains)
    _collect_legacy_parameter_domains(data.get("configuration_space"), domains)
    return domains


def _validate_assignment_against_domain(
    name: str,
    value: Any,
    domain: _AssignmentDomain,
) -> list[str]:
    if domain.legacy_parameter:
        return _validate_legacy_parameter_default(
            name, cast(dict[str, Any], domain.domain), value
        )
    return _validate_domain_structure(
        name,
        domain.domain,
        raw_type=domain.raw_type,
        default=value,
    )


def _validate_defaults_section(
    defaults: Any, domains: dict[str, _AssignmentDomain]
) -> list[str]:
    if defaults is None:
        return []
    if not isinstance(defaults, dict):
        return [f"defaults should be dict, got {type(defaults).__name__}"]
    if not domains:
        return []

    issues: list[str] = []
    for name, value in defaults.items():
        if not isinstance(name, str):
            issues.append(f"default key must be string, got {type(name).__name__}")
            continue
        domain = domains.get(name)
        if domain is None:
            issues.append(f"defaults contains unknown TVAR '{_short(name)}'")
            continue
        issues.extend(_validate_assignment_against_domain(name, value, domain))
    return issues


def _collect_tvl_schema_issues(data: dict[str, Any]) -> list[_TVLSchemaIssue]:
    errors: list[str] = []

    # Check for unknown top-level sections
    unknown_sections = set(data.keys()) - _KNOWN_TVL_SECTIONS
    if unknown_sections:
        errors.append(
            f"Unknown top-level sections: {sorted(unknown_sections)}. "
            f"Valid sections: {sorted(_KNOWN_TVL_SECTIONS)}"
        )

    errors.extend(_check_section_types(data))

    # Validate tvars structure if present
    if "tvars" in data:
        tvars = data["tvars"]
        if isinstance(tvars, dict):
            errors.extend(_validate_tvars_structure(tvars))
        elif isinstance(tvars, list):
            errors.extend(_validate_tvars_list_structure(tvars))

    if "configuration_space" in data and isinstance(data["configuration_space"], dict):
        errors.extend(
            _validate_configuration_space_domains(data["configuration_space"])
        )

    assignment_domains = _collect_assignment_domains(data)
    if "defaults" in data:
        errors.extend(_validate_defaults_section(data["defaults"], assignment_domains))

    # Validate objectives structure if present
    if "objectives" in data:
        errors.extend(_validate_objectives_structure(data["objectives"]))

    # Validate constraints structure if present
    if "constraints" in data:
        errors.extend(_validate_constraints_structure(data["constraints"]))

    # Validate exploration section if present
    if "exploration" in data and isinstance(data["exploration"], dict):
        errors.extend(_validate_exploration_structure(data["exploration"]))

    return [_TVLSchemaIssue(message=message, severity="error") for message in errors]


def validate_tvl_schema(
    data: dict[str, Any],
    *,
    strict: bool = False,
    include_warnings: bool = False,
) -> list[str]:
    """Validate TVL spec structure before detailed parsing (T-5).

    Performs early validation to catch obvious errors like invalid section
    names, missing required fields, incorrect types, etc. This provides
    clearer error messages than later parsing failures.

    Args:
        data: Parsed YAML data (raw dictionary).
        strict: If True, raise TVLValidationError on error-severity issues.
                If False, return validation messages but don't raise.
        include_warnings: If True, include warning-severity schema messages in
            the returned list. Strict mode still raises only on errors.

    Returns:
        List of validation error messages found.

    Raises:
        TVLValidationError: If strict=True and validation errors are found.

    Example::

        data = yaml.safe_load(path.read_text())
        issues = validate_tvl_schema(data)
        if issues:
            print("Warnings:", issues)
    """
    schema_issues = _collect_tvl_schema_issues(data)
    errors = _schema_messages(schema_issues, "error")
    if strict and errors:
        raise TVLValidationError(_format_schema_validation_error(errors))

    messages = errors
    if include_warnings:
        messages = messages + _schema_messages(schema_issues, "warning")
    return messages


def _validate_tvl_schema_or_raise(data: dict[str, Any], *, path_name: str) -> None:
    schema_issues = _collect_tvl_schema_issues(data)
    schema_errors = _schema_messages(schema_issues, "error")
    schema_warnings = _schema_messages(schema_issues, "warning")
    for warning in schema_warnings:
        logger.warning("TVL schema warning in %s: %s", path_name, warning)
    if schema_errors:
        raise TVLValidationError(
            _format_schema_validation_error(schema_errors, path_name=path_name)
        )


def _validate_tvars_structure(tvars: dict[str, Any]) -> list[str]:
    """Validate structure of tvars section (legacy dict format)."""
    issues: list[str] = []

    for name, tvar_def in tvars.items():
        if not isinstance(name, str):
            issues.append(f"TVAR name must be string, got {type(name).__name__}")
            continue

        if not isinstance(tvar_def, dict):
            issues.append(f"TVAR '{_short(name)}' definition must be a dict")
            continue

        raw_type = tvar_def.get("type")
        issues.extend(
            _validate_domain_structure(
                name,
                tvar_def.get("domain"),
                raw_type=raw_type if isinstance(raw_type, str) else None,
                default=tvar_def.get("default", _MISSING),
            )
        )

    return issues


def _validate_tvar_type_field(name: str, tvar_def: dict[str, Any]) -> list[str]:
    """Validate the 'type' field of a TVAR definition."""
    tvar_type = tvar_def.get("type")
    if not isinstance(tvar_type, str):
        return [f"TVAR '{_short(name)}' missing required 'type' string"]
    normalized_type = normalize_tvar_type(tvar_type)
    valid_types = {"float", "int", "str", "bool", "categorical", "registry"}
    extended_normalized = {"enum", "tuple", "callable"}
    if (
        tvar_type.lower() not in valid_types
        and normalized_type not in extended_normalized
    ):
        return [
            f"TVAR '{_short(name)}' has invalid type '{_short(tvar_type)}'. Valid: {valid_types}"
        ]
    return []


def _validate_tvars_list_structure(tvars: list[Any]) -> list[str]:
    """Validate structure of tvars section (TVL 0.9 array format)."""
    issues: list[str] = []
    first_index: dict[str, int] = {}

    for idx, tvar_def in enumerate(tvars):
        if not isinstance(tvar_def, dict):
            issues.append(
                f"TVAR at index {idx} must be a dict, got {type(tvar_def).__name__}"
            )
            continue

        name = tvar_def.get("name")
        if not isinstance(name, str) or not name:
            issues.append(f"TVAR at index {idx} missing required 'name' string")
            name = f"<index {idx}>"
        elif name in first_index:
            # Last-wins would silently drop the earlier domain from
            # configuration_space while both entries stay in tvars.
            issues.append(
                f"duplicate TVAR name '{_short(name)}' at tvars[{idx}] "
                f"(first declared at tvars[{first_index[name]}])"
            )
        else:
            first_index[name] = idx

        issues.extend(_validate_tvar_type_field(name, tvar_def))
        raw_type = tvar_def.get("type")
        issues.extend(
            _validate_domain_structure(
                name,
                tvar_def.get("domain"),
                raw_type=raw_type if isinstance(raw_type, str) else None,
                default=tvar_def.get("default", _MISSING),
            )
        )

    return issues


_VALID_DIRECTIONS = frozenset({"maximize", "minimize"})


def _is_member(value: Any, allowed: frozenset[str]) -> bool:
    """``value in allowed`` for spec-supplied values (lists/maps are unhashable)."""
    return isinstance(value, str) and value in allowed


def _validate_objective_list_entry(i: int, obj: Any) -> list[str]:
    """Validate a single objective entry in list format."""
    if isinstance(obj, str):
        return []
    if not isinstance(obj, dict):
        return [f"Objective {i} should be string or dict, got {type(obj).__name__}"]
    issues: list[str] = []
    if "name" not in obj:
        issues.append(f"Objective {i} missing 'name' field")
    if "direction" in obj and not _is_member(obj["direction"], _VALID_DIRECTIONS):
        issues.append(
            f"Objective {i} has invalid direction '{_short(obj['direction'])}'"
        )
    return issues


def _validate_objective_dict_entry(name: str, obj_def: Any) -> list[str]:
    """Validate a single objective entry in dict format."""
    if not isinstance(obj_def, dict) or "direction" not in obj_def:
        return []
    if not _is_member(obj_def["direction"], _VALID_DIRECTIONS):
        return [
            f"Objective '{_short(name)}' has invalid direction '{_short(obj_def['direction'])}'"
        ]
    return []


def _validate_objectives_structure(objectives: Any) -> list[str]:
    """Validate structure of objectives section."""
    if isinstance(objectives, list):
        issues: list[str] = []
        for i, obj in enumerate(objectives):
            issues.extend(_validate_objective_list_entry(i, obj))
        return issues
    if isinstance(objectives, dict):
        issues = []
        for name, obj_def in objectives.items():
            issues.extend(_validate_objective_dict_entry(name, obj_def))
        return issues
    return []


_VALID_CONSTRAINT_TYPES = frozenset(
    {"structural", "derived", "expression", "conditional", "forbidden"}
)


def _validate_constraint_list_entry(i: int, constraint: Any) -> list[str]:
    """Validate a single constraint entry in list format."""
    if not isinstance(constraint, dict):
        if isinstance(constraint, str):
            return []
        return [
            f"Constraint {i} should be string or dict, got {type(constraint).__name__}"
        ]
    issues: list[str] = []
    if "type" in constraint and not _is_member(
        constraint["type"], _VALID_CONSTRAINT_TYPES
    ):
        issues.append(f"Constraint {i} has invalid type '{_short(constraint['type'])}'")
    ctype = constraint.get("type")
    if ctype in ("structural", "derived") and "require" not in constraint:
        issues.append(f"{ctype.title()} constraint {i} missing 'require' field")
    return issues


def _validate_constraints_structure(constraints: Any) -> list[str]:
    """Validate structure of constraints section."""
    if isinstance(constraints, list):
        issues: list[str] = []
        for i, constraint in enumerate(constraints):
            issues.extend(_validate_constraint_list_entry(i, constraint))
        return issues
    if isinstance(constraints, dict):
        issues = []
        if "structural" in constraints and not isinstance(
            constraints["structural"], list
        ):
            issues.append("constraints.structural should be a list")
        if "derived" in constraints and not isinstance(constraints["derived"], list):
            issues.append("constraints.derived should be a list")
        return issues
    return []


def _positive_number_issues(
    field: str,
    value: Any,
    *,
    integer: bool,
    allow_zero: bool = False,
    allow_wrapper: bool = False,
) -> list[str]:
    """Report a value that is not a finite positive number (bool is rejected).

    ``allow_wrapper`` accepts the ``{value: N}`` form, only for fields whose
    parser unwraps it (see ``_extract_numeric_field``).
    """
    kind = "integer" if integer else "number"
    if allow_wrapper and isinstance(value, dict) and set(value) == {"value"}:
        value = value["value"]
    valid_type = isinstance(value, int) if integer else isinstance(value, (int, float))
    if isinstance(value, bool) or not valid_type:
        return [f"{field} should be {kind}, got {_vr(value)}"]
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        bound = "non-negative" if allow_zero else "positive"
        return [f"{field} should be a {bound} {kind}, got {_vr(value)}"]
    return []


def _validate_exploration_budgets(budgets: Any) -> list[str]:
    """Validate exploration.budgets (TVL 0.9) values.

    Range and integrality rules live in ``ExplorationBudgets`` (#1616); this
    only rejects what it would silently coerce: quoted numbers, other
    non-numeric types, and a non-finite ``max_spend_usd``.
    """
    if budgets is None:
        return []
    if not isinstance(budgets, dict):
        return ["exploration.budgets should be a mapping"]
    issues: list[str] = []
    for key in ("max_trials", "max_spend_usd", "max_wallclock_s"):
        value = budgets.get(key)
        if value is None:
            continue
        field = f"exploration.budgets.{key}"
        if isinstance(value, bool):
            # ExplorationBudgets rejects bool for the integer fields with its own
            # message (#1616); max_spend_usd would otherwise coerce True to 1.0.
            if key == "max_spend_usd":
                issues.append(f"{field} should be a number, got {_vr(value)}")
        elif not isinstance(value, (int, float)):
            issues.append(f"{field} should be a number, got {_vr(value)}")
        elif key == "max_spend_usd" and not math.isfinite(value):
            issues.append(f"{field} should be a finite number, got {_vr(value)}")
    return issues


def _validate_exploration_budget(budget: Any) -> list[str]:
    """Validate exploration.budget values (no silent dropping of bad values)."""
    if budget is None:
        return []
    if not isinstance(budget, dict):
        return ["exploration.budget should be a mapping"]
    issues: list[str] = []
    # The parsers unwrap {value: N} for these three only.
    for key, integer, wrapper in (
        ("max_trials", True, True),
        ("timeout_seconds", False, True),
        ("max_total_examples", True, True),
        ("parallel_trials", True, False),
    ):
        if key in budget:
            issues.extend(
                _positive_number_issues(
                    f"exploration.budget.{key}",
                    budget[key],
                    integer=integer,
                    allow_wrapper=wrapper,
                )
            )
    if "samples_include_pruned" in budget and not isinstance(
        budget["samples_include_pruned"], bool
    ):
        issues.append(
            "exploration.budget.samples_include_pruned should be boolean, "
            f"got {_vr(budget['samples_include_pruned'])}"
        )
    return issues


def _validate_exploration_structure(exploration: dict[str, Any]) -> list[str]:
    """Validate structure of exploration section."""
    issues: list[str] = []

    # Known exploration fields
    known_fields = {
        "budget",
        "algorithm",
        "convergence",
        "budgets",
        "parallelism",
        "max_trials",
        "timeout",
        "parallel_trials",
    }
    unknown = set(exploration.keys()) - known_fields
    if unknown:
        # Just a warning, not critical
        pass  # Allow unknown fields for extensibility

    # Validate budget if present
    if "budget" in exploration:
        issues.extend(_validate_exploration_budget(exploration["budget"]))

    # Validate TVL 0.9 budgets if present
    if "budgets" in exploration:
        issues.extend(_validate_exploration_budgets(exploration["budgets"]))

    # Validate parallelism if present
    if "parallelism" in exploration:
        parallelism = exploration["parallelism"]
        if parallelism is not None and not isinstance(parallelism, dict):
            issues.append("exploration.parallelism should be a mapping")
        elif isinstance(parallelism, dict) and "max_parallel_trials" in parallelism:
            issues.extend(
                _positive_number_issues(
                    "exploration.parallelism.max_parallel_trials",
                    parallelism["max_parallel_trials"],
                    integer=True,
                )
            )

    # Validate convergence if present
    if "convergence" in exploration:
        convergence = exploration["convergence"]
        if (
            isinstance(convergence, dict)
            and "threshold" in convergence
            and not isinstance(convergence["threshold"], (int, float))
        ):
            issues.append("exploration.convergence.threshold should be numeric")

    return issues


def _parse_config_space_format(
    resolved: dict,
    registry_resolver: RegistryResolver | None,
) -> tuple[list | None, dict, dict, dict]:
    """Parse configuration space in either TVL 0.9 (tvars) or legacy format."""
    has_tvars = "tvars" in resolved
    has_config_space = "configuration_space" in resolved

    if has_tvars and has_config_space:
        raise TVLValidationError(
            "TVL spec contains both 'tvars' (TVL 0.9) and 'configuration_space' "
            "(legacy). Please remove 'configuration_space' to use the new format."
        )

    if has_tvars:
        tvars, config_space, defaults, units = _parse_tvars(
            resolved, registry_resolver=registry_resolver
        )
        return tvars, config_space, defaults, units

    if has_config_space:
        warnings.warn(
            "TVL spec uses legacy 'configuration_space' format. "
            "This format is deprecated in TVL 0.9; migrate to 'tvars'.",
            DeprecationWarning,
            stacklevel=3,
        )
        config_space, defaults, units = _parse_configuration_space(resolved)
        return None, config_space, defaults, units

    # Empty spec - no configuration space defined
    return None, {}, {}, {}


def _parse_exploration_section(
    resolved: dict,
) -> tuple[
    TVLBudget,
    str | None,
    ConvergenceCriteria | None,
    ExplorationBudgets | None,
    int | None,
]:
    """Parse exploration/optimization section, handling legacy format."""
    has_exploration = "exploration" in resolved
    has_optimization = "optimization" in resolved

    if has_exploration and has_optimization:
        raise TVLValidationError(
            "TVL spec contains both 'exploration' and 'optimization' sections. "
            "Use only 'exploration' (TVL 0.9) or 'optimization' (legacy), not both."
        )

    if has_optimization and not has_exploration:
        warnings.warn(
            "TVL spec uses legacy 'optimization' section. "
            "This format is deprecated in TVL 0.9; migrate to 'exploration'.",
            DeprecationWarning,
            stacklevel=3,
        )

    exploration_section = resolved.get("exploration") or resolved.get("optimization")
    budget = _parse_budget(exploration_section)
    algorithm = _resolve_algorithm(exploration_section)
    convergence = _parse_convergence(exploration_section)
    exploration_budgets = _parse_exploration_budgets(exploration_section)
    exploration_parallelism = _parse_exploration_parallelism(exploration_section)
    return budget, algorithm, convergence, exploration_budgets, exploration_parallelism


# Limits on one tvar definition (or configuration value), counted over the
# UNFOLDED tree: a node reachable through N references is visited N times, so
# aliased or self-referencing YAML cannot hide work behind shared nodes.
#   * strings: at most 1 MiB of characters cumulatively per value, counted per
#     reference (500 aliases of a 1 MiB string are 500 MiB, not 1 MiB);
#   * list/tuple/dict containers: at most 65536 visits per value;
#   * every element (container, scalar or dict key) at most 1 MiB visits per
#     value, and 2 MiB visits across all the values of one spec or config.
_MAX_SPEC_STRING_CHARS = 1024 * 1024
_MAX_SPEC_CONTAINER_VISITS = 65536
_MAX_SPEC_ELEMENT_VISITS = 1024 * 1024
_MAX_SPEC_TOTAL_ELEMENT_VISITS = 2 * 1024 * 1024
_MAX_YAML_MERGED_MAPPING_ENTRIES = 65536
_MAX_YAML_NESTING_DEPTH = 100
_YAML_MERGE_LIMIT_MESSAGE = (
    "A YAML mapping built with merge keys (<<) is limited to "
    f"{_MAX_YAML_MERGED_MAPPING_ENTRIES} entries, counting each merged reference "
    "in the whole document"
)
_YAML_DEPTH_LIMIT_MESSAGE = (
    f"YAML nesting in a TVL document is limited to {_MAX_YAML_NESTING_DEPTH} levels"
)


def _check_value_size(
    value: Any,
    *,
    check_ints: bool,
    total_budget: list[int] | None = None,
    where: str = "a tvar or configuration value",
    total_where: str | None = None,
) -> None:
    """Bound one tvar/config value, counting every reference to a shared node.

    Iterative (no recursion, no id()-based de-duplication) and it stops at the
    first breach, so work stays proportional to the limits however the value is
    aliased. ``total_budget`` is a one-item list of element visits left across
    several values (see ``_check_values_size``).
    """
    stack: list[Any] = [value]
    chars = 0
    containers = 0
    elements = 0
    while stack:
        node = stack.pop()
        elements += 1
        if isinstance(node, str):
            chars += len(node)
            if chars > _MAX_SPEC_STRING_CHARS:
                raise TVLValidationError(  # no-echo-ok: own description, spec section name and limit only
                    f"String values in {where} are limited to "
                    f"{_MAX_SPEC_STRING_CHARS} characters in total, counting each "
                    "reference to a shared string"
                )
        elif isinstance(node, (dict, list, tuple)):
            containers += 1
            if containers > _MAX_SPEC_CONTAINER_VISITS:
                raise TVLValidationError(  # no-echo-ok: own description, spec section name and limit only
                    f"{where[0].upper()}{where[1:]} is limited to "
                    f"{_MAX_SPEC_CONTAINER_VISITS} nested lists, tuples or mappings "
                    "in total, counting each reference to a shared one"
                )
            if isinstance(node, dict):
                stack.extend(node.keys())
                stack.extend(node.values())
            else:
                stack.extend(node)
            if len(stack) > _MAX_SPEC_ELEMENT_VISITS:
                raise TVLValidationError(  # no-echo-ok: own description, spec section name and limit only
                    f"{where[0].upper()}{where[1:]} is limited to "
                    f"{_MAX_SPEC_ELEMENT_VISITS} elements"
                )
        elif (
            check_ints
            and isinstance(node, int)
            and not isinstance(node, bool)
            and node.bit_length() > _MAX_CONSTRAINT_INT_BITS
        ):
            raise TVLValidationError(  # no-echo-ok: own description, spec section name and limit only
                f"Integer value in {where} is limited to "
                f"{_MAX_CONSTRAINT_INT_BITS} bits"
            )
        if elements > _MAX_SPEC_ELEMENT_VISITS:
            raise TVLValidationError(  # no-echo-ok: own description, spec section name and limit only
                f"{where[0].upper()}{where[1:]} is limited to "
                f"{_MAX_SPEC_ELEMENT_VISITS} elements"
            )
        if total_budget is not None:
            total_budget[0] -= 1
            if total_budget[0] < 0:
                scope = total_where or where
                verb = "are" if scope.endswith("values") else "is"
                raise TVLValidationError(  # no-echo-ok: own description, spec section name and limit only
                    f"{scope[0].upper()}{scope[1:]} {verb} limited to "
                    f"{_MAX_SPEC_TOTAL_ELEMENT_VISITS} elements in total, counting "
                    "each reference to a shared node"
                )


def _check_values_size(values: Any, *, check_ints: bool) -> None:
    """``_check_value_size`` over several values sharing one total element budget."""
    budget = [_MAX_SPEC_TOTAL_ELEMENT_VISITS]
    for value in values:
        _check_value_size(
            value,
            check_ints=check_ints,
            total_budget=budget,
            total_where="tvar definitions and configuration values",
        )


def _reject_oversized_spec_values(data: dict[str, Any]) -> None:
    """Reject oversized tvar domains/defaults before any constraint sees them.

    Every definition under ``tvars``/``configuration_space``/``defaults`` is
    bounded over its unfolded tree (see ``_check_value_size``), so shared nodes
    cannot multiply the work and constraint evaluation stays cheap per value.
    """
    items: list[Any] = []
    for section in ("tvars", "configuration_space", "defaults"):
        value = data.get(section)
        if isinstance(value, dict):
            items.extend(value.values())
        elif isinstance(value, (list, tuple)):
            items.extend(value)
        else:
            items.append(value)
    _check_values_size(items, check_ints=True)


def _construct_bounded_yaml_int(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> int:
    """``yaml`` int constructor that refuses oversized values before building them.

    YAML hex/octal/binary/sexagesimal/decimal scalars have no digit limit. The
    scalar text is length-checked first (one char per bit at most, plus prefix
    and sign), so ``int()`` never sees a string it would reject or grind on.
    """
    message = (
        f"Integer value in a TVL spec is limited to {_MAX_CONSTRAINT_INT_BITS} bits"
    )
    if len(str(loader.construct_scalar(node))) > _MAX_CONSTRAINT_INT_BITS + 16:
        raise TVLValidationError(message)  # no-echo-ok: own constant limit message
    value = yaml.SafeLoader.construct_yaml_int(loader, node)
    if value.bit_length() > _MAX_CONSTRAINT_INT_BITS:
        raise TVLValidationError(message)  # no-echo-ok: own constant limit message
    return value


class _BoundedSafeLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` whose integers, merge keys and nesting are bounded.

    The merge budget and the depth counter live on the loader instance, so each
    document gets its own: merges are counted across the whole document, not per
    mapping, and a deeply nested document is refused while it is composed rather
    than by the interpreter's recursion limit.
    """

    def __init__(self, stream: Any) -> None:
        super().__init__(stream)
        self._merged_total = 0
        self._depth = 0

    def compose_node(self, parent: Any, index: Any) -> Any:
        self._depth += 1
        try:
            if self._depth > _MAX_YAML_NESTING_DEPTH:
                raise TVLValidationError(
                    _YAML_DEPTH_LIMIT_MESSAGE
                )  # no-echo-ok: own constant limit message
            return super().compose_node(parent, index)
        finally:
            self._depth -= 1

    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        # ``<<: [*m, *m, ...]`` copies every pair of ``m`` into the node once per
        # reference, and a chain of such merges multiplies the pair list at each
        # level. Count the pairs of every merge source (flattening the sources
        # first, which is idempotent) BEFORE the parent copies them, so the cost
        # is proportional to the number of references, not to the merged size.
        has_merge = False
        for key_node, value_node in node.value:
            if key_node.tag != "tag:yaml.org,2002:merge":
                continue
            has_merge = True
            sources = (
                value_node.value
                if isinstance(value_node, yaml.SequenceNode)
                else [value_node]
            )
            for source in sources:
                if isinstance(source, yaml.MappingNode):
                    self.flatten_mapping(source)
                    self._merged_total += len(source.value)
                    if self._merged_total > _MAX_YAML_MERGED_MAPPING_ENTRIES:
                        raise TVLValidationError(
                            _YAML_MERGE_LIMIT_MESSAGE
                        )  # no-echo-ok: own constant limit message
        super().flatten_mapping(node)
        # Only mappings built with a merge key are bounded here; a flat mapping
        # is bounded by the whole-document check after parsing.
        if has_merge and len(node.value) > _MAX_YAML_MERGED_MAPPING_ENTRIES:
            raise TVLValidationError(
                _YAML_MERGE_LIMIT_MESSAGE
            )  # no-echo-ok: own constant limit message


_BoundedSafeLoader.add_constructor("tag:yaml.org,2002:int", _construct_bounded_yaml_int)


def _safe_load_yaml(text: str, *, source: str = "the TVL document") -> Any:
    """Load YAML with bounded integers and merge keys, then bound the document.

    The whole document is measured over its unfolded tree right after parsing
    (every reference to an aliased node counts), before schema validation,
    ``extends`` / environment merges or any repr can walk it. This also caps the
    constraint expression text of one document at 1 MiB, counted per reference.
    ``source`` names the document in the error message; the top-level section is
    named too, when it can be identified within the shared budget.

    The text itself is capped at 1 MiB (the same figure as the per-value string
    cap) before parsing, nesting at 100 levels and merge-key work per document.
    Residual cost: PyYAML is a pure-Python parser, so an adversarial document
    that stays inside these caps can still take tens of seconds (about 30 s was
    measured for 1 MiB of dense flow syntax) to parse; the caps bound memory and
    recursion, not parser CPU.
    """
    if len(text) > _MAX_SPEC_STRING_CHARS:
        raise TVLValidationError(  # no-echo-ok: own description, spec section name and limit only
            f"{source[:1].upper()}{source[1:]} is limited to "
            f"{_MAX_SPEC_STRING_CHARS} characters of text"
        )
    try:
        data = yaml.load(text, Loader=_BoundedSafeLoader)  # nosec B506 - SafeLoader subclass
    except RecursionError:
        raise TVLValidationError(
            _YAML_DEPTH_LIMIT_MESSAGE
        ) from None  # no-echo-ok: own constant limit message
    try:
        _check_value_size(
            data,
            check_ints=False,
            total_budget=[_MAX_SPEC_TOTAL_ELEMENT_VISITS],
            where=source,
        )
    except TVLValidationError as breach:
        if isinstance(data, dict):
            # Name the breaching section. The labelling pass shares ONE budget, so
            # sections that each fit but together breach cost one extra walk at
            # most (not one walk per section); exhausting it means no single
            # section is at fault, so the document-level error stands.
            label_budget = [_MAX_SPEC_TOTAL_ELEMENT_VISITS]
            for key, value in data.items():
                try:
                    _check_value_size(
                        value,
                        check_ints=False,
                        total_budget=label_budget,
                        where=f"{source}, section '{_short(str(key))}'",
                    )
                except TVLValidationError:
                    if label_budget[0] < 0:
                        raise breach from None
                    raise
        raise
    return data


def load_tvl_spec(
    *,
    spec_path: str | Path,
    validate_constraints: bool = True,
    validator: str = "python",
    validate_schema: bool = True,
    registry_resolver: RegistryResolver | None = None,
) -> TVLSpecArtifact:
    """Load and normalize a TVL specification from disk.

    Supports both legacy format (configuration_space) and TVL 0.9 format (tvars).
    Auto-detects format based on presence of 'tvars' vs 'configuration_space'.

    Float ranges: a TVAR range is continuous unless it declares ``resolution``,
    in which case it becomes the discrete grid ``min, min+resolution, ...`` (never
    above ``max``). This differs from the official TVL default step of 0.001.

    Registry domains: raising ``TVLValidationError`` at load time for a registry
    domain with no resolver is deliberate. It fails fast so an optimisation never
    starts with a missing setting; it differs from the official TVL reference
    model, which keeps lazy placeholders. Pass ``registry_resolver`` to load
    such specs.

    Args:
        spec_path: Path to the TVL spec file.
        validate_constraints: Whether to compile and validate structural constraints.
        validator: Constraint validator plugin name (``traigent.validators`` entry point).
        validate_schema: Whether to perform early schema validation (T-5).
            When True, validates the TVL spec structure before detailed parsing
            to catch errors early with clearer error messages.
        registry_resolver: Optional resolver used to materialize registry domains
            into concrete configuration values. If a spec contains a registry
            domain and no resolver is provided, spec loading fails fast
            (deliberately, see above).
    """
    path = Path(spec_path).expanduser()
    raw_data = _load_and_parse_yaml(path)

    # Resolve spec-level inheritance (extends) before any other processing
    raw_data = _resolve_spec_extends(raw_data, path)
    _reject_oversized_spec_values(raw_data)

    # Canonical tvl-spec 2.0.0 has no multi-environment overlays.
    _reject_noncanonical_root_constructs(raw_data)

    # T-5: Early schema validation before detailed parsing
    if validate_schema:
        _validate_tvl_schema_or_raise(raw_data, path_name=path.name)

    resolved = raw_data

    # Parse TVL 0.9 header (tvl section)
    tvl_header = _parse_tvl_header(resolved.get("tvl"))
    tvl_version = resolved.get("tvl_version")
    if isinstance(tvl_version, (int, float)):
        tvl_version = str(tvl_version)

    # Parse TVL 0.9 environment snapshot and evaluation set
    environment_snapshot = _parse_environment_snapshot(resolved.get("environment"))
    evaluation_set = _parse_evaluation_set(resolved.get("evaluation_set"))

    # Parse configuration space (tvars or legacy)
    tvars, config_space, defaults, units = _parse_config_space_format(
        resolved, registry_resolver
    )

    # Extract multi-agent parameter mappings from tvars
    parameter_agents = _extract_parameter_agents_from_tvars(tvars)

    objective_schema = _parse_objectives(resolved)

    # Warn about legacy constraints format
    constraints_section = resolved.get("constraints")
    if isinstance(constraints_section, list) and constraints_section:
        warnings.warn(
            "TVL spec uses legacy 'constraints' list format. "
            "This format is deprecated in TVL 0.9; use 'constraints: {structural: [...], derived: [...]}' instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    _validate_structural_constraints_if_enabled(
        constraints_section=constraints_section,
        configuration_space=config_space,
        validate_constraints=validate_constraints,
        validator_name=validator,
    )

    # Parse constraints - support both legacy and TVL 0.9 format
    compiled_constraints, derived_constraints = _compile_constraints_unified(
        resolved.get("constraints", []) or [], path
    )
    constraint_wrappers = [
        constraint.to_callable() for constraint in compiled_constraints
    ]

    # Compile derived constraints and add to constraint_wrappers for runtime evaluation
    if derived_constraints:
        for dc in derived_constraints:
            label = f"derived_constraint_{dc.index}"
            try:
                compiled_derived = compile_constraint_expression(
                    dc.require, label=label
                )
                constraint_wrappers.append(compiled_derived)
            except TVLValidationError as exc:
                # Re-raise with more context about derived constraint
                raise TVLValidationError(  # no-echo-ok: constraint index only
                    f"Invalid derived constraint at index {dc.index}: "
                    "expression is not valid"
                ) from exc

    _warn_derived_constraints_using_environment_context(derived_constraints)

    # Parse exploration section
    budget, algorithm, convergence, exploration_budgets, exploration_parallelism = (
        _parse_exploration_section(resolved)
    )

    # Parse promotion policy (TVL 0.9)
    promotion_policy = _parse_promotion_policy(resolved.get("promotion_policy"))

    # Parse TVL 1.1 sections (RFC 0001) — cvars are governed but NOT
    # searched: they never enter configuration_space (P2/P5)
    cvars_decls = _parse_cvar_decls(resolved.get("cvars"), config_space)
    policy_decls = _parse_policy_decls(resolved.get("policies"))

    metadata = _build_metadata(
        resolved,
        path,
        units,
        compiled_constraints,
    )

    return TVLSpecArtifact(
        path=path,
        configuration_space=config_space,
        objective_schema=objective_schema,
        constraints=constraint_wrappers,
        default_config=defaults,
        metadata=metadata,
        budget=budget,
        algorithm=algorithm,
        promotion_policy=promotion_policy,
        tvars=tvars,
        derived_constraints=derived_constraints,
        tvl_header=tvl_header,
        environment_snapshot=environment_snapshot,
        cvars=cvars_decls,
        policies=policy_decls,
        evaluation_set=evaluation_set,
        tvl_version=tvl_version,
        convergence=convergence,
        exploration_budgets=exploration_budgets,
        exploration_parallelism=exploration_parallelism,
        parameter_agents=parameter_agents,
    )


def _bind_constraint_names(context: dict[str, Any], config: dict[str, Any]) -> None:
    for key, value in (config or {}).items():
        root = key.split(".", 1)[0]
        if root in context:
            continue
        if root == key:
            context[root] = _AttributeView.wrap_value(value)
        elif root not in (config or {}):
            context[root] = _DottedPrefixView(config or {}, root)


def compile_constraint_expression(
    expression: str, *, label: str
) -> Callable[[dict[str, Any], dict[str, Any] | None], bool]:
    """Compile a CEL-like constraint into a safe Python callable.

    The expression language supports a subset of Python syntax for safety:
    - Identifiers: `params.x`, `metrics.accuracy`
    - Literals: Numbers, strings, booleans (`True`, `False`)
    - Operators: `+`, `-`, `*`, `/`, `==`, `!=`, `<`, `<=`, `>`, `>=`
    - Logical: `and`, `or`, `not`
    - Functions: `min`, `max`, `abs`, `len`, `sum`, `any`, `all`

    Note on Equality:
    Both the SDK dialect (`==`) and canonical TVL (`=`) are accepted; the
    translation step rewrites single `=` outside quoted strings.

    Note on Names:
    Canonical bare tvar names are bound from the config (dotted names are
    FLAT keys). The reserved context names — `params`, `metrics`, `math`,
    `len`, `min`, `max`, `sum`, `abs`, `any`, `all` — always win: a tvar
    whose root collides with one of them cannot be referenced bare (use the
    `params.<name>` form instead). When BOTH a nested mapping and a flat
    dotted key exist for the same path, the nested mapping deterministically
    wins (`_AttributeView` checks exact keys before the dotted fallback).

    Args:
        expression: The constraint expression string.
        label: Label for the compiled code object (for tracebacks).

    Returns:
        A callable that takes (config, metrics) and returns a boolean.

    Raises:
        TVLValidationError: If the expression is invalid or unsafe.
    """

    if len(expression) > _MAX_CONSTRAINT_EXPRESSION_CHARS:
        raise TVLValidationError(  # no-echo-ok: limit and size only
            "Constraint expression is limited to "
            f"{_MAX_CONSTRAINT_EXPRESSION_CHARS} characters "
            f"(got {len(expression)})"
        )
    translated = _translate_expression(expression)
    try:
        parsed = ast.parse(translated, mode="eval")
    except (SyntaxError, RecursionError, MemoryError) as exc:
        raise TVLValidationError(  # no-echo-ok: constraint label, Python parser problem text, not the expression
            f"Invalid constraint expression ({_short(label, 300)}): {_exc_text(exc)}"
        ) from exc
    _validate_expression_ast(parsed, source=label)
    parsed = _bound_constraint_operators(parsed)
    try:
        code = compile(parsed, filename=label, mode="eval")
    except (RecursionError, MemoryError) as exc:
        raise TVLValidationError("Constraint expression is nested too deeply") from exc

    def _evaluate(
        config: dict[str, Any], metrics: dict[str, Any] | None = None
    ) -> bool:
        _check_values_size((config or {}).values(), check_ints=False)
        context = {
            "params": _AttributeView(config or {}),
            "metrics": _AttributeView(metrics or {}),
            "math": _CONSTRAINT_MATH,
            "len": len,
            "min": min,
            "max": max,
            "sum": _guarded_sum,
            "abs": abs,
            "any": any,
            "all": all,
        }
        # Canonical TVL atoms reference tvars by BARE name (`zero_shot`) and
        # treat dotted names as FLAT keys (`retriever.k` is one name). Bind
        # each config-key root into the context — reserved names always win.
        _bind_constraint_names(context, config)
        # Bounded operator helpers (installed last so no tvar can shadow them).
        context[_GUARDED_MUL] = _guarded_mul
        context[_GUARDED_MOD] = _guarded_mod
        context[_GUARDED_ADD] = _guarded_add
        try:
            # SECURITY: This eval() is safe because:
            # 1. Expression is parsed and validated by _validate_expression_ast()
            # 2. Only whitelisted AST nodes are allowed (no imports, lambdas)
            # 3. __builtins__ is empty, removing access to dangerous functions
            # 4. Context only exposes params, metrics, and safe math functions
            result = eval(code, {"__builtins__": {}}, context)  # nosec B307
        except Exception as exc:  # pragma: no cover - defensive guard
            raise TVLValidationError(  # no-echo-ok: constraint label, own limit text or exception class name
                f"Failed to evaluate constraint ({_short(label, 300)}): "
                f"{_exc_text(exc) if isinstance(exc, TVLValidationError) else type(exc).__name__}"
            ) from exc
        if not isinstance(result, bool):
            raise TVLValidationError(  # no-echo-ok: constraint label only
                f"Constraint ({_short(label, 300)}) must evaluate to a boolean"
            )
        return bool(result)

    return _evaluate


def _declared_parameter_type(name: str, definition: dict[str, Any]) -> str:
    """Lower-cased declared type, inferred from ``values``/``range`` when absent."""
    raw_type = definition.get("type")
    if raw_type is not None and not isinstance(raw_type, str):
        raise TVLValidationError(
            f"Parameter '{_short(name)}' type must be a string"
        )  # no-echo-ok: parameter name from the caller's local spec
    parameter_type = (raw_type or "").lower()
    if parameter_type:
        return parameter_type
    if "values" in definition:
        return "categorical"
    if "range" in definition:
        return "continuous"
    raise TVLValidationError(  # no-echo-ok: parameter name from the caller's local spec
        f"Parameter '{_short(name)}' must define 'type', 'values', or 'range'"
    )


def _parse_configuration_space(
    resolved: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    space_section = resolved.get("configuration_space")
    if not isinstance(space_section, dict) or not space_section:
        raise TVLValidationError("configuration_space must be a non-empty mapping")

    configuration_space: dict[str, Any] = {}
    defaults: dict[str, Any] = {}
    units: dict[str, str] = {}

    for name, definition in space_section.items():
        if not isinstance(name, str):
            raise TVLValidationError("Configuration parameter names must be strings")
        if not isinstance(definition, dict):
            raise TVLValidationError(  # no-echo-ok: parameter name from the caller's local spec
                f"Parameter '{_short(name)}' must be defined as a mapping"
            )
        parameter_type = _declared_parameter_type(name, definition)

        units_value = definition.get("unit")
        if isinstance(units_value, str):
            units[name] = units_value

        configuration_space[name] = _normalize_parameter(
            name, parameter_type, definition
        )

        if "default" in definition:
            defaults[name] = definition["default"]

    return configuration_space, defaults, units


def _normalize_parameter(
    name: str, parameter_type: str, definition: dict[str, Any]
) -> list[Any] | tuple[Any, Any]:
    if parameter_type in {"categorical", "discrete"}:
        values = definition.get("values")
        if not isinstance(values, list) or not values:
            raise TVLValidationError(  # no-echo-ok: parameter name from the caller's local spec
                f"Parameter '{_short(name)}' must define a non-empty 'values' list"
            )
        return values

    if parameter_type in {"continuous", "float"}:
        lower, upper = _resolve_range(definition.get("range"), name)
        return float(lower), float(upper)

    if parameter_type == "integer":
        lower, upper = _resolve_range(definition.get("range"), name)
        return int(lower), int(upper)

    if parameter_type == "boolean":
        return [True, False]

    raise TVLValidationError(  # no-echo-ok: parameter name from the caller's local spec
        f"Unsupported parameter type for '{_short(name)}'"
    )


def _resolve_registry_domain(
    name: str,
    domain: DomainSpec,
    registry_resolver: RegistryResolver | None,
) -> list[Any]:
    """Resolve a registry domain to concrete values."""
    # Fail fast on purpose (#1616): never start an optimisation with a missing
    # setting. Unlike the official TVL reference model's lazy placeholders,
    # callers load such specs by passing ``registry_resolver``.
    if registry_resolver is None:
        raise TVLValidationError(  # no-echo-ok: TVAR and registry names from the caller's local spec
            f"TVAR '{_short(name)}' uses a registry domain ('{_short(domain.registry)}') "
            "but no registry_resolver was provided."
        )
    if domain.registry is None:
        raise TVLValidationError(  # no-echo-ok: TVAR and registry names from the caller's local spec
            f"TVAR '{_short(name)}' has a registry domain but registry field is None"
        )
    resolved_values = registry_resolver.resolve(
        domain.registry, filter_expr=domain.filter, version=domain.version
    )
    if not isinstance(resolved_values, list):
        raise TVLValidationError(
            f"RegistryResolver.resolve() must return a list; got {type(resolved_values)}"
        )
    if not resolved_values:
        raise TVLValidationError(  # no-echo-ok: TVAR and registry names from the caller's local spec
            f"Registry domain '{_short(domain.registry)}' for TVAR '{_short(name)}' resolved to no values"
        )
    return resolved_values


def _parse_single_tvar(
    idx: int, decl: dict[str, Any]
) -> tuple[str, TVarType, str, DomainSpec, Any, str | None, str | None]:
    """Parse a single TVAR declaration and validate its fields.

    Returns:
        Tuple of (name, tvar_type, raw_type, domain, default, unit, agent).
    """
    if not isinstance(decl, dict):
        raise TVLValidationError(f"TVAR declaration at index {idx} must be a mapping")

    name = decl.get("name")
    if not isinstance(name, str) or not name:
        raise TVLValidationError(f"TVAR at index {idx} requires a 'name' string")

    raw_type = decl.get("type")
    if not isinstance(raw_type, str):
        raise TVLValidationError(
            f"TVAR '{_short(name)}' requires a 'type' string"
        )  # no-echo-ok: parameter name from the caller's local spec

    tvar_type = normalize_tvar_type(raw_type)
    if tvar_type is None:
        raise TVLValidationError(  # no-echo-ok: parameter name from the caller's local spec
            f"TVAR '{_short(name)}' has an unsupported type"
        )

    domain_data = decl.get("domain")
    try:
        domain = parse_domain_spec(name, tvar_type, domain_data)
    except ValueError as exc:
        raise TVLValidationError(  # no-echo-ok: TVAR name and exception class name only
            f"TVAR '{_short(name)}' has an invalid domain specification "
            f"({type(exc).__name__}); use a list of values, a range [min, max] of "
            "finite numbers (whole numbers for int), a set, tuple components "
            f"(at most {_MAX_TUPLE_PRODUCT} combinations) or a registry"
        ) from exc

    unit = decl.get("unit") if isinstance(decl.get("unit"), str) else None
    default = decl.get("default")
    agent = decl.get("agent") if isinstance(decl.get("agent"), str) else None

    return name, tvar_type, raw_type, domain, default, unit, agent


def _parse_tvars(
    resolved: dict[str, Any],
    *,
    registry_resolver: RegistryResolver | None = None,
) -> tuple[list[TVarDecl], dict[str, Any], dict[str, Any], dict[str, str]]:
    """Parse TVL 0.9 tvars array format.

    Args:
        resolved: The resolved TVL spec dictionary.
        registry_resolver: Optional resolver used to materialize registry domains.

    Returns:
        Tuple of (tvars, configuration_space, defaults, units).
    """
    tvars_section = resolved.get("tvars")
    if not isinstance(tvars_section, list) or not tvars_section:
        raise TVLValidationError("tvars must be a non-empty array")

    tvars: list[TVarDecl] = []
    configuration_space: dict[str, Any] = {}
    defaults: dict[str, Any] = {}
    units: dict[str, str] = {}

    for idx, decl in enumerate(tvars_section):
        name, tvar_type, raw_type, domain, default, unit, agent = _parse_single_tvar(
            idx, decl
        )

        if unit:
            units[name] = unit

        tvar = TVarDecl(
            name=name,
            type=tvar_type,
            raw_type=raw_type,
            domain=domain,
            default=default,
            unit=unit,
            agent=agent,
        )
        tvars.append(tvar)

        # Convert to configuration space format
        if domain.kind == "registry":
            configuration_space[name] = _resolve_registry_domain(
                name, domain, registry_resolver
            )
        else:
            try:
                configuration_space[name] = domain.to_configuration_space_entry()
            except ValueError as exc:
                raise TVLValidationError(  # no-echo-ok: TVAR name and exception class name only
                    f"TVAR '{_short(name)}' has an invalid domain; check its range and "
                    f"resolution ({type(exc).__name__})"
                ) from exc

        if default is not None:
            # YAML spells a tuple default as a list; config-space values are tuples.
            defaults[name] = (
                tuple(default)
                if tvar_type == "tuple" and isinstance(default, list)
                else default
            )

    return tvars, configuration_space, defaults, units


def _extract_parameter_agents_from_tvars(
    tvars: list[TVarDecl] | None,
) -> dict[str, str] | None:
    """Extract parameter-to-agent mappings from TVarDecl objects.

    Args:
        tvars: List of parsed TVarDecl objects from TVL spec.

    Returns:
        Dictionary mapping parameter names to agent IDs for parameters
        that have explicit agent assignments, or None if no agents specified.
    """
    if not tvars:
        return None

    result: dict[str, str] = {}
    for tvar in tvars:
        if tvar.agent:
            result[tvar.name] = tvar.agent

    return result if result else None


def _parse_promotion_policy(policy_data: Any) -> PromotionPolicy | None:
    """Parse TVL 0.9 promotion_policy section.

    Args:
        policy_data: The raw promotion_policy dictionary.

    Returns:
        PromotionPolicy if present, None otherwise.
    """
    if policy_data is None:
        return None

    if not isinstance(policy_data, dict):
        raise TVLValidationError("promotion_policy must be a mapping")

    try:
        return PromotionPolicy.from_dict(policy_data)
    except (ValueError, KeyError) as exc:
        raise TVLValidationError(
            f"Invalid promotion_policy ({type(exc).__name__}); check alpha in (0, 1), "
            "adjust (none, BH, holm, bonferroni), non-negative min_effect, "
            "chance_constraints (name; threshold must be in [0, 1]; confidence in "
            "(0, 1]) and require_calibration"
        ) from exc  # no-echo-ok: exception class name and own field rules only


def _parse_cvar_decls(
    cvars_data: Any, configuration_space: dict[str, Any]
) -> list[dict[str, Any]] | None:
    """Parse TVL 1.1 ``cvars`` declarations (RFC 0001 §3.3).

    Returns the RAW declaration dicts (typed knob bindings are built by the
    ``traigent.knobs`` surface). Enforces: list-of-dicts shape, unique names,
    and the shared-namespace rule — a CVAR shadowing a TVAR is an error.
    CVARs are NEVER added to the configuration space (optimizer-invisible).
    """
    if cvars_data is None:
        return None
    if not isinstance(cvars_data, list):
        raise TVLValidationError("cvars must be a list of declarations")
    seen: set[str] = set()
    for index, decl in enumerate(cvars_data):
        if not isinstance(decl, dict) or not isinstance(decl.get("name"), str):
            raise TVLValidationError(
                f"cvars[{index}] must be a mapping with a string name"
            )
        name = decl["name"]
        if name in seen:
            raise TVLValidationError(  # no-echo-ok: CVAR name from the caller's local spec
                f"CVAR {_short(name)!r} is declared multiple times"
            )
        seen.add(name)
        if name in configuration_space:
            raise TVLValidationError(  # no-echo-ok: CVAR name from the caller's local spec
                f"CVAR {_short(name)!r} shadows a TVAR — tvars, cvars, and policies "
                "share one namespace (RFC 0001 §3.7)"
            )
        calibration = decl.get("calibration")
        if not isinstance(calibration, dict) or not isinstance(
            calibration.get("source"), str
        ):
            raise TVLValidationError(  # no-echo-ok: CVAR name from the caller's local spec
                f"CVAR {_short(name)!r} requires calibration.source"
            )
    return [dict(decl) for decl in cvars_data]


def _parse_policy_decls(policies_data: Any) -> list[dict[str, Any]] | None:
    """Parse TVL 1.1 ``policies`` declarations (RFC 0001 §3.8) — raw dicts."""
    if policies_data is None:
        return None
    if not isinstance(policies_data, list):
        raise TVLValidationError("policies must be a list of declarations")
    seen: set[str] = set()
    for index, decl in enumerate(policies_data):
        if not isinstance(decl, dict) or not isinstance(decl.get("name"), str):
            raise TVLValidationError(
                f"policies[{index}] must be a mapping with a string name"
            )
        name = decl["name"]
        if name in seen:
            raise TVLValidationError(  # no-echo-ok: policy name from the caller's local spec
                f"policy {_short(name)!r} is declared multiple times"
            )
        seen.add(name)
        if decl.get("kind") != "policy":
            raise TVLValidationError(  # no-echo-ok: policy name from the caller's local spec
                f"policy {_short(name)!r} kind must be the literal 'policy'"
            )
    return [dict(decl) for decl in policies_data]


def _parse_tvl_header(header_data: Any) -> TVLHeader | None:
    """Parse TVL module header.

    Args:
        header_data: The raw tvl header dictionary.

    Returns:
        TVLHeader if present, None otherwise.
    """
    if header_data is None:
        return None

    if not isinstance(header_data, dict):
        raise TVLValidationError("tvl header must be a mapping")

    try:
        return TVLHeader.from_dict(header_data)
    except ValueError as exc:
        raise TVLValidationError(
            f"Invalid tvl header: {_exc_text(exc)}"
        ) from exc  # no-echo-ok: own fixed model messages, no spec values


def _parse_environment_snapshot(env_data: Any) -> EnvironmentSnapshot | None:
    """Parse TVL 0.9 environment section.

    Args:
        env_data: The raw environment dictionary.

    Returns:
        EnvironmentSnapshot if present, None otherwise.
    """
    if env_data is None:
        return None

    if not isinstance(env_data, dict):
        raise TVLValidationError("environment must be a mapping")

    try:
        return EnvironmentSnapshot.from_dict(env_data)
    except ValueError as exc:
        raise TVLValidationError(
            f"Invalid environment: {_exc_text(exc)}"
        ) from exc  # no-echo-ok: own fixed model messages, no spec values


def _parse_evaluation_set(eval_data: Any) -> EvaluationSet | None:
    """Parse TVL 0.9 evaluation_set section.

    Args:
        eval_data: The raw evaluation_set dictionary.

    Returns:
        EvaluationSet if present, None otherwise.
    """
    if eval_data is None:
        return None

    if not isinstance(eval_data, dict):
        raise TVLValidationError("evaluation_set must be a mapping")

    try:
        return EvaluationSet.from_dict(eval_data)
    except ValueError as exc:
        raise TVLValidationError(
            f"Invalid evaluation_set: {_exc_text(exc)}"
        ) from exc  # no-echo-ok: own fixed model messages, no spec values


def _parse_convergence(exploration_data: Any) -> ConvergenceCriteria | None:
    """Parse convergence criteria from exploration section.

    Args:
        exploration_data: The raw exploration dictionary.

    Returns:
        ConvergenceCriteria if present, None otherwise.
    """
    if not isinstance(exploration_data, dict):
        return None

    convergence_data = exploration_data.get("convergence")
    if convergence_data is None:
        return None

    if not isinstance(convergence_data, dict):
        raise TVLValidationError("convergence must be a mapping")

    try:
        return ConvergenceCriteria.from_dict(convergence_data)
    except ValueError as exc:
        raise TVLValidationError(
            f"Invalid convergence ({type(exc).__name__}); window must be an integer "
            "and threshold a number"
        ) from exc  # no-echo-ok: exception class name and own field rules only


def _parse_exploration_budgets(exploration_data: Any) -> ExplorationBudgets | None:
    """Parse exploration budgets from exploration section.

    Args:
        exploration_data: The raw exploration dictionary.

    Returns:
        ExplorationBudgets if present, None otherwise.
    """
    if not isinstance(exploration_data, dict):
        return None

    budgets_data = exploration_data.get("budgets")
    if budgets_data is None:
        return None

    if not isinstance(budgets_data, dict):
        raise TVLValidationError("budgets must be a mapping")

    try:
        return ExplorationBudgets.from_dict(budgets_data)
    except ValueError as exc:
        raise TVLValidationError(
            f"Invalid budgets ({type(exc).__name__}); exploration.budgets.max_trials "
            "and max_wallclock_s "
            "must be integers >= 1 and max_spend_usd "
            "a number >= 0"
        ) from exc  # no-echo-ok: exception class name and own field rules only


def _parse_exploration_parallelism(exploration_data: Any) -> int | None:
    """Parse parallelism config from exploration section.

    Args:
        exploration_data: The raw exploration dictionary.

    Returns:
        max_parallel_trials if present, None otherwise.
    """
    if not isinstance(exploration_data, dict):
        return None

    parallelism = exploration_data.get("parallelism")
    if parallelism is None:
        return None

    if isinstance(parallelism, dict):
        max_parallel = parallelism.get("max_parallel_trials")
        if isinstance(max_parallel, int):
            return max_parallel
    return None


def _normalize_constraint_entry_for_validation(
    entry: dict[str, Any], index: int
) -> StructuralConstraint | None:
    """Attempt to normalize a single constraint entry into a StructuralConstraint."""
    # TVL 0.9 structural format
    if any(key in entry for key in ("expr", "when", "then")):
        try:
            return StructuralConstraint.from_dict(entry, index)
        except ValueError:
            return None

    # Legacy list format
    raw_type = entry.get("type") or "expression"
    if not isinstance(raw_type, str):
        return None  # the compile step rejects it with a precise error
    constraint_type = raw_type.lower()
    if constraint_type == "conditional":
        when_expr = entry.get("when")
        then_expr = entry.get("then")
        if isinstance(when_expr, str) and isinstance(then_expr, str):
            return StructuralConstraint(when=when_expr, then=then_expr, index=index)
        return None

    rule_expr = entry.get("rule")
    if isinstance(rule_expr, str):
        return StructuralConstraint(expr=rule_expr, index=index)
    return None


def _extract_structural_constraints_for_validation(
    constraints_section: Any,
) -> list[StructuralConstraint]:
    """Normalize constraints into StructuralConstraint objects for plugin validation."""
    if isinstance(constraints_section, dict):
        entries = constraints_section.get("structural", [])
    elif isinstance(constraints_section, list):
        entries = constraints_section
    else:
        return []

    if not isinstance(entries, list):
        return []

    normalized: list[StructuralConstraint] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        result = _normalize_constraint_entry_for_validation(entry, index)
        if result is not None:
            normalized.append(result)

    return normalized


def _validate_structural_constraints_if_enabled(
    *,
    constraints_section: Any,
    configuration_space: dict[str, Any],
    validate_constraints: bool,
    validator_name: str,
) -> None:
    """Validate structural constraints through optional validator plugins."""
    if not validate_constraints:
        return

    structural_constraints = _extract_structural_constraints_for_validation(
        constraints_section
    )
    if not structural_constraints:
        return

    try:
        from traigent_validation.plugins import get_validator
    except ImportError:
        logger.warning(
            "Constraint validation package is unavailable; skipping structural validation."
        )
        return

    validator = get_validator(validator_name)
    if validator is None:
        logger.warning(
            "No constraint validator named '%s' is registered; skipping structural validation.",
            validator_name,
        )
        return

    validate_fn = getattr(validator, "validate_structural_constraints", None)
    if not callable(validate_fn):
        logger.warning(
            "Validator '%s' does not implement validate_structural_constraints(); skipping.",
            validator_name,
        )
        return

    available_parameters = set(configuration_space.keys())
    try:
        issues = validate_fn(structural_constraints, available_parameters)
    except Exception as exc:  # pragma: no cover - defensive guard
        raise TVLValidationError(  # no-echo-ok: validator plugin name and exception class name only
            f"Constraint validator '{_short(validator_name)}' failed: "
            f"{type(exc).__name__}"
        ) from exc

    # Decide on the rendered lines, not on ``bool(issues)``/``len(issues)``: a
    # plugin object whose ``__bool__`` or ``__len__`` raises must not escape,
    # and an empty generator is truthy yet has no issue.
    rendered = ""
    if issues is not None:
        try:
            rendered = _render_validator_issues(issues)
        except Exception:  # noqa: BLE001 - a hostile plugin result
            rendered = "- <unprintable issue>"
    if rendered:
        raise TVLValidationError(  # no-echo-ok: bounded validator issue lines and parameter names, to the local caller
            "Structural constraint validation failed:\n"
            f"{rendered}\n"
            f"Available parameters: {_available_parameters_text(available_parameters)}"
        )


_MAX_LISTED_PARAMETERS = 50


def _available_parameters_text(names: set[str]) -> str:
    """Sorted parameter names for an error message, capped like the issue lines."""
    ordered = sorted(names, key=str)
    listed = [_short(name) for name in ordered[:_MAX_LISTED_PARAMETERS]]
    hidden = len(ordered) - len(listed)
    text = repr(listed)
    return f"{text[:-1]}, ... and {hidden} more]" if hidden > 0 else text


def _compile_constraints_unified(
    entries: list[Any] | dict[str, Any],
    path: Path,
) -> tuple[list[CompiledConstraint], list[DerivedConstraint] | None]:
    """Compile constraints supporting both legacy and TVL 0.9 formats.

    Legacy format: list of constraint objects with type/rule/when/then
    TVL 0.9 format: dict with 'structural' and/or 'derived' arrays

    Returns:
        Tuple of (compiled_constraints, derived_constraints).
        derived_constraints is None for legacy format.
    """
    # Handle TVL 0.9 format (dict with structural/derived)
    if isinstance(entries, dict):
        structural = entries.get("structural", [])
        derived_raw = entries.get("derived", [])
        compiled = _compile_structural_constraints(structural, path)
        derived = _parse_derived_constraints(derived_raw)
        return compiled, derived

    # Handle legacy format (list)
    if isinstance(entries, list):
        return _compile_constraints(entries, path), None

    return [], None


_ENV_CONTEXT_REF = re.compile(r"\benvironment\.context\b")


def _warn_derived_constraints_using_environment_context(
    derived_constraints: list[DerivedConstraint] | None,
) -> None:
    """Warn once when derived constraints reference ``environment.context``.

    The SDK evaluates derived constraints per trial only; it does not check
    them against the runtime environment. The message names constraint
    positions only, never expression text or values.

    The check is advisory. It is a literal substring match on the text
    ``environment.context`` (word boundaries only), so it does not detect
    ``environment . context`` or ``environment["context"]``, and it can match
    the same text inside a quoted string literal. A warning is a hint to read
    the spec, not a verdict on it.
    """
    if not derived_constraints:
        return
    flagged = [
        dc.index for dc in derived_constraints if _ENV_CONTEXT_REF.search(dc.require)
    ]
    if not flagged:
        return
    ids = ", ".join(f"derived_constraint_{i}" for i in flagged)
    warnings.warn(
        f"TVL derived constraint(s) {ids} reference environment.context. "
        "The SDK evaluates derived constraints per trial only and does not "
        "check them against the runtime environment; do not rely on them to "
        "verify environment feasibility.",
        UserWarning,
        stacklevel=2,
    )


def _parse_derived_constraints(entries: list[Any]) -> list[DerivedConstraint] | None:
    """Parse TVL 0.9 derived constraints.

    Derived constraints are linear arithmetic expressions over environment
    symbols. They are stored as data only - actual SMT compilation is
    handled by TVL tools, not the runtime.

    Args:
        entries: List of derived constraint dictionaries.

    Returns:
        List of DerivedConstraint objects, or None if empty.
    """
    if not entries:
        return None

    derived: list[DerivedConstraint] = []

    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TVLValidationError(
                f"Derived constraint at index {index} must be a mapping"
            )

        try:
            constraint = DerivedConstraint.from_dict(entry, index)
        except ValueError as exc:
            raise TVLValidationError(
                _exc_text(exc)
            ) from exc  # no-echo-ok: own fixed model messages, no spec values

        derived.append(constraint)

    return derived if derived else None


def _compile_structural_constraints(
    entries: list[Any],
    path: Path,
) -> list[CompiledConstraint]:
    """Compile TVL 0.9 structural constraints.

    Structural constraints are typed DNF clauses that support:
    - expr: standalone expression
    - when/then: conditional implication
    """
    compiled: list[CompiledConstraint] = []

    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TVLValidationError(
                f"Structural constraint at index {index} must be a mapping"
            )

        # Use explicit id from YAML if provided, otherwise generate from index
        constraint_id = entry.get("id") or f"structural_{index}"
        error_message = (
            entry.get("error_message")
            or f"Structural constraint {_short(constraint_id)} violated"
        )

        try:
            struct_constraint = StructuralConstraint.from_dict(entry, index)
        except ValueError as exc:
            raise TVLValidationError(
                _exc_text(exc)
            ) from exc  # no-echo-ok: own fixed model messages, no spec values

        # Convert to rule expression
        rule_expr = struct_constraint.to_rule_expression()

        # Check if metrics are referenced (structural constraints shouldn't use metrics)
        requires_metrics = _METRICS_PREFIX in rule_expr

        compiled_rule = compile_constraint_expression(
            rule_expr, label=f"{path}:{constraint_id}"
        )

        compiled.append(
            CompiledConstraint(
                identifier=constraint_id,
                description=error_message,
                requires_metrics=requires_metrics,
                evaluator=compiled_rule,
                constraint_type="structural",
            )
        )

    return compiled


def _resolve_range(range_value: Any, name: str) -> tuple[float, float]:
    bounds: tuple[Any, Any] | None = None
    if isinstance(range_value, (list, tuple)) and len(range_value) == 2:
        bounds = (range_value[0], range_value[1])
    elif isinstance(range_value, dict):
        if "min" in range_value and "max" in range_value:
            bounds = (range_value["min"], range_value["max"])
        elif "start" in range_value and "end" in range_value:
            bounds = (range_value["start"], range_value["end"])
    if bounds is not None:
        cause: Exception | None = None
        try:
            lo, hi = float(bounds[0]), float(bounds[1])
        except (ValueError, TypeError, OverflowError) as exc:
            cause = exc
        else:
            if math.isfinite(lo) and math.isfinite(hi):
                return lo, hi
        raise TVLValidationError(  # no-echo-ok: objective name from the caller's local spec
            f"Parameter '{_short(name)}' range bounds must be finite numbers"
        ) from cause
    raise TVLValidationError(  # no-echo-ok: objective name from the caller's local spec
        f"Parameter '{_short(name)}' requires a numeric range with min/max values"
    )


def _parse_banded_objective(
    name: str, band_spec: dict[str, Any], weight: float, unit: str | None
) -> ObjectiveDefinition:
    """Parse a banded objective (TVL 0.9)."""
    from .models import BandTarget

    if not isinstance(band_spec, dict):
        raise TVLValidationError(
            f"Objective '{_short(name)}' band must be a mapping"
        )  # no-echo-ok: objective name from the caller's local spec

    target = band_spec.get("target")
    if target is None:
        raise TVLValidationError(  # no-echo-ok: objective name from the caller's local spec
            f"Banded objective '{_short(name)}' requires a 'target'"
        )

    try:
        band_target = BandTarget.from_dict(target)
    except ValueError as exc:
        raise TVLValidationError(  # no-echo-ok: objective name and exception class name only
            f"Invalid band target for objective '{_short(name)}' "
            f"({type(exc).__name__}); give [low, high] with low < high, "
            "or center and tol, as numbers"
        ) from exc

    test_type = band_spec.get("test", "TOST")
    if test_type != "TOST":
        raise TVLValidationError(  # no-echo-ok: objective name from the caller's local spec
            f"Banded objective '{_short(name)}' test must be 'TOST'"
        )

    try:
        alpha = _real_number(band_spec.get("alpha", 0.05), "alpha")
    except ValueError as exc:
        raise TVLValidationError(
            "Banded objective alpha must be a real number"
        ) from exc
    if not 0 < alpha < 1:
        raise TVLValidationError(  # no-echo-ok: objective name and a validated number
            f"Banded objective '{_short(name)}' alpha must be in (0, 1), got {alpha}"
        )

    return ObjectiveDefinition(
        name=name,
        orientation="band",
        weight=weight,
        unit=unit,
        band=band_target,
        band_test="TOST",
        band_alpha=alpha,
    )


def _parse_standard_objective(
    name: str, entry: dict[str, Any], weight: float, unit: str | None
) -> ObjectiveDefinition:
    """Parse a standard objective with direction."""
    raw_direction = entry.get("direction")
    explicit = str(raw_direction).lower() if raw_direction is not None else None
    try:
        direction = resolve_objective_orientation(name, explicit)
    except ValueError as exc:
        # The core message echoes the (spec-supplied) objective name and the
        # direction in full; bound both here so a long name cannot push the
        # actionable part of the message past the exception-text limit.
        text = str(exc).replace(repr(name), repr(_short(name)))
        if explicit is not None:
            text = text.replace(repr(explicit), "<value not shown>")
        raise TVLValidationError(  # no-echo-ok: objective name and own help text, direction value removed
            _exc_text(ValueError(text), keep_newlines=True)
        ) from exc
    return ObjectiveDefinition(
        name=name,
        orientation=cast(Literal["maximize", "minimize"], direction),
        weight=weight,
        unit=unit,
    )


def _parse_objectives(resolved: dict[str, Any]) -> ObjectiveSchema | None:
    """Parse objectives supporting both standard and banded objectives (TVL 0.9).

    Standard objectives have a direction (maximize/minimize).
    Banded objectives have a band with target, test, and alpha.
    """
    objectives = resolved.get("objectives")
    if objectives is None:
        return None
    if not isinstance(objectives, list) or not objectives:
        raise TVLValidationError("objectives must be a non-empty list when provided")

    definitions: list[ObjectiveDefinition] = []
    for entry in objectives:
        if not isinstance(entry, dict):
            raise TVLValidationError("Each objective entry must be a mapping")
        name = entry.get("name")
        if not isinstance(name, str):
            raise TVLValidationError("Each objective requires a 'name'")

        # Not a TVL file field (rejected in load_tvl_spec); the hybrid-API wire
        # contract still carries weights through this parser.
        weight = float(entry.get("weight", 1.0))
        unit = entry.get("unit") if isinstance(entry.get("unit"), str) else None

        band_spec = entry.get("band")
        if band_spec is not None:
            definitions.append(_parse_banded_objective(name, band_spec, weight, unit))
        else:
            definitions.append(_parse_standard_objective(name, entry, weight, unit))

    return ObjectiveSchema.from_objectives(definitions)


def _parse_budget(optimization_section: Any) -> TVLBudget:
    if not isinstance(optimization_section, dict):
        return TVLBudget()

    budget_section = optimization_section.get("budget") or {}
    if not isinstance(budget_section, dict):
        budget_section = {}

    max_trials_raw = _extract_numeric_field(budget_section.get("max_trials"))
    max_trials = int(max_trials_raw) if max_trials_raw is not None else None

    timeout_seconds = _extract_numeric_field(budget_section.get("timeout_seconds"))

    # Validate the raw value: int() would turn True into 1 and 2.5 into 2
    # silently, and NaN/inf raise errors that do not name the field (#2898).
    budget_examples_field = budget_section.get("max_total_examples")
    if isinstance(budget_examples_field, dict) and "value" in budget_examples_field:
        budget_examples_field = budget_examples_field["value"]
    max_total_examples = (
        validate_positive_int("max_total_examples", budget_examples_field)
        if budget_examples_field is not None
        else None
    )

    parallel_trials_value = budget_section.get("parallel_trials")
    parallel_trials = (
        int(parallel_trials_value)
        if isinstance(parallel_trials_value, (int, float))
        else None
    )
    samples_include_pruned = budget_section.get("samples_include_pruned")
    if not isinstance(samples_include_pruned, bool):
        samples_include_pruned = None

    return TVLBudget(
        max_trials=max_trials,
        parallel_trials=parallel_trials,
        timeout_seconds=timeout_seconds,
        max_total_examples=max_total_examples,
        samples_include_pruned=samples_include_pruned,
    )


def _extract_numeric_field(value: Any) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, dict) and "value" in value:
        raw = value["value"]
        if isinstance(raw, (int, float)):
            return raw
    return None


def _resolve_algorithm(optimization_section: Any) -> str | None:
    if not isinstance(optimization_section, dict):
        return None
    strategy = optimization_section.get("strategy")

    # Handle TVL 0.9 dict format: {type: "nsga2", ...}
    if isinstance(strategy, dict):
        strategy = strategy.get("type")

    if not isinstance(strategy, str):
        return None

    # A retired strategy-preset name is refused by name here, exactly as at a
    # call site. Without this the name survives loading as an "algorithm" and
    # the run fails much later with "Unknown optimizer '<preset>'" — after the
    # session exists — on the one route where a retired name is most likely to
    # be checked into a repo rather than typed at a call site. Imported inside
    # the function because traigent.core.optimized_function imports this module.
    #
    # Checked against the *normalized* value, unlike a call site. The call-site
    # helper refuses only the exact spelling because a case variant there can be
    # a legitimately registered optimizer name (see its docstring); that reason
    # does not hold on this route, because this function lowercases every
    # strategy it resolves, so no casing from a spec can ever reach a
    # differently-cased registration. Refusing the literal value only would let
    # ``strategy: PARETO_FRONTIER`` load clean and die mid-run — the exact
    # failure this check exists to prevent. The message names the spelling the
    # spec actually used, so it can be found in the file.
    from traigent.core.optimized_function import (
        _REMOVED_STRATEGY_PRESETS,
        _removed_strategy_preset_message,
    )

    normalized = strategy.lower()
    if normalized in _REMOVED_STRATEGY_PRESETS:
        raise TypeError(_removed_strategy_preset_message(strategy))

    mapping = {
        "pareto_optimal": "nsga2",
        "nsga2": "nsga2",
        "grid": "grid",
        "grid_search": "grid",
        "random": "random",
        "random_search": "random",
        "bayesian": "bayesian",
        "tpe": "optuna",
    }
    return mapping.get(normalized, normalized)


def _compile_conditional_constraint(
    entry: dict[str, Any], constraint_id: Any, path: Path
) -> tuple[Callable[..., bool], bool]:
    when_expr = entry.get("when")
    then_expr = entry.get("then")
    if not isinstance(when_expr, str) or not isinstance(then_expr, str):
        raise TVLValidationError(  # no-echo-ok: constraint id from the caller's local spec
            f"Conditional constraint '{_short(constraint_id)}' requires 'when' and 'then' expressions"
        )
    when_compiled = compile_constraint_expression(
        when_expr, label=f"{path}:{constraint_id}:when"
    )
    then_compiled = compile_constraint_expression(
        then_expr, label=f"{path}:{constraint_id}:then"
    )
    requires_metrics = _METRICS_PREFIX in when_expr or _METRICS_PREFIX in then_expr

    def _conditional(
        config: dict[str, Any],
        metrics: dict[str, Any] | None = None,
        *,
        _when: Callable[..., Any] = when_compiled,
        _then: Callable[..., Any] = then_compiled,
    ) -> bool:
        if not _when(config, metrics):
            return True
        return bool(_then(config, metrics))

    return _conditional, requires_metrics


def _compile_rule_constraint(
    entry: dict[str, Any], constraint_id: Any, constraint_type: str, path: Path
) -> tuple[Callable[..., bool], bool]:
    rule_expr = entry.get("rule")
    if not isinstance(rule_expr, str):
        raise TVLValidationError(  # no-echo-ok: constraint id from the caller's local spec
            f"Constraint '{_short(constraint_id)}' requires a string 'rule' expression"
        )
    requires_metrics = _METRICS_PREFIX in rule_expr
    compiled_rule = compile_constraint_expression(
        rule_expr, label=f"{path}:{constraint_id}:rule"
    )

    if constraint_type != "forbidden":
        return compiled_rule, requires_metrics

    def _forbidden(
        config: dict[str, Any],
        metrics: dict[str, Any] | None = None,
        *,
        _rule: Callable[..., Any] = compiled_rule,
    ) -> bool:
        return not bool(_rule(config, metrics))

    return _forbidden, requires_metrics


def _compile_constraints(
    entries: list[Any],
    path: Path,
) -> list[CompiledConstraint]:
    compiled: list[CompiledConstraint] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TVLValidationError("constraint entries must be mappings")
        constraint_id = entry.get("id") or f"constraint_{index}"
        raw_constraint_type = entry.get("type") or "expression"
        if not isinstance(raw_constraint_type, str):
            raise TVLValidationError(  # no-echo-ok: constraint id and class name only
                f"Constraint '{_short(constraint_id)}' type must be a string, "
                f"got {type(raw_constraint_type).__name__}"
            )
        constraint_type = raw_constraint_type.lower()
        error_message = (
            entry.get("error_message") or f"Constraint {_short(constraint_id)} violated"
        )

        if constraint_type == "conditional":
            evaluator, requires_metrics = _compile_conditional_constraint(
                entry, constraint_id, path
            )
        else:
            evaluator, requires_metrics = _compile_rule_constraint(
                entry, constraint_id, constraint_type, path
            )

        compiled.append(
            CompiledConstraint(
                identifier=constraint_id,
                description=error_message,
                requires_metrics=requires_metrics,
                evaluator=evaluator,
                constraint_type=constraint_type,
            )
        )

    return compiled


def _build_metadata(
    resolved: dict[str, Any],
    path: Path,
    units: dict[str, str],
    constraints: list[CompiledConstraint],
) -> dict[str, Any]:
    spec_section = resolved.get("spec") or {}
    metadata_section = resolved.get("metadata") or {}
    triagent_section = resolved.get("triagent") or {}
    evaluation_section = resolved.get("evaluation") or {}

    metadata: dict[str, Any] = {
        "spec_id": spec_section.get("id"),
        "spec_version": spec_section.get("version"),
        "spec_path": str(path),
        "owner": metadata_section.get("owner"),
        "description": metadata_section.get("description"),
        "units": units,
        "triagent": triagent_section,
        "evaluation": evaluation_section,
        "constraints": [
            {
                "id": constraint.identifier,
                "type": constraint.constraint_type,
                "requires_metrics": constraint.requires_metrics,
            }
            for constraint in constraints
        ],
    }
    tags = metadata_section.get("tags")
    if isinstance(tags, list):
        metadata["tags"] = list(tags)
    return metadata


def _reject_noncanonical_root_constructs(raw_data: dict[str, Any]) -> None:
    """Reject SDK-only root constructs that canonical tvl-spec 2.0.0 rejects."""
    if "environments" in raw_data:
        raise TVLValidationError(
            "TVL spec uses unsupported root section 'environments'; canonical "
            "tvl-spec 2.0.0 has no multi-environment overlays"
        )
    objectives = raw_data.get("objectives")
    if isinstance(objectives, list) and any(
        isinstance(entry, dict) and "weight" in entry for entry in objectives
    ):
        raise TVLValidationError(
            "TVL objective declares unsupported field 'weight'; canonical "
            "TVL objectives have no weight"
        )


def _deep_merge_lists(
    base: dict[str, Any], overlay: dict[str, Any], list_keys: set[str]
) -> dict[str, Any]:
    """Deep merge with list concatenation for specified keys.

    Unlike _deep_merge which replaces lists, this function concatenates lists
    for specified keys (e.g., safety_constraints, objectives).

    Args:
        base: Base dictionary to merge into.
        overlay: Overlay dictionary with values to merge.
        list_keys: Set of keys where lists should be concatenated rather than replaced.

    Returns:
        Merged dictionary with lists concatenated for specified keys.
    """
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if key in list_keys and isinstance(value, list):
            # Concatenate lists for inheritance
            base_list = result.get(key, [])
            if isinstance(base_list, list):
                result[key] = base_list + copy.deepcopy(value)
            else:
                result[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge_lists(result[key], value, list_keys)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _resolve_spec_extends(
    raw_data: dict[str, Any],
    spec_path: Path,
    seen_paths: set[Path] | None = None,
) -> dict[str, Any]:
    """Resolve spec-level inheritance via 'extends' key.

    Supports inheriting from another TVL spec file. The base spec is loaded
    and deep-merged with the current spec. Lists for safety_constraints,
    objectives, tvars, and constraints are concatenated (not replaced).

    Args:
        raw_data: Parsed YAML data (raw dictionary).
        spec_path: Path to the current spec file (for relative path resolution).
        seen_paths: Set of already-visited paths for cycle detection.

    Returns:
        Resolved spec with inheritance applied.

    Raises:
        TVLValidationError: If there's a cycle in the extends chain or
            the base spec cannot be loaded.

    Example:
        # child.tvl.yml
        extends: ./base_safety.tvl.yml
        tvars:
          - name: model
            domain: ["gpt-4o"]

        # The child spec inherits all sections from base_safety.tvl.yml
        # and can override or extend them.
    """
    if seen_paths is None:
        seen_paths = set()

    extends = raw_data.get("extends")
    if not extends:
        return raw_data

    if not isinstance(extends, str):
        raise TVLValidationError(
            f"'extends' must be a string path, got {type(extends).__name__}"
        )

    # Resolve path relative to current spec. ``resolve()`` raises ValueError for
    # an embedded NUL; an over-long path only fails later, in ``is_file()``
    # (ENAMETOOLONG), with the whole path in the message.
    try:
        base_path = (spec_path.parent / extends).resolve()
    except (OSError, ValueError) as exc:
        raise TVLValidationError(  # no-echo-ok: file path in the caller's local spec
            f"Base spec path cannot be resolved: {_short(extends)}"
        ) from exc

    # Cycle detection
    if base_path in seen_paths:
        cycle_list = " -> ".join(str(p) for p in seen_paths) + f" -> {base_path}"
        raise TVLValidationError(f"Circular extends detected: {cycle_list}")

    seen_paths.add(spec_path.resolve())

    # Load base spec
    try:
        base_found = base_path.is_file()
    except (OSError, ValueError) as exc:
        raise TVLValidationError(  # no-echo-ok: file path in the caller's local spec
            f"Base spec path cannot be checked: {_short(extends)}"
        ) from exc
    if not base_found:
        raise TVLValidationError(  # no-echo-ok: local file paths only
            f"Base spec not found: {_short(extends)} (resolved to {_short(base_path, 300)})"
        )

    try:
        base_data = _safe_load_yaml(
            base_path.read_text(encoding="utf-8"), source="an extends base spec"
        )
    except UnicodeDecodeError as exc:
        raise TVLValidationError(  # no-echo-ok: local file path and byte offset only
            f"Base spec {_short(extends)} is not valid UTF-8 "
            f"(undecodable byte at offset {exc.start})"
        ) from exc
    except OSError as exc:
        raise TVLValidationError(  # no-echo-ok: file path in the caller's local spec
            f"Base spec cannot be read: {_short(extends)}"
        ) from exc
    except yaml.YAMLError as exc:
        raise TVLValidationError(  # no-echo-ok: local file path and YAML problem, which can name an alias or tag
            f"Failed to parse base spec {_short(extends)}: {_exc_text(exc)}"
        ) from exc

    if not isinstance(base_data, dict):
        raise TVLValidationError(
            f"Base spec {_short(extends)} must be a mapping"
        )  # no-echo-ok: file path in the caller's local spec

    # Recursively resolve base spec's extends
    resolved_base = _resolve_spec_extends(base_data, base_path, seen_paths)

    # Remove 'extends' from current spec before merging
    current_data = {k: v for k, v in raw_data.items() if k != "extends"}

    # Keys where lists should be concatenated (inherited + child)
    list_concat_keys = {
        "safety_constraints",
        "objectives",
        "tvars",
        # Note: constraints can be list or dict, handle dict case separately
    }

    # Deep merge with list concatenation for specified keys
    merged = _deep_merge_lists(resolved_base, current_data, list_concat_keys)

    # Special handling for constraints: if both are lists, concatenate
    inherited = _merge_inherited_constraints(
        resolved_base.get("constraints"),
        current_data.get("constraints"),
    )
    if inherited is not None:
        merged["constraints"] = inherited

    logger.debug("Resolved spec extends: %s -> %s", spec_path.name, base_path.name)
    return merged


def _merge_inherited_constraints(
    base_constraints: Any, current_constraints: Any
) -> Any | None:
    """Merge constraints from base and child specs during inheritance.

    Returns merged constraints, or None if no special merging needed.
    """
    if isinstance(base_constraints, list) and isinstance(current_constraints, list):
        return base_constraints + current_constraints

    if not isinstance(base_constraints, dict) or not isinstance(
        current_constraints, dict
    ):
        return None

    merged: dict[str, Any] = {}
    for section in ("structural", "derived"):
        base_list = base_constraints.get(section, [])
        current_list = current_constraints.get(section, [])
        if isinstance(base_list, list) and isinstance(current_list, list):
            merged[section] = base_list + current_list
        elif current_list:
            merged[section] = current_list
        elif base_list:
            merged[section] = base_list
    return merged


def _quote_is_unescaped(expression: str, index: int) -> bool:
    backslashes = 0
    j = index - 1
    while j >= 0 and expression[j] == "\\":
        backslashes += 1
        j -= 1
    return backslashes % 2 == 0


def _translate_expression(expression: str) -> str:
    """Translate canonical/CEL-like surface syntax to the Python dialect.

    ALL rewrites are quote-aware: quoted string spans pass through verbatim,
    so values like "k=v-style", "a && b", or "true" are never corrupted.
    Outside quotes the rewrites are: `&&`/`||`/`!` logicals, case-insensitive
    `true`/`false`/`null` literals, and canonical TVL `=` equality -> `==`
    (idempotent on `==`, `!=`, `<=`, `>=`).
    """

    def _rewrite_segment(segment: str) -> str:
        segment = segment.replace("&&", " and ")
        segment = segment.replace("||", " or ")
        segment = re.sub(r"(?<![=!<>])!(?![=])", " not ", segment)
        segment = re.sub(r"\btrue\b", "True", segment, flags=re.IGNORECASE)
        segment = re.sub(r"\bfalse\b", "False", segment, flags=re.IGNORECASE)
        segment = re.sub(r"\bnull\b", "None", segment, flags=re.IGNORECASE)
        segment = re.sub(r"(?<![=!<>])=(?!=)", "==", segment)
        return segment

    out: list[str] = []
    segment_start = 0
    i = 0
    n = len(expression)
    quote: str | None = None
    while i < n:
        ch = expression[i]
        if quote is None:
            if ch in ("'", '"'):
                out.append(_rewrite_segment(expression[segment_start:i]))
                segment_start = i
                quote = ch
            i += 1
            continue
        # inside a quoted span: a quote closes it only if preceded by an
        # EVEN number of backslashes (odd means the quote is escaped)
        if ch == quote:
            if _quote_is_unescaped(expression, i):
                out.append(expression[segment_start : i + 1])
                segment_start = i + 1
                quote = None
        i += 1
    out.append(
        expression[segment_start:]
        if quote is not None
        else _rewrite_segment(expression[segment_start:])
    )
    # The `!` -> " not " rewrite can leave leading/trailing whitespace, which
    # ast.parse(mode="eval") rejects as "unexpected indent" (#3229).
    return "".join(out).strip()


_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Call,
    ast.IfExp,
    ast.Attribute,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Subscript,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Mod,
    # ast.Pow intentionally excluded (#1966): the ``**`` operator on ints is
    # unbounded arbitrary-precision and enables integer-explosion DoS from
    # spec content (e.g. ``9**9**9**9``). Use the bounded float ``math.pow``
    # (whitelisted in _SAFE_MATH_CALLS) for legitimate exponentiation.
    ast.USub,
)

_SAFE_CONSTRAINT_CALLS = frozenset({"len", "min", "max", "sum", "abs", "any", "all"})
_SAFE_MATH_CALLS = frozenset(
    {
        "sqrt",
        "log",
        "log2",
        "log10",
        "exp",
        "expm1",
        "pow",
        "floor",
        "ceil",
        "trunc",
        "fabs",
        # NOTE: factorial / comb / perm intentionally excluded (#1966). They
        # return unbounded arbitrary-precision integers, so a literal argument
        # (e.g. ``math.factorial(100000000)``) is an integer-explosion DoS from
        # spec content — the same class the ``ast.Pow`` removal closes, reachable
        # via a plain integer literal without the ``**`` operator. Bounded float
        # exponentiation stays available via ``math.pow`` / ``math.exp``.
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "degrees",
        "radians",
        "hypot",
        "isfinite",
        "isinf",
        "isnan",
        "prod",
        "fsum",
        "gcd",
        "lcm",
        # comb / perm excluded with factorial above (#1966): unbounded ints.
        "copysign",
        "fmod",
        "remainder",
        "dist",
        "erf",
        "erfc",
        "gamma",
        "lgamma",
        "cbrt",
    }
)


def _is_allowed_constraint_call(func_node: ast.AST) -> bool:
    """Return True when a call target is explicitly permitted in constraints."""
    if isinstance(func_node, ast.Name):
        return func_node.id in _SAFE_CONSTRAINT_CALLS

    if isinstance(func_node, ast.Attribute):
        # Allow explicit math.<fn> subset only (e.g., math.sqrt, math.log)
        if (
            isinstance(func_node.value, ast.Name)
            and func_node.value.id == "math"
            and func_node.attr in _SAFE_MATH_CALLS
        ):
            return True

    return False


# Longest constraint expression accepted (the longest in the repo is < 100).
_MAX_CONSTRAINT_EXPRESSION_CHARS = 64 * 1024

# Largest sequence a constraint expression may build by repetition. Legitimate
# constraints never need more than a handful of elements; the bound is checked
# on the operands BEFORE the allocation, so it never relies on MemoryError.
_MAX_CONSTRAINT_SEQUENCE_LEN = 1024

_GUARDED_MUL = "__tvl_mul__"
_GUARDED_MOD = "__tvl_mod__"
_GUARDED_ADD = "__tvl_add__"
_SEQUENCE_TYPES = (str, bytes, bytearray, list, tuple)


# Largest integer (in bits) a constraint expression may produce. Checked from
# the operands' bit lengths BEFORE multiplying, so nesting cannot amplify cost.
_MAX_CONSTRAINT_INT_BITS = 4096


_INT_LIMIT_MSG = (
    "Integer result in a constraint expression is limited to "
    f"{_MAX_CONSTRAINT_INT_BITS} bits"
)


_CONTAINER_TYPES = (list, tuple, dict, set, frozenset)


def _as_int(value: Any) -> int | None:
    """The plain ``int`` for any integral operand (``numpy.int64`` too), else None."""
    if isinstance(value, int):
        return value
    if isinstance(value, (float, complex, str, bytes, bytearray)):
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None


def _int_bits(value: Any) -> int:
    as_int = _as_int(value)
    return abs(as_int).bit_length() if as_int is not None else 0


def _guarded_mul(left: Any, right: Any) -> Any:
    """``left * right`` with repetition and integer growth bounded up front."""
    for seq, raw_count in ((left, right), (right, left)):
        count = _as_int(raw_count)
        if isinstance(seq, _SEQUENCE_TYPES) and count is not None:
            # count <= 1 never grows the sequence, so it is always allowed.
            if count > 1 and len(seq) * count > _MAX_CONSTRAINT_SEQUENCE_LEN:
                raise TVLValidationError(  # no-echo-ok: own constant limit only
                    "Sequence repetition in a constraint expression is limited "
                    f"to {_MAX_CONSTRAINT_SEQUENCE_LEN} elements"
                )
            # Repeating a container of containers aliases it: each level passes
            # the length cap, yet comparing/hashing the result walks
            # len**depth elements. Only flat repetition is allowed.
            if count > 1 and any(isinstance(e, _CONTAINER_TYPES) for e in seq):
                raise TVLValidationError(
                    "Repeating a sequence that contains containers is not "
                    "supported in constraint expressions"
                )
    # x * 0 and x * +-1 never grow x, so they are allowed at the cap itself.
    left_int, right_int = _as_int(left), _as_int(right)
    trivial = any(i is not None and abs(i) <= 1 for i in (left_int, right_int))
    if not trivial and _int_bits(left) + _int_bits(right) > _MAX_CONSTRAINT_INT_BITS:
        raise TVLValidationError(
            _INT_LIMIT_MSG
        )  # no-echo-ok: own constant limit message
    return left * right


def _guarded_add(left: Any, right: Any) -> Any:
    """``left + right`` with concatenation length and integer growth bounded."""
    if isinstance(left, _SEQUENCE_TYPES) and isinstance(right, _SEQUENCE_TYPES):
        if len(left) + len(right) > _MAX_CONSTRAINT_SEQUENCE_LEN:
            raise TVLValidationError(  # no-echo-ok: own constant limit only
                "Sequence concatenation in a constraint expression is limited "
                f"to {_MAX_CONSTRAINT_SEQUENCE_LEN} elements"
            )
    elif max(_int_bits(left), _int_bits(right)) > _MAX_CONSTRAINT_INT_BITS:
        raise TVLValidationError(
            _INT_LIMIT_MSG
        )  # no-echo-ok: own constant limit message
    return left + right


def _guarded_sum(iterable: Any, /, start: Any = 0) -> Any:
    """``sum`` that cannot concatenate sequences past the cap or grow big ints.

    Folds through ``_guarded_add`` one item at a time, so the first operand
    that would breach a cap raises before any further work, and the iterable is
    never copied. A string/bytes argument is rejected without being walked.
    """
    if isinstance(iterable, (str, bytes, bytearray)):
        raise TVLValidationError(
            "sum() over a string or bytes is not supported in constraint expressions"
        )
    if isinstance(start, _SEQUENCE_TYPES):
        total = start
        for item in iterable:
            total = _guarded_add(total, item)
        return total
    # Numeric path: check each operand lazily (the first breach raises before
    # any further work), then let builtin sum do the arithmetic so float
    # summation keeps its compensated result.
    items = []
    for item in iterable:
        if isinstance(item, _SEQUENCE_TYPES):
            raise TVLValidationError(
                "sum() of sequences needs a sequence start value in constraint "
                "expressions"
            )
        _reject_oversized_int_operands((item,))
        items.append(item)
    _reject_oversized_int_operands((start,))
    return sum(items, start)


def _guarded_prod(iterable: Any, /, *, start: Any = 1) -> Any:
    """``math.prod`` routed pairwise through ``_guarded_mul``.

    Every step gets the sequence-repetition and integer-growth bounds, so a
    non-numeric operand (``math.prod([1000, 1000, "ab"])``) cannot repeat.
    """
    result = start
    for item in tuple(iterable):
        result = _guarded_mul(result, item)
    return result


def _guarded_lcm(*values: Any) -> Any:
    if any(isinstance(v, _SEQUENCE_TYPES) for v in values):
        raise TVLValidationError("math.lcm in a constraint requires integers")
    if sum(_int_bits(v) for v in values) > _MAX_CONSTRAINT_INT_BITS:
        raise TVLValidationError(  # no-echo-ok: own constant limit only
            "Integer result in a constraint expression is limited to "
            f"{_MAX_CONSTRAINT_INT_BITS} bits"
        )
    return math.lcm(*values)


def _guarded_gcd(*values: Any) -> Any:
    """``math.gcd`` with operand size bounded (cost is quadratic in it)."""
    _reject_oversized_int_operands(values)
    return math.gcd(*values)


def _reject_oversized_int_operands(values: Any) -> None:
    for value in values:
        if _int_bits(value) > _MAX_CONSTRAINT_INT_BITS:
            raise TVLValidationError(  # no-echo-ok: own constant limit only
                "Integer operand in a constraint expression is limited to "
                f"{_MAX_CONSTRAINT_INT_BITS} bits"
            )


# ``math`` as seen by constraints: the stdlib module with the two functions
# whose integer results grow with their operands replaced by bounded versions.
_CONSTRAINT_MATH = types.SimpleNamespace(
    **{n: getattr(math, n) for n in dir(math) if not n.startswith("_")}
)
_CONSTRAINT_MATH.prod = _guarded_prod
_CONSTRAINT_MATH.lcm = _guarded_lcm
_CONSTRAINT_MATH.gcd = _guarded_gcd


def _guarded_mod(left: Any, right: Any) -> Any:
    """``left % right``; printf-style string formatting is not permitted.

    ``"%99999999d" % 1`` allocates an operand-controlled amount of memory, and
    constraints have no use for string formatting, so str/bytes on the left is
    rejected outright (numeric modulo is unaffected).
    """
    if isinstance(left, (str, bytes, bytearray)):
        raise TVLValidationError(
            "String formatting ('%') is not supported in constraint expressions"
        )
    _reject_oversized_int_operands((left, right))
    return left % right


_GUARDED_BINOPS: dict[type, str] = {
    ast.Mult: _GUARDED_MUL,
    ast.Mod: _GUARDED_MOD,
    ast.Add: _GUARDED_ADD,
}


def _bound_constraint_operators(tree: ast.Expression) -> ast.Expression:
    """Rewrite a VALIDATED tree so ``*``, ``%`` and ``+`` are size-bounded.

    Iterative (children before parents) so long operator chains do not hit the
    interpreter recursion limit.
    """
    nodes = list(ast.walk(tree))
    # Process deepest nodes first: ast.walk is breadth-first, so reversed order
    # visits every child before its parent.
    for parent in reversed(nodes):
        for field, value in ast.iter_fields(parent):
            if isinstance(value, ast.BinOp) and type(value.op) in _GUARDED_BINOPS:
                setattr(parent, field, _guard_binop(value))
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, ast.BinOp) and type(item.op) in _GUARDED_BINOPS:
                        value[i] = _guard_binop(item)
    return tree


def _guard_binop(node: ast.BinOp) -> ast.Call:
    # Locations are copied per node (ast.fix_missing_locations is recursive).
    func = ast.copy_location(
        ast.Name(id=_GUARDED_BINOPS[type(node.op)], ctx=ast.Load()), node
    )
    call = ast.Call(func=func, args=[node.left, node.right], keywords=[])
    return ast.copy_location(call, node)


_EXC_TEXT_LIMIT = 500
_YAML_PART_LIMIT = 200


def _yaml_error_text(exc: yaml.MarkedYAMLError) -> str:
    """Parser diagnostic with its problem and position, not the source snippet.

    ``str(exc)`` leads with context and appends the offending source lines, so
    a blanket cut loses the part that says what is wrong and where.
    """
    parts = [
        _short(part, _YAML_PART_LIMIT)
        for part in (exc.context, exc.problem)
        if isinstance(part, str) and part
    ]
    text = "; ".join(parts) or type(exc).__name__
    mark = exc.problem_mark or exc.context_mark
    if mark is not None:
        text += f" (line {mark.line + 1}, column {mark.column + 1})"
    return text


_MAX_VALIDATOR_ISSUES = 20


def _render_validator_issues(issues: Any) -> str:
    """One bounded, escaped line per issue a validator plugin returned.

    Plugin issue text is third-party: it can carry spec bytes, so each one goes
    through the same escaping and cap as an exception message, a ``__str__``
    that raises degrades to a placeholder, and the number of lines is capped.
    """
    lines: list[str] = []
    more = 0
    try:
        total = len(issues)
    except Exception:  # noqa: BLE001 - an unsized iterable: count what is read
        total = None
    try:
        for index, issue in enumerate(issues):
            if index >= _MAX_VALIDATOR_ISSUES:
                if total is None:
                    more = -1
                else:
                    more = total - _MAX_VALIDATOR_ISSUES
                break
            try:
                text = _exc_text(ValueError(str(issue)))
            except Exception:  # noqa: BLE001 - a hostile ``__str__``
                text = "<unprintable issue>"
            lines.append(f"- {text}")
    except Exception:  # noqa: BLE001 - a hostile iterator
        lines.append("- <unprintable issue>")
    if more > 0:
        lines.append(f"... and {more} more")
    elif more < 0:
        lines.append("... and more")
    return "\n".join(lines)


def _exc_text(exc: BaseException, *, keep_newlines: bool = False) -> str:
    """Bounded ``str(exc)`` that cannot itself raise.

    ``str(KeyError(<huge int>))`` raises ``ValueError`` (int-to-str digit
    limit), which would escape the constraint error contract. The limit is
    generous because the echoed spec values inside a message are bounded where
    the message is built; this cap only guards against an unbounded remainder.
    Every control character, newline and tab included, is escaped, so a
    third-party exception cannot add lines to the message; ``keep_newlines``
    is for our own multi-line help text only.
    """
    try:
        if isinstance(exc, yaml.MarkedYAMLError):
            return _yaml_error_text(exc)
        raw = str(exc)
        clipped = len(raw) > _EXC_TEXT_LIMIT
        # Third-party text can carry spec bytes: escape every unprintable
        # character (C0, DEL, C1, bidi/zero-width format characters, newline
        # and tab) unless the caller passes our own multi-line help text.
        keep = "\n\t" if keep_newlines else ""
        text = "".join(
            (
                ch
                if ch in keep or ch.isprintable()
                else ch.encode("unicode_escape").decode("ascii")
            )
            for ch in raw[:_EXC_TEXT_LIMIT]
        )
        return (
            text[:_EXC_TEXT_LIMIT] + "..."
            if clipped or len(text) > _EXC_TEXT_LIMIT
            else text
        )
    except Exception:  # noqa: BLE001 - formatting must never mask the real error
        return type(exc).__name__


def _validate_expression_ast(node: ast.AST, source: str) -> None:
    shown = _short(source, 300)
    for child in ast.walk(node):
        if not isinstance(child, _ALLOWED_AST_NODES):
            raise TVLValidationError(  # no-echo-ok: class name and constraint label only
                f"Unsupported expression construct '{type(child).__name__}' "
                f"in '{shown}'"
            )
        if isinstance(child, ast.Attribute) and child.attr.startswith("__"):
            raise TVLValidationError(  # no-echo-ok: dunder identifier and constraint label only
                f"Unsafe attribute access '{_short(child.attr)}' in '{shown}'"
            )
        if isinstance(child, ast.Name) and child.id.startswith("__"):
            raise TVLValidationError(  # no-echo-ok: dunder identifier and constraint label only
                f"Unsafe identifier '{_short(child.id)}' in '{shown}'"
            )
        if isinstance(child, ast.Call) and not _is_allowed_constraint_call(child.func):
            raise TVLValidationError(  # no-echo-ok: constraint label only
                f"Unsupported function call in '{shown}'; "
                "only len/min/max/sum/abs/any/all and math.<fn> are allowed"
            )
        # Integer literals are bounded like computed integers: hex/octal/binary
        # literals are not subject to Python's decimal digit limit, and
        # ``%``/``math.gcd`` cost grows with operand size on every evaluation.
        # bit_length() is O(1); the value is never rendered.
        if (
            isinstance(child, ast.Constant)
            and isinstance(child.value, int)
            and not isinstance(child.value, bool)
            and child.value.bit_length() > _MAX_CONSTRAINT_INT_BITS
        ):
            raise TVLValidationError(  # no-echo-ok: own constant limit only
                "Integer literal in a constraint expression is limited to "
                f"{_MAX_CONSTRAINT_INT_BITS} bits"
            )
        # Hash-colliding elements make set/dict/list construction and
        # comparison quadratic, so display sizes are capped like repetition.
        if isinstance(child, (ast.Set, ast.List, ast.Tuple)):
            size = len(child.elts)
        elif isinstance(child, ast.Dict):
            size = len(child.keys)
        else:
            size = 0
        if size > _MAX_CONSTRAINT_SEQUENCE_LEN:
            raise TVLValidationError(  # no-echo-ok: own constant limit only
                "A list, tuple, set or dict literal in a constraint expression "
                f"is limited to {_MAX_CONSTRAINT_SEQUENCE_LEN} elements"
            )


class _AttributeView:
    """Proxy that exposes dictionary keys as attributes.

    Dotted tvar names are FLAT keys in canonical TVL (`retriever.k` is one
    name), so a missing attribute falls back to a dotted-prefix view that
    resolves attribute chains against the flat key set. Genuinely nested
    mappings keep their attribute-chain semantics (checked first).
    """

    __slots__ = ("_data",)

    def __init__(self, data: dict[str, Any]):
        self._data = data

    def __getattr__(self, item: str) -> Any:
        if item in self._data:
            return self._wrap(self._data[item])
        prefix = item + "."
        if any(isinstance(key, str) and key.startswith(prefix) for key in self._data):
            return _DottedPrefixView(self._data, item)
        return None

    def __getitem__(self, key: str) -> Any:
        return self._wrap(self._data[key])

    def get(self, key: str, default: Any = None) -> Any:
        return self._wrap(self._data.get(key, default))

    @staticmethod
    def _wrap(value: Any) -> Any:
        if isinstance(value, dict):
            return _AttributeView(value)
        return value

    @staticmethod
    def wrap_value(value: Any) -> Any:
        """Public wrapper used when binding bare config roots."""
        return _AttributeView._wrap(value)


class _DottedPrefixView:
    """Resolves attribute chains against FLAT dotted keys (`a.b.c`)."""

    __slots__ = ("_data", "_prefix")

    def __init__(self, data: dict[str, Any], prefix: str):
        self._data = data
        self._prefix = prefix

    def __getattr__(self, item: str) -> Any:
        full = f"{self._prefix}.{item}"
        if full in self._data:
            return _AttributeView.wrap_value(self._data[full])
        deeper = full + "."
        if any(isinstance(key, str) and key.startswith(deeper) for key in self._data):
            return _DottedPrefixView(self._data, full)
        return None
