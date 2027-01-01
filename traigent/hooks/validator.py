"""Agent configuration validator for Traigent hooks.

Validates @traigent.optimize decorated functions against constraints
defined in traigent.yml.
"""

# Traceability: CONC-Layer-Core CONC-Quality-Reliability CONC-Quality-Maintainability FUNC-ORCH-LIFECYCLE REQ-ORCH-003

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from traigent.hooks.config import HooksConfig, load_hooks_config
from traigent.utils.cost_calculator import (
    ESTIMATION_MODEL_PRICING,
    MODEL_NAME_ALIASES,
    UnknownModelError,
    cost_from_tokens,
)
from traigent.utils.logging import get_logger

logger = get_logger(__name__)


# A dated snapshot suffix of the SAME model id: -YYYYMMDD, -YYYY-MM-DD, @YYYYMMDD.
_SNAPSHOT_SUFFIX = re.compile(r"^[-@](\d{8}|\d{4}-\d{2}-\d{2})\Z")


def _build_model_cost_per_1k() -> dict[str, float]:
    """Derive MODEL_COST_PER_1K from the canonical ESTIMATION_MODEL_PRICING.

    Computes a blended (input+output)/2 average per-1K-token cost for each
    model, then adds short-name aliases so that user configs in traigent.yml
    using names like ``"gpt-5.6-sol"`` or ``"claude-3-haiku"`` still resolve.
    """
    result: dict[str, float] = {}
    for model, pricing in ESTIMATION_MODEL_PRICING.items():
        avg_per_token = (
            pricing["input_cost_per_token"] + pricing["output_cost_per_token"]
        ) / 2
        result[model] = avg_per_token * 1000

    # Compatibility aliases are sourced from the canonical pricing module
    # to avoid duplicated alias maps drifting over time.
    for alias, canonical in MODEL_NAME_ALIASES.items():
        if alias not in result and canonical in result:
            result[alias] = result[canonical]

    return result


# Model cost estimates per 1K tokens (input + output average).
# Derived from the canonical ESTIMATION_MODEL_PRICING in cost_calculator.py.
MODEL_COST_PER_1K: dict[str, float] = _build_model_cost_per_1k()

# Ids that may be the base of a dated-snapshot match. Family aliases
# (``claude-haiku``) are exact-only: they must never price another generation.
_SNAPSHOT_BASES: frozenset[str] = frozenset(ESTIMATION_MODEL_PRICING)

# Default tokens per query estimate
DEFAULT_TOKENS_PER_QUERY = 1000


@dataclass
class ValidationIssue:
    """A single validation issue found during agent validation."""

    severity: str  # "error" or "warning"
    code: str  # Issue code (e.g., "BLOCKED_MODEL", "COST_EXCEEDED")
    message: str  # Human-readable message
    suggestion: str | None = None  # How to fix the issue


@dataclass
class ValidationResult:
    """Result of validating an agent configuration."""

    function_name: str
    is_valid: bool
    issues: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    # Configuration details
    models_found: list[str] = field(default_factory=list)
    estimated_cost_per_query: float | None = None

    @property
    def has_errors(self) -> bool:
        """Check if there are any blocking errors."""
        return any(issue.severity == "error" for issue in self.issues)

    @property
    def has_warnings(self) -> bool:
        """Check if there are any warnings."""
        return bool(self.warnings)

    def get_summary(self) -> str:
        """Get a one-line summary of validation result."""
        if self.is_valid:
            warnings_text = f" ({len(self.warnings)} warnings)" if self.warnings else ""
            return f"{self.function_name}: PASSED{warnings_text}"
        else:
            return f"{self.function_name}: FAILED ({len(self.issues)} issues)"


@dataclass
class AgentInfo:
    """Information about a discovered @traigent.optimize decorated function."""

    name: str
    file_path: str
    configuration_space: dict[str, Any]
    objectives: list[str]
    constraints: list[Any]

    @property
    def models(self) -> list[str]:
        """Extract model names from configuration space."""
        models: list[str] = []
        for key in ["model", "models", "llm_model", "model_name"]:
            if key in self.configuration_space:
                value = self.configuration_space[key]
                if isinstance(value, list):
                    models.extend(str(v) for v in value)
                else:
                    models.append(str(value))
        return models

    @property
    def max_tokens(self) -> int:
        """Get maximum tokens from configuration or default."""
        for key in ["max_tokens", "maxTokens", "max_output_tokens"]:
            if key in self.configuration_space:
                value = self.configuration_space[key]
                if isinstance(value, tuple):
                    return int(value[1])  # Use upper bound
                elif isinstance(value, list):
                    return int(max(value))
                else:
                    return int(value)
        return DEFAULT_TOKENS_PER_QUERY


class AgentValidator:
    """Validates agent configurations against Traigent constraints."""

    def __init__(self, config: HooksConfig | None = None) -> None:
        """Initialize validator with configuration.

        Args:
            config: HooksConfig to use, or None to auto-load from traigent.yml
        """
        if config is None:
            config = load_hooks_config()
        self.config = config

    def validate_agent(self, agent: AgentInfo) -> ValidationResult:
        """Validate a single agent against all constraints.

        Args:
            agent: AgentInfo describing the decorated function

        Returns:
            ValidationResult with all issues found
        """
        issues: list[ValidationIssue] = []
        warnings: list[ValidationIssue] = []

        # Run all validation checks
        issues.extend(self._validate_models(agent))
        cost_issues, cost_warnings = self._validate_cost(agent)
        issues.extend(cost_issues)
        warnings.extend(cost_warnings)

        # Tuned variable detection: warn about unoptimized variables
        # when no configuration_space is configured.
        if not agent.configuration_space:
            warnings.extend(self._warn_unoptimized_tvars(agent))

        # Calculate estimated cost
        estimated_cost = self._estimate_cost_per_query(agent)

        # Determine if valid (no errors)
        is_valid = not any(issue.severity == "error" for issue in issues)

        return ValidationResult(
            function_name=agent.name,
            is_valid=is_valid,
            issues=issues,
            warnings=warnings,
            models_found=agent.models,
            estimated_cost_per_query=estimated_cost,
        )

    def _warn_unoptimized_tvars(self, agent: AgentInfo) -> list[ValidationIssue]:
        """Detect unoptimized tuned variables and return warnings.

        Only runs when the agent has no configuration_space, giving actionable
        suggestions rather than errors.

        Args:
            agent: AgentInfo to inspect.

        Returns:
            List of warning ValidationIssues (never errors).
        """
        try:
            from traigent.tuned_variables.detection_types import DetectionConfidence
            from traigent.tuned_variables.detector import TunedVariableDetector

            detector = TunedVariableDetector()
            results = detector.detect_from_file(agent.file_path, agent.name)

            high_medium = [
                c
                for r in results
                for c in r.candidates
                if c.confidence
                in (DetectionConfidence.HIGH, DetectionConfidence.MEDIUM)
            ]

            if not high_medium:
                return []

            names = [c.name for c in high_medium]
            snippets = [
                c.suggested_range.to_parameter_range_code()
                for c in high_medium
                if c.suggested_range
            ]
            return [
                ValidationIssue(
                    severity="warning",
                    code="UNOPTIMIZED_TVARS",
                    message=(
                        f"No configuration_space set for '{agent.name}', "
                        f"but {len(high_medium)} tunable variable(s) detected: {names}"
                    ),
                    suggestion=(
                        "Add to @traigent.optimize(configuration_space={...}). "
                        f"Suggested ranges: {snippets}"
                    ),
                )
            ]
        except Exception:
            logger.debug(
                "Tuned variable detection failed during validation", exc_info=True
            )
            return []

    def _validate_models(self, agent: AgentInfo) -> list[ValidationIssue]:
        """Validate model constraints.

        Args:
            agent: AgentInfo to validate

        Returns:
            List of validation issues
        """
        issues = []
        model_constraints = self.config.constraints.models

        for model in agent.models:
            # Check blocked models
            if model in model_constraints.blocked_models:
                reason = model_constraints.blocked_reasons.get(
                    model, "Listed in blocked_models"
                )
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="BLOCKED_MODEL",
                        message=f"Model '{model}' is in blocked_models list",
                        suggestion=f"Reason: {reason}. Use an allowed model: {', '.join(model_constraints.allowed_models[:3]) or 'any non-blocked model'}",
                    )
                )

            # Check allowed models (if whitelist is specified)
            if (
                model_constraints.allowed_models
                and model not in model_constraints.allowed_models
            ):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="MODEL_NOT_ALLOWED",
                        message=f"Model '{model}' is not in allowed_models list",
                        suggestion=f"Use an allowed model: {', '.join(model_constraints.allowed_models)}",
                    )
                )

        return issues

    def _validate_cost(
        self, agent: AgentInfo
    ) -> tuple[list[ValidationIssue], list[ValidationIssue]]:
        """Validate cost constraints.

        Args:
            agent: AgentInfo to validate

        Returns:
            Tuple of (errors, warnings)
        """
        errors: list[ValidationIssue] = []
        warnings: list[ValidationIssue] = []

        cost_constraints = self.config.constraints.cost
        estimated_cost = self._estimate_cost_per_query(agent)

        # Fail closed: a cost ceiling is a policy surface, so a model with no
        # known price must never count as free (error, not warning).
        if cost_constraints.max_cost_per_query is not None:
            unpriced = self._unpriced_models(agent)
            if unpriced:
                errors.append(
                    ValidationIssue(
                        severity="error",
                        code="COST_UNKNOWN",
                        message=(
                            f"{len(unpriced)} configured model(s) have no known price, "
                            "so max_cost_per_query cannot be verified"
                        ),
                        suggestion="Use a model with a known price",
                    )
                )

        if estimated_cost is None:
            return errors, warnings

        # Check max cost per query
        if cost_constraints.max_cost_per_query is not None:
            if estimated_cost > cost_constraints.max_cost_per_query:
                errors.append(
                    ValidationIssue(
                        severity="error",
                        code="COST_EXCEEDED",
                        message=f"Estimated cost ${estimated_cost:.4f}/query exceeds max_cost_per_query (${cost_constraints.max_cost_per_query})",
                        suggestion="Use a more cost-effective model or reduce max_tokens",
                    )
                )
            elif (
                estimated_cost
                > cost_constraints.max_cost_per_query
                * cost_constraints.warn_threshold_pct
            ):
                warnings.append(
                    ValidationIssue(
                        severity="warning",
                        code="COST_WARNING",
                        message=f"Estimated cost ${estimated_cost:.4f}/query is close to limit (${cost_constraints.max_cost_per_query})",
                        suggestion="Consider cost optimization for production",
                    )
                )

        return errors, warnings

    @staticmethod
    def _lookup_cost_per_1k(model: str) -> float | None:
        """Return blended cost per 1K tokens for a model, or None if unpriced.

        Exact match first, then a dated snapshot of the same model id
        (``gpt-4o-mini-2024-07-18`` -> ``gpt-4o-mini``,
        ``claude-haiku-4-5-20260101`` -> ``claude-haiku-4-5``). Family aliases
        and other-generation ids never match by prefix. A model outside the
        static table is priced by the SDK's resolver, and an unknown model is
        reported as unpriced rather than mis-priced.
        """
        name = model.lower()
        exact = MODEL_COST_PER_1K.get(name)
        if exact is not None:
            return exact
        best: str | None = None
        for known in _SNAPSHOT_BASES:
            if (
                name.startswith(known)
                and _SNAPSHOT_SUFFIX.match(name[len(known) :])
                and (best is None or len(known) > len(best))
            ):
                best = known
        if best is not None:
            return MODEL_COST_PER_1K[best]

        # The resolver drops a "host/" or "host:" prefix, so it would price an
        # unknown host's model as the bare one. Such a name stays unpriced here.
        if "/" in name or ":" in name:
            return None

        # The static table lags current-generation models. Fall back to the
        # resolver the pre-run cost check uses; a zero price stays unpriced.
        # ValueError: the custom pricing file or JSON cannot be read.
        try:
            input_per_1k, _ = cost_from_tokens(1000, 0, model, strict=True)
            _, output_per_1k = cost_from_tokens(0, 1000, model, strict=True)
        except (ImportError, RuntimeError, UnknownModelError, ValueError):
            return None
        if input_per_1k + output_per_1k <= 0:
            return None
        return (input_per_1k + output_per_1k) / 2

    def _unpriced_models(self, agent: AgentInfo) -> list[str]:
        """Models in the agent config that have no known price."""
        return [m for m in agent.models if self._lookup_cost_per_1k(m) is None]

    def _estimate_cost_per_query(self, agent: AgentInfo) -> float | None:
        """Estimate cost per query for an agent.

        Args:
            agent: AgentInfo to estimate cost for

        Returns:
            Estimated cost in dollars, or None if cannot estimate
        """
        if not agent.models:
            return None

        max_tokens = agent.max_tokens

        # Calculate max cost across all configured models
        costs = []
        for model in agent.models:
            cost_per_1k = self._lookup_cost_per_1k(model)

            if cost_per_1k is not None:
                costs.append(cost_per_1k * (max_tokens / 1000))

        return max(costs) if costs else None

    def validate_file(self, file_path: Path | str) -> list[ValidationResult]:
        """Validate all @traigent.optimize functions in a Python file.

        Args:
            file_path: Path to Python file

        Returns:
            List of ValidationResults for each function found
        """
        from traigent.cli.function_discovery import discover_optimized_functions

        file_path = Path(file_path)
        results = []

        try:
            functions = discover_optimized_functions(str(file_path))

            for func_info in functions:
                agent = AgentInfo(
                    name=func_info.name,
                    file_path=str(file_path),
                    configuration_space=func_info.decorator_config.get(
                        "configuration_space", {}
                    ),
                    objectives=func_info.objectives,
                    constraints=func_info.decorator_config.get("constraints", []),
                )
                results.append(self.validate_agent(agent))

        except (Exception, SystemExit) as e:
            # SystemExit: a scanned module may call sys.exit() at import time;
            # it must be reported as a failure, not terminate the validator.
            # Report only the exception class: the message may carry content
            # from the scanned module (e.g. sys.exit("<secret>")).
            error_type = type(e).__name__
            logger.warning(f"Failed to validate file: {error_type}")
            results.append(
                ValidationResult(
                    function_name=str(file_path),
                    is_valid=False,
                    issues=[
                        ValidationIssue(
                            severity="error",
                            code="DISCOVERY_ERROR",
                            message=f"Failed to discover functions ({error_type})",
                            suggestion="Check file syntax and imports",
                        )
                    ],
                )
            )

        return results

    def validate_directory(
        self, directory: Path | str, recursive: bool = True
    ) -> list[ValidationResult]:
        """Validate all Python files in a directory.

        Args:
            directory: Directory to scan
            recursive: Whether to scan subdirectories

        Returns:
            List of ValidationResults for all functions found
        """
        directory = Path(directory)
        results = []

        pattern = "**/*.py" if recursive else "*.py"
        for py_file in directory.glob(pattern):
            # Skip common non-source directories
            # Only inspect components below the scan root so an explicit
            # target such as ``_agents/`` is not skipped.
            if any(
                part.startswith((".", "_", "venv", "node_modules", "__pycache__"))
                for part in py_file.relative_to(directory).parts
            ):
                continue

            # Check skip patterns
            if self._should_skip(py_file):
                continue

            results.extend(self.validate_file(py_file))

        return results

    def _should_skip(self, file_path: Path) -> bool:
        """Check if a file should be skipped based on patterns.

        Args:
            file_path: File path to check

        Returns:
            True if file should be skipped
        """
        import fnmatch

        file_str = str(file_path)

        for pattern in self.config.skip_patterns:
            if fnmatch.fnmatch(file_str, pattern):
                return True

        return False


def validate_agents_for_push(
    target_files: list[Path] | None = None,
    config_path: Path | str | None = None,
) -> tuple[bool, list[ValidationResult]]:
    """Validate agent configurations for a Git push operation.

    This is the main entry point for the pre-push hook.

    Args:
        target_files: Specific files to validate (None = auto-detect changed files)
        config_path: Path to traigent.yml (None = auto-detect)

    Returns:
        Tuple of (should_allow_push, list_of_results)
    """
    config = load_hooks_config(config_path)

    if not config.enabled:
        logger.info("Traigent hooks are disabled")
        return True, []

    validator = AgentValidator(config)
    all_results = []

    if target_files:
        for file_path in target_files:
            all_results.extend(validator.validate_file(file_path))
    else:
        # Validate current directory
        all_results = validator.validate_directory(Path.cwd())

    # Determine if push should be allowed
    has_errors = any(not result.is_valid for result in all_results)
    has_warnings = any(result.has_warnings for result in all_results)

    should_block = has_errors or (config.fail_on_warning and has_warnings)

    return not should_block, all_results
