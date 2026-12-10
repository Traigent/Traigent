"""Tool implementations for the local Traigent MCP server."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast
from urllib.parse import urlsplit, urlunsplit

from traigent.analytics.optimization_plan import OptimizationPlanClient
from traigent.cloud.credential_manager import CredentialManager
from traigent.config.backend_config import BackendConfig
from traigent.config.plan_endpoint import (
    backend_url_from_env,
    resolve_api_key,
    resolve_backend_url,
)
from traigent.config.project import read_optional_project_env
from traigent.config.tenant import TENANT_ENV_VAR, read_optional_env
from traigent.evaluators.base import DATASET_ROOT_ENV, _resolve_dataset_source
from traigent.hooks.validator import (
    _SNAPSHOT_BASES,
    DEFAULT_TOKENS_PER_QUERY,
    MODEL_COST_PER_1K,
)
from traigent.tuned_variables.detection_types import DetectionResult
from traigent.tuned_variables.detector import TunedVariableDetector
from traigent.utils.cost_calculator import (
    UnknownModelError,
    _is_dated_snapshot_of,
    cost_from_tokens,
)
from traigent.utils.env_config import mock_cost_preflight_guidance
from traigent.utils.exceptions import CostLimitExceeded
from traigent.utils.exceptions import ValidationError as TraigentValidationError
from traigent.utils.function_identity import sanitize_identifier
from traigent.utils.module_loading import (
    ModuleSpecError,
    find_optimized_functions,
    load_user_module,
)
from traigent.utils.persistence import PersistenceManager
from traigent.utils.secure_path import PathTraversalError, validate_path
from traigent.utils.validation import ValidationResult, Validators

_TRAIGENT_DIRNAME = ".traigent"

V1_TOOL_NAMES: tuple[str, ...] = (
    "auth_status",
    "detect_tvars",
    "scaffold_eval",
    "validate_dataset",
    "estimate_cost",
    "get_optimization_plan",
    "run_optimization",
    "get_results",
    "export_evidence",
)

_REAL_SPEND_MESSAGE = (
    "Real optimization spends provider tokens/money. Re-run with confirm=true "
    "and an explicit positive cost_limit to start a real run."
)
logger = logging.getLogger(__name__)

# Pre-run cost preflight refusals; for a mock run they get the dry-run guidance.
_COST_PREFLIGHT_REFUSALS = (CostLimitExceeded, UnknownModelError)

_EVAL_MANIFEST_SUFFIX = ".traigent-eval.json"
_APPROVED_EVAL_STATUSES = {"approved", "user_approved"}


class ToolInputError(ValueError):
    """Raised for user-correctable MCP tool input errors."""


def _failure(message: str, *, code: str = "invalid_input") -> dict[str, Any]:
    return {"ok": False, "code": code, "message": message}


def _optimization_failure(exc: Exception, *, mode: str) -> dict[str, Any]:
    """Build a content-free failure for a script/evaluator exception (#2625).

    Exception text can carry prompts, completions, customer data or credentials
    that pattern redaction cannot reliably catch, and the MCP response lands in
    the coding assistant's transcript. Both modes therefore return only a fixed
    message plus the exception class name. The log records the class name and a
    non-content fingerprint (length and a short hash of the message), never the
    text. No dedicated log file is created or named: the server's logger
    destination is deployer-configured, not a fixed path the SDK owns.
    """
    error_type = type(exc).__name__
    raw = str(exc)
    fingerprint = hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()[:12]
    logger.error(
        "run_optimization failed (mode=%s, type=%s, message_len=%d, sha256=%s)",
        mode,
        error_type,
        len(raw),
        fingerprint,
    )
    message = (
        f"Optimization failed with {error_type}. Exception details are withheld "
        "from the tool response; re-run the script directly to see them."
    )
    if mode == "mock" and isinstance(exc, _COST_PREFLIGHT_REFUSALS):
        # Fixed text, no exception content: a simulated run refused by the
        # pre-run cost preflight needs the dry-run route, not spend approval
        # (#2795).
        message += " " + mock_cost_preflight_guidance()
    return _failure(message, code="optimization_failed")


# Draft eval JSONL and manifests can hold customer examples: owner-only
# (CodeQL py/overly-permissive-file, confidentiality).
_PRIVATE_FILE_MODE = 0o600


def _open_after_lstat_checks(
    path: Path, root: Path, rel_parts: tuple[str, ...], flags: int
) -> int:
    """Reduced-guarantee open: refuse symlinked components, then a plain open."""
    current = root
    for part in rel_parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise OSError(f"refusing to write through symlink: {current}")
    if path.is_symlink():
        raise OSError(f"refusing to write through symlink: {path}")
    return os.open(path, flags, _PRIVATE_FILE_MODE)


def _write_text_nofollow(
    path: Path, text: str, *, overwrite: bool, root: Path | None = None
) -> None:
    """Write ``text`` without ever following a symlink (#2626).

    ``root`` is the trusted workspace root (default: the resolved cwd). Where
    the platform has ``O_NOFOLLOW``, ``O_DIRECTORY`` and ``dir_fd`` support
    (POSIX), the path is walked from ``root`` one component at a time, each
    directory opened with ``O_NOFOLLOW`` relative to its parent's fd, and the
    final file opened relative to the last directory fd, so a symlink swapped
    in at ANY level after an earlier check is refused (``OSError``). Without
    ``overwrite`` the final open is also ``O_EXCL``.

    Reduced guarantee (e.g. Windows, no ``O_NOFOLLOW``/``dir_fd``): fall back to
    ``lstat`` checks of every component under ``root`` followed by a plain
    ``os.open``. That narrows but cannot close the check-then-open race.
    """
    root = (root or Path.cwd()).resolve()
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError as exc:
        raise OSError(f"path escapes the workspace root: {path}") from exc
    if not rel_parts:
        raise OSError("refusing to write to the workspace root itself")

    no_follow = getattr(os, "O_NOFOLLOW", 0)
    o_directory = getattr(os, "O_DIRECTORY", 0)
    flags = os.O_WRONLY | os.O_CREAT | no_follow
    flags |= os.O_TRUNC if overwrite else os.O_EXCL

    if no_follow and o_directory and os.open in os.supports_dir_fd:
        dir_flags = os.O_RDONLY | o_directory | no_follow
        fd = os.open(root, os.O_RDONLY | o_directory)
        try:
            for part in rel_parts[:-1]:
                next_fd = os.open(part, dir_flags, dir_fd=fd)
                os.close(fd)
                fd = next_fd
            file_fd = os.open(rel_parts[-1], flags, _PRIVATE_FILE_MODE, dir_fd=fd)
        finally:
            os.close(fd)
    else:
        file_fd = _open_after_lstat_checks(path, root, rel_parts, flags)
    if hasattr(os, "fchmod"):
        # Tighten a pre-existing file too (os.open's mode only applies on create).
        os.fchmod(file_fd, _PRIVATE_FILE_MODE)
    with os.fdopen(file_fd, "w", encoding="utf-8") as handle:
        handle.write(text)


def _serialize_validation_result(result: ValidationResult) -> dict[str, Any]:
    return {
        "ok": result.is_valid,
        "errors": [
            {
                "field": error.field,
                "message": error.message,
                "error_code": error.error_code,
                "severity": error.severity,
                "suggestions": list(error.suggestions),
                "context": dict(error.context),
            }
            for error in result.errors
        ],
        "warnings": [
            {
                "field": warning.field,
                "message": warning.message,
                "error_code": warning.error_code,
                "severity": warning.severity,
                "suggestions": list(warning.suggestions),
                "context": dict(warning.context),
            }
            for warning in result.warnings
        ],
        "suggestions": list(result.suggestions),
        "feedback": result.get_feedback(),
    }


def _resolve_cwd_file(
    file_path: str | Path,
    *,
    field_name: str,
    suffix: str | None = None,
) -> Path:
    root = Path.cwd().resolve()
    try:
        resolved = validate_path(Path(file_path).expanduser(), root, must_exist=True)
    except FileNotFoundError as exc:
        raise ToolInputError(f"{field_name} does not exist: {file_path}") from exc
    except PathTraversalError as exc:
        raise ToolInputError(
            f"{field_name} must stay under the current working directory: {root}"
        ) from exc

    if not resolved.is_file():
        raise ToolInputError(f"{field_name} must be a file: {resolved}")
    if suffix is not None and resolved.suffix != suffix:
        raise ToolInputError(f"{field_name} must be a {suffix} file: {resolved}")
    return cast(Path, resolved)


def _resolve_cwd_output_file(
    file_path: str | Path,
    *,
    field_name: str,
    suffix: str | None = None,
) -> Path:
    root = Path.cwd().resolve()
    try:
        resolved = validate_path(Path(file_path).expanduser(), root, must_exist=False)
    except PathTraversalError as exc:
        raise ToolInputError(
            f"{field_name} must stay under the current working directory: {root}"
        ) from exc

    if suffix is not None and resolved.suffix != suffix:
        raise ToolInputError(f"{field_name} must be a {suffix} file: {resolved}")
    try:
        resolved.parent.relative_to(root)
    except ValueError as exc:
        raise ToolInputError(
            f"{field_name} parent must stay under the current working directory: {root}"
        ) from exc
    return cast(Path, resolved)


def _dataset_root() -> Path:
    configured = os.environ.get(DATASET_ROOT_ENV)
    if configured:
        # resolve(strict=True) raises FileNotFoundError when the configured root
        # is missing; surface it as a structured path_rejected failure instead of
        # letting it crash the tool call.
        try:
            return Path(configured).expanduser().resolve(strict=True)
        except FileNotFoundError as exc:
            raise ToolInputError(
                f"{DATASET_ROOT_ENV} points at a directory that does not exist: "
                f"{configured}"
            ) from exc
    return Path.cwd().resolve()


def _resolve_dataset_path(path: str | Path) -> tuple[Path, Path]:
    root = _dataset_root()
    try:
        resolved_path, _registry_entry = _resolve_dataset_source(str(path))
    except TraigentValidationError as exc:
        raise ToolInputError(str(exc)) from exc
    except FileNotFoundError as exc:
        raise ToolInputError(str(exc)) from exc

    # Resolve to the REAL path before the containment check. A lexical
    # relative_to() on a possibly-unresolved path would let a symlink inside the
    # dataset root point outside and pass. validate_path() resolves symlinks and
    # re-checks containment against the resolved root.
    try:
        contained = validate_path(resolved_path, root, must_exist=True)
    except FileNotFoundError as exc:
        raise ToolInputError(f"Dataset path does not exist: {resolved_path}") from exc
    except PathTraversalError as exc:
        raise ToolInputError(
            f"Dataset path must stay under {DATASET_ROOT_ENV or 'cwd'} ({root}): "
            f"{resolved_path}"
        ) from exc
    return cast(Path, contained), root


def _mask_api_key(api_key: str | None) -> dict[str, Any]:
    if not api_key:
        return {"present": False, "prefix": None, "last4": None, "masked": None}

    prefix = api_key[:4]
    last4 = api_key[-4:] if len(api_key) > 8 else None
    masked = f"{prefix}...{last4}" if last4 is not None else f"{prefix}..."
    return {"present": True, "prefix": prefix, "last4": last4, "masked": masked}


def _sanitize_backend_url(url: str | None) -> str | None:
    """Strip any userinfo (``user:pass@``) from a backend URL before returning it.

    Credentials embedded in the URL must never leak into the MCP payload.
    """
    if not url:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.username or parts.password:
        host = parts.hostname or ""
        if parts.port is not None:
            host = f"{host}:{parts.port}"
        parts = parts._replace(netloc=host)
    return urlunsplit(parts)


async def auth_status_tool(check: bool = False) -> dict[str, Any]:
    """Return local auth status with masked key metadata only."""
    credentials = CredentialManager.get_credentials()
    api_key = credentials.get("api_key")
    if api_key is not None and not isinstance(api_key, str):
        api_key = None

    tenant_id = credentials.get("tenant_id") or read_optional_env(TENANT_ENV_VAR)
    project_id = credentials.get("project_id") or read_optional_project_env()
    backend_url = credentials.get("backend_url") or BackendConfig.get_backend_url()
    authenticated = bool(api_key or credentials.get("jwt_token"))
    validity: dict[str, Any] = {
        "checked": False,
        "valid": None,
        "source": "not_checked",
    }

    if check:
        if not api_key:
            validity = {
                "checked": True,
                "valid": False,
                "source": "local",
                "message": "No API key is available to validate.",
            }
        else:
            try:
                from traigent.cli.auth_commands import TraigentAuthCLI

                auth_cli = TraigentAuthCLI(backend_url_override=cast(str, backend_url))
                key_check = await auth_cli._check_api_key_state(api_key, verbose=False)
            except Exception:
                # Live validation must NEVER propagate an exception into the MCP
                # payload — its message could embed response bodies or URLs.
                # Return a structured failure with a generic message instead.
                validity = {
                    "checked": True,
                    "valid": None,
                    "source": "backend",
                    "message": "Live validation could not be completed.",
                }
            else:
                # Tri-state: an unanswered check (429/5xx/timeout) is "unknown",
                # not "invalid" (#2832).
                validity = {
                    "checked": True,
                    "valid": {"valid": True, "rejected": False}.get(
                        key_check.state.value
                    ),
                    "source": "backend",
                }

    auth_type = _auth_type(api_key, credentials)

    return {
        "ok": True,
        "authenticated": authenticated,
        "credential_source": credentials.get("source") or "none",
        "api_key": _mask_api_key(api_key),
        "auth_type": auth_type,
        "tenant_id": tenant_id,
        "project_id": project_id,
        "backend_url": _sanitize_backend_url(cast("str | None", backend_url)),
        "validity": validity,
    }


def _auth_type(api_key: str | None, credentials: dict[str, Any]) -> str:
    if api_key:
        return "api_key"
    elif credentials.get("jwt_token"):
        return "jwt"
    else:
        return "none"


def _serialize_detection_result(result: DetectionResult) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for candidate in result.candidates:
        suggested_range = candidate.suggested_range
        candidates.append(
            {
                "name": candidate.name,
                "type": candidate.candidate_type.value,
                "confidence": candidate.confidence.value,
                "line": candidate.location.line,
                "col_offset": candidate.location.col_offset,
                "current_value": candidate.current_value,
                "canonical_name": candidate.canonical_name,
                "reasoning": candidate.reasoning,
                "detection_source": candidate.detection_source,
                "suggested_range": (
                    {
                        "range_type": suggested_range.range_type,
                        "kwargs": dict(suggested_range.kwargs),
                        "code": suggested_range.to_parameter_range_code(),
                    }
                    if suggested_range
                    else None
                ),
            }
        )

    return {
        "function_name": result.function_name,
        "count": result.count,
        "source_hash": result.source_hash,
        "detection_strategies_used": list(result.detection_strategies_used),
        "warnings": list(result.warnings),
        "configuration_space": result.to_configuration_space(min_confidence="low"),
        "candidates": candidates,
    }


def detect_tvars_tool(
    file_path: str,
    function_name: str | None = None,
) -> dict[str, Any]:
    """Detect tuned variables in a Python file contained by cwd."""
    try:
        resolved = _resolve_cwd_file(file_path, field_name="file_path", suffix=".py")
    except ToolInputError as exc:
        return _failure(str(exc), code="path_rejected")

    detector = TunedVariableDetector()
    results = detector.detect_from_file(resolved, function_name)
    return {
        "ok": True,
        "file_path": str(resolved),
        "path_policy": "file_path must resolve under the current working directory.",
        "results": [_serialize_detection_result(result) for result in results],
    }


def validate_dataset_tool(path: str) -> dict[str, Any]:
    """Validate a dataset path contained by TRAIGENT_DATASET_ROOT/cwd."""
    try:
        resolved_path, root = _resolve_dataset_path(path)
    except ToolInputError as exc:
        return _failure(str(exc), code="path_rejected")

    result = Validators.validate_dataset(str(resolved_path))
    payload = _serialize_validation_result(result)
    payload.update(
        {
            "dataset_path": str(resolved_path),
            "dataset_root": str(root),
            "path_policy": (
                f"path must resolve under {DATASET_ROOT_ENV} when set; "
                "otherwise under the current working directory."
            ),
        }
    )
    return payload


def _eval_manifest_path(dataset_path: Path) -> Path:
    return dataset_path.with_name(dataset_path.name + _EVAL_MANIFEST_SUFFIX)


def _draft_eval_row(index: int, agent_type: str) -> dict[str, Any]:
    return {
        "input": {
            "query": f"REVIEW_ME_{index:03d}",
            "context": f"Draft {agent_type} evaluation example. Replace before real evidence.",
        },
        "output": f"REVIEW_ME_EXPECTED_{index:03d}",
    }


def scaffold_eval_tool(
    agent_type: str = "agent",
    output_path: str = "eval.draft.jsonl",
    example_count: int = 3,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create a reviewable draft evaluation JSONL plus approval manifest."""
    if example_count < 1 or example_count > 50:
        return _failure("example_count must be between 1 and 50.")

    try:
        resolved_path = _resolve_cwd_output_file(
            output_path,
            field_name="output_path",
            suffix=".jsonl",
        )
    except ToolInputError as exc:
        return _failure(str(exc), code="path_rejected")

    manifest_path = _eval_manifest_path(resolved_path)
    # The manifest name is derived lexically, so a pre-existing symlink there
    # could redirect the write outside the workspace (#2626). `exists()` also
    # follows links and reads a dangling one as absent, so check the link itself.
    if manifest_path.is_symlink():
        return _failure(
            "The approval manifest path is a symbolic link; refusing to write "
            "through it. Remove the link or choose a different output_path.",
            code="path_rejected",
        )
    if not overwrite and (resolved_path.exists() or manifest_path.exists()):
        return _failure(
            "Draft eval output or manifest already exists. Re-run with overwrite=true "
            "or choose a different output_path.",
            code="already_exists",
        )

    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [_draft_eval_row(index, agent_type) for index in range(1, example_count + 1)]
    try:
        _write_text_nofollow(
            resolved_path,
            "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
            overwrite=overwrite,
        )
    except OSError:
        return _failure(
            "Could not write the draft eval file (symlink or existing file).",
            code="path_rejected",
        )

    now = datetime.now(UTC).isoformat()
    manifest = {
        "schema_version": "traigent.eval_provenance.v1",
        "dataset_path": str(resolved_path),
        "dataset_sha256": None,
        "provenance": "draft_scaffold",
        "approval_status": "draft",
        "generated_by": "traigent.mcp.scaffold_eval",
        "generated_at": now,
        "approved_by": None,
        "approved_at": None,
        "notes": [
            "Generated examples are draft evidence only.",
            "Real optimization refuses this dataset until approval_status is user_approved or approved.",
        ],
    }
    try:
        _write_text_nofollow(
            manifest_path,
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            overwrite=overwrite,
        )
    except OSError:
        return _failure(
            "Could not write the approval manifest (symlink or existing file).",
            code="path_rejected",
        )

    validation = validate_dataset_tool(str(resolved_path))
    return {
        "ok": True,
        "dataset_path": str(resolved_path),
        "manifest_path": str(manifest_path),
        "example_count": example_count,
        "approval_status": "draft",
        "evidence_status": "draft_evidence",
        "validation": validation,
        "next_steps": [
            "Review or replace every generated example.",
            "Set manifest approval_status to user_approved only after human review.",
            "Do not use draft evidence to certify final improvement.",
        ],
    }


def _count_dataset_examples(path: Path) -> int:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as handle:
            return sum(1 for line in handle if line.strip())

    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict) and isinstance(payload.get("examples"), list):
        return len(payload["examples"])
    return 1


def _estimate_model_cost_per_call(model: str | None) -> tuple[float | None, str | None]:
    if not model:
        return None, None

    # Strip an optional provider prefix (``openai/gpt-4o`` -> ``gpt-4o``).
    normalized = model.lower().split("/", 1)[-1]
    cost_per_1k = MODEL_COST_PER_1K.get(normalized)
    if cost_per_1k is None:
        # Only <known model> + a strict dated-snapshot suffix matches. No
        # substring match in either direction: typos and different models
        # sharing a stem must stay unpriced (Traigent#3218).
        for known_model in _SNAPSHOT_BASES:
            if _is_dated_snapshot_of(normalized, known_model.lower()):
                cost_per_1k = MODEL_COST_PER_1K.get(known_model.lower())
                if cost_per_1k is not None:
                    break

    if cost_per_1k is not None:
        return cost_per_1k * (DEFAULT_TOKENS_PER_QUERY / 1000), "sdk_estimation_table"

    # The static table lags current-generation models. Fall back to the same
    # canonical resolver the pre-run cost check uses (``cost_from_tokens``,
    # strict), so the estimate and the pre-run check agree. Offline, and it
    # honours custom pricing overrides. Unresolvable names stay unpriced.
    try:
        input_per_1k, _ = cost_from_tokens(1000, 0, model, strict=True)
        _, output_per_1k = cost_from_tokens(0, 1000, model, strict=True)
    except (RuntimeError, UnknownModelError):
        return None, None
    if input_per_1k + output_per_1k <= 0:
        return None, None  # same "no non-zero price" rule as the pre-run check
    blended_per_1k = (input_per_1k + output_per_1k) / 2
    return (
        blended_per_1k * (DEFAULT_TOKENS_PER_QUERY / 1000),
        "sdk_pricing_resolver",
    )


def estimate_cost_tool(
    dataset_path: str,
    max_trials: int,
    model: str | None = None,
) -> dict[str, Any]:
    """Estimate dry-run/real-run scale from trials multiplied by examples."""
    if max_trials <= 0:
        return _failure("max_trials must be a positive integer.")

    validation = validate_dataset_tool(dataset_path)
    if not validation.get("ok"):
        return validation

    resolved_path = Path(cast(str, validation["dataset_path"]))
    example_count = _count_dataset_examples(resolved_path)
    llm_calls_upper_bound = max_trials * example_count
    cost_per_call, pricing_source = _estimate_model_cost_per_call(model)
    estimated_total_cost = (
        llm_calls_upper_bound * cost_per_call if cost_per_call is not None else None
    )

    assumptions = [
        "Upper-bound LLM calls = max_trials * dataset example count.",
        "Assumes one model invocation per trial/example and no retries/tool fan-out.",
        (
            "When model pricing is available, the SDK pricing is used "
            f"with {DEFAULT_TOKENS_PER_QUERY} tokens per call."
        ),
        "Actual provider billing depends on prompt size, output size, retries, tools, and provider pricing.",
    ]
    return {
        "ok": True,
        "dataset_path": str(resolved_path),
        "dataset_root": validation["dataset_root"],
        "dataset_examples": example_count,
        "max_trials": max_trials,
        "llm_calls_upper_bound": llm_calls_upper_bound,
        "model": model,
        "estimated_cost_per_call_usd": cost_per_call,
        "estimated_total_cost_usd": estimated_total_cost,
        "pricing_source": pricing_source,
        "assumptions": assumptions,
    }


async def get_optimization_plan_tool(
    *,
    task_description: str,
    dataset_size: int,
    dataset_has_holdout: bool,
    objectives: list[str],
    max_trials: int,
    cost_limit_usd: float,
    task_type: str | None = None,
    agent_shape: str | None = None,
    weights: dict[str, float] | None = None,
    offline: bool | None = None,
) -> dict[str, Any]:
    """Fetch a backend-provided optimization plan without local planning."""
    # Same resolution as ``traigent plan``: env, stored CLI credentials, default.
    try:
        backend_url, _ = resolve_backend_url(backend_url_from_env())
    except ValueError as exc:
        # The message names the kind of problem and never echoes the value.
        return _failure(str(exc))
    api_key = resolve_api_key(None)
    async with OptimizationPlanClient(
        backend_url=backend_url, api_key=api_key
    ) as client:
        return await client.get_optimization_plan(
            task_description=task_description,
            dataset_size=dataset_size,
            dataset_has_holdout=dataset_has_holdout,
            objectives=objectives,
            max_trials=max_trials,
            cost_limit_usd=cost_limit_usd,
            task_type=task_type,
            agent_shape=agent_shape,
            weights=weights,
            offline=offline,
        )


def _load_user_module(script_path: Path) -> ModuleType:
    module_name = (
        f"_traigent_mcp_{sanitize_identifier(script_path.stem)}_"
        f"{abs(hash(str(script_path)))}"
    )
    try:
        return load_user_module(script_path, module_name)
    except ModuleSpecError as exc:
        raise ToolInputError(
            f"Could not load Python module from {script_path}"
        ) from exc


def _find_optimizable_functions(module: ModuleType) -> list[tuple[str, Any]]:
    return find_optimized_functions(module)


@contextlib.contextmanager
def _temporary_env(updates: dict[str, str | None]) -> Iterator[None]:
    previous = {key: os.environ.get(key) for key in updates}
    for key, value in updates.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _serialize_optimization_result_summary(
    function_name: str,
    result_name: str,
    result: Any,
) -> dict[str, Any]:
    successful_trials = getattr(result, "successful_trials", None) or []
    trials = getattr(result, "trials", None) or []
    return {
        "function_name": function_name,
        "result_name": result_name,
        "algorithm": getattr(result, "algorithm", None),
        "best_config": getattr(result, "best_config", None),
        "best_score": getattr(result, "best_score", None),
        "best_metrics": getattr(result, "best_metrics", None),
        "total_trials": len(trials),
        "successful_trials": len(successful_trials),
        "stop_reason": getattr(result, "stop_reason", None),
        "duration": getattr(result, "duration", None),
    }


def _run_loaded_optimizations(
    script_path: Path,
    *,
    mode: Literal["mock", "real"],
    cost_limit: float | None,
    max_trials: int | None,
    algorithm: str,
) -> tuple[list[dict[str, Any]], str, str]:
    module = _load_user_module(script_path)
    optimizable_functions = _find_optimizable_functions(module)
    if not optimizable_functions:
        raise ToolInputError(f"No @traigent.optimize functions found in {script_path}.")

    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    persistence = PersistenceManager(_TRAIGENT_DIRNAME)
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    summaries: list[dict[str, Any]] = []
    with (
        contextlib.redirect_stdout(stdout_buffer),
        contextlib.redirect_stderr(stderr_buffer),
    ):
        for function_name, function in optimizable_functions:
            kwargs: dict[str, Any] = {
                "algorithm": algorithm,
                "progress_bar": False,
            }
            if max_trials is not None:
                # An explicit max_trials is the user's consent to run that many
                # trials even when their cost cannot be measured (#2441). Pass
                # it only when there is one, so an unsized MCP run keeps the
                # default safety limit.
                kwargs["max_trials"] = max_trials
            if mode == "real":
                kwargs["cost_limit"] = cost_limit
            result = function.optimize_sync(**kwargs)
            trials_label = "default" if max_trials is None else max_trials
            result_name = f"{sanitize_identifier(function_name)}_{algorithm}_{trials_label}_{timestamp}"
            persistence.save_result(result, result_name)
            summaries.append(
                _serialize_optimization_result_summary(
                    function_name, result_name, result
                )
            )

    return summaries, stdout_buffer.getvalue(), stderr_buffer.getvalue()


def _iter_eval_manifests(root: Path) -> Iterator[Path]:
    excluded_dirs = {".git", ".venv", "node_modules", "__pycache__"}
    for path in root.rglob(f"*{_EVAL_MANIFEST_SUFFIX}"):
        if any(part in excluded_dirs for part in path.parts):
            continue
        if path.is_file():
            yield path


def _read_eval_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Eval manifest must be a JSON object: {path}")
    return cast(dict[str, Any], payload)


def _find_unapproved_eval_manifests(root: Path) -> list[dict[str, Any]]:
    unapproved: list[dict[str, Any]] = []
    for manifest_path in _iter_eval_manifests(root):
        try:
            manifest = _read_eval_manifest(manifest_path)
        except Exception:
            unapproved.append(
                {
                    "manifest_path": str(manifest_path),
                    "approval_status": "malformed",
                    "provenance": "unknown",
                }
            )
            continue

        approval_status = str(manifest.get("approval_status", "")).strip().lower()
        provenance = str(manifest.get("provenance", "")).strip().lower()
        if approval_status not in _APPROVED_EVAL_STATUSES:
            unapproved.append(
                {
                    "manifest_path": str(manifest_path),
                    "dataset_path": manifest.get("dataset_path"),
                    "approval_status": approval_status or "missing",
                    "provenance": provenance or "missing",
                }
            )
    return unapproved


def _eval_approval_summary(root: Path) -> dict[str, Any]:
    manifests = list(_iter_eval_manifests(root))
    unapproved = _find_unapproved_eval_manifests(root)
    approved_count = max(0, len(manifests) - len(unapproved))
    if unapproved:
        status = "draft"
    elif approved_count > 0:
        status = "user_approved"
    else:
        status = "unknown"
    return {
        "approval_status": status,
        "manifest_count": len(manifests),
        "approved_manifest_count": approved_count,
        "unapproved_manifests": unapproved,
    }


def run_optimization_tool(
    script_path: str | None = None,
    mode: Literal["mock", "real"] = "mock",
    confirm: bool = False,
    cost_limit: float | None = None,
    max_trials: int | None = None,
    algorithm: str | None = None,
) -> dict[str, Any]:
    """Run local optimization; real mode is gated by confirm and cost_limit."""
    refusal = _optimization_mode_refusal(mode, confirm, cost_limit)
    if refusal is not None:
        return refusal

    if script_path is None:
        return _failure("script_path is required for run_optimization v1.")

    if max_trials is not None and max_trials <= 0:
        return _failure("max_trials must be a positive integer when provided.")

    try:
        resolved_script = _resolve_cwd_file(
            script_path, field_name="script_path", suffix=".py"
        )
    except ToolInputError as exc:
        return _failure(str(exc), code="path_rejected")

    if mode == "real":
        refusal = _real_optimization_refusal(resolved_script)
        if refusal is not None:
            return refusal

    # Mock runs keep their small default (no real spend to protect). A real
    # run without a caller-supplied max_trials uses the function's own
    # configured max_trials (the SDK default is 10, the previous MCP default)
    # and is not treated as explicitly sized, so the unmeasured-cost safety
    # limit still applies (#2441).
    effective_trials: int | None = max_trials
    if effective_trials is None and mode == "mock":
        effective_trials = 4
    effective_algorithm = algorithm or "random"

    # v1 single-agent limitation: optimization runs synchronously below and
    # blocks the MCP stdio event loop for the full duration of the run. No other
    # tool requests are serviced until it returns. This is acceptable for the
    # local single-client v1 server; concurrency is deferred to a later version.
    try:
        if mode == "mock":
            env = {
                "TRAIGENT_MOCK_LLM": "true",
                "TRAIGENT_OFFLINE_MODE": "true",
                "TRAIGENT_API_KEY": None,
                "TRAIGENT_DEV_API_KEY": None,
            }
            with _temporary_env(env):
                summaries, stdout_text, stderr_text = _run_loaded_optimizations(
                    resolved_script,
                    mode=mode,
                    cost_limit=None,
                    max_trials=effective_trials,
                    algorithm=effective_algorithm,
                )
        else:
            summaries, stdout_text, stderr_text = _run_loaded_optimizations(
                resolved_script,
                mode=mode,
                cost_limit=cost_limit,
                max_trials=effective_trials,
                algorithm=effective_algorithm,
            )
    except Exception as exc:
        return _optimization_failure(exc, mode=mode)

    stdout_payload, stderr_payload = _optimization_output(
        mode, stdout_text, stderr_text
    )

    return {
        "ok": True,
        "mode": mode,
        "script_path": str(resolved_script),
        "max_trials": effective_trials,
        "algorithm": effective_algorithm,
        "path_policy": "script_path must resolve under the current working directory.",
        "results": summaries,
        "stdout": stdout_payload,
        "stderr": stderr_payload,
    }


def _optimization_output(
    mode: str, stdout_text: str, stderr_text: str
) -> tuple[str, str]:
    if mode == "real":
        # Real runs touch live providers; captured stdout/stderr can contain
        # prompts, completions, or other sensitive provider data. Scrub the tails
        # rather than returning them. Mock mode output is canned and harmless.
        stdout_payload = (
            "<redacted: real-run stdout suppressed to avoid leaking provider data>"
        )
        stderr_payload = (
            "<redacted: real-run stderr suppressed to avoid leaking provider data>"
        )
    else:
        stdout_payload = stdout_text[-4000:]
        stderr_payload = stderr_text[-4000:]

    return stdout_payload, stderr_payload


def _optimization_mode_refusal(
    mode: str, confirm: bool, cost_limit: float | None
) -> dict[str, Any] | None:
    if mode not in {"mock", "real"}:
        return _failure("mode must be either 'mock' or 'real'.")

    if mode == "real":
        if not confirm:
            return {"ok": False, "refused": True, "message": _REAL_SPEND_MESSAGE}
        if cost_limit is None or cost_limit <= 0:
            return {
                "ok": False,
                "refused": True,
                "message": "Real optimization requires an explicit positive cost_limit.",
            }

    return None


def _real_optimization_refusal(resolved_script: Path) -> dict[str, Any] | None:
    unapproved_evals = _find_unapproved_eval_manifests(resolved_script.parent)
    if unapproved_evals:
        return {
            "ok": False,
            "refused": True,
            "code": "draft_eval_unapproved",
            "message": (
                "Real optimization refuses unapproved draft evaluation data. "
                "Review or replace the dataset, then set approval_status to "
                "user_approved in the eval manifest."
            ),
            "unapproved_evals": unapproved_evals,
        }
    from traigent.utils.env_config import is_mock_llm

    if is_mock_llm():
        return {
            "ok": False,
            "refused": True,
            "message": (
                "Real optimization cannot run while mock mode is active in this "
                "server process. Restart the MCP server without mock mode for a "
                "real spend run."
            ),
        }

    return None


def _serialize_loaded_result(result: Any) -> dict[str, Any]:
    trials = []
    for trial in getattr(result, "trials", []) or []:
        trials.append(
            {
                "trial_id": getattr(trial, "trial_id", None),
                "config": getattr(trial, "config", None),
                "metrics": getattr(trial, "metrics", None),
                "status": str(getattr(trial, "status", "")),
                "duration": getattr(trial, "duration", None),
            }
        )

    return {
        "algorithm": getattr(result, "algorithm", None),
        "objectives": list(getattr(result, "objectives", []) or []),
        "best_config": getattr(result, "best_config", None),
        "best_score": getattr(result, "best_score", None),
        "best_metrics": getattr(result, "best_metrics", None),
        "status": str(getattr(result, "status", "")),
        "duration": getattr(result, "duration", None),
        "metadata": dict(getattr(result, "metadata", {}) or {}),
        "trials": trials,
    }


def get_results_tool(result_name: str | None = None) -> dict[str, Any]:
    """List or show local optimization results from the .traigent store."""
    persistence = PersistenceManager(_TRAIGENT_DIRNAME)
    if result_name is None:
        return {
            "ok": True,
            "storage_dir": str(persistence.base_dir),
            "results": persistence.list_results(),
        }

    try:
        result = persistence.load_result(result_name)
    except FileNotFoundError as exc:
        return _failure(str(exc), code="not_found")
    except (PathTraversalError, ValueError) as exc:
        return _failure(str(exc), code="path_rejected")

    return {
        "ok": True,
        "storage_dir": str(persistence.base_dir),
        "result_name": result_name,
        "result": _serialize_loaded_result(result),
    }


def export_evidence_tool(
    result_name: str | None = None,
    output_dir: str = ".traigent/evidence",
) -> dict[str, Any]:
    """Export a local evidence bundle from saved optimization results."""
    persistence = PersistenceManager(_TRAIGENT_DIRNAME)
    if result_name is None:
        results = persistence.list_results()
        if not results:
            return _failure("No local optimization results found.", code="not_found")
        result_name = str(results[0]["name"])

    try:
        result = persistence.load_result(result_name)
    except FileNotFoundError as exc:
        return _failure(str(exc), code="not_found")
    except (PathTraversalError, ValueError) as exc:
        return _failure(str(exc), code="path_rejected")

    try:
        resolved_output_dir = validate_path(
            Path(output_dir).expanduser(),
            Path.cwd().resolve(),
            must_exist=False,
        )
    except PathTraversalError as exc:
        return _failure(str(exc), code="path_rejected")
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    result_payload = _serialize_loaded_result(result)
    approval_summary = _eval_approval_summary(Path.cwd().resolve())
    evidence_status = (
        "user_approved_evidence"
        if approval_summary["approval_status"] == "user_approved"
        else "draft_evidence"
    )
    bundle = {
        "schema_version": "traigent.evidence_bundle.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "result_name": result_name,
        "evidence_status": evidence_status,
        "dataset_approval": approval_summary,
        "result": result_payload,
        "limitations": [
            "Generated or unapproved evaluation data cannot certify final improvement.",
            "Mock-mode scores prove plumbing only.",
            "Report claims as scoped to the evaluated slice and selected configuration.",
        ],
    }

    safe_name = sanitize_identifier(result_name)
    json_path = resolved_output_dir / f"{safe_name}.evidence.json"
    md_path = resolved_output_dir / f"{safe_name}.evidence.md"
    json_path.write_text(
        json.dumps(bundle, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    md_lines = [
        "# Traigent Evidence Bundle",
        "",
        f"- Result: `{result_name}`",
        f"- Evidence status: `{evidence_status}`",
        f"- Dataset approval: `{approval_summary['approval_status']}`",
        f"- Best score: `{result_payload.get('best_score')}`",
        f"- Best config: `{json.dumps(result_payload.get('best_config'), sort_keys=True, default=str)}`",
        "",
        "## Limitations",
        "",
        "- Generated or unapproved evaluation data cannot certify final improvement.",
        "- Mock-mode scores prove plumbing only.",
        "- Claims must stay scoped to the evaluated slice and selected configuration.",
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "ok": True,
        "result_name": result_name,
        "evidence_status": evidence_status,
        "dataset_approval": approval_summary,
        "json_path": str(json_path),
        "markdown_path": str(md_path),
    }
