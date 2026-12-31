"""Unified optimization logging with versioning and secret sanitization."""

# Traceability: CONC-Layer-Core CONC-Quality-Observability CONC-Quality-Security FUNC-ORCH-LIFECYCLE FUNC-STORAGE FUNC-ANALYTICS REQ-ORCH-003 REQ-STOR-007 REQ-ANLY-011 SYNC-OptimizationFlow SYNC-StorageLogging

from __future__ import annotations

import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np

from traigent._version import __version__ as TRAIGENT_VERSION
from traigent.api.types import OptimizationResult, TrialResult
from traigent.config.types import ExecutionMode, resolve_execution_mode
from traigent.core.objectives import ObjectiveSchema, normalize_objectives
from traigent.security.redaction import (
    LOG_REDACTION_MARKER,
    credential_record_value_keys,
    has_class_level_custom_repr,
    has_key_shape,
    is_numeric_token_telemetry,
    is_secret_key_name,
    is_setting_key_name,
    key_hint_for_logging,
    redact_credential_text,
    redact_mapping_for_log,
    unique_masked_key,
)
from traigent.utils.file_lock import storage_lock
from traigent.utils.file_versioning import FileVersionManager, RunVersionInfo
from traigent.utils.logging import get_logger
from traigent.utils.private_files import mkdir_private, open_private
from traigent.utils.secure_path import (
    PathTraversalError,
    resolve_path_components,
    safe_open,
    validate_path,
)
from traigent.utils.trial_costs import coerce_finite_cost, is_cost_unmeasured

logger = get_logger(__name__)

# One lock per path for the whole process: loggers of one log root share files.
_FILE_LOCKS: dict[Path, threading.Lock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def _validate_run_child_dir(
    run_path: Path,
    child_name: str,
    *,
    must_exist: bool = False,
) -> Path:
    """Validate a known run subdirectory against the trusted run root."""
    child_dir = run_path / child_name
    if child_dir.is_symlink():
        raise PathTraversalError(f"Run directory child is a symlink: {child_dir}")
    return cast(
        Path,
        validate_path(child_dir, run_path, must_exist=must_exist),
    )


_SENSITIVE_KEYWORDS = {
    "api_key",
    "apikey",
    "api_token",
    "api_keys",
    "access_token",
    "refresh_token",
    "token",
    "authorization",
    "auth_header",
    "auth_token",
    "bearer",
    "bearer_token",
    "client_secret",
    "client_token",
    "secret",
    "password",
    "private_key",
    "jwt",
    "jwt_token",
}
_SECRET_VALUE_PREFIXES = (
    "ak_",
    "ghp_",
    "github_pat_",
    "pk-",
    "pk_",
    "sk-",
    "sk_",
    "tk_",
    "traigent_",
    "uk_",
    "xai-",
    "rk-",
    "rk_",
    "token-",
    "token_",
    "bearer ",
)
_NAME_LIKE_PREFIXES = frozenset({"ak_", "pk-", "pk_", "sk_", "rk-", "rk_"})
_BARE_SECRET_VALUE_PREFIX_RE = re.compile(
    r"^(?:(?:akia|asia)[a-z0-9]{16,}|aiza[a-z0-9_-]{16,})$",
    re.IGNORECASE,
)
_SECRET_VALUE_SUBSTRINGS = (
    "-----BEGIN",
    "PRIVATE KEY",
)
_SAFE_LOGGING_KEYS = {
    "checksum",
    "checksums",
    "created_at",
    "end_time",
    "experiment_name",
    "file_sha256",
    "manifest",
    "manifest_sha256",
    "modified_at",
    "run_id",
    "run_name",
    "session_id",
    "sha256",
    "start_time",
    "timestamp",
    "updated_at",
}
_HEX_DIGEST_RE = re.compile(r"^[0-9a-fA-F]{32,128}$")
_TOKENISH_VALUE_RE = re.compile(r"^[A-Za-z0-9_.+/=-]{40,}$")


def _mask_string(value: str) -> str:
    """Mask a string value completely.

    No prefix or suffix is kept: a short secret would be mostly disclosed by a
    4+4 form, and a long one still leaks its provider prefix.
    """
    return "***" if not value else "***REDACTED***"


def _normalize_key_name(key: str) -> str:
    return key.lower().replace("-", "_")


def _is_sensitive_key(key: str) -> bool:
    # Canonical predicate first: handles camelCase, kebab, dotted spellings and
    # roots such as cookie/credential/passwd/passphrase; the legacy name rules
    # below stay as an additional net.
    if is_secret_key_name(key):
        return True
    normalized = _normalize_key_name(key)
    if normalized in _SENSITIVE_KEYWORDS:
        return True
    if normalized.endswith(("_key", "_token", "_secret", "_password")):
        return True
    if normalized.startswith(("token_", "secret_", "password_", "jwt_")):
        return True
    return False


def _is_credential_entry(key: str, value: Any) -> bool:
    """A sensitive key name, unless it names a setting (``stop_token``)."""
    return _is_sensitive_key(key) and not is_setting_key_name(key, value)


def _is_safe_logging_key(key: str) -> bool:
    normalized = _normalize_key_name(key)
    if normalized in _SAFE_LOGGING_KEYS:
        return True
    return normalized.endswith(
        (
            "_checksum",
            "_checksums",
            "_hash",
            "_id",
            "_name",
            "_sha256",
            "_time",
            "_timestamp",
        )
    )


def _is_iso_datetime(value: str) -> bool:
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return any(separator in value for separator in ("T", " "))


def _has_secret_value_prefix(value: str) -> bool:
    lowered = value.lower()
    # A generic prefix also starts ordinary names, so it needs a key shape.
    return any(
        lowered.startswith(prefix)
        and (
            prefix not in _NAME_LIKE_PREFIXES
            or has_key_shape(prefix, value[len(prefix) :])
        )
        for prefix in _SECRET_VALUE_PREFIXES
    ) or bool(_BARE_SECRET_VALUE_PREFIX_RE.fullmatch(value))


# A model id (``together_ai/meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo``):
# four or more parts split at ``/ _ . -``, each a word, a short number or a size
# such as ``8x22B``.
_ID_PART = r"(?:[A-Z]?[a-z]+(?:[A-Z][a-z]+)*[0-9]{0,4}|[A-Z]{1,5}|[0-9]{1,4}[A-Za-z]?|[0-9]{8}|[0-9]{1,3}x[0-9]{1,3}[A-Za-z])"
_MODEL_ID_RE = re.compile(
    rf"(?=[^/]*/)(?=(?:[^/_.-]{{1,16}}[/_.-]){{3}})"
    rf"(?:{_ID_PART}(?<![A-Za-z0-9]{{17}})[/_.-])+{_ID_PART}(?<![A-Za-z0-9]{{17}})"
)


def _has_secret_token_shape(value: str) -> bool:
    if _MODEL_ID_RE.fullmatch(value):
        return False
    if not _TOKENISH_VALUE_RE.fullmatch(value):
        return False
    if not any(ch.isupper() for ch in value):
        return False
    classes = sum(
        (
            any(ch.islower() for ch in value),
            any(ch.isupper() for ch in value),
            any(ch.isdigit() for ch in value),
            any(ch in "_.+/=-" for ch in value),
        )
    )
    return classes >= 3 and len(set(value)) >= 12


def _looks_like_secret(value: str, *, key_hint: str | None = None) -> bool:
    if _has_secret_value_prefix(value):
        return True
    if value.startswith("eyJ") and value.count(".") == 2:
        # Likely a JWT
        return True
    for marker in _SECRET_VALUE_SUBSTRINGS:
        if marker in value:
            return True
    if _HEX_DIGEST_RE.fullmatch(value):
        return not (key_hint is not None and _is_safe_logging_key(key_hint))
    if _is_iso_datetime(value):
        return False
    if _has_secret_token_shape(value):
        return True
    return False


def sanitize_for_logging(
    value: Any,
    *,
    key_hint: str | None = None,
    _visited: set[int] | None = None,
    _memo: dict[int, Any] | None = None,
) -> Any:
    """Return a copy of ``value`` with sensitive information masked."""
    if _visited is None:
        _visited = set()
    if _memo is None:
        _memo = {}

    if isinstance(value, dict):
        if (
            key_hint
            and _is_sensitive_key(key_hint)
            and not is_numeric_token_telemetry(key_hint, value)
        ):
            return _mask_subtree(value)
        return _sanitize_mapping(value, _visited, _memo)

    if isinstance(value, tuple) and hasattr(value, "_fields"):
        # Namedtuple: map by field name so a secret-named field is masked.
        return sanitize_for_logging(
            dict(zip(value._fields, value, strict=True)),
            key_hint=key_hint,
            _visited=_visited,
            _memo=_memo,
        )

    if isinstance(value, (list, tuple, set)):
        return _sanitize_sequence(value, key_hint, _visited, _memo)

    if isinstance(value, str):
        return _sanitize_string(value, key_hint)

    if isinstance(value, (int, float, bool)) or value is None:
        return value

    return _sanitize_other(value, key_hint, _visited, _memo)


def _masking_changed(config: Any) -> bool:
    """True when masking changed the stored form of ``config``.

    Every mask writes one of these markers. The stored form also differs where
    only the JSON conversion applies (a set becomes a list); that keeps the
    markers it had.
    """
    stored = json.dumps(sanitize_for_logging(config), default=str)
    original = json.dumps(config, default=str)
    return any(stored.count(m) != original.count(m) for m in ("REDACTED", "***"))


def _mask_subtree(value: Any) -> Any:
    """Mask every leaf beneath a credential-named key (bool/None keep shape)."""
    if isinstance(value, Mapping):
        masked: dict[Any, Any] = {}
        for k, v in value.items():
            masked[unique_masked_key(masked, _sanitize_key(k))] = _mask_subtree(v)
        return masked
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_mask_subtree(v) for v in value]
    if value is None or isinstance(value, bool):
        return value
    return LOG_REDACTION_MARKER


def _sanitize_text(text: str) -> str:
    """Scrub credential shapes and key=value / DSN / auth-header forms."""
    return redact_credential_text(text)


def _sanitize_key(key: Any) -> Any:
    """Keys are data too: a credential used as a dict key must not be logged."""
    if isinstance(key, str):
        return _sanitize_text(key)
    if key is None or isinstance(key, (int, float, bool)):
        return key
    return _sanitize_text(str(key))


def _sanitize_other(
    value: Any, key_hint: str | None, _visited: set[int], _memo: dict[int, Any]
) -> Any:
    """Types without a dedicated rule (dataclasses, exceptions, bytes, ...).

    ``str(value)`` alone would print a dataclass' credential fields or an
    exception message quoting a key verbatim, so structured objects are walked
    field by field and everything textual is scrubbed.
    """
    if isinstance(value, type):
        return str(value)
    obj_id = id(value)
    if is_dataclass(value):
        if obj_id in _visited:
            return "<recursion>"
        if has_class_level_custom_repr(value):
            return _sanitize_text(repr(value))
        _visited.add(obj_id)
        result = {
            f.name: (
                LOG_REDACTION_MARKER
                if f.repr is False
                else sanitize_for_logging(
                    getattr(value, f.name, None),
                    key_hint=f.name,
                    _visited=_visited,
                    _memo=_memo,
                )
            )
            for f in dataclass_fields(value)
        }
        _visited.discard(obj_id)
        return result
    if isinstance(value, (bytes, bytearray)):
        text = bytes(value).decode("utf-8", errors="replace")
        if key_hint and _is_credential_entry(key_hint, value):
            return _mask_string(text)
        return _sanitize_text(text)
    if isinstance(value, BaseException):
        return _sanitize_text(f"{type(value).__name__}: {value}")
    return _sanitize_text(str(value))


def _sanitize_mapping(
    value: dict[Any, Any], _visited: set[int], _memo: dict[int, Any]
) -> Any:
    obj_id = id(value)
    if obj_id in _memo:
        return _memo[obj_id]
    if obj_id in _visited:
        return "<recursion>"
    _visited.add(obj_id)
    sanitized: dict[str, Any] = {}
    _memo[obj_id] = sanitized
    record_value_keys = credential_record_value_keys(value)
    for nested_key, nested_value in value.items():
        if nested_key in record_value_keys:
            safe_key = unique_masked_key(sanitized, _sanitize_key(nested_key))
            sanitized[safe_key] = _mask_subtree(nested_value)
            continue
        sanitized[unique_masked_key(sanitized, _sanitize_key(nested_key))] = (
            sanitize_for_logging(
                nested_value,
                key_hint=key_hint_for_logging(nested_key),
                _visited=_visited,
                _memo=_memo,
            )
        )
    return sanitized


def _sanitize_sequence(
    value: list[Any] | tuple[Any, ...] | set[Any],
    key_hint: str | None,
    _visited: set[int],
    _memo: dict[int, Any],
) -> Any:
    obj_id = id(value)
    if obj_id in _memo:
        return _memo[obj_id]
    if obj_id in _visited:
        return "<recursion>"
    _visited.add(obj_id)
    sanitized_sequence = [
        sanitize_for_logging(item, key_hint=key_hint, _visited=_visited, _memo=_memo)
        for item in value
    ]
    _memo[obj_id] = sanitized_sequence
    return sanitized_sequence


def _sanitize_string(value: str, key_hint: str | None) -> str:
    if key_hint and _is_credential_entry(key_hint, value):
        return _mask_string(value)
    if _looks_like_secret(value, key_hint=key_hint):
        return _mask_string(value)
    return _sanitize_text(value)


def _extract_output_text(output: Any) -> str | None:
    """Best-effort extraction of the human-readable response text."""
    if output is None:
        return None
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        # Common shape: {"response": "...", "query": "..."}
        for key in ("response", "text", "content", "answer"):
            if key in output:
                return str(output[key])
    return None


#: Set in a stored best config when masking changed it; loaders must refuse it.
CONFIG_MASKED_FIELD = "config_masked"

ENV_LOG_EXAMPLE_CONTENT = "TRAIGENT_LOG_EXAMPLE_CONTENT"
_CONTENT_LOGGING_DISABLED_VALUES = {"0", "false", "no", "off", ""}

ENV_OPTIMIZATION_LOG_MAX_RUNS = "TRAIGENT_OPTIMIZATION_LOG_MAX_RUNS"
# Matches the run_id format minted in OptimizationLogger.__init__:
# f"{YYYYMMDD_HHMMSS}_{session_short}_{random6}". Anything not matching this is left
# alone by retention pruning — better to skip than to guess.
_RUN_DIR_NAME_PATTERN = re.compile(r"^\d{8}_\d{6}_.+$")
# Terminal statuses written by log_session_end() -> _update_status(); a run
# dir whose status file carries one of these has provably finished.
_TERMINAL_RUN_STATUSES = {"completed", "failed", "cancelled"}
# Status filenames the logger itself mints at the run-dir root:
# FILE_PATTERNS["status"] = "status_v{version}.json" (v2) and
# LEGACY_PATTERNS["status"] = "status.json" (v1).
_STATUS_FILE_GLOB_PATTERNS = ("status.json", "status_v*.json")


def _run_dir_shows_completion_evidence(run_dir: Path) -> bool:
    """Whether ``run_dir`` provably belongs to a *finished* run.

    Completion evidence = a status file the run writer itself produces at run
    end (``log_session_end()`` -> ``_update_status("completed"|"failed"|"cancelled")``,
    written to ``<run_dir>/status_v2.json`` / legacy ``status.json``) carrying
    a terminal status. An active run has ``"running"`` (written at session
    start) or no status file at all — neither counts as evidence. Any doubt
    (missing file, unreadable file, unparseable JSON, unknown status) returns
    ``False`` so the caller skips the directory.
    """
    for pattern in _STATUS_FILE_GLOB_PATTERNS:
        for status_file in run_dir.glob(pattern):
            try:
                with open(status_file, encoding="utf-8") as handle:
                    status_data = json.load(handle)
            except (OSError, ValueError):
                continue  # unreadable/unparseable -> not evidence
            if (
                isinstance(status_data, dict)
                and status_data.get("status") in _TERMINAL_RUN_STATUSES
            ):
                return True
    return False


def _should_log_example_content() -> bool:
    """Whether per-example query/response/expected content is persisted to disk.

    Controlled by ``TRAIGENT_LOG_EXAMPLE_CONTENT`` and enabled by default (for
    DX). Set it to a falsey value (``0`` / ``false`` / ``no`` / ``off``) to keep
    ids and metrics on disk but omit prompt/response/expected content — without
    having to enable full privacy mode. Note that even with content logging on,
    on-disk redaction covers structured PII only (emails, cards, tokens), not
    free-text bodies.
    """
    raw = os.getenv(ENV_LOG_EXAMPLE_CONTENT)
    if raw is None:
        return True
    return raw.strip().lower() not in _CONTENT_LOGGING_DISABLED_VALUES


def _example_cost_fields(cost: Any, row_flag: Any, metrics: Any) -> dict[str, Any]:
    """``cost_usd`` (and the unmeasured flag) for one serialized example row.

    An absent cost is never written as a measured ``0.0`` (#2517): a row flagged
    ``cost_unmeasured`` (on the row itself, as ``HybridExampleResult`` does, or
    in its metrics) carries ``cost_usd: None`` plus the flag, and a row that
    reports no cost of its own falls back to the per-example ``total_cost``
    metric the local lane writes, else ``None``. A reported ``0.0`` stays ``0.0``.
    """
    if is_cost_unmeasured({"cost_unmeasured": row_flag}) or is_cost_unmeasured(metrics):
        return {"cost_usd": None, "cost_unmeasured": True}
    value = coerce_finite_cost(cost)
    if value is None and isinstance(metrics, dict):
        value = coerce_finite_cost(metrics.get("total_cost"))
    return {"cost_usd": value}


def _serialize_example_result(ex: Any, *, log_content: bool = True) -> dict[str, Any]:
    """Serialize a per-example result (dataclass or dict) for jsonl logging.

    When ``log_content`` is False, the content-bearing ``query`` / ``response`` /
    ``expected`` fields are emitted as ``None`` (ids and metrics are retained), so
    no prompt/response/expected text is written to disk.
    """
    if isinstance(ex, dict):
        return _serialize_example_result_dict(ex, log_content=log_content)
    # Dataclass: ExampleResult exposes error_message, HybridExampleResult exposes error.
    metrics = getattr(ex, "metrics", {}) or {}
    actual = getattr(ex, "actual_output", None)
    error = getattr(ex, "error_message", None)
    if error is None:
        error = getattr(ex, "error", None)
    return {
        "example_id": getattr(ex, "example_id", None),
        "query": (
            actual.get("query") if log_content and isinstance(actual, dict) else None
        ),
        "response": _extract_output_text(actual) if log_content else None,
        "expected": getattr(ex, "expected_output", None) if log_content else None,
        "accuracy": metrics.get("accuracy") if isinstance(metrics, dict) else None,
        **_example_cost_fields(
            getattr(ex, "cost_usd", None),
            getattr(ex, "cost_unmeasured", None),
            metrics,
        ),
        "latency_ms": getattr(ex, "latency_ms", 0.0),
        "error": error,
    }


def _serialize_example_result_dict(
    ex: dict[str, Any], *, log_content: bool
) -> dict[str, Any]:
    metrics = ex.get("metrics", {})
    actual = ex.get("actual_output")
    # ExampleResult uses error_message; HybridExampleResult uses error. Accept either.
    error = (
        ex.get("error_message")
        if ex.get("error_message") is not None
        else ex.get("error")
    )
    return {
        "example_id": ex.get("example_id"),
        "query": (
            actual.get("query") if log_content and isinstance(actual, dict) else None
        ),
        "response": _extract_output_text(actual) if log_content else None,
        "expected": ex.get("expected_output") if log_content else None,
        "accuracy": metrics.get("accuracy") if isinstance(metrics, dict) else None,
        **_example_cost_fields(ex.get("cost_usd"), ex.get("cost_unmeasured"), metrics),
        "latency_ms": ex.get("latency_ms", 0.0),
        "error": error,
    }


_BEST_CONFIG_IDENTITY_KEYS = ("config_id", "function_ref", "environment")


class OptimizationLogger:
    """Thread-safe optimization logger with versioned files and sanitization."""

    ENV_BASE_PATH = "TRAIGENT_OPTIMIZATION_LOG_DIR"

    def __init__(
        self,
        experiment_name: str,
        session_id: str,
        execution_mode: ExecutionMode | str,
        base_path: Path | None = None,
        buffer_size: int = 10,
        log_example_content: bool | None = None,
        best_config_identity: Mapping[str, str] | None = None,
    ) -> None:
        # Stamped on every best-config artifact so a later auto-load can verify the
        # artifact belongs to the function / environment asking for it. The run
        # directory is keyed on the bare function name, which two modules can share.
        self.best_config_identity: dict[str, str] = {
            key: value
            for key, value in dict(best_config_identity or {}).items()
            if key in _BEST_CONFIG_IDENTITY_KEYS and isinstance(value, str) and value
        }
        self.experiment_name = self._sanitize_name(experiment_name)
        self.session_id = session_id
        self.execution_mode_enum = resolve_execution_mode(execution_mode)
        self.execution_mode = self.execution_mode_enum.value
        self.base_path = (
            Path(base_path).expanduser().resolve()
            if base_path
            else self._resolve_default_base_path()
        )
        self.buffer_size = buffer_size
        # Persist per-example query/response/expected content to disk? Defaults to
        # the TRAIGENT_LOG_EXAMPLE_CONTENT env switch (on unless explicitly disabled).
        self.log_example_content = (
            _should_log_example_content()
            if log_example_content is None
            else log_example_content
        )

        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        session_short = session_id[:8] if len(session_id) >= 8 else session_id
        # Random suffix: two same-name runs started in the same second may share
        # the same session prefix (e.g. "local-session"); without a uniquifier
        # they would share one run directory and overwrite each other's files.
        self.run_id = f"{timestamp}_{session_short}_{uuid.uuid4().hex[:6]}"

        self.run_path = resolve_path_components(
            self.base_path / "experiments",
            self.experiment_name,
            "runs",
            self.run_id,
        )
        self.experiment_path = self.run_path.parent.parent

        self._trial_buffer: list[TrialResult] = []
        self._buffer_lock = threading.Lock()

        self._ensure_directories()
        self._prune_old_runs()
        self.start_time = datetime.now(UTC)

        self.file_manager = FileVersionManager(version="2")
        _validate_run_child_dir(self.run_path, "meta", must_exist=True)
        self.version_info = RunVersionInfo(self.run_path)
        self.version_info.create_version_info(
            traigent_version=TRAIGENT_VERSION,
            file_naming_version="2",
            custom_metadata={
                "experiment_name": experiment_name,
                "execution_mode": self.execution_mode,
                "session_id": session_id,
            },
        )

        logger.info(
            f"Initialized OptimizationLogger for {experiment_name} run {self.run_id}"
        )

    @classmethod
    def _resolve_default_base_path(cls) -> Path:
        override = os.getenv(cls.ENV_BASE_PATH) or os.getenv("TRAIGENT_RESULTS_FOLDER")
        if override:
            try:
                return Path(override).expanduser().resolve()
            except OSError:
                logger.debug(
                    "Failed to resolve override base path %s; falling back to workspace directory",
                    override,
                )
        try:
            return (Path.cwd() / ".traigent" / "optimization_logs").resolve()
        except OSError:
            fallback = Path(tempfile.gettempdir()) / "traigent" / "optimization_logs"
            logger.debug("Falling back to temporary optimization log path %s", fallback)
            return fallback

    def _sanitize_name(self, name: str) -> str:
        invalid_chars = ["/", "\\", ":", "*", "?", '"', "<", ">", "|"]
        for char in invalid_chars:
            name = name.replace(char, "_")
        return name[:100]

    def _ensure_directories(self) -> None:
        # The run directory holds raw dataset rows / prompts / outputs: create
        # it owner-only (parents keep the default mode; they hold no row data).
        mkdir_private(self.run_path)
        for child_name in (
            "meta",
            "trials",
            "metrics",
            "checkpoints",
            "artifacts",
            "logs",
        ):
            directory = _validate_run_child_dir(self.run_path, child_name)
            mkdir_private(directory)
        self._write_log_dir_gitignore()

    def _prune_old_runs(self) -> None:
        """Opt-in retention pruning for the local run-dir store (Traigent/Traigent#1884).

        Controlled by ``TRAIGENT_OPTIMIZATION_LOG_MAX_RUNS``. When unset (the
        default), this is a no-op — behavior is byte-for-byte identical to
        before this fix: every run dir is kept forever. When set to a positive
        integer N, after this run's directory has been created, the oldest
        **completed** run dirs under ``experiments/<name>/runs/`` (by mtime)
        are deleted so that at most N-1 completed runs remain alongside the
        just-created active run — i.e. runs with completion evidence
        (including the active one, once it finishes) are capped at N. Dirs
        without completion evidence are never counted nor deleted.

        Conservative by construction:
        - Never touches the currently active run (``self.run_path``).
        - Never touches a run without **completion evidence** (a terminal
          ``status`` in the run's own ``status_v2.json``/``status.json``, see
          :func:`_run_dir_shows_completion_evidence`) — this protects other
          processes' concurrently-ACTIVE runs, which carry ``"running"`` or
          no status file yet. Crashed runs that never wrote a terminal
          status are likewise never pruned.
        - Never follows symlinks (skipped outright).
        - Only ever deletes entries whose name matches the run-dir naming
          pattern this class itself mints (``YYYYMMDD_HHMMSS_<session>``);
          anything else — including any non-run-dir file or unparseable name
          — is left alone.
        - Deletion failures are logged loudly (never silently swallowed).

        Residual: the list -> evidence-check -> stat -> rmtree sequence is
        not atomic (TOCTOU); a full cross-process lock is intentionally out
        of scope. The completion-evidence gate means the worst residual race
        deletes an old run that *finished* moments earlier, never one that
        is still active.
        """
        raw_max_runs = os.getenv(ENV_OPTIMIZATION_LOG_MAX_RUNS)
        if not raw_max_runs:
            return  # default: unset = no pruning, current behavior preserved

        try:
            max_runs = int(raw_max_runs.strip())
        except ValueError:
            logger.warning(
                "Ignoring invalid %s=%r (must be a positive integer); "
                "skipping optimization-log retention pruning",
                ENV_OPTIMIZATION_LOG_MAX_RUNS,
                raw_max_runs,
            )
            return
        if max_runs <= 0:
            logger.warning(
                "Ignoring %s=%d (must be > 0); skipping optimization-log "
                "retention pruning",
                ENV_OPTIMIZATION_LOG_MAX_RUNS,
                max_runs,
            )
            return

        runs_dir = self.run_path.parent
        if not runs_dir.is_dir():
            return

        try:
            entries = list(runs_dir.iterdir())
        except OSError as exc:
            logger.warning(
                "Could not list run directories under %s for retention pruning: %s",
                runs_dir,
                exc,
            )
            return

        candidates = OptimizationLogger._retention_candidates(self, entries)

        keep_count = max(max_runs - 1, 0)  # -1 reserves a slot for the active run
        if len(candidates) <= keep_count:
            return  # nothing to prune yet

        try:
            candidates.sort(key=lambda p: p.stat().st_mtime)
        except OSError as exc:
            logger.warning(
                "Could not stat candidate run directories under %s for "
                "retention pruning: %s",
                runs_dir,
                exc,
            )
            return

        to_delete = candidates[: len(candidates) - keep_count]
        for old_run in to_delete:
            try:
                shutil.rmtree(old_run)
                logger.info(
                    "Pruned old optimization-log run directory (retention "
                    "cap %s=%d): %s",
                    ENV_OPTIMIZATION_LOG_MAX_RUNS,
                    max_runs,
                    old_run,
                )
            except OSError:
                logger.exception(
                    "Failed to prune old optimization-log run directory %s "
                    "while enforcing %s=%d",
                    old_run,
                    ENV_OPTIMIZATION_LOG_MAX_RUNS,
                    max_runs,
                )

    def _retention_candidates(self, entries: list[Path]) -> list[Path]:
        candidates: list[Path] = []
        for entry in entries:
            if entry.is_symlink():
                continue  # never follow symlinks
            if not entry.is_dir():
                continue
            if entry.name == self.run_path.name:
                continue  # never touch the active run
            if not _RUN_DIR_NAME_PATTERN.match(entry.name):
                continue  # unparseable name -> on any doubt, skip
            if not _run_dir_shows_completion_evidence(entry):
                # No terminal status on disk: this may be another process's
                # concurrently ACTIVE run (or a crashed one). No completion
                # evidence -> skip.
                continue
            candidates.append(entry)

        return candidates

    def _write_log_dir_gitignore(self) -> None:
        """Drop a ``.gitignore`` into the log root so per-example content (which
        may contain prompts/responses) isn't one stray ``git add .`` from being
        committed. Best-effort; never fails a run."""
        try:
            self.base_path.mkdir(parents=True, exist_ok=True)
            gitignore = self.base_path / ".gitignore"
            if not gitignore.exists():
                gitignore.write_text(
                    "# Auto-generated by Traigent. Optimization logs may contain\n"
                    "# per-example prompt/response content; keep them out of git.\n"
                    "*\n",
                    encoding="utf-8",
                )
        except OSError:
            logger.debug("Could not write .gitignore to %s", self.base_path)

    @contextmanager
    def _file_lock(self, file_path: Path, *, cross_process: bool = False):
        """Serialise access to ``file_path`` across every logger in this process.

        ``cross_process`` also takes an OS file lock, for files shared by
        several runs of one log root (the experiment index).
        """
        with _FILE_LOCKS_GUARD:
            lock = _FILE_LOCKS.setdefault(file_path, threading.Lock())
        with lock:
            if cross_process:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                with storage_lock(file_path):
                    yield
            else:
                yield

    def _atomic_write(self, file_path: Path, data: Any) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = file_path.with_suffix(
            f"{file_path.suffix}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
        )
        sanitized = sanitize_for_logging(data)
        try:
            # nosec - temp_path derives from caller-supplied file_path which the
            # logger already constrains to its own run/experiment directory.
            with open_private(temp_path, "w", encoding="utf-8") as handle:
                json.dump(sanitized, handle, indent=2, default=str, ensure_ascii=False)
            temp_path.replace(file_path)
        except Exception as exc:
            logger.exception(f"Failed to write {file_path}: {exc}")
            raise
        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    def _append_jsonl(self, file_path: Path, data: dict[str, Any]) -> None:
        sanitized = sanitize_for_logging(data)
        with self._file_lock(file_path):
            with open_private(file_path, "a", encoding="utf-8") as handle:
                json.dump(sanitized, handle, default=str, ensure_ascii=False)
                handle.write("\n")

    def log_session_start(
        self,
        config: dict[str, Any],
        objectives: list[str] | ObjectiveSchema | None,
        algorithm: str | None,
        dataset_info: dict[str, Any] | None = None,
    ) -> None:
        session_metadata = {
            "session_id": self.session_id,
            "run_id": self.run_id,
            "experiment_name": self.experiment_name,
            "execution_mode": self.execution_mode,
            "start_time": self.start_time.isoformat(),
            "status": "running",
            "file_version": self.file_manager.version,
        }

        session_file = (
            self.run_path / "meta" / self.file_manager.get_filename("session")
        )
        self._atomic_write(session_file, session_metadata)

        config_file = self.run_path / "meta" / self.file_manager.get_filename("config")
        self._atomic_write(config_file, config or {})

        objective_schema: ObjectiveSchema | None
        objectives_data: dict[str, Any] | None
        objective_schema = normalize_objectives(objectives)
        objectives_data = objective_schema.to_dict() if objective_schema else None
        self._primary_objective = (
            objective_schema.objectives[0].name
            if objective_schema and objective_schema.objectives
            else None
        )

        if objectives_data is not None and objective_schema is not None:
            objectives_data["metadata"] = {
                "algorithm": algorithm,
                "timestamp": datetime.now(UTC).isoformat(),
                "normalization_strategy": "min_max",
                "weights_normalized": True,
                "schema_version": objective_schema.schema_version,
            }
            objectives_data["algorithm"] = algorithm
            objectives_data["timestamp"] = datetime.now(UTC).isoformat()
            objectives_data["summary"] = {
                "names": [obj.name for obj in objective_schema.objectives],
                "orientations": {
                    obj.name: obj.orientation for obj in objective_schema.objectives
                },
                "weights": {
                    obj.name: obj.weight for obj in objective_schema.objectives
                },
                "normalized_weights": objective_schema.weights_normalized,
                "weights_sum": objective_schema.weights_sum,
                "bounds": {
                    obj.name: list(obj.bounds) if obj.bounds else None
                    for obj in objective_schema.objectives
                },
            }
            objectives_file = (
                self.run_path / "meta" / self.file_manager.get_filename("objectives")
            )
            self._atomic_write(objectives_file, objectives_data)

        if dataset_info:
            dataset_file = (
                self.run_path / "meta" / self.file_manager.get_filename("dataset")
            )
            self._atomic_write(dataset_file, dataset_info)

        environment_data = {
            "python_version": (
                f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
            ),
            "platform": sys.platform,
            "traigent_version": TRAIGENT_VERSION,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        environment_file = (
            self.run_path / "meta" / self.file_manager.get_filename("environment")
        )
        self._atomic_write(environment_file, environment_data)

        manifest = self.file_manager.create_manifest(self.run_path)
        manifest_file = (
            self.run_path / "meta" / self.file_manager.get_filename("manifest")
        )
        self._atomic_write(manifest_file, manifest)

        self._update_status("running")
        logger.info(f"Logged session start for {self.run_id}")

    def log_config(self, config: dict[str, Any]) -> None:
        config_file = self.run_path / "meta" / self.file_manager.get_filename("config")
        self._atomic_write(config_file, config)
        logger.info(f"Logged optimization config for {self.run_id}")

    def log_objectives(self, objectives: Any) -> None:
        if hasattr(objectives, "to_dict"):
            objectives_data = objectives.to_dict()
            if "objectives" in objectives_data:
                objectives_data["summary"] = {
                    "names": [obj["name"] for obj in objectives_data["objectives"]],
                    "orientations": {
                        obj["name"]: obj["orientation"]
                        for obj in objectives_data["objectives"]
                    },
                    "weights": {
                        obj["name"]: obj["weight"]
                        for obj in objectives_data["objectives"]
                    },
                }
        else:
            objectives_data = objectives
        objectives_file = (
            self.run_path / "meta" / self.file_manager.get_filename("objectives")
        )
        self._atomic_write(objectives_file, objectives_data)
        logger.info(f"Logged objectives for {self.run_id}")

    def log_trial_result(self, trial_result: TrialResult) -> None:
        with self._buffer_lock:
            self._trial_buffer.append(trial_result)
            if len(self._trial_buffer) >= self.buffer_size:
                self._flush_trial_buffer()

    def _flush_trial_buffer(self) -> None:
        if not self._trial_buffer:
            return
        trials_file = (
            self.run_path / "trials" / self.file_manager.get_filename("trials_stream")
        )
        for trial in self._trial_buffer:
            trial_data = {
                "trial_id": trial.trial_id,
                "config": trial.config,
                "metrics": trial.metrics,
                "status": trial.status,
                "duration": trial.duration,
                "timestamp": trial.timestamp.isoformat() if trial.timestamp else None,
            }
            serialized_examples: list[dict[str, Any]] | None = None
            example_results = (
                trial.metadata.get("example_results") if trial.metadata else None
            )
            if example_results:
                serialized_examples = [
                    _serialize_example_result(ex, log_content=self.log_example_content)
                    for ex in example_results
                ]
                trial_data["example_results"] = serialized_examples
            self._append_jsonl(trials_file, trial_data)
            if example_results:
                trial_file = (
                    self.run_path
                    / "trials"
                    / self.file_manager.get_filename(
                        "trial_detail", trial_id=trial.trial_id
                    )
                )
                self._atomic_write(trial_file, trial_data)
            # Append human-readable summary table
            self._append_trial_summary(trial, serialized_examples)
        self._trial_buffer.clear()

    def _append_trial_summary(
        self,
        trial: Any,
        serialized_examples: list[dict[str, Any]] | None,
    ) -> None:
        """Append a human-readable summary table for one trial."""
        summary_file = self.run_path / "trials" / "trial_summary.txt"
        lines: list[str] = []
        primary = getattr(self, "_primary_objective", None) or "accuracy"
        acc = trial.metrics.get(primary, "?") if trial.metrics else "?"
        safe_config = redact_mapping_for_log(trial.config)
        lines.append(
            f"=== {trial.trial_id}  |  {primary}={acc}  |  config={safe_config} ==="
        )
        if serialized_examples:
            hdr = f"  {'example_id':<14} {'acc':>4}  {'expected':<22} {'response'}"
            lines.append(hdr)
            lines.append(f"  {'-' * 14} {'-' * 4}  {'-' * 22} {'-' * 50}")
            for ex in serialized_examples:
                iid = str(ex.get("example_id") or "?")
                a = ex.get("accuracy", "?")
                exp = str(ex.get("expected") or "")[:22]
                resp = str(ex.get("response") or ex.get("query") or "")[:80]
                lines.append(f"  {iid:<14} {a!s:>4}  {exp:<22} {resp}")
        lines.append("")
        try:
            with open_private(summary_file, "a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
        except OSError:
            pass

    def log_metrics_update(self, metrics: dict[str, Any]) -> None:
        timestamp = datetime.now(UTC).isoformat()
        for metric_name, metric_value in metrics.items():
            if metric_value is None:
                continue
            metric_file = (
                self.run_path
                / "metrics"
                / self.file_manager.get_filename(
                    "metric_stream", metric_name=metric_name
                )
            )
            metric_data = {"timestamp": timestamp, "value": metric_value}
            self._append_jsonl(metric_file, metric_data)

    def save_checkpoint(
        self,
        optimizer_state: dict[str, Any],
        trials_history: list[TrialResult],
        trial_count: int,
    ) -> None:
        checkpoint_data = {
            "timestamp": datetime.now(UTC).isoformat(),
            "trial_count": trial_count,
            "optimizer_state": optimizer_state,
            "random_state": {
                "numpy": (
                    np.random.get_state() if hasattr(np.random, "get_state") else None
                ),
                "python": random.getstate(),
            },
            "trials_summary": {
                "total": len(trials_history),
                "successful": sum(1 for t in trials_history if t.is_successful),
                "failed": sum(1 for t in trials_history if t.status == "failed"),
            },
        }
        checkpoint_file = (
            self.run_path
            / "checkpoints"
            / self.file_manager.get_filename("checkpoint", trial_count=trial_count)
        )
        self._atomic_write(checkpoint_file, checkpoint_data)

        history_file = (
            self.run_path
            / "checkpoints"
            / self.file_manager.get_filename("trial_history")
        )
        history_data = [
            {
                "trial_id": trial.trial_id,
                "config": trial.config,
                "metrics": trial.metrics,
                "status": trial.status,
                "duration": trial.duration,
            }
            for trial in trials_history
        ]
        self._atomic_write(history_file, history_data)

        latest_file = (
            self.run_path
            / "checkpoints"
            / self.file_manager.get_filename("checkpoint_latest")
        )
        latest_data = {
            "checkpoint_file": checkpoint_file.name,
            "trial_count": trial_count,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        self._atomic_write(latest_file, latest_data)
        logger.debug(f"Saved checkpoint at trial {trial_count}")

    def log_results(self, results: Any) -> None:
        artifacts_dir = self.run_path / "artifacts"
        mkdir_private(artifacts_dir)

        if hasattr(results, "best_config"):
            config = results.best_config
            score = results.best_score
            metrics = getattr(results, "best_metrics", {})
            full_results = {
                "trials": [
                    trial.__dict__ if hasattr(trial, "__dict__") else trial
                    for trial in results.trials
                ],
                "best_config": config,
                "best_score": score,
                "optimization_id": results.optimization_id,
                "duration": results.duration,
                "convergence_info": results.convergence_info,
                "status": str(results.status),
                "objectives": results.objectives,
                "algorithm": results.algorithm,
            }
        elif isinstance(results, dict):
            config = results.get("best_config", {})
            score = results.get("best_score")
            metrics = results.get("best_metrics", {})
            full_results = results
        else:
            config = {}
            score = None
            metrics = {}
            full_results = {"raw_results": results}

        file_path = artifacts_dir / self.file_manager.get_filename("best_config")
        payload = {
            **self.best_config_identity,
            CONFIG_MASKED_FIELD: _masking_changed(config),
            "config": config,
            "score": score,
            "metrics": metrics,
            "timestamp": datetime.now(UTC).isoformat(),
            "full_results": full_results,
        }
        self._atomic_write(file_path, payload)
        logger.info(f"Logged results for {self.run_id}")

    def log_outcome_matrix(self, optimization_result: OptimizationResult) -> None:
        """Persist the per-example x per-trial outcome matrix (issue #1838).

        Reuses the per-example outcomes already computed in
        ``trial.metadata["example_results"]`` — no recomputation, no re-run — and
        writes them as a single ``outcome_matrix`` artifact next to
        ``best_config``. Skipped (no file written) when the run produced no
        per-example detail, to avoid an empty artifact. See
        ``traigent.utils.outcome_matrix`` for the file schema and the
        ``load_outcome_matrix`` accessor used by downstream consumers.
        """
        from traigent.utils.outcome_matrix import build_outcome_matrix

        matrix = build_outcome_matrix(optimization_result)
        if not self.log_example_content:
            # Honor the content opt-out like the trial serializer does: the
            # model's answers are customer content, so none reach the file. The
            # in-memory ``OptimizationResult.eval_audit`` builds its own matrix
            # and still sees them, so the consensus detector keeps working there;
            # only an audit run later over this persisted file loses it.
            for example in matrix.get("examples") or []:
                for cell in (example.get("cells") or {}).values():
                    cell["predicted"] = None
        if not matrix.get("examples"):
            logger.debug(
                "No per-example results for %s; skipping outcome matrix", self.run_id
            )
            return

        matrix_file = (
            self.run_path
            / "artifacts"
            / self.file_manager.get_filename("outcome_matrix")
        )
        self._atomic_write(matrix_file, matrix)
        logger.info(
            "Logged outcome matrix for %s (%d examples x %d trials)",
            self.run_id,
            matrix.get("example_count", 0),
            matrix.get("trial_count", 0),
        )

    def log_session_end(
        self,
        optimization_result: OptimizationResult,
        weighted_results: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._buffer_lock:
            self._flush_trial_buffer()

        run_status = self._terminal_run_status(optimization_result, error)

        best_config_file = (
            self.run_path / "artifacts" / self.file_manager.get_filename("best_config")
        )
        best_config_data = {
            **self.best_config_identity,
            CONFIG_MASKED_FIELD: _masking_changed(optimization_result.best_config),
            "config": optimization_result.best_config,
            "score": optimization_result.best_score,
            "objectives": optimization_result.objectives,
            "metrics": optimization_result.best_metrics,
        }
        self._atomic_write(best_config_file, best_config_data)

        if weighted_results:
            weighted_file = (
                self.run_path
                / "artifacts"
                / self.file_manager.get_filename("weighted_results")
            )
            self._atomic_write(weighted_file, weighted_results)

        # Persist the per-example x per-trial outcome matrix (#1838) so
        # example-level analysis (#1880/#1881) needs no re-collection. Always
        # attempted, like best_config above; a no-op when the run carried no
        # per-example detail. Best-effort and isolated: this artifact runs
        # BEFORE metrics_summary / session-status / manifest finalization, so a
        # failure here must never leave the run un-finalized — log loudly and
        # continue rather than aborting session end.
        try:
            self.log_outcome_matrix(optimization_result)
        except Exception:  # noqa: BLE001 - best-effort artifact, never fatal
            logger.warning(
                "Failed to persist outcome matrix for %s; continuing session end",
                self.run_id,
                exc_info=True,
            )

        if len(optimization_result.objectives) > 1:
            from traigent.utils.multi_objective import ParetoFrontCalculator

            maximize = {
                objective: optimization_result._objective_orientation(objective)
                == "maximize"
                for objective in optimization_result.objectives
            }
            calculator = ParetoFrontCalculator(maximize=maximize)
            pareto_front = calculator.calculate_pareto_front(
                optimization_result.trials, optimization_result.objectives
            )
            if pareto_front:
                pareto_data = {
                    "configurations": [p.config for p in pareto_front],
                    "objectives": [p.objectives for p in pareto_front],
                    "count": len(pareto_front),
                    "timestamp": datetime.now(UTC).isoformat(),
                }
                pareto_file = (
                    self.run_path
                    / "artifacts"
                    / self.file_manager.get_filename("pareto_front")
                )
                self._atomic_write(pareto_file, pareto_data)

        metrics_summary_file = (
            self.run_path
            / "metrics"
            / self.file_manager.get_filename("metrics_summary")
        )
        metrics_summary = {
            "total_trials": len(optimization_result.trials),
            "successful_trials": len(optimization_result.successful_trials),
            "failed_trials": len(optimization_result.failed_trials),
            "success_rate": optimization_result.success_rate,
            "duration": optimization_result.duration,
            "total_cost": optimization_result.total_cost,
            "total_tokens": optimization_result.total_tokens,
            "best_metrics": optimization_result.best_metrics,
            "algorithm": optimization_result.algorithm,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        self._atomic_write(metrics_summary_file, metrics_summary)

        session_file = (
            self.run_path / "meta" / self.file_manager.get_filename("session")
        )
        with self._file_lock(session_file):
            if session_file.exists():
                with open(session_file, encoding="utf-8") as handle:
                    session_data = json.load(handle)
            else:
                session_data = {}
            session_data.update(
                {
                    "end_time": datetime.now(UTC).isoformat(),
                    "duration": optimization_result.duration,
                    "status": run_status,
                    "error": error,
                }
            )
            self._atomic_write(session_file, session_data)

        final_manifest = self.file_manager.create_manifest(self.run_path)
        final_manifest["finalized"] = True
        final_manifest["finalized_at"] = datetime.now(UTC).isoformat()
        manifest_file = (
            self.run_path / "meta" / self.file_manager.get_filename("manifest")
        )
        self._atomic_write(manifest_file, final_manifest)

        status = run_status
        self._update_status(status)
        self._update_experiment_index()
        logger.info(f"Logged session end for {self.run_id} with status: {status}")

    @staticmethod
    def _terminal_run_status(
        optimization_result: OptimizationResult, error: str | None
    ) -> str:
        """Real terminal status for the run log (#3258).

        An explicit ``error`` or a result whose status is FAILED/CANCELLED is
        recorded as such; only a result that really completed says "completed".
        """
        if error:
            return "failed"
        result_status = getattr(optimization_result, "status", None)
        value = getattr(result_status, "value", result_status)
        if value in ("failed", "cancelled", "unknown"):
            # "unknown" is a neutral, non-terminal status: never asserted as
            # success (types.OptimizationStatus.UNKNOWN, #1302).
            return str(value)
        return "completed"

    def _update_status(self, status: str) -> None:
        status_file = self.run_path / self.file_manager.get_filename("status")
        status_data = {
            "status": status,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        self._atomic_write(status_file, status_data)

    def _update_experiment_index(self) -> None:
        index_file = self.base_path / "index.json"
        with self._file_lock(index_file, cross_process=True):
            if index_file.exists():
                with open(index_file, encoding="utf-8") as handle:
                    index_data = json.load(handle)
            else:
                index_data = {"experiments": {}, "version": "2.0.0"}
            experiments = index_data.setdefault("experiments", {})
            experiment_entry = experiments.setdefault(
                self.experiment_name,
                {"runs": [], "created": datetime.now(UTC).isoformat()},
            )
            run_info = {
                "run_id": self.run_id,
                "session_id": self.session_id,
                "timestamp": self.start_time.isoformat(),
                "execution_mode": self.execution_mode,
                "path": str(self.run_path),
                "file_version": self.file_manager.version,
            }
            if not any(
                run.get("run_id") == self.run_id for run in experiment_entry["runs"]
            ):
                experiment_entry["runs"].append(run_info)
            self._atomic_write(index_file, index_data)

    @classmethod
    def load_checkpoint(
        cls,
        experiment_name: str,
        run_id: str,
        base_path: Path | None = None,
    ) -> dict[str, Any]:
        base_path = base_path or cls._resolve_default_base_path()
        run_path = resolve_path_components(
            Path(base_path).expanduser().resolve() / "experiments",
            experiment_name,
            "runs",
            run_id,
        )

        _validate_run_child_dir(run_path, "meta")
        version_info = RunVersionInfo(run_path)
        compatibility = version_info.check_compatibility(TRAIGENT_VERSION)
        if not compatibility["compatible"]:
            logger.warning(f"Version compatibility issues: {compatibility['warnings']}")

        file_manager = FileVersionManager(version="2")
        latest_file = (
            run_path / "checkpoints" / file_manager.get_filename("checkpoint_latest")
        )
        checkpoints_dir = _validate_run_child_dir(run_path, "checkpoints")
        if not latest_file.exists():
            raise FileNotFoundError(f"No checkpoint found for run {run_id}") from None

        validated_latest_file = validate_path(
            latest_file, checkpoints_dir, must_exist=True
        )
        with safe_open(
            validated_latest_file, run_path, mode="r", encoding="utf-8"
        ) as handle:
            latest_data = json.load(handle)

        # Constrain the checkpoint reference to the run's checkpoints directory.
        # The filename comes from latest.json on disk; a tampered manifest
        # could otherwise traverse out of run_path via "../" segments.
        try:
            checkpoint_file = validate_path(
                latest_data["checkpoint_file"], checkpoints_dir, must_exist=True
            )
        except PathTraversalError as exc:
            raise ValueError(
                f"Invalid checkpoint reference in {latest_file}: {exc}"
            ) from exc
        with safe_open(checkpoint_file, run_path, mode="r", encoding="utf-8") as handle:
            checkpoint_data = json.load(handle)

        history_file = (
            run_path / "checkpoints" / file_manager.get_filename("trial_history")
        )
        validated_history_file = validate_path(
            history_file, checkpoints_dir, must_exist=True
        )
        with safe_open(
            validated_history_file, run_path, mode="r", encoding="utf-8"
        ) as handle:
            trial_history = json.load(handle)

        checkpoint_data["trial_history"] = trial_history
        checkpoint_data["run_path"] = str(run_path)
        checkpoint_data["version_compatibility"] = compatibility
        logger.info(
            f"Loaded checkpoint from {run_id} at trial {checkpoint_data.get('trial_count')}"
        )
        return cast(dict[str, Any], checkpoint_data)

    def generate_manifest(self) -> Path:
        manifest = self.file_manager.create_manifest(self.run_path)
        manifest_file = (
            self.run_path / "meta" / self.file_manager.get_filename("manifest")
        )
        with open_private(manifest_file, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
        return manifest_file

    def load_latest_checkpoint(self) -> dict[str, Any]:
        return self.load_checkpoint(self.experiment_name, self.run_id)

    @classmethod
    def load_latest_checkpoint_static(
        cls, experiment_name: str, run_id: str, base_path: Path | None = None
    ) -> dict[str, Any]:
        return cls.load_checkpoint(experiment_name, run_id, base_path)
