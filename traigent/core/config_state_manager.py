"""Configuration state management for optimized functions.

Manages the lifecycle of optimization configuration: loading, saving,
applying, and exporting best configurations. Extracted from
OptimizedFunction to reduce class complexity.
"""

# Traceability: CONC-Layer-Core FUNC-ORCH-LIFECYCLE REQ-ORCH-003

from __future__ import annotations

import copy
import json
import logging
import os
import stat
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from enum import Enum, auto
from pathlib import Path
from typing import Any, TypeVar, cast

from traigent.api.types import OptimizationResult, OptimizationStatus
from traigent.core import best_config_diagnostics as diag
from traigent.core.best_config_runtime import (
    BEST_CONFIG_SCHEMA_VERSION,
    BestConfigSnapshot,
    BestConfigSource,
    BestConfigSourceMode,
    CloudBestConfigHeadRefusedError,
    CloudBestConfigStaleHeadError,
    CloudPublishUnavailable,
    CloudPublishUnavailableReason,
    HeadRefusalCode,
    SafetySensitiveBestConfigError,
    canonical_json,
    check_publishable_spec,
    compute_spec_hash,
    function_ref_for,
    resolve_cloud_cache_best_config,
    resolve_repo_best_config,
    sha256_digest,
    snapshot_from_spec,
    source_order_for_mode,
    thaw_config,
    write_cloud_cache_best_config,
    write_repo_best_config,
)
from traigent.utils.error_handler import OfflineModeError
from traigent.utils.exceptions import (
    ConfigurationError,
    OptimizationStateError,
    TraigentError,
)
from traigent.utils.logging import get_logger
from traigent.utils.optimization_logger import CONFIG_MASKED_FIELD
from traigent.utils.secure_path import (
    PathTraversalError,
    safe_open,
    validate_path,
    validate_user_path,
)

logger = get_logger(__name__)

# Legacy files the user named themselves. A discovered dev log is not one of them.
_EXPLICIT_LEGACY_SOURCES = frozenset(
    {BestConfigSource.LOAD_FROM.value, BestConfigSource.ENV.value}
)

# What a log line or exception text calls a best-config file. The path is chosen by the
# user (it can carry a customer or project name), so it is never interpolated into a log
# line or a message: it travels only as ``ConfigurationError.details["path"]``.
_SOURCE_LABELS = {
    BestConfigSource.LOAD_FROM.value: "load_from",
    BestConfigSource.ENV.value: "TRAIGENT_CONFIG_PATH",
    BestConfigSource.DEV_LOG.value: "dev-log",
}
_FALLBACK_SOURCE_LABEL = "best config file"

# A schema_version in this namespace marks a canonical best-config envelope.
_CANONICAL_SCHEMA_NAMESPACE = "traigent.best_config."
_CANONICAL_ENVELOPE_KEYS = frozenset({"schema_version", "config_id", "config"})


#: (function, reason) pairs already warned about: one line each, not one per load.
_UNUSED_PUBLISHED_CONFIG_WARNED: set[tuple[str, str]] = set()


def _warn_published_config_not_used(func: Any, exc: Exception) -> None:
    """Say once that the published best config could not be read, and why.

    The reason is a status and closed code, a fixed phrase or an exception type
    name, never server text.
    """
    reason = getattr(exc, "fetch_reason", None)
    if not isinstance(reason, str):
        reason = (
            "unreadable answer"
            if isinstance(exc, ConfigurationError)
            else type(exc).__name__
        )
    function = function_ref_for(func)
    if (function, reason) in _UNUSED_PUBLISHED_CONFIG_WARNED:
        return
    _UNUSED_PUBLISHED_CONFIG_WARNED.add((function, reason))
    logger.warning(  # no-echo-ok: function ref, status and closed code
        "Published best config NOT used for %s: %s. The function runs without it [%s]",
        function,
        reason,
        diag.Category.FETCH_FAILED.value,
    )


def _source_label(source: str) -> str:
    return _SOURCE_LABELS.get(source, _FALLBACK_SOURCE_LABEL)


_T = TypeVar("_T")

DEFAULT_OPTIMIZATION_HISTORY_LIMIT = 100


class CloudBestConfigIntegrityError(ConfigurationError):
    """Raised when a cloud best-config response fails hash integrity checks."""


class ResultNotPersistableError(ConfigurationError, ValueError):
    """Refusal to write a result its own loader could not read back.

    A ``ValueError`` too, so callers that caught the encoder's error keep working; the
    message is a fixed literal and the rejected value is never in it.
    """


class OptimizationState(Enum):
    """Lifecycle state of an OptimizedFunction.

    States:
        UNOPTIMIZED: Before any optimization has been run.
        OPTIMIZING: During an active optimization run.
        OPTIMIZED: After optimization has completed successfully.
        ERROR: Optimization failed.
    """

    UNOPTIMIZED = auto()
    OPTIMIZING = auto()
    OPTIMIZED = auto()
    ERROR = auto()


# Content-bearing fields of a serialized `ExampleResult` (see
# `traigent.api.types.ExampleResult.to_dict`) — the ones that hold raw
# question/response/expected text rather than ids or metrics. Mirrors the
# `query`/`response`/`expected` triple `optimization_logger._should_log_example_content`
# already redacts for the trial jsonl (#1069); kept in sync deliberately rather
# than derived, since the two on-disk shapes are not the same dict.
_EXAMPLE_RESULT_CONTENT_FIELDS = ("input_data", "expected_output", "actual_output")


def _redact_example_content_for_disk_save(result_dict: dict[str, Any]) -> None:
    """Null out per-example content fields when raw-content logging is off.

    Issue #2223: `save_optimization_results` dumps the full `OptimizationResult`
    dataclass, including `trial.metadata["example_results"]` — which carries
    each example's raw input/expected/actual content — with no awareness of
    `TRAIGENT_LOG_EXAMPLE_CONTENT`. `optimization_logger.py` already applies
    that opt-out to its own trial jsonl; `_should_log_example_content()` is the
    single source of truth for the switch, so this reuses it rather than
    reading the env var again with a second, possibly-divergent default.

    Mutates `result_dict` in place. `ids`/`metrics`/`success`/`error_message`
    are left untouched — only the fields that hold prompt/response/expected
    text are nulled, matching what the sibling opt-out keeps and drops.
    """
    from traigent.utils.optimization_logger import _should_log_example_content

    if _should_log_example_content():
        return

    trials = result_dict.get("trials")
    if not isinstance(trials, list):
        return
    for trial in trials:
        if not isinstance(trial, dict):
            continue
        metadata = trial.get("metadata")
        if not isinstance(metadata, dict):
            continue
        example_results = metadata.get("example_results")
        if not isinstance(example_results, list):
            continue
        _redact_examples(example_results)


def _redact_examples(example_results: list[Any]) -> None:
    for example in example_results:
        if not isinstance(example, dict):
            continue
        for field_name in _EXAMPLE_RESULT_CONTENT_FIELDS:
            if field_name in example:
                example[field_name] = None


def _integrity_error(message: str) -> CloudBestConfigIntegrityError:
    """A trusted integrity error; ``message`` is a literal written in this module."""

    return cast(
        CloudBestConfigIntegrityError,
        diag._mark_safe(CloudBestConfigIntegrityError(message)),
    )


def _cloud_unavailable(
    reason: CloudPublishUnavailableReason, message: str
) -> CloudPublishUnavailable:
    """A trusted ``CloudPublishUnavailable``; ``message`` is a literal."""

    return cast(
        CloudPublishUnavailable,
        diag._mark_safe(CloudPublishUnavailable(reason, message)),
    )


def _publish_boundary_failure(exc: BaseException) -> ConfigurationError:
    """What an unanticipated failure in ``publish_best_config`` leaves as: the class
    callers already catch on that path, with a fixed message and the type name only."""

    return ConfigStateManager._unavailable(
        CloudPublishUnavailableReason.REQUEST_FAILED,
        "Cloud best-config publish failed",
        diag.Category.PUBLISH_FAILED,
        exc,
    )


_FAILED_TO_SAVE_OPTIMIZATION_RESULTS = "Failed to save optimization results"


class ConfigStateManager:
    """Manages optimization config state: results, history, load/save/export.

    This class is owned by OptimizedFunction and manages all config persistence
    and lifecycle state. It uses a callback to re-wrap the function when
    configuration changes.
    """

    def __init__(
        self,
        func: Callable[..., Any],
        default_config: dict[str, Any],
        local_storage_path: str | None,
        configuration_space: dict[str, Any] | None,
        auto_load_best: bool,
        load_from: str | None,
        setup_wrapper_callback: Callable[[], None],
        config_id: str | None = None,
        best_config_source: str = BestConfigSourceMode.OFF.value,
        best_config_strict: bool = False,
        best_config_cache_dir: str | None = None,
        best_config_cache_ttl_seconds: int = 24 * 60 * 60,
        best_config_stale_ok_ttl_seconds: int | None = None,
        best_config_environment: str | None = None,
        enable_auto_load_dev_logs: bool | None = None,
        optimization_history_limit: int = DEFAULT_OPTIMIZATION_HISTORY_LIMIT,
    ) -> None:
        """Initialize config state manager.

        Args:
            func: The original user function
            default_config: Default configuration to use
            local_storage_path: Path for local optimization logs
            configuration_space: Config space definition
            auto_load_best: Whether to auto-load best config on init
            load_from: Explicit path to load config from
            setup_wrapper_callback: Callback to re-wrap function with new config
            optimization_history_limit: Maximum number of optimization results to
                retain in in-memory history.
        """
        self.func = func
        self.default_config = default_config
        self.local_storage_path = local_storage_path
        self.configuration_space = configuration_space
        self._auto_load_best = auto_load_best
        self._load_from = load_from
        self._setup_wrapper_callback = setup_wrapper_callback
        self.config_id = config_id
        self.best_config_source = best_config_source
        self.best_config_strict = best_config_strict
        self.best_config_cache_dir = best_config_cache_dir
        self.best_config_cache_ttl_seconds = best_config_cache_ttl_seconds
        self.best_config_stale_ok_ttl_seconds = best_config_stale_ok_ttl_seconds
        self.best_config_environment = self._resolve_best_config_environment(
            best_config_environment
        )
        # Whether the environment was SET (argument or TRAIGENT_BEST_CONFIG_ENVIRONMENT)
        # rather than defaulted: an explicit value, "default" included, outranks
        # TRAIGENT_ENVIRONMENT when a content-less run picks its environment.
        self.best_config_environment_explicit = (
            self._best_config_environment_is_explicit(best_config_environment)
        )
        self.enable_auto_load_dev_logs = (
            auto_load_best
            if enable_auto_load_dev_logs is None
            else enable_auto_load_dev_logs
        )
        if optimization_history_limit < 1:
            raise ValueError("optimization_history_limit must be >= 1")
        self._optimization_history_limit = optimization_history_limit

        # Core state
        self._state = OptimizationState.UNOPTIMIZED
        self._state_lock = threading.RLock()
        # Head-generation precondition of the run whose result produced
        # ``_best_config``; None for loaded, manual and default configs.
        self._best_config_precondition: dict[str, Any] | None = None
        self._optimization_results: OptimizationResult | None = None
        self._optimization_history: list[OptimizationResult] = []
        self._current_config: dict[str, Any] = default_config.copy()
        self._best_config: dict[str, Any] | None = None
        self._best_config_snapshot: BestConfigSnapshot = BestConfigSnapshot.from_config(
            self._current_config,
            config_id=self.config_id,
            source=BestConfigSource.DEFAULT.value,
        )
        self._override_sticky = False

    # -- Properties --------------------------------------------------------

    @property
    def state(self) -> OptimizationState:
        """Get the current lifecycle state."""
        return self._state

    @state.setter
    def state(self, value: OptimizationState) -> None:
        self._state = value

    @property
    def state_lock(self) -> threading.RLock:
        """Access the state lock for atomic operations."""
        return self._state_lock

    @property
    def optimization_results(self) -> OptimizationResult | None:
        return self._optimization_results

    @optimization_results.setter
    def optimization_results(self, value: OptimizationResult | None) -> None:
        self._optimization_results = value

    @property
    def optimization_history(self) -> list[OptimizationResult]:
        return self._optimization_history

    @property
    def current_config(self) -> dict[str, Any]:
        """Get the configuration this function uses when called.

        Raises:
            OptimizationStateError: If accessed during an active optimization.
        """
        with self._state_lock:
            if self._state == OptimizationState.OPTIMIZING:
                raise OptimizationStateError(
                    "Cannot access current_config during an active optimization. "
                    "Use traigent.get_config() to access the current trial's "
                    "configuration within your optimized function.",
                    current_state=self._state.name,
                    expected_states=["UNOPTIMIZED", "OPTIMIZED", "ERROR"],
                )
            return self._current_config.copy()

    @property
    def current_config_raw(self) -> dict[str, Any]:
        """Direct access to current config without lock/state check (internal use)."""
        return self._current_config

    @current_config_raw.setter
    def current_config_raw(self, value: dict[str, Any]) -> None:
        self._current_config = value

    @property
    def best_config(self) -> dict[str, Any] | None:
        """Get the best configuration found during optimization."""
        return self._best_config.copy() if self._best_config else None

    @best_config.setter
    def best_config(self, value: dict[str, Any] | None) -> None:
        with self._state_lock:
            self._best_config = value
            self._best_config_precondition = None

    @property
    def best_config_snapshot(self) -> BestConfigSnapshot:
        """Return the active immutable best-config snapshot."""
        return self._best_config_snapshot

    # -- Query methods -----------------------------------------------------

    @diag.boundary(
        diag.Category.RESULT_INVALID,
        "Best config could not be read",
    )
    def get_best_config(self) -> dict[str, Any] | None:
        """Get the best configuration found or loaded for runtime use."""
        if self._optimization_results and self._optimization_results.best_config:
            best: dict[str, Any] = self._optimization_results.best_config
            return best
        return self.best_config

    def get_optimization_results(self) -> OptimizationResult | None:
        """Get the latest optimization results."""
        return self._optimization_results

    def get_optimization_history(self) -> list[OptimizationResult]:
        """Get history of all optimization runs."""
        return self._optimization_history.copy()

    def append_optimization_result(self, result: OptimizationResult) -> None:
        """Append optimization result and enforce bounded history."""
        self._optimization_history.append(result)
        overflow = len(self._optimization_history) - self._optimization_history_limit
        if overflow > 0:
            del self._optimization_history[:overflow]

    def is_optimization_complete(self) -> bool:
        """Check if optimization has been completed."""
        return self._optimization_results is not None

    def _set_snapshot(
        self,
        snapshot: BestConfigSnapshot,
        *,
        best_config: dict[str, Any] | None,
        promotion_precondition: dict[str, Any] | None = None,
    ) -> None:
        # The config and its precondition are one pair: write both under the
        # state lock (re-entrant, so callers that already hold it are fine) so
        # a concurrent publish never reads one half of a replaced pair.
        with self._state_lock:
            self._best_config_precondition = (
                dict(promotion_precondition) if promotion_precondition else None
            )
            self._best_config_snapshot = snapshot
            self._current_config = thaw_config(snapshot.config)
            self._best_config = best_config.copy() if best_config else None

    def _reset_to_default_snapshot(self) -> None:
        snapshot = BestConfigSnapshot.from_config(
            self.default_config.copy(),
            config_id=self.config_id,
            source=BestConfigSource.DEFAULT.value,
        )
        self._set_snapshot(snapshot, best_config=None)

    def _snapshot_from_plain_config(
        self,
        config: dict[str, Any],
        *,
        source: str,
    ) -> BestConfigSnapshot:
        return BestConfigSnapshot.from_config(
            {**self.default_config, **config},
            config_id=self.config_id,
            source=source,
        )

    @staticmethod
    def _read_spec_file(path: str, label: str) -> Any:
        """Decode a JSON file; a read failure never echoes the (user-chosen) path."""
        try:
            with Path(path).open(encoding="utf-8") as handle:
                return json.load(handle)
        except OSError:
            raise diag._safe_error(
                f"Best config file could not be read ({label})",
                details={"path": path},
            ) from None

    def _load_snapshot_from_file(
        self,
        path: str,
        *,
        source: str,
        explicit: bool = False,
    ) -> BestConfigSnapshot | None:
        label = _source_label(source)
        try:
            spec = self._read_spec_file(path, label)
            snapshot = snapshot_from_spec(
                spec,
                configuration_space=self.configuration_space,
                expected_config_id=self.config_id,
                expected_function_ref=function_ref_for(self.func),
                expected_environment=self.best_config_environment,
                source=source,
            )
            merged = {**self.default_config, **thaw_config(snapshot.config)}
            return BestConfigSnapshot.from_config(
                merged,
                config_id=snapshot.config_id,
                source=source,
                spec_hash=snapshot.spec_hash,
                provenance=thaw_config(snapshot.provenance),
            )
        except Exception as spec_exc:
            if isinstance(spec_exc, SafetySensitiveBestConfigError):
                raise
            envelope = self._canonical_envelope_data(path)
            if envelope is not None:
                # A canonical envelope (its schema_version is in the best-config
                # namespace, or it has the envelope shape) is final: a version this
                # SDK does not support, or any other canonical refusal, never falls
                # back to the identity-blind legacy reader.
                refusal = self._canonical_refusal(envelope, spec_exc)
                if self.best_config_strict or explicit:
                    raise self._canonical_failure(refusal, path, label) from None
                logger.warning(
                    "Ignoring invalid canonical best config (%s): %s",
                    label,
                    self._exception_text(refusal),
                )
                return None

            is_legacy_config, legacy = self._load_legacy_snapshot(path, source=source)
            if is_legacy_config:
                return legacy
            if self.best_config_strict or explicit:
                # An explicitly named path (load_from) that is missing or
                # malformed must fail loudly (#3268): it never degrades to a
                # lower-precedence source or the default config.
                raise self._canonical_failure(spec_exc, path, label) from None
            logger.warning(
                "Failed to load best config (%s): %s. Function will use fallback.",
                label,
                self._exception_text(spec_exc),
            )
            return None

    @staticmethod
    def _unavailable(
        reason: CloudPublishUnavailableReason,
        message: str,
        category: diag.Category,
        cause: BaseException,
    ) -> CloudPublishUnavailable:
        """A fixed-message ``CloudPublishUnavailable``; the cause stays out of text/chain."""
        error = diag._mark_safe(CloudPublishUnavailable(reason, message))
        inner_type = (
            cause.details.get("error_type")
            if isinstance(cause, ConfigurationError) and diag.is_safe(cause)
            else None
        )
        error.details.update(
            {
                "category": category.value,
                "error_type": inner_type or type(cause).__name__,
            }
        )
        error.__cause__ = None
        error.__suppress_context__ = True
        return error

    @staticmethod
    def _exception_text(exc: BaseException) -> str:
        """Fixed, log-safe text: a refusal's fixed message, else the exception type.

        Rejected values, keys and paths live on ``exc.details`` only.
        """

        return diag.fixed_reason(exc)

    @staticmethod
    def _canonical_refusal(
        envelope: dict[str, Any], spec_exc: BaseException
    ) -> BaseException:
        """Name an unsupported ``schema_version`` as such, whatever else is wrong."""
        version = envelope["schema_version"]
        if version == BEST_CONFIG_SCHEMA_VERSION:
            return spec_exc
        return diag._mark_safe(
            ConfigurationError(
                "Unsupported best config schema_version",
                details={"schema_version": version},
            )
        )

    @classmethod
    def _canonical_failure(
        cls, exc: BaseException, path: str, label: str
    ) -> ConfigurationError:
        inner = exc.details if isinstance(exc, TraigentError) else {}
        return diag._mark_safe(
            ConfigurationError(
                f"Failed to load best config ({label}): {cls._exception_text(exc)}",
                details={**inner, "path": path},
            )
        )

    def _refuse_legacy_file(
        self, path: str, label: str, reason: str, *, explicit: bool = False
    ) -> None:
        """Refuse a legacy file: strict or an explicit load_from raises (#3268);
        otherwise warn and the caller skips."""
        message = f"Refusing legacy best config ({label}): {reason}"
        if self.best_config_strict or explicit:
            raise diag._safe_error(message, details={"path": path})
        logger.warning("%s", message)

    def _legacy_identity_mismatch(self, data: dict[str, Any]) -> str | None:
        """Name the first identity field of a legacy file that contradicts the request.

        Same normalisation as the canonical path: ``config_id`` / ``function_ref`` are
        trimmed, the environment is trimmed and lower-cased, and an absent environment
        is ``default``. ``None`` fields are treated as absent. Values are not echoed.
        """

        if data.get("config_id") is not None and self.config_id:
            value = data["config_id"]
            if not isinstance(value, str) or value.strip() != self.config_id.strip():
                return "config_id does not match the requested config_id"
        if data.get("function_ref") is not None:
            value = data["function_ref"]
            if not isinstance(value, str) or value.strip() != function_ref_for(
                self.func
            ):
                return "function_ref does not match the requested function"
        if data.get("environment") is not None:
            value = data["environment"]
            if (
                not isinstance(value, str)
                or value.strip().lower() != self.best_config_environment
            ):
                return "environment does not match the requested environment"
        return None

    def _load_legacy_snapshot(
        self, path: str, *, source: str
    ) -> tuple[bool, BestConfigSnapshot | None]:
        """Read a legacy (non-canonical) file under the request's identity.

        Returns ``(False, None)`` when the file holds no legacy config at all (the
        caller then reports the canonical failure); ``(True, None)`` when the file is
        refused or skipped; otherwise ``(True, snapshot)``.

        * identity fields that contradict the request: refused, always;
        * a file bound to the requested function (``function_ref`` present and equal)
          loads;
        * an identity-free file (or one that cannot establish the function) loads only
          when the user named it (``load_from`` / ``TRAIGENT_CONFIG_PATH``), with a
          warning; ``best_config_strict`` refuses it. A discovered dev log is skipped.
        """

        label = _source_label(source)
        explicit = source == BestConfigSource.LOAD_FROM.value
        payload = self._read_legacy_payload(path, label)
        if payload is None:
            return False, None
        data, loaded_config = payload
        if not loaded_config:
            return False, None

        mismatch = self._legacy_identity_mismatch(data)
        if mismatch is not None:
            self._refuse_legacy_file(
                path, label, f"identity mismatch: {mismatch}", explicit=explicit
            )
            return True, None

        function_ref = data.get("function_ref")
        if not (isinstance(function_ref, str) and function_ref.strip()):
            if source not in _EXPLICIT_LEGACY_SOURCES:
                logger.debug(
                    "Skipping identity-free discovered best config (%s): it cannot "
                    "establish which function it belongs to",
                    label,
                )
                return True, None
            if self.best_config_strict:
                self._refuse_legacy_file(
                    path,
                    label,
                    "no function identity (function_ref); best_config_strict only "
                    "loads a best config bound to the requested function",
                    explicit=explicit,
                )
                return True, None
            logger.warning(
                "Loading legacy best config (%s) without verifying its identity: the "
                "file names no function_ref, so it may belong to another function "
                "or environment",
                label,
            )
        elif data.get("environment") is None and self.best_config_environment != (
            "default"
        ):
            self._refuse_legacy_file(
                path,
                label,
                "identity mismatch: environment does not match the requested "
                "environment",
                explicit=explicit,
            )
            return True, None
        return True, self._snapshot_from_plain_config(loaded_config, source=source)

    @staticmethod
    def _best_config_environment_is_explicit(explicit: str | None) -> bool:
        raw = explicit or os.environ.get("TRAIGENT_BEST_CONFIG_ENVIRONMENT") or ""
        return bool(raw.strip())

    @staticmethod
    def _resolve_best_config_environment(explicit: str | None) -> str:
        raw = (
            explicit or os.environ.get("TRAIGENT_BEST_CONFIG_ENVIRONMENT") or "default"
        )
        normalized = raw.strip().lower()
        return normalized or "default"

    @staticmethod
    def _verify_cloud_response_hashes(
        data: dict[str, Any], spec: dict[str, Any]
    ) -> None:
        response_spec_hash = data.get("spec_hash")
        response_config_hash = data.get("config_hash")
        if not isinstance(response_spec_hash, str) or not response_spec_hash:
            raise _integrity_error(
                "Cloud best-config response did not include spec_hash"
            )
        if not isinstance(response_config_hash, str) or not response_config_hash:
            raise _integrity_error(
                "Cloud best-config response did not include config_hash"
            )
        config = spec.get("config")
        if not isinstance(config, dict):
            raise _integrity_error("Cloud best-config spec.config must be an object")

        actual_spec_hash = compute_spec_hash(spec)
        actual_config_hash = sha256_digest(canonical_json(config))
        if response_spec_hash != actual_spec_hash:
            raise _integrity_error("Cloud best-config spec_hash mismatch")
        if response_config_hash != actual_config_hash:
            raise _integrity_error("Cloud best-config config_hash mismatch")

    @staticmethod
    def _verify_publish_response(
        result: Any, sent_spec: dict[str, Any], *, environment: str | None = None
    ) -> None:
        """Verify a publish answer against the spec the Backend RETURNED.

        The Backend normalizes a request before it hashes it (trimmed ``config_id``,
        effective environment), so the digest it returns belongs to the stored spec.
        The client recomputes it independently under the one frozen v1 rule; it never
        just accepts the returned digest, and it never hashes its own request instead.

        The returned digest is additionally bound to the request: the frozen rule applied
        to the SENT spec (with the request envelope ``environment``) must give the same
        digest. That admits exactly the documented normalization (``config_id`` trim,
        NFC, environment precedence, validation stripping) and refuses a stored spec for
        a different environment, function or config.
        """

        stored = result.get("spec") if isinstance(result, dict) else None
        if not isinstance(stored, dict):
            raise _integrity_error(
                "Cloud best-config publish response did not include the stored spec"
            )
        ConfigStateManager._verify_cloud_response_hashes(result, stored)
        sent_config = sent_spec.get("config")
        sent_id = sent_spec.get("config_id")
        if not isinstance(sent_config, dict) or not isinstance(sent_id, str):
            raise _integrity_error(
                "Published best-config spec lacks a config object or config_id"
            )
        if result.get("config_hash") != sha256_digest(canonical_json(sent_config)):
            raise _integrity_error("Cloud best-config config_hash mismatch")
        try:
            expected_spec_hash = compute_spec_hash(sent_spec, environment=environment)
        except ConfigurationError as exc:
            raise diag.refusal(
                "Published best-config spec cannot be hashed",
                category=diag.Category.PUBLISH_INTEGRITY_FAILED,
                cause=exc,
                error_cls=CloudBestConfigIntegrityError,
            ) from None
        if result.get("spec_hash") != expected_spec_hash:
            raise _integrity_error(
                "Cloud best-config spec_hash mismatch: the response is not for the "
                "published spec (environment, function or content differs)"
            )
        if stored.get("config_id") != sent_id.strip():
            raise _integrity_error(
                "Cloud best-config response is for a different config_id"
            )
        ConfigStateManager._verify_top_level_identity(
            result, stored, request_environment=environment
        )

    @staticmethod
    def _verify_top_level_identity(
        data: dict[str, Any],
        spec: dict[str, Any],
        *,
        request_environment: str | None = None,
    ) -> None:
        """The response's own ``config_id`` / ``environment`` / ``function_ref`` must agree
        with the verified spec (after the documented normalization: ``config_id`` and
        ``function_ref`` trimmed, ``environment`` trimmed and lower-cased). A key the
        response omits cannot contradict; a present key must match exactly.
        """

        spec_id = spec.get("config_id")
        spec_environment = spec.get("environment")
        spec_ref = spec.get("function_ref")
        expected = {
            "config_id": spec_id.strip() if isinstance(spec_id, str) else spec_id,
            "environment": (
                spec_environment.strip().lower()
                if isinstance(spec_environment, str)
                else (request_environment or "default").strip().lower()
            ),
            "function_ref": spec_ref.strip() if isinstance(spec_ref, str) else spec_ref,
        }
        for key, want in expected.items():
            if key not in data:
                continue
            got = data[key]
            if isinstance(got, str):
                got = got.strip().lower() if key == "environment" else got.strip()
            if got != want:
                raise _integrity_error(
                    f"Cloud best-config response top-level {key} does not match "
                    "the verified spec"
                )

    @staticmethod
    def _verify_returned_identity(
        data: Any,
        *,
        config_id: str,
        function_ref: str | None,
        environment: str | None,
    ) -> None:
        """Bind a backend answer to the request at the transport boundary.

        Same normalization as the runtime fetch path (``config_id`` / ``function_ref``
        trimmed, ``environment`` trimmed and lower-cased, absent environment =
        ``"default"``). With a stored ``spec`` the full binding applies; without one,
        whatever top-level identity the answer carries must still match the request.
        A request with no ``function_ref`` is explicitly unbound and constrains none.
        """

        if not isinstance(data, dict):
            return
        requested_environment = (environment or "default").strip().lower() or "default"
        spec = data.get("spec")
        if isinstance(spec, dict):
            ConfigStateManager._verify_fetch_binding(
                data,
                spec,
                config_id=config_id,
                function_ref=function_ref,
                environment=requested_environment,
            )
            return
        view = (
            data
            if function_ref
            else {key: value for key, value in data.items() if key != "function_ref"}
        )
        ConfigStateManager._verify_top_level_identity(
            view,
            {
                "config_id": config_id,
                "environment": requested_environment,
                "function_ref": function_ref,
            },
            request_environment=requested_environment,
        )

    @staticmethod
    def _verify_fetch_binding(
        data: dict[str, Any],
        spec: dict[str, Any],
        *,
        config_id: str,
        function_ref: str | None,
        environment: str,
    ) -> None:
        """Bind a fetched spec to the request: config id, function and effective environment.

        A spec for another environment, function or config is never loaded (and never
        cached), whatever its hashes say. When the caller names a function, a spec with
        no ``function_ref`` (missing or null) is refused too: it cannot establish that it
        belongs to that function. An explicitly unbound request (``function_ref`` None)
        keeps accepting legacy unbound configs.
        """

        spec_id = spec.get("config_id")
        if not isinstance(spec_id, str) or spec_id.strip() != config_id.strip():
            raise _integrity_error(
                "Cloud best-config response is not for the requested config_id"
            )
        spec_ref = spec.get("function_ref")
        if function_ref:
            if spec_ref is None:
                raise _integrity_error(
                    "Cloud best-config response is not bound to the requested "
                    "function_ref"
                )
            if (
                not isinstance(spec_ref, str)
                or spec_ref.strip() != function_ref.strip()
            ):
                raise _integrity_error(
                    "Cloud best-config response is not for the requested function_ref"
                )
        spec_environment = spec.get("environment")
        if spec_environment is None:
            effective = "default"
        elif isinstance(spec_environment, str):
            effective = spec_environment.strip().lower()
        else:
            effective = None
        if effective != environment.strip().lower():
            raise _integrity_error(
                "Cloud best-config response is not for the requested environment "
                "(request mismatch)"
            )
        ConfigStateManager._verify_top_level_identity(
            data, spec, request_environment=environment
        )

    def _is_pure_cloud_source_mode(self) -> bool:
        mode_value = (
            self.best_config_source.value
            if isinstance(self.best_config_source, BestConfigSourceMode)
            else str(self.best_config_source)
        )
        return mode_value == BestConfigSourceMode.CLOUD.value

    def _resolve_cloud_fetch_best_config(self) -> BestConfigSnapshot | None:
        if not self.config_id:
            return None

        from traigent.cloud.backend_client import get_backend_client

        client = get_backend_client(enable_fallback=False)
        data = client.fetch_best_config_sync(
            self.config_id,
            environment=self.best_config_environment,
            function_ref=function_ref_for(self.func),
        )
        if data is None:
            if self._is_pure_cloud_source_mode():
                raise _cloud_unavailable(
                    CloudPublishUnavailableReason.REQUEST_FAILED,
                    "Cloud best-config fetch returned no active config",
                )
            return None
        spec = data.get("spec")
        if not isinstance(spec, dict):
            raise diag._safe_error("Cloud best-config response did not include a spec")
        self._verify_cloud_response_hashes(data, spec)
        # Bind the answer to the request BEFORE it can be cached or loaded.
        self._verify_fetch_binding(
            data,
            spec,
            config_id=self.config_id,
            function_ref=function_ref_for(self.func),
            environment=self.best_config_environment,
        )

        if self.best_config_cache_dir:
            try:
                write_cloud_cache_best_config(
                    self.best_config_cache_dir,
                    spec,
                    etag=(
                        data.get("etag") if isinstance(data.get("etag"), str) else None
                    ),
                    version=data.get("version"),
                )
            except Exception as cache_exc:
                if self.best_config_strict:
                    raise diag.refusal(
                        "Failed to update cloud best-config cache",
                        category=diag.Category.CACHE_WRITE_FAILED,
                        cause=cache_exc,
                        cache_dir=str(self.best_config_cache_dir),
                    ) from None
                diag.log(
                    logger,
                    logging.WARNING,
                    "Fetched cloud best config but failed to update cache",
                    category=diag.Category.CACHE_WRITE_FAILED,
                    exc=cache_exc,
                )

        snapshot = snapshot_from_spec(
            spec,
            configuration_space=self.configuration_space,
            expected_config_id=self.config_id,
            expected_function_ref=function_ref_for(self.func),
            expected_environment=self.best_config_environment,
            source=BestConfigSource.CLOUD_FETCH.value,
        )
        merged = {**self.default_config, **thaw_config(snapshot.config)}
        return BestConfigSnapshot.from_config(
            merged,
            config_id=snapshot.config_id,
            source=BestConfigSource.CLOUD_FETCH.value,
            spec_hash=snapshot.spec_hash,
            loaded_at=snapshot.loaded_at,
            provenance=thaw_config(snapshot.provenance),
        )

    def _resolve_agent_head_best_config(self) -> BestConfigSnapshot:
        """The exact version the agent head pins (``agent_head`` source; no fallback).

        The agent digest comes from ``TRAIGENT_AGENT_REF`` (head route); the reactive
        agent id, if any, from ``TRAIGENT_REACTIVE_AGENT_ID``.  The read returns the head's
        pinned version and generation together; the spec is validated for schema and
        environment but not bound to this function's id (the head is the agent's).
        """
        import os

        from traigent.runtime.head_loader import config_values, load_pinned_config
        from traigent.runtime.hosted import ReactiveClient, TokenMap

        agent_ref = os.environ.get("TRAIGENT_AGENT_REF", "")
        pinned = load_pinned_config(ReactiveClient(agent_ref, TokenMap()))
        snapshot = snapshot_from_spec(
            pinned.spec,
            configuration_space=self.configuration_space,
            expected_environment=self.best_config_environment,
            source=BestConfigSource.AGENT_HEAD.value,
        )
        merged = {**self.default_config, **thaw_config(snapshot.config)}
        config_values(pinned)  # fail closed on a spec without knob values
        return BestConfigSnapshot.from_config(
            merged,
            config_id=snapshot.config_id,
            source=BestConfigSource.AGENT_HEAD.value,
            spec_hash=snapshot.spec_hash,
            loaded_at=snapshot.loaded_at,
            provenance={
                **thaw_config(snapshot.provenance),
                "head_generation": pinned.generation,
                "head_version": pinned.version,
            },
        )

    def _resolve_mode_snapshot(self) -> BestConfigSnapshot | None:
        for source in source_order_for_mode(self.best_config_source):
            try:
                snapshot = ConfigStateManager._resolve_snapshot_source(self, source)
            except Exception as exc:
                failure_kind = ConfigStateManager._snapshot_failure_kind(
                    self, source, exc
                )
                match failure_kind:
                    case "safety":
                        raise
                    case "unavailable":
                        raise
                    case "strict":
                        raise
                    case "integrity":
                        raise self._unavailable(
                            CloudPublishUnavailableReason.INTEGRITY_FAILED,
                            "Cloud best-config integrity check failed",
                            diag.Category.FETCH_INTEGRITY_FAILED,
                            exc,
                        ) from None
                    case "fetch":
                        raise self._unavailable(
                            CloudPublishUnavailableReason.REQUEST_FAILED,
                            "Cloud best-config fetch failed",
                            diag.Category.FETCH_FAILED,
                            exc,
                        ) from None
                    case "head":
                        # Pure mode: the pinned version or nothing, never a fallback.
                        raise self._unavailable(
                            CloudPublishUnavailableReason.REQUEST_FAILED,
                            "Agent head config read failed",
                            diag.Category.FETCH_FAILED,
                            exc,
                        ) from None
                if source is BestConfigSource.CLOUD_FETCH and not isinstance(
                    exc, (CloudBestConfigIntegrityError, OfflineModeError)
                ):
                    _warn_published_config_not_used(self.func, exc)
                elif isinstance(exc, CloudBestConfigIntegrityError):
                    diag.log(
                        logger,
                        logging.ERROR,
                        f"Cloud best-config integrity failure; ignoring "
                        f"{source.value} source",
                        category=diag.Category.FETCH_INTEGRITY_FAILED,
                        exc=exc,
                    )
                else:
                    diag.log(
                        logger,
                        logging.WARNING,
                        f"Ignoring {source.value} best-config source after failure",
                        category=diag.Category.SOURCE_IGNORED,
                        exc=exc,
                    )
                snapshot = None
            if snapshot is not None:
                merged = {**self.default_config, **thaw_config(snapshot.config)}
                return BestConfigSnapshot.from_config(
                    merged,
                    config_id=snapshot.config_id,
                    source=snapshot.source,
                    spec_hash=snapshot.spec_hash,
                    loaded_at=snapshot.loaded_at,
                    expires_at=snapshot.expires_at,
                    provenance=thaw_config(snapshot.provenance),
                )
        return None

    def _resolve_snapshot_source(
        self, source: BestConfigSource
    ) -> BestConfigSnapshot | None:
        if source is BestConfigSource.REPO:
            return resolve_repo_best_config(
                config_id=self.config_id,
                repo_root=Path.cwd(),
                configuration_space=self.configuration_space,
                expected_function_ref=function_ref_for(self.func),
                expected_environment=self.best_config_environment,
                strict=self.best_config_strict,
            )
        if source is BestConfigSource.CLOUD_CACHE:
            return resolve_cloud_cache_best_config(
                config_id=self.config_id,
                cache_dir=self.best_config_cache_dir,
                configuration_space=self.configuration_space,
                ttl_seconds=self.best_config_cache_ttl_seconds,
                stale_ok_ttl_seconds=self.best_config_stale_ok_ttl_seconds,
                strict=self.best_config_strict,
                expected_function_ref=function_ref_for(self.func),
                expected_environment=self.best_config_environment,
            )
        if source is BestConfigSource.CLOUD_FETCH:
            return self._resolve_cloud_fetch_best_config()
        if source is BestConfigSource.AGENT_HEAD:
            return self._resolve_agent_head_best_config()
        return None

    def _snapshot_failure_kind(self, source: BestConfigSource, exc: Exception) -> str:
        if isinstance(exc, SafetySensitiveBestConfigError):
            return "safety"
        if (
            isinstance(exc, CloudPublishUnavailable)
            and exc.reason is CloudPublishUnavailableReason.KEY_LACKS_ACCESS
        ):
            return "unavailable"
        mode_value = (
            self.best_config_source.value
            if isinstance(self.best_config_source, BestConfigSourceMode)
            else str(self.best_config_source)
        )
        if source is BestConfigSource.CLOUD_FETCH and (
            mode_value == BestConfigSourceMode.CLOUD.value or self.best_config_strict
        ):
            if isinstance(exc, CloudPublishUnavailable):
                return "unavailable"
            if isinstance(exc, CloudBestConfigIntegrityError):
                return "integrity"
            return "fetch"
        if source is BestConfigSource.AGENT_HEAD:
            return "head"
        if self.best_config_strict:
            return "strict"
        return "ignore"

    # -- State mutation methods --------------------------------------------

    def reset_optimization(self) -> None:
        """Reset optimization state and restore default configuration."""
        self._optimization_results = None
        self._optimization_history = []
        self._override_sticky = False
        self._reset_to_default_snapshot()
        self._state = OptimizationState.UNOPTIMIZED
        self._setup_wrapper_callback()
        logger.info(f"Reset optimization state for {self.func.__name__}")

    @diag.boundary(
        diag.Category.RESULT_INVALID,
        "Best config could not be set",
    )
    def set_config(self, config: dict[str, Any]) -> None:
        """Set current configuration manually as a sticky override.

        An explicit user call with the values in hand: it does not verify stored
        identity (``config_id`` / ``function_ref`` / environment) of anything.
        """
        with self._state_lock:
            snapshot = self._snapshot_from_plain_config(
                config, source=BestConfigSource.OVERRIDE.value
            )
            self._set_snapshot(snapshot, best_config=config)
            self._override_sticky = True
            self._setup_wrapper_callback()
        logger.debug(
            "Set configuration for %s (%d knobs)", self.func.__name__, len(config)
        )

    @diag.boundary(
        diag.Category.RESULT_INVALID,
        "Best config could not be applied",
    )
    def apply_best_config(
        self,
        results: OptimizationResult | None = None,
        *,
        get_wrapped_func: Callable[[], Any] | None = None,
        set_wrapped_func: Callable[[Any], None] | None = None,
    ) -> bool:
        """Apply best configuration from optimization results.

        An explicit user call with the result in hand: it does not verify the stored
        identity (``config_id`` / ``function_ref`` / environment) of ``results``.

        Args:
            results: OptimizationResult to use (defaults to latest optimization)
            get_wrapped_func: Getter for the wrapped function (for rollback)
            set_wrapped_func: Setter for the wrapped function (for rollback)

        Returns:
            True if configuration applied successfully

        Raises:
            ConfigurationError: If no optimization results are available
        """
        if results is None:
            results = self._optimization_results

        if not results or not results.best_config:
            raise diag._safe_error(
                "No optimization results available to apply. "
                "Please run optimization first using .optimize()"
            )

        with self._state_lock:
            old_config = self._current_config.copy()
            old_best = self._best_config.copy() if self._best_config else None
            old_wrapped_func = get_wrapped_func() if get_wrapped_func else None
            old_snapshot = self._best_config_snapshot
            old_override_sticky = self._override_sticky
            old_precondition = self._best_config_precondition
            try:
                snapshot = self._snapshot_from_plain_config(
                    results.best_config,
                    source=BestConfigSource.APPLY_BEST_CONFIG.value,
                )
                result_metadata = getattr(results, "metadata", None)
                precondition = (
                    result_metadata.get("promotion_precondition")
                    if isinstance(result_metadata, dict)
                    else None
                )
                self._set_snapshot(
                    snapshot,
                    best_config=results.best_config,
                    promotion_precondition=(
                        precondition if isinstance(precondition, dict) else None
                    ),
                )
                self._override_sticky = True
                self._setup_wrapper_callback()
            except Exception:
                self._current_config = old_config
                self._best_config = old_best
                self._best_config_snapshot = old_snapshot
                self._best_config_precondition = old_precondition
                self._override_sticky = old_override_sticky
                if set_wrapped_func and old_wrapped_func is not None:
                    set_wrapped_func(old_wrapped_func)
                raise

        logger.info(
            "Applied best config for %s (%d knobs)",
            self.func.__name__,
            len(results.best_config),
        )

        return True

    @diag.boundary(
        diag.Category.LOAD_FAILED,
        "Best config override could not be cleared",
    )
    def clear_override(self) -> bool:
        """Clear any sticky per-instance config override and re-resolve sources."""
        with self._state_lock:
            had_override = self._override_sticky
            self._override_sticky = False
        self.maybe_auto_load_config()
        return had_override

    # -- Persistence methods -----------------------------------------------

    @diag.boundary(
        diag.Category.RESULT_INVALID,
        _FAILED_TO_SAVE_OPTIMIZATION_RESULTS,
    )
    def save_optimization_results(self, path: str) -> None:
        """Save optimization results to file.

        Raises:
            ConfigurationError: If no optimization results to save
            ValueError: If the result holds a ``status`` or ``timestamp``
                :meth:`load_optimization_results` could not read back.
        """
        if not self._optimization_results:
            raise diag._safe_error("No optimization results to save")

        from traigent.utils.optimization_result_persistence import (
            encode_whole_result_dump,
        )

        # Dump the whole dataclass through the #2031 encoder, which stamps the
        # schema version — so the loader can tell a full-fidelity artifact
        # (every restorable field present; a missing one is corruption) from a
        # pre-#2031 one (missing fields are expected and take dataclass
        # defaults) — and *validates* the fields the loader decodes explicitly.
        # Stamping without encoding is what let this writer persist a
        # version-1 artifact its own loader then refused: a bare `asdict` +
        # `json.dump(default=str)` wrote `timestamp: None` happily and
        # load_optimization_results raised on it, one process later.
        try:
            result_dict = encode_whole_result_dump(self._optimization_results)
        except (ValueError, TypeError) as exc:
            # the encoder's text quotes the rejected value; keep it off str / args /
            # traceback (the offending field's type name lives on details)
            raise diag.refusal(
                "Cannot persist optimization result: invalid 'status' or "
                "'timestamp' field",
                category=diag.Category.RESULT_INVALID,
                cause=exc,
                error_cls=ResultNotPersistableError,
            ) from None
        except Exception as exc:
            # an arbitrary value's own __deepcopy__ / __str__ can raise text that
            # quotes customer content; only the exception type name is kept
            raise diag.refusal(
                "Cannot persist optimization result: serialization failed",
                category=diag.Category.RESULT_INVALID,
                cause=exc,
                error_cls=ResultNotPersistableError,
            ) from None

        # #2223: this writer had no idea `TRAIGENT_LOG_EXAMPLE_CONTENT` exists.
        # `optimization_logger.py` already honors it for the trial jsonl (its
        # `_should_log_example_content()` is the single source of truth for
        # this switch); reuse that check here instead of inventing a second,
        # possibly differently-defaulting reading of the same env var, so a
        # customer who opted out of raw-content logging gets that promise kept
        # on every artifact this SDK writes, not just the jsonl trial log.
        _redact_example_content_for_disk_save(result_dict)

        try:
            with diag.fs_guard(_FAILED_TO_SAVE_OPTIMIZATION_RESULTS):
                output_path = Path(path).expanduser()
                base_dir = (
                    output_path.parent
                    if output_path.is_absolute()
                    else Path.cwd().resolve()
                )
                output_path = validate_path(output_path, base_dir, must_exist=False)
                # #3256: stage in the same directory, fsync, then replace, so a
                # crash or a full disk cannot truncate the previous good file.
                temp_path = validate_path(
                    output_path.with_name(
                        f"{output_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                    ),
                    base_dir,
                    must_exist=False,
                )
                # Created with the previous file's exact mode (0o600 when there
                # is none) before any byte is written, so the staged copy is
                # never more permissive than the original, even if killed.
                mode = (
                    stat.S_IMODE(output_path.stat().st_mode)
                    if output_path.exists()
                    else 0o600
                )
                try:
                    fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        if hasattr(os, "fchmod"):
                            os.fchmod(f.fileno(), mode)
                        json.dump(result_dict, f, indent=2, default=str)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(temp_path, output_path)
                finally:
                    if temp_path.exists():
                        temp_path.unlink()
        except ConfigurationError as exc:
            if diag.is_safe(exc):
                raise
            # a value's own __str__ can raise ConfigurationError(<customer text>):
            # only a refusal built by this SDK passes unchanged
            raise diag.refusal(
                _FAILED_TO_SAVE_OPTIMIZATION_RESULTS,
                category=diag.Category.FILESYSTEM_FAILED,
                cause=exc,
            ) from None
        except Exception as exc:
            # PathTraversalError / secure_path's ValueError quote the path, and a
            # value's own __str__ can raise customer text: fixed refusal, type only
            raise diag.refusal(
                _FAILED_TO_SAVE_OPTIMIZATION_RESULTS,
                category=diag.Category.FILESYSTEM_FAILED,
                cause=exc,
            ) from None

        logger.info("Saved optimization results")

    @diag.boundary(
        diag.Category.LOAD_FAILED,
        "Failed to load optimization results",
    )
    def load_optimization_results(self, path: str) -> None:
        """Load optimization results from file.

        An explicit user call with a saved result in hand: it does not verify the
        stored identity (``config_id`` / ``function_ref`` / environment) of the file
        and installs its winner as a sticky override.

        Raises:
            ConfigurationError: If results cannot be loaded
        """
        try:
            input_path = Path(path).expanduser()
            base_dir = (
                input_path.parent if input_path.is_absolute() else Path.cwd().resolve()
            )
            input_path = validate_path(input_path, base_dir, must_exist=True)
            with safe_open(input_path, base_dir, mode="r", encoding="utf-8") as f:
                result_dict = json.load(f)

            from traigent.api.types import TrialResult, TrialStatus

            # error/score restored through the #2047 trial manifest. This
            # writer dumps via `asdict`, so both have always been ON DISK here;
            # only this decoder discarded them, which made a crashed trial
            # reload as an ordinary low-scoring one. The required-key reads
            # below stay required: a config_state artifact missing them is
            # corrupt, and this loader fails loudly rather than defaulting.
            from traigent.utils.optimization_result_persistence import (
                decode_trial_error,
                decode_trial_score,
            )

            trials = []
            for trial_data in result_dict.get("trials", []):
                trial = TrialResult(
                    trial_id=trial_data["trial_id"],
                    config=trial_data["config"],
                    metrics=trial_data["metrics"],
                    status=TrialStatus(trial_data["status"]),
                    duration=trial_data["duration"],
                    timestamp=datetime.fromisoformat(trial_data["timestamp"]),
                    error_message=trial_data.get("error_message"),
                    metadata=trial_data.get("metadata", {}),
                    error=decode_trial_error(trial_data.get("error")),
                    score=decode_trial_score(trial_data.get("score")),
                )
                trials.append(trial)

            # Rebuild through the #2031 manifest rather than a hand-written
            # constructor call: the old call named 11 of the dataclass's 27
            # fields, so every field added since (cost, tokens, stop_reason,
            # warnings, source, ...) was silently dropped on load. The manifest
            # also drops sync_session_id unconditionally (#2020) even though
            # the asdict-based writer puts it on disk.
            from traigent.utils.optimization_result_persistence import decode_result

            self._optimization_results = decode_result(
                result_dict,
                trials=trials,
                legacy_format="config_state",
            )
            self.append_optimization_result(self._optimization_results)

            if self._optimization_results.best_config:
                snapshot = self._snapshot_from_plain_config(
                    self._optimization_results.best_config,
                    source=BestConfigSource.APPLY_BEST_CONFIG.value,
                )
                self._set_snapshot(
                    snapshot, best_config=self._optimization_results.best_config
                )
                self._override_sticky = True
                self._setup_wrapper_callback()

            if self._optimization_results.status == OptimizationStatus.COMPLETED:
                self._state = OptimizationState.OPTIMIZED
            elif self._optimization_results.status == OptimizationStatus.FAILED:
                self._state = OptimizationState.ERROR
            else:
                self._state = OptimizationState.OPTIMIZED

            logger.info("Loaded optimization results")

        except Exception as e:
            raise diag.refusal(
                "Failed to load optimization results",
                category=diag.Category.LOAD_FAILED,
                cause=e,
                path=str(path),
                reason=str(e),  # details only: may quote file content or the path
            ) from None

    # -- Auto-load methods -------------------------------------------------

    @diag.boundary(
        diag.Category.LOAD_FAILED,
        "Failed to load best config",
    )
    def maybe_auto_load_config(self) -> None:
        """Resolve startup best config from explicit, repo, cache, or dev sources."""
        with self._state_lock:
            if self._override_sticky:
                return

        resolved: BestConfigSnapshot | None = None

        if self._load_from:
            logger.debug("Using explicit load_from path")
            resolved = self._load_snapshot_from_file(
                self._load_from,
                source=BestConfigSource.LOAD_FROM.value,
                explicit=True,
            )

        if resolved is None:
            env_path = os.environ.get("TRAIGENT_CONFIG_PATH")
            if env_path:
                logger.debug("Using TRAIGENT_CONFIG_PATH")
                resolved = self._load_snapshot_from_file(
                    env_path, source=BestConfigSource.ENV.value
                )

        if resolved is None:
            resolved = self._resolve_mode_snapshot()

        if resolved is None and self.enable_auto_load_dev_logs:
            dev_log_path = self._find_latest_config_path()
            if dev_log_path:
                logger.debug("Auto-found latest dev log config")
                resolved = self._load_snapshot_from_file(
                    dev_log_path, source=BestConfigSource.DEV_LOG.value
                )

        with self._state_lock:
            if self._override_sticky:
                return
            if resolved is None:
                self._reset_to_default_snapshot()
            else:
                self._set_snapshot(resolved, best_config=thaw_config(resolved.config))
            self._setup_wrapper_callback()
            logger.debug(
                "Resolved best config for %s from %s",
                self.func.__name__,
                self._best_config_snapshot.source,
            )

    def _find_latest_config_path(self) -> str | None:
        """Find the newest best_config artifact in the optimization logs that is ours.

        The log directory is keyed on the bare function name, so two functions in
        different modules share it. An artifact is only a candidate when it names the
        requested function's qualified ``function_ref``: identity-free artifacts and
        another function's artifacts are skipped. Among candidates the newest one
        bound to the requested environment (and config id) wins; when none is, the
        newest function-matching artifact is returned so that loading it refuses it
        (strict raises, non-strict skips) rather than silently serving defaults.
        """
        log_dirs = [
            Path.cwd() / ".traigent" / "optimization_logs",
            # expanduser: the optimizer's writer expands ``~``, so must the reader (#3013).
            Path(
                os.environ.get("TRAIGENT_RESULTS_FOLDER", Path.home() / ".traigent")
            ).expanduser()
            / "optimization_logs",
        ]

        if self.local_storage_path:
            log_dirs.insert(0, Path(self.local_storage_path) / "optimization_logs")

        func_name = getattr(self.func, "__name__", "unknown")
        fallback: str | None = None

        for log_dir in log_dirs:
            experiments_dir = log_dir / "experiments" / func_name / "runs"
            if not experiments_dir.exists():
                continue

            run_dirs = sorted(
                [d for d in experiments_dir.iterdir() if d.is_dir()],
                key=lambda d: d.stat().st_mtime,
                reverse=True,
            )

            match, fallback = ConfigStateManager._find_in_run_dirs(
                self, run_dirs, fallback
            )
            if match is not None:
                return match or fallback

        return fallback

    def _find_in_run_dirs(
        self, run_dirs: list[Path], fallback: str | None
    ) -> tuple[str | None, str | None]:
        for run_dir in run_dirs:
            for config_file in [
                run_dir / "artifacts" / "best_config_v2.json",
                run_dir / "artifacts" / "best_config.json",
            ]:
                if not config_file.exists():
                    continue
                verdict = self._dev_log_candidate(config_file)
                if verdict == "match":
                    return str(config_file), fallback
                if verdict == "masked":
                    return "", fallback  # stop: no older run stands in for it
                if verdict == "function" and fallback is None:
                    fallback = str(config_file)
        return None, fallback

    def _dev_log_candidate(self, config_file: Path) -> str | None:
        """Classify a dev-log artifact: ``match``, ``function`` (only) or ``None``.

        ``masked`` is a match that must not be served and ends the search.
        """
        try:
            with open(config_file, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:  # noqa: BLE001 - an unreadable artifact is not a candidate
            return None
        if not isinstance(data, dict):
            return None
        function_ref = data.get("function_ref")
        if not isinstance(function_ref, str):
            return None
        if function_ref.strip() != function_ref_for(self.func):
            return None
        if data.get(CONFIG_MASKED_FIELD):
            if self._legacy_identity_mismatch(data) is not None:
                return None
            diag.log(  # no-echo-ok: fixed text; the first argument is the logger
                logger,
                logging.WARNING,
                "The newest run's artifacts/best_config.json (under optimization_logs) "
                "was changed by credential masking when it was saved. Using the "
                "defaults; no older run is loaded instead.",
                category=diag.Category.LOAD_FAILED,
            )
            return "masked"
        if self._legacy_identity_mismatch(data) is None and (
            data.get("environment") is not None
            or self.best_config_environment == "default"
        ):
            return "match"
        return "function"

    @staticmethod
    def _declares_canonical_envelope(data: Any) -> bool:
        """Return True when decoded JSON is a canonical best-config envelope.

        An envelope is a ``schema_version`` in the ``traigent.best_config.`` namespace,
        or the envelope shape (``schema_version`` + ``config_id`` + ``config``). Any other
        ``schema_version`` is an ordinary key of a legacy / bare config: a knob may well
        be called ``schema_version``.
        """
        if not isinstance(data, dict) or "schema_version" not in data:
            return False
        version = data["schema_version"]
        if isinstance(version, str) and version.startswith(_CANONICAL_SCHEMA_NAMESPACE):
            return True
        return _CANONICAL_ENVELOPE_KEYS <= data.keys()

    @classmethod
    def _canonical_envelope_data(cls, path: str) -> dict[str, Any] | None:
        """The decoded file when it is a canonical envelope, else ``None``."""
        try:
            config_path = validate_user_path(path, for_write=False)
            with open(config_path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:  # noqa: BLE001 - an unreadable file is not an envelope
            return None
        return data if cls._declares_canonical_envelope(data) else None

    @staticmethod
    def _read_legacy_payload(
        path: str, label: str = _FALLBACK_SOURCE_LABEL
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Read a legacy file: ``(whole decoded object, extracted config)``.

        Returns ``None`` (after the historical warning) when the file cannot be read or
        holds no recognisable config. Warnings name ``label``, never the path.
        """
        try:
            config_path = validate_user_path(path, for_write=False)
            if not config_path.exists():
                logger.warning("Config file not found (%s)", label)
                return None

            with open(config_path, encoding="utf-8") as f:
                data = json.load(f)

            if not isinstance(data, dict):
                logger.warning("Unrecognized config format (%s).", label)
                return None
            if data.get(CONFIG_MASKED_FIELD):
                diag.log(  # no-echo-ok: fixed text; the first argument is the logger
                    logger,
                    logging.WARNING,
                    "Not loading a stored best config: credential masking changed it when "
                    "it was saved, so it is not the configuration that was run.",
                    category=diag.Category.LOAD_FAILED,
                )
                return None
            if "config" in data:
                config = data["config"]
                return (data, dict(config)) if config is not None else None
            elif "best_config" in data:
                best_config = data["best_config"]
                return (data, dict(best_config)) if best_config is not None else None
            elif not any(k in data for k in ["trials", "metrics", "metadata"]):
                # A bare config dict: its top-level identity fields (config_id /
                # function_ref / environment) are still checked against the request, so a
                # file naming another agent, function or environment is never loaded.
                return data, dict(data)
            else:
                logger.warning(
                    "Unrecognized config format (%s). "
                    "Expected 'config' or 'best_config' key, or direct config dict.",
                    label,
                )
                return None

        except json.JSONDecodeError as e:
            logger.warning("Invalid JSON in config file (%s): %s", label, e.msg)
            return None
        except PathTraversalError:
            logger.warning("Security: config path rejected (%s)", label)
            return None
        except Exception as e:
            logger.warning("Error loading config (%s): %s", label, type(e).__name__)
            return None

    @staticmethod
    def _load_config_from_path(path: str) -> dict[str, Any] | None:
        """Load the bare configuration from a JSON file (no identity check).

        Low-level read: it returns only the config dict. Identity-bound loading goes
        through ``_load_snapshot_from_file``.
        """
        payload = ConfigStateManager._read_legacy_payload(path)
        return payload[1] if payload else None

    # -- Export methods ----------------------------------------------------

    @diag.boundary(
        diag.Category.FILESYSTEM_FAILED,
        "Config could not be exported",
    )
    def export_config(
        self,
        path: str | Path,
        *,
        format: str = "slim",  # noqa: A002
        include_metadata: bool = True,
    ) -> Path:
        """Export the best configuration to a file."""
        if not self._best_config:
            raise diag._safe_error(
                "No best configuration available to export. "
                "Please run optimization first using .optimize() or load a config."
            )

        output_path: Path = validate_user_path(path, for_write=True)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "slim":
            export_data = self._create_slim_export(include_metadata)
        elif format == "full":
            export_data = self._create_full_export(include_metadata)
        else:
            # the caller-supplied format token is a rejected value: details only
            raise diag._safe_error(
                "Unknown export format. Use 'slim' or 'full'.",
                details={"format": format},
            )

        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(export_data, f, indent=2, default=str)
        except UnicodeEncodeError:
            # repr/args of the encode error carry the unencodable customer string
            raise diag.refusal(
                "Config could not be exported",
                category=diag.Category.FILESYSTEM_FAILED,
                error_type="UnicodeEncodeError",
            ) from None

        logger.info("Exported config for %s", self.func.__name__)
        return output_path

    @diag.boundary(
        diag.Category.FILESYSTEM_FAILED,
        "Best config could not be exported",
    )
    def export_best_config(
        self,
        directory: str | Path = ".traigent/best-configs",
        *,
        config_id: str | None = None,
        include_metadata: bool = True,
    ) -> Path:
        """Export the active best config as a canonical repo runtime spec."""
        if not self._best_config:
            raise diag._safe_error(
                "No best configuration available to export. "
                "Please run optimization first using .optimize() or load a config."
            )

        effective_config_id = config_id or self.config_id or self.func.__name__
        provenance = None
        if include_metadata:
            provenance = {
                "source": self._best_config_snapshot.source,
                "exported_at": datetime.now(UTC).isoformat(),
            }
            if self._optimization_results:
                provenance["optimization_id"] = (
                    self._optimization_results.optimization_id
                )

        return write_repo_best_config(
            directory,
            config_id=effective_config_id,
            config=self._best_config,
            function_ref=function_ref_for(self.func),
            provenance=provenance,
            environment=self.best_config_environment,
        )

    @diag.boundary(
        diag.Category.PUBLISH_FAILED,
        "Cloud best-config publish failed",
        convert=_publish_boundary_failure,
    )
    def publish_best_config(self, *, target: str = "cloud") -> dict[str, Any]:
        """Publish the active best config to durable backend cloud storage."""
        if target != "cloud":
            raise _cloud_unavailable(
                CloudPublishUnavailableReason.DISABLED_BY_CONFIG,
                "Only target='cloud' is reserved for best-config publishing. "
                "Use export_best_config() for local repo artifacts.",
            )
        from traigent.cloud.backend_client import get_backend_client

        # Snapshot the config together with the precondition of the run that
        # produced it, before any network I/O, so a concurrent run or apply
        # cannot pair this config with another run's head generation.
        with self._state_lock:
            if not self._best_config:
                raise diag._safe_error(
                    "No best configuration available to publish. "
                    "Please run optimization first using .optimize() or load a config."
                )
            effective_config_id = self.config_id or self.func.__name__
            environment = self.best_config_environment
            provenance: dict[str, Any] = {
                "source": self._best_config_snapshot.source,
                "published_at": datetime.now(UTC).isoformat(),
            }
            if self._optimization_results:
                provenance["optimization_id"] = (
                    self._optimization_results.optimization_id
                )
            spec = {
                "schema_version": BEST_CONFIG_SCHEMA_VERSION,
                "config_id": effective_config_id,
                "function_ref": function_ref_for(self.func),
                "environment": environment,
                "config": copy.deepcopy(thaw_config(self._best_config)),
                "provenance": provenance,
            }
            # A NEW publish with object keys equal after NFC is refused by the Backend;
            # fail here, before any request (the message never echoes a key).
            check_publishable_spec(spec)
            # Detached from the live state and from the run's result, so later
            # mutation of either cannot change what is reported on refusal.
            refused_config = copy.deepcopy(spec["config"])
            try:
                precondition_kwargs = self._promotion_precondition_kwargs(
                    self._best_config_precondition, environment
                )
            except CloudBestConfigHeadRefusedError as refusal:
                # Refused locally, before any request: the caller keeps the config.
                refusal.best_config = copy.deepcopy(refused_config)
                raise
            # A protected publish names the session it came from; the Backend
            # resolves the authoritative agent/environment binding from it (without
            # it the request is refused head_capture_invalid).
            captured = self._best_config_precondition
            if isinstance(captured, dict) and captured.get("protected") is True:
                provenance["source_session_id"] = captured["session_id"]
                # The session-bound environment (already canonical) is the one the
                # Backend stored at session create and compares the publish with.
                environment = captured["environment"]
                spec["environment"] = environment
        try:
            client = get_backend_client(enable_fallback=False)
            current = client.fetch_best_config_sync(
                effective_config_id,
                environment=environment,
                function_ref=function_ref_for(self.func),
            )
            if_match = (
                current.get("etag")
                if isinstance(current, dict) and isinstance(current.get("etag"), str)
                else None
            )
            result = client.publish_best_config_sync(
                spec,
                environment=environment,
                if_match=if_match,
                **precondition_kwargs,
            )
            self._verify_publish_response(result, spec, environment=environment)
            return result
        except CloudBestConfigStaleHeadError as exc:
            # The backend refused and wrote nothing. Keep the refused config on
            # the error so the caller can re-publish it deliberately.
            exc.best_config = copy.deepcopy(refused_config)
            raise
        except CloudBestConfigHeadRefusedError as exc:
            # Closed refusal from the protected path (stale included). Nothing was
            # written and nothing is retried or re-read here: the caller decides.
            exc.best_config = copy.deepcopy(refused_config)
            raise
        except CloudPublishUnavailable:
            raise
        except CloudBestConfigIntegrityError as exc:
            raise ConfigStateManager._unavailable(
                CloudPublishUnavailableReason.INTEGRITY_FAILED,
                "Cloud best-config publish integrity check failed",
                diag.Category.PUBLISH_INTEGRITY_FAILED,
                exc,
            ) from None
        except Exception as exc:
            raise ConfigStateManager._unavailable(
                CloudPublishUnavailableReason.REQUEST_FAILED,
                "Cloud best-config publish failed",
                diag.Category.PUBLISH_FAILED,
                exc,
            ) from None

    @staticmethod
    def _promotion_precondition_kwargs(
        captured: dict[str, Any] | None, environment: str
    ) -> dict[str, Any]:
        """Head precondition captured at the start of the run that made the config.

        Empty (the publish then behaves exactly as before) when the config has no
        producing run (loaded or manual), the run reported no head generation
        (older backend, offline run, no agent), or the head was captured for a
        different environment than the one being published.
        """
        if not isinstance(captured, dict):
            logger.debug("No agent head generation captured; publishing without one")
            return {}
        if captured.get("protected") is True:
            return ConfigStateManager._protected_precondition_kwargs(
                captured, environment
            )
        agent_id = captured.get("agent_id")
        generation = captured.get("generation")
        if (
            not isinstance(agent_id, str)
            or not agent_id
            or isinstance(generation, bool)
            or not isinstance(generation, int)
            or generation < 0
        ):
            logger.debug("Captured agent head generation is malformed; ignoring it")
            return {}
        if captured.get("environment") != environment:
            # both environments are caller/captured input: not logged
            logger.debug(
                "Agent head generation was captured for a different environment; "
                "publishing without one"
            )
            return {}
        return {"agent_id": agent_id, "expected_head_generation": generation}

    @staticmethod
    def _protected_precondition_kwargs(
        captured: dict[str, Any], environment: str
    ) -> dict[str, Any]:
        """Head precondition of a content-less (protected) session.

        Unlike the legacy path this NEVER degrades to "publish without one": if the
        run could not capture its head (no ``agent_ref``, failed head read), or the
        capture is malformed or for another environment, the publish is refused here,
        locally, with a closed code and nothing is sent.
        """
        refusal = captured.get("capture_refusal")
        if isinstance(refusal, str) and refusal:
            try:
                code = HeadRefusalCode(refusal)
            except ValueError:
                code = HeadRefusalCode.CAPTURE_MISSING
            raise CloudBestConfigHeadRefusedError(
                code,
                reason=CloudPublishUnavailableReason.HEAD_CAPTURE_MISSING,
            )
        agent_ref = captured.get("agent_ref")
        generation = captured.get("generation")
        session_id = captured.get("session_id")
        if (
            not isinstance(session_id, str)
            or not session_id
            or not isinstance(agent_ref, str)
            or not agent_ref
            or isinstance(generation, bool)
            or not isinstance(generation, int)
            or generation < 0
        ):
            raise CloudBestConfigHeadRefusedError(
                HeadRefusalCode.CAPTURE_MISSING,
                reason=CloudPublishUnavailableReason.HEAD_CAPTURE_MISSING,
            )
        from traigent.cloud.content_less import ENVIRONMENTS

        if captured.get("environment") not in ENVIRONMENTS:
            raise CloudBestConfigHeadRefusedError(
                HeadRefusalCode.HEAD_CAPTURE_INVALID,
                reason=CloudPublishUnavailableReason.HEAD_CAPTURE_MISSING,
            )
        return {"agent_ref": agent_ref, "expected_head_generation": generation}

    def _create_slim_export(self, include_metadata: bool) -> dict[str, Any]:
        """Create a slim export suitable for git and deployment."""
        from traigent import __version__

        export: dict[str, Any] = {
            "config": dict(self._best_config) if self._best_config else {}
        }

        if include_metadata:
            export["function_name"] = getattr(self.func, "__name__", "unknown")
            export["exported_at"] = datetime.now(UTC).isoformat()
            export["traigent_version"] = __version__

            if self._optimization_results and self._optimization_results.best_metrics:
                export["metrics"] = {
                    k: v
                    for k, v in self._optimization_results.best_metrics.items()
                    if not k.startswith("_")
                }

        return export

    def _create_full_export(self, include_metadata: bool) -> dict[str, Any]:
        """Create a full export including trial history."""
        export = self._create_slim_export(include_metadata)

        if self._optimization_results:
            export["trials"] = [
                {
                    "trial_id": t.trial_id,
                    "config": t.config,
                    "metrics": t.metrics,
                    "status": t.status,
                }
                for t in self._optimization_results.trials
            ]

            export["optimization"] = {
                "total_trials": len(self._optimization_results.trials),
                "stop_reason": self._optimization_results.stop_reason,
                "duration_seconds": getattr(
                    self._optimization_results, "duration_seconds", None
                ),
            }

        if self.configuration_space:
            if hasattr(self.configuration_space, "to_dict"):
                export["configuration_space"] = self.configuration_space.to_dict()
            else:
                export["configuration_space"] = dict(self.configuration_space)

        return export
