"""File-based persistence system for Traigent optimization results."""

# Traceability: CONC-Layer-Data CONC-Quality-Reliability CONC-Quality-Maintainability FUNC-STORAGE REQ-STOR-007 SYNC-StorageLogging

from __future__ import annotations

import contextlib
import copy
import dataclasses
import gzip
import hashlib
import json
import logging
import os
import pickle
import shutil
import stat
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from ..api.types import (
    OptimizationResult,
    TrialResult,
)
from ..utils.file_versioning import (
    verify_integrity_manifest,
    write_integrity_manifest,
)
from ..utils.function_identity import sanitize_identifier

# Imported by full dotted path, never via `traigent.utils` — that barrel is
# eager and `traigent.api.types` imports from it, so re-exporting the manifest
# module there would cycle (see its module docstring).
from ..utils.optimization_result_persistence import (
    RESULT_SCHEMA_VERSION,
    SCHEMA_VERSION_KEY,
    decode_result,
    decode_trial_error,
    decode_trial_score,
    encode_result_fields,
    verify_envelope_version,
)
from ..utils.private_files import mkdir_private, open_private
from ..utils.secure_path import (
    PathTraversalError,
    safe_open,
    validate_path,
)

logger = logging.getLogger(__name__)


def result_created_at(result_info: dict[str, Any]) -> str:
    """A listing entry's ``created_at`` when it is a string, else "" (sort and display).

    A missing, null or numeric ``created_at`` sorts as oldest instead of making
    the sort raise and hide every other result (#3131).
    """
    value = result_info.get("created_at")
    return value if isinstance(value, str) else ""


# File name constants
_INTEGRITY_FILES = ("metadata.json", "trials.json.gz")
METADATA_FILE = "metadata.json"
# #3257: in-progress / displaced result directories; never listed as results.
_STAGING_PREFIX = ".traigent-staging-"
_ASIDE_PREFIX = _STAGING_PREFIX + "old."
_PUBLISH_LOCK = threading.Lock()
_SEQ_LAST = 0


try:  # POSIX only; elsewhere the in-process lock is the only guard
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


def _next_seq() -> int:
    """Strictly increasing within the process, wall-clock ordered across them."""
    global _SEQ_LAST
    _SEQ_LAST = max(time.time_ns(), _SEQ_LAST + 1)
    return _SEQ_LAST


TRIALS_JSON_FILE = "trials.json.gz"
TRIALS_PKL_FILE = "trials.pkl.gz"
TRIALS_SUMMARY_FILE = "trials_summary.json"

_TRAIGENT_API_TYPES = "traigent.api.types"
_TRAIGENT_CORE_TYPES = "traigent.core.types"
_TRAIGENT_OPTIMIZERS_RESULTS = "traigent.optimizers.results"

_SAFE_PICKLE_GLOBALS = frozenset(
    {
        ("_codecs", "encode"),
        ("__builtin__", "complex"),
        ("__builtin__", "frozenset"),
        ("__builtin__", "set"),
        ("builtins", "complex"),
        ("builtins", "frozenset"),
        ("builtins", "set"),
        ("datetime", "datetime"),
        ("datetime", "timedelta"),
        ("datetime", "timezone"),
        (_TRAIGENT_API_TYPES, "OptimizationStatus"),
        (_TRAIGENT_API_TYPES, "Trial"),
        (_TRAIGENT_API_TYPES, "TrialError"),
        (_TRAIGENT_API_TYPES, "TrialResult"),
        (_TRAIGENT_API_TYPES, "TrialStatus"),
        (_TRAIGENT_CORE_TYPES, "OptimizationStatus"),
        (_TRAIGENT_CORE_TYPES, "Trial"),
        (_TRAIGENT_CORE_TYPES, "TrialResult"),
        (_TRAIGENT_CORE_TYPES, "TrialStatus"),
        (_TRAIGENT_OPTIMIZERS_RESULTS, "OptimizationResult"),
        (_TRAIGENT_OPTIMIZERS_RESULTS, "Trial"),
        # The renamed batch types. The old names above stay so existing
        # artifacts keep loading; without the new ones a freshly pickled
        # BatchTrial/BatchResult would be rejected by RestrictedUnpickler --
        # the aliases would protect old data while new data of the same type
        # became unrestorable.
        (_TRAIGENT_OPTIMIZERS_RESULTS, "BatchResult"),
        (_TRAIGENT_OPTIMIZERS_RESULTS, "BatchTrial"),
    }
)


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler for legacy Traigent trial files with pinned safe globals."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _SAFE_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(
                f"Attempted to unpickle unsafe global: {module}.{name}"
            )
        return super().find_class(module, name)


def _safe_json_value(value: Any) -> Any:
    """Convert a value to a JSON-safe type, handling nested structures recursively.

    This handles:
    - Objects with to_dict() methods (EvaluationResult, ExampleResult, etc.)
    - datetime objects (converted to ISO format strings)
    - Nested dicts and lists (recursively processed)
    - Unknown types (converted to string representation as fallback)
    """
    if value is None:
        return None

    # Handle objects with to_dict() method
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()

    # Handle datetime objects
    if isinstance(value, datetime):
        return value.isoformat()

    # Handle dicts recursively
    if isinstance(value, dict):
        return {k: _safe_json_value(v) for k, v in value.items()}

    # Handle lists recursively
    if isinstance(value, list):
        return [_safe_json_value(item) for item in value]

    # Handle tuples (convert to list)
    if isinstance(value, tuple):
        return [_safe_json_value(item) for item in value]

    # Handle sets (convert to list)
    if isinstance(value, set):
        return [_safe_json_value(item) for item in value]

    # Primitives that are already JSON-safe
    if isinstance(value, (str, int, float, bool)):
        return value

    # Handle numpy types (must come after primitives check)
    # numpy scalars have item() method to convert to Python native types
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass

    # Fallback: convert to string representation
    try:
        # Try to see if it's JSON serializable as-is
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        # Last resort: string representation
        return str(value)


def _serialize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Serialize metadata dict, converting objects with to_dict() methods.

    This handles EvaluationResult, ExampleResult, and other dataclass objects
    that need to be converted to dicts for JSON serialization. Recursively
    processes nested dicts and lists.
    """
    return cast(dict[str, Any], _safe_json_value(metadata))


# Content-bearing fields of a per-example result (`ExampleResult` or its
# `to_dict()` form): the raw question/expected/actual text, as opposed to ids
# and metrics. Mirrors `config_state_manager._EXAMPLE_RESULT_CONTENT_FIELDS`
# (#2223); kept local rather than imported so `utils` does not depend on `core`.
_EXAMPLE_CONTENT_FIELDS = ("input_data", "expected_output", "actual_output")


def _example_content_opted_out() -> bool:
    """Whether ``TRAIGENT_LOG_EXAMPLE_CONTENT`` asks for example content to be omitted.

    Issue #2234: reuses ``optimization_logger._should_log_example_content()``,
    the single source of truth for the switch, so this writer cannot drift
    to a second reading of the variable with a different default.
    """
    from .optimization_logger import _should_log_example_content

    return not _should_log_example_content()


def _redact_example_content(example: Any) -> Any:
    """Return ``example`` with its content fields nulled; the input is not mutated."""
    if isinstance(example, dict):
        redacted = dict(example)
        for key in _EXAMPLE_CONTENT_FIELDS:
            if key in redacted:
                redacted[key] = None
        return redacted
    if dataclasses.is_dataclass(example) and not isinstance(example, type):
        present = {
            f.name
            for f in dataclasses.fields(example)
            if f.name in _EXAMPLE_CONTENT_FIELDS
        }
        if present:
            return dataclasses.replace(example, **dict.fromkeys(present))
    return example


def _metadata_without_example_content(metadata: Any) -> Any:
    """Return a copy of trial ``metadata`` whose ``example_results`` hold no content."""
    if not isinstance(metadata, dict):
        return metadata
    example_results = metadata.get("example_results")
    if not isinstance(example_results, list):
        return metadata
    redacted = dict(metadata)
    redacted["example_results"] = [
        _redact_example_content(ex) for ex in example_results
    ]
    return redacted


def _trial_without_example_content(trial: Any) -> Any:
    """Return a shallow copy of ``trial`` whose metadata carries no example content.

    Used for the pickle artifact, which serializes whole trial objects: the
    caller's in-memory result must not be altered by saving it.
    """
    metadata = getattr(trial, "metadata", None)
    redacted_metadata = _metadata_without_example_content(metadata)
    if redacted_metadata is metadata:
        return trial
    trial_copy = copy.copy(trial)
    try:
        trial_copy.metadata = redacted_metadata
    except AttributeError:
        trial_copy = dataclasses.replace(trial, metadata=redacted_metadata)
    return trial_copy


def _rehydrate_evaluation_result(value: dict) -> Any:
    """Rehydrate an EvaluationResult from its dict representation."""
    from ..evaluators.base import EvaluationResult

    return EvaluationResult.from_dict(value)


def _rehydrate_example_results(value: list) -> list:
    """Rehydrate a list of ExampleResult from their dict representations."""
    from ..api.types import ExampleResult

    return [
        (
            ExampleResult.from_dict(item)
            if isinstance(item, dict) and "example_id" in item
            else item
        )
        for item in value
    ]


def _rehydrate_value(key: str, value: Any) -> Any:
    """Rehydrate a single value based on its key and type."""
    if key == "evaluation_result" and isinstance(value, dict):
        return _rehydrate_evaluation_result(value)
    if key == "example_results" and isinstance(value, list):
        return _rehydrate_example_results(value)
    if isinstance(value, dict):
        return _rehydrate_metadata(value)
    if isinstance(value, list):
        return [
            _rehydrate_metadata(item) if isinstance(item, dict) else item
            for item in value
        ]
    return value


def _rehydrate_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Rehydrate metadata dict, converting dicts back to typed objects where possible.

    This reconstructs EvaluationResult and ExampleResult objects from their
    dict representations when loading from JSON.
    """
    if not metadata:
        return metadata

    return {key: _rehydrate_value(key, value) for key, value in metadata.items()}


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _value_in_domain(value: Any, domain: Any, legacy: bool = False) -> bool | None:
    """True/False when ``domain`` is a recognised shape, None when it is not.

    Follows the SDK's own config-space representation (see
    ``discrete_domains``): a plain ``list`` is a set of choices, a
    ``{"low", "high"}`` dict is a range, ``{"choices"|"values": [...]}`` is a
    choice set. A list is never read as an interval, whatever its length.
    """
    if isinstance(domain, dict):
        return _value_in_dict_domain(value, domain)
    if isinstance(domain, list):
        if value in domain:
            return True
        # Saves without a manifest predate tuple ranges being written as
        # {"low","high"}: a range (0.0, 1.0) was stored as the list [0.0, 1.0],
        # indistinguishable from two choices. Never reject a valid legacy
        # load: also accept anything inside the two-number span.
        if legacy and len(domain) == 2 and all(_is_number(x) for x in (*domain, value)):
            return bool(min(domain) <= value <= max(domain))
        return False
    return None


def _value_in_dict_domain(value: Any, domain: dict[str, Any]) -> bool | None:
    if "low" in domain and "high" in domain:
        lo, hi = domain["low"], domain["high"]
        if not (_is_number(lo) and _is_number(hi)):
            return None
        if not _is_number(value):
            return False  # type mismatch against numeric bounds
        return bool(lo <= value <= hi)
    for key in ("choices", "values"):
        if isinstance(domain.get(key), list):
            return value in domain[key]
    return None


def _serialize_configuration_space(space: Any) -> Any:
    """JSON-safe config space; a two-number tuple range stays a range.

    JSON has no tuple, so ``(0.0, 1.0)`` would otherwise round-trip as the
    list ``[0.0, 1.0]`` - which the SDK reads as two choices.
    """
    if isinstance(space, dict):
        return {k: _serialize_configuration_space(v) for k, v in space.items()}
    if (
        isinstance(space, tuple)
        and len(space) == 2
        and all(_is_number(x) for x in space)
    ):
        return {"low": space[0], "high": space[1]}
    return _safe_json_value(space)


def _restore_tuple_ranges(result: Any, curated_space: Any) -> None:
    """Turn flattened ranges in the decoded config space back into tuples.

    The curated copy keeps a tuple range as ``{"low", "high"}`` while the
    encoded copy inside ``result_fields`` flattens it to ``[low, high]``. Left
    as a list it would be saved again as two choices and reject a winner
    inside the range on the next load (#1961).
    """
    meta = getattr(result, "metadata", None)
    if not isinstance(meta, dict) or not isinstance(curated_space, dict):
        return
    space = meta.get("configuration_space")
    if not isinstance(space, dict):
        return
    for key, domain in curated_space.items():
        if (
            isinstance(domain, dict)
            and set(domain) == {"low", "high"}
            and _is_number(domain["low"])
            and _is_number(domain["high"])
            and space.get(key) == [domain["low"], domain["high"]]
        ):
            space[key] = (domain["low"], domain["high"])


def _check_best_config_in_space(
    name: str, best_config: Any, space: Any, legacy: bool = False
) -> None:
    """Raise a value-free ValueError when best_config leaves the saved space.

    Only keys present in both are compared. Unrecognised domain shapes are
    skipped (and logged), never guessed (#1961).
    """
    if not isinstance(best_config, dict) or not isinstance(space, dict) or not space:
        return
    for key, value in best_config.items():
        if key not in space:
            continue
        verdict = _value_in_domain(value, space[key], legacy)
        if verdict is False:
            raise ValueError(
                f"Corrupted metadata for result '{name}': best_config is "
                "outside the saved configuration space"
            )
        if verdict is None:
            logger.warning(
                "best_config membership check skipped for a parameter of result "
                "'%s': unrecognised configuration-space shape",
                name,
            )


def _check_returned_best_config(
    name: str, result: Any, metadata: dict, legacy: bool = False
) -> None:
    """Validate the best_config actually returned (the decoded one)."""
    returned = getattr(result, "best_config", None)
    outer = metadata.get("best_config")
    if isinstance(outer, dict) and isinstance(returned, dict) and outer != returned:
        raise ValueError(
            f"Corrupted metadata for result '{name}': best_config copies disagree"
        )
    # Only the curated space is judged: it is the one written by
    # _serialize_configuration_space (tuple ranges kept as ranges); the encoded
    # copy inside result_fields flattens tuples to lists.
    _check_best_config_in_space(
        name, returned, metadata.get("configuration_space"), legacy
    )


def _serialize_trial_for_persistence(
    trial: Any, omit_example_content: bool
) -> dict[str, Any]:
    # Serialize metadata, converting objects with to_dict() methods
    raw_metadata = trial.metadata if hasattr(trial, "metadata") else {}
    serialized_metadata = _serialize_metadata(raw_metadata)
    if omit_example_content:
        serialized_metadata = _metadata_without_example_content(serialized_metadata)

    trial_dict = {
        # Persist the real id so the winning_trial_ids stamp (#1854)
        # still matches after a round-trip (load already reads it).
        # getattr: save tolerates duck-typed trials (CLI tests use
        # bare stand-ins), matching the hasattr guards below.
        "trial_id": getattr(trial, "trial_id", None),
        "config": _safe_json_value(trial.config),
        "metrics": _safe_json_value(trial.metrics if hasattr(trial, "metrics") else {}),
        "duration": trial.duration if hasattr(trial, "duration") else 0.0,
        "status": trial.status if hasattr(trial, "status") else "unknown",
        "timestamp": (
            trial.timestamp.isoformat()
            if hasattr(trial, "timestamp") and trial.timestamp
            else None
        ),
        # load_result has always read this key; nothing ever wrote it,
        # so a failed trial's diagnosis was dropped by the round trip
        # while its FAILED status survived. getattr for the same reason
        # as trial_id above.
        "error_message": getattr(trial, "error_message", None),
        "metadata": serialized_metadata,
        # #2047: this format's JSON sub-path wrote neither key, so a
        # reloaded run could not tell a crashed trial from a
        # badly-scoring one. (The pickle sub-path below always kept
        # both, which is why the two disagreed.)
        #
        # Both go through _safe_json_value for the same reason the
        # sibling `config` key above does: _atomic_write_gzip_json
        # calls json.dump with no `default=`, so an un-hardened value
        # raises mid-write and leaves the run with only metadata.json
        # -- destroying a completed optimization instead of merely
        # losing a field. _safe_json_value also routes TrialError
        # through its own to_dict(), which applies the redaction that
        # object already defines for itself.
        "error": _safe_json_value(getattr(trial, "error", None)),
        "score": _safe_json_value(getattr(trial, "score", None)),
    }
    return trial_dict


class PersistenceManager:
    """Manages saving and loading optimization results to/from disk."""

    def __init__(self, base_dir: str | Path = ".traigent") -> None:
        """Initialize persistence manager.

        Args:
            base_dir: Base directory for storing optimization results
        """
        self.base_dir = Path(base_dir).expanduser().resolve()
        mkdir_private(self.base_dir, parents=False)
        # Entries the last ``list_results()`` call could not read (#3026).
        self.last_skipped_results = 0
        self.last_skipped_result_names: list[str] = []

    def _resolve_path(self, path: Path, must_exist: bool = False) -> Path:
        return cast(Path, validate_path(path, self.base_dir, must_exist=must_exist))

    def _atomic_write_json(self, file_path: Path, data: Any) -> None:
        """Write JSON data atomically using temp file + rename pattern.

        This prevents data corruption if the process crashes during write.

        Args:
            file_path: Target file path
            data: Data to serialize as JSON
        """
        validated_path = self._resolve_path(file_path)
        temp_path = validated_path.with_suffix(
            f"{validated_path.suffix}.tmp.{os.getpid()}"
        )
        temp_path = self._resolve_path(temp_path)
        try:
            with open_private(temp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            temp_path.replace(validated_path)  # Atomic rename on POSIX
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def _atomic_write_gzip_json(self, file_path: Path, data: Any) -> None:
        """Write gzipped JSON data atomically.

        Args:
            file_path: Target file path
            data: Data to serialize as JSON
        """
        validated_path = self._resolve_path(file_path)
        temp_path = validated_path.with_suffix(
            f"{validated_path.suffix}.tmp.{os.getpid()}"
        )
        temp_path = self._resolve_path(temp_path)
        try:
            with (
                open_private(temp_path, "wb") as raw,
                gzip.open(raw, "wt") as f,
            ):
                json.dump(data, f, indent=2)
            temp_path.replace(validated_path)  # Atomic rename on POSIX
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def _atomic_write_gzip_pickle(self, file_path: Path, data: Any) -> None:
        """Write gzipped pickle data atomically.

        Args:
            file_path: Target file path
            data: Data to pickle
        """
        validated_path = self._resolve_path(file_path)
        temp_path = validated_path.with_suffix(
            f"{validated_path.suffix}.tmp.{os.getpid()}"
        )
        try:
            with (
                open_private(temp_path, "wb") as raw,
                gzip.open(raw, "wb") as f,
            ):
                pickle.dump(data, f)
            temp_path.replace(validated_path)  # Atomic rename on POSIX
        finally:
            if temp_path.exists():
                temp_path.unlink()

    @contextlib.contextmanager
    def _publish_guard(self) -> Any:
        """Serialise swaps and recovery across threads AND processes.

        The thread lock covers this process; an exclusive ``flock`` on the base
        directory itself (no lock file, so nothing extra is listed) covers other
        processes sharing it.
        """
        with _PUBLISH_LOCK:
            fd = None
            if fcntl is not None:
                try:
                    fd = os.open(self.base_dir, os.O_RDONLY)
                    fcntl.flock(fd, fcntl.LOCK_EX)
                except OSError:
                    if fd is not None:
                        os.close(fd)
                    fd = None
            try:
                yield
            finally:
                if fd is not None:
                    os.close(fd)  # closing releases the flock

    def _recover_displaced(self) -> None:
        """Restore generations displaced by a save that died mid-swap.

        ``_publish_result_dir`` renames the old directory aside before moving
        the new one in. A hard kill between the two leaves the name absent and
        the old generation under
        ``.traigent-staging-old.<name>.<seq>.<pid>.<id>``, where ``<seq>`` is a
        zero-padded, process-monotonic nanosecond stamp. The NEWEST aside copy
        is put back, and older copies are deleted only after that rename
        succeeded. When the name is present, leftover copies are stale and are
        removed. Runs under the publish lock so it cannot restore a copy a
        concurrent in-process save is about to replace.

        Savers and recovery in different processes are serialised by an
        ``flock`` on the base directory (POSIX). Known limit: a reader racing
        an overwrite can still see a mixed generation (readers are not locked).
        """
        with self._publish_guard():
            groups: dict[str, list[tuple[str, Path]]] = {}
            for aside in self.base_dir.glob(f"{_ASIDE_PREFIX}*"):
                parts = aside.name[len(_ASIDE_PREFIX) :].rsplit(".", 3)
                if len(parts) != 4 or not parts[0] or not aside.is_dir():
                    continue
                groups.setdefault(parts[0], []).append((parts[1], aside))
            for name, copies in groups.items():
                copies.sort(key=lambda c: c[0])
                target = self.base_dir / name
                if not target.exists():
                    try:
                        os.replace(copies[-1][1], target)
                    except OSError:
                        logger.warning("Could not restore a displaced saved result")
                        continue
                    copies = copies[:-1]
                for _seq, stale in copies:
                    shutil.rmtree(stale, ignore_errors=True)

    def result_exists(self, name: str) -> bool:
        """Return True if a result named ``name`` is already saved."""
        self._recover_displaced()
        return self._resolve_path(self.base_dir / name).is_dir()

    def save_result(self, result: OptimizationResult, name: str | None = None) -> str:
        """Save optimization result to disk.

        Args:
            result: Optimization result to save
            name: Optional name for the saved result

        Returns:
            Path to saved file
        """
        if name is None:
            # Generate name from metadata or generic name
            timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            func_slug = result.metadata.get("function_slug") or sanitize_identifier(
                str(result.metadata.get("function_name", "optimization"))
            )
            name = f"{func_slug}_{timestamp}"

        # #3257: the result is built in a sibling staging directory (files and
        # integrity manifest together) and only then swapped into place, so a
        # crash mid-save can neither expose a half-written result nor mix old
        # and new generations under one name.
        if name.startswith(_STAGING_PREFIX):
            raise ValueError("Result names must not start with the staging prefix")
        self._recover_displaced()
        result_dir = self._resolve_path(self.base_dir / name)
        stage_dir = self._resolve_path(
            self.base_dir
            / f"{_STAGING_PREFIX}{name}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        )
        stage_dir.mkdir(mode=0o700)  # private while being built
        try:
            self._write_result_files(result, stage_dir)
            self._publish_result_dir(stage_dir, result_dir)
        except BaseException:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise
        return str(result_dir)

    def _publish_result_dir(self, stage_dir: Path, result_dir: Path) -> None:
        """Swap a fully built staging directory into place as ``result_dir``.

        Directory rename-over-existing is not portable (it fails on Windows),
        so an existing generation is renamed aside first and restored if the
        final rename fails.
        """
        with self._publish_guard():
            if result_dir.exists():
                # the new generation must not be more permissive than the one
                # it replaces (e.g. a private 0700 result directory)
                os.chmod(stage_dir, stat.S_IMODE(result_dir.stat().st_mode))
            self._swap_in(stage_dir, result_dir)

    def _swap_in(self, stage_dir: Path, result_dir: Path) -> None:
        if not result_dir.exists():
            os.replace(stage_dir, result_dir)
            return
        aside = self._resolve_path(
            self.base_dir
            / f"{_ASIDE_PREFIX}{result_dir.name}.{_next_seq():020d}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        )
        os.replace(result_dir, aside)
        try:
            os.replace(stage_dir, result_dir)
        except BaseException:
            os.replace(aside, result_dir)
            raise
        shutil.rmtree(aside, ignore_errors=True)

    def _write_result_files(self, result: OptimizationResult, result_dir: Path) -> None:
        """Write every artifact of ``result`` into ``result_dir``."""
        # Save metadata as JSON
        metadata = {
            "function_identifier": result.metadata.get("function_name", "unknown"),
            "function_name": result.metadata.get(
                "function_display_name",
                result.metadata.get("function_name", "unknown"),
            ),
            "algorithm": result.algorithm,
            "objectives": _safe_json_value(result.objectives),
            "configuration_space": _serialize_configuration_space(
                result.metadata.get("configuration_space", {})
            ),
            "best_score": _safe_json_value(result.best_score),
            "best_config": _safe_json_value(result.best_config),
            "preset_selection": _safe_json_value(
                result.preset_selection.to_dict()
                if result.preset_selection is not None
                else None
            ),
            "success_rate": _safe_json_value(result.success_rate),
            "duration": result.duration,
            "convergence_info": _safe_json_value(result.convergence_info),
            "created_at": datetime.now(UTC).isoformat(),
            "total_trials": len(result.trials),
            "successful_trials": len(result.successful_trials),
            # #1854 hardening: the aggregated winner's replicate identity lives
            # in session_summary["winning_trial_ids"]; without persisting it a
            # save->load round-trip silently degrades best_metrics to the
            # full-config-equality fallback (sol post-ship finding).
            "session_summary": _safe_json_value(result.metadata.get("session_summary")),
        }

        # #2031: the 15 curated keys above are the human/CLI-readable summary
        # (list_results sorts on created_at, can_resume matches on
        # function_name + configuration_space), and they are kept exactly as
        # they were. They are NOT a faithful record of the dataclass: they never
        # carried optimization_id, status, source, stop_reason, total_cost,
        # warnings, ... so load_result had nothing to restore them from. The
        # full restorable field set is written alongside them, under its own
        # schema version.
        #
        # This method has always accepted any object shaped like a result — it
        # read ~10 attributes — so a duck-typed one must not start raising here.
        # But "not an OptimizationResult" is not the same as "has nothing worth
        # recording": an object that does carry optimization_id, timestamp and
        # the rest encodes exactly as faithfully as the real dataclass, and
        # falling back to the curated artifact for it would throw away fields
        # this writer is holding. So the encode is attempted for every result and
        # only a genuine encoding failure downgrades the artifact.
        #
        # A real OptimizationResult is not given that escape hatch: it cannot
        # legitimately fail to encode (a dataclass always carries every
        # attribute), so a failure there means a type-violating field value —
        # e.g. `status="bogus"` — and silently writing a lossy artifact for it
        # would hide a caller bug behind a log line.
        try:
            result_fields = encode_result_fields(result)
        except (TypeError, ValueError) as exc:
            if isinstance(result, OptimizationResult):
                raise
            # Required fields (`optimization_id`, `timestamp`) have no declared
            # default to fall back to, and `status` may be an arbitrary string
            # rather than an OptimizationStatus. Rather than fabricate those
            # values or reject the caller, such a result gets exactly the
            # pre-#2031 curated artifact it has always got; load_result reads it
            # back through its `legacy_format="persistence"` branch.
            logger.warning(
                "Saving a %s rather than an OptimizationResult, and it cannot "
                "be encoded as a full result record (%s): writing the pre-#2031 "
                "summary artifact only. Fields such as optimization_id, status, "
                "source and total_cost will not survive load_result.",
                type(result).__name__,
                type(exc).__name__,
            )
        else:
            # Sanitizing is a *separate* failure class from encoding, and it is
            # deliberately not fatal even for a real OptimizationResult. The
            # strict re-raise above is justified by a field whose declared type
            # was violated; this step walks the free-form containers — above
            # all `metadata`, declared `dict[str, Any]`, which the encode now
            # carries in full where the pre-#2031 artifact only ever held a
            # curated four keys of it. Any object a user or plugin put in there
            # is in scope, and `_safe_json_value` calls `to_dict()` on anything
            # that has one, so an arbitrary caller exception can arrive here.
            # Letting it out would lose the whole artifact — the run is simply
            # not persisted — where the pre-#2031 writer wrote the curated one.
            # So this degrades to exactly that artifact, loudly. `Exception`,
            # not `(TypeError, ValueError)`: a third-party `to_dict()` raises
            # whatever it likes, and the point is that none of it destroys the
            # save.
            try:
                encoded_fields = _safe_json_value(result_fields)
            except Exception as exc:  # noqa: BLE001 - see comment above
                logger.warning(
                    "Could not convert the full result record of %s to a "
                    "JSON-safe form (%s), most likely because result.metadata "
                    "holds an object that cannot be serialized: writing the "
                    "pre-#2031 summary artifact only. Fields such as "
                    "optimization_id, status, source and total_cost will not "
                    "survive load_result.",
                    type(result).__name__,
                    type(exc).__name__,
                )
            else:
                metadata[SCHEMA_VERSION_KEY] = RESULT_SCHEMA_VERSION
                metadata["result_fields"] = encoded_fields

        self._atomic_write_json(result_dir / METADATA_FILE, metadata)

        # #2234: this writer ignored TRAIGENT_LOG_EXAMPLE_CONTENT. When the
        # user opted out, drop per-example input/expected/actual content from
        # both trial artifacts below (JSON and pickle), as #2223 did for the
        # sibling writer in config_state_manager.
        omit_example_content = _example_content_opted_out()

        # Save trials as compressed JSON (secure and portable)
        trials_data = []
        for trial in result.trials:
            trial_dict = _serialize_trial_for_persistence(trial, omit_example_content)
            trials_data.append(trial_dict)

        self._atomic_write_gzip_json(result_dir / TRIALS_JSON_FILE, trials_data)

        # #1961: record sha256 digests of the two files load_result trusts.
        write_integrity_manifest(result_dir, list(_INTEGRITY_FILES))

        # Also save as pickle for backward compatibility (will be deprecated)
        # The pickle carries whole trial objects, so redact copies rather than
        # the caller's in-memory result.
        pickled_trials = (
            [_trial_without_example_content(trial) for trial in result.trials]
            if omit_example_content
            else result.trials
        )
        self._atomic_write_gzip_pickle(result_dir / TRIALS_PKL_FILE, pickled_trials)

        # Save successful trials summary as JSON for easy reading
        trials_summary = []
        for trial in result.successful_trials[:50]:  # Limit to first 50 for readability
            trials_summary.append(
                {
                    "config": _safe_json_value(trial.config),
                    "metrics": _safe_json_value(trial.metrics),
                    "duration": trial.duration,
                    "status": trial.status,
                }
            )

        self._atomic_write_json(result_dir / TRIALS_SUMMARY_FILE, trials_summary)

    def _load_trials(self, name: str, result_dir: Path) -> list[TrialResult]:
        """Read the saved trials: JSON first, legacy pickle with a warning."""
        # Load trials using JSON instead of pickle for security
        trials_file = self._resolve_path(result_dir / TRIALS_JSON_FILE)
        pkl_file = self._resolve_path(result_dir / TRIALS_PKL_FILE)

        # Try JSON first (secure), fall back to pickle with warning
        trials: list[TrialResult]
        if trials_file.exists():
            validated_trials_file = self._resolve_path(
                result_dir / TRIALS_JSON_FILE, must_exist=True
            )
            with gzip.open(validated_trials_file, "rt") as f:
                trials_data = json.load(f)
                # Reconstruct TrialResult objects from JSON
                from ..api.types import TrialStatus

                trials = []
                for i, t in enumerate(trials_data):
                    # Rehydrate metadata objects if present
                    raw_metadata = t.get("metadata", {})
                    rehydrated_metadata = _rehydrate_metadata(raw_metadata)

                    trial = TrialResult(
                        trial_id=t.get("trial_id") or f"trial_{i}",
                        config=t["config"],
                        metrics=t.get("metrics", {}),
                        status=TrialStatus(t.get("status", "completed")),
                        duration=t.get("duration", 0.0),
                        timestamp=(
                            datetime.fromisoformat(t["timestamp"])
                            if t.get("timestamp")
                            else datetime.now(UTC)
                        ),
                        error_message=t.get("error_message"),
                        metadata=rehydrated_metadata,
                        # #2047. Absent in every artifact written before this
                        # format started emitting them, which decodes to None —
                        # the same value those trials already had. This
                        # loader's deliberate tolerance for missing keys
                        # (above) is preserved; only a PRESENT-but-corrupt
                        # payload raises.
                        error=decode_trial_error(t.get("error")),
                        score=decode_trial_score(t.get("score")),
                    )
                    trials.append(trial)
        elif pkl_file.exists():
            logger.warning(
                f"Loading legacy pickle file for '{name}' - consider re-saving in JSON format"
            )
            validated_pkl_file = self._resolve_path(
                result_dir / TRIALS_PKL_FILE, must_exist=True
            )
            with gzip.open(validated_pkl_file, "rb") as fp:
                trials = cast(list[TrialResult], RestrictedUnpickler(fp).load())
        else:
            raise ValueError(f"Trials file missing for result '{name}'")
        return trials

    def load_result(self, name: str) -> OptimizationResult:
        """Load optimization result from disk.

        Args:
            name: Name of the saved result

        Returns:
            Loaded optimization result

        Raises:
            FileNotFoundError: If result doesn't exist
            ValueError: If result data is corrupted, fails its sha256
                integrity check, or its best_config lies outside the saved
                configuration space

        Integrity (#1961): ``save_result`` writes ``integrity.sha256.json``
        with digests of ``metadata.json`` and ``trials.json.gz``; they are
        verified here. Results saved before that change have no manifest and
        load with one warning. This detects corruption and casual edits only;
        it is not tamper-proof, because someone who can rewrite the files can
        rewrite the manifest as well.
        """
        self._recover_displaced()
        result_dir = self._resolve_path(self.base_dir / name)

        if not result_dir.exists():
            raise FileNotFoundError(
                f"Optimization result '{name}' not found in {self.base_dir}"
            )

        has_manifest = verify_integrity_manifest(result_dir, list(_INTEGRITY_FILES))
        if not has_manifest:
            logger.warning(
                "Result '%s' has no integrity manifest (saved by an older "
                "version); loading without integrity verification. Re-save it "
                "to add one.",
                name,
            )

        # Load metadata
        metadata_file = self._resolve_path(result_dir / METADATA_FILE)
        if not metadata_file.exists():
            raise ValueError(f"Metadata file missing for result '{name}'")

        with safe_open(metadata_file, self.base_dir, mode="r") as f:
            metadata = json.load(f)

        trials = self._load_trials(name, result_dir)

        # Validate required metadata fields before reconstruction so a
        # truncated / hand-edited / legacy metadata.json surfaces as the
        # documented ValueError ("If result data is corrupted") rather than a
        # bare KeyError that callers catching ValueError would miss (#1962).
        required_keys = (
            "best_config",
            "best_score",
            "duration",
            "convergence_info",
            "objectives",
            "algorithm",
            "created_at",
            "function_name",
            "configuration_space",
        )
        for key in required_keys:
            if key not in metadata:
                raise ValueError(
                    f"Corrupted metadata for result '{name}': missing '{key}'"
                )

        legacy_best = metadata.get("best_config")
        legacy_space = metadata.get("configuration_space")

        # Reconstruct optimization result through the #2031 manifest. The old
        # hand-written constructor named 11 of the dataclass's 27 fields and
        # fabricated three of them (a "loaded_<name>" id, a COMPLETED status,
        # and the save time as the run timestamp).
        result_fields = metadata.get("result_fields")
        # The version is stamped twice — on the envelope and on the payload —
        # and only the payload's copy is decoded below. Checking that they agree
        # is what stops an envelope declaring a version this build cannot read
        # from being decoded anyway at whatever version its payload claims.
        verify_envelope_version(metadata, result_fields, artifact_name=name)
        if isinstance(result_fields, dict):
            # The decoded `metadata` is authoritative and is returned exactly as
            # the run recorded it. The curated keys around it are a *derived*
            # summary written for list_results / can_resume — several of them
            # (function_name, configuration_space) are copies with defaults
            # substituted at save time. Merging them back in would let a
            # `"function_name": "unknown"` or a `"configuration_space": {}`
            # placeholder override the authoritative persisted field, and would
            # break the verbatim metadata round trip pinned by #2026: a result
            # saved with `metadata == {}` would come back non-empty.
            decoded = decode_result(result_fields, trials=trials, artifact_name=name)
            _restore_tuple_ranges(decoded, metadata.get("configuration_space"))
            _check_returned_best_config(name, decoded, metadata, not has_manifest)
            return decoded

        # Pre-#2031 artifact: the curated keys are all there ever was, so the
        # loader rebuilds `metadata` from them (see `_legacy_view`) — there is
        # no authoritative inner record to defer to.
        _check_best_config_in_space(name, legacy_best, legacy_space, True)
        return decode_result(
            metadata,
            trials=trials,
            legacy_format="persistence",
            artifact_name=name,
        )

    def _read_listing_metadata(self, result_dir: Path) -> dict[str, Any] | None:
        """Curated listing entry for one result directory, None without metadata.

        Raises:
            ValueError: if the metadata is not a readable JSON object.
            OSError: if the metadata file cannot be read.
        """
        metadata_file = self._resolve_path(result_dir / METADATA_FILE)
        if not metadata_file.exists():
            return None
        with safe_open(metadata_file, self.base_dir, mode="r") as f:
            metadata: Any = json.load(f)
        # #3131: valid JSON of the wrong type is as unreadable as invalid JSON.
        if not isinstance(metadata, dict):
            raise ValueError("metadata is not a JSON object")
        # #2666: surface the run outcome for the CLI list
        # from the full field set; absent on legacy results
        # (never guessed), so renderers show "unknown".
        fields = metadata.pop("result_fields", None)
        if isinstance(fields, dict) and isinstance(fields.get("status"), str):
            metadata["status"] = fields["status"]
        # … and the version stamp that describes it: it says
        # nothing about the curated summary keys, and a renderer
        # that dumps every key of a listing entry would show it
        # as if it were one of the result's own values.
        metadata.pop(SCHEMA_VERSION_KEY, None)
        metadata["name"] = result_dir.name
        return metadata

    def list_results(self) -> list[dict[str, Any]]:
        """List all saved optimization results.

        Returns:
            List of result metadata dictionaries (the curated summary keys; the
            full #2031 ``result_fields`` payload and its schema-version stamp
            are dropped — they are for ``load_result``, and a listing must not
            carry a second copy of every result's metadata, metrics and
            best_config).

        A result whose metadata cannot be read is skipped with a WARNING, counted
        in ``last_skipped_results`` and named (its directory, never its contents)
        in ``last_skipped_result_names``.
        """
        self._recover_displaced()
        results = []
        skipped: list[str] = []

        for result_dir in self.base_dir.iterdir():
            if result_dir.is_dir() and not result_dir.name.startswith(_STAGING_PREFIX):
                # ValueError covers JSONDecodeError, UnicodeDecodeError and
                # metadata that is not an object; OSError covers a vanished or
                # unreadable file (#3131). PathTraversalError stays loud.
                try:
                    metadata = self._read_listing_metadata(result_dir)
                except (ValueError, OSError) as exc:
                    skipped.append(result_dir.name)
                    logger.warning(
                        "Skipping an unreadable optimization result",
                        extra={
                            "result_name": result_dir.name,
                            "error": type(exc).__name__,
                        },
                    )
                    continue
                if metadata is not None:
                    results.append(metadata)

        self.last_skipped_results = len(skipped)
        self.last_skipped_result_names = sorted(skipped)
        # Sort by creation time, newest first
        results.sort(key=result_created_at, reverse=True)
        return results

    def delete_result(self, name: str) -> bool:
        """Delete a saved optimization result.

        Args:
            name: Name of the result to delete

        Returns:
            True if deleted successfully, False if not found
        """
        # Only a single plain name (on this platform) is accepted: separators,
        # '.', '..' and absolute names are rejected before any path is built,
        # so no intermediate component can alias another result.
        if name in {"", ".", ".."} or Path(name).name != name:
            raise PathTraversalError("Result name must be a single plain name")
        result_dir = self._resolve_path(self.base_dir / name)
        entry = self.base_dir / name
        if entry.is_symlink() or (
            hasattr(entry, "is_junction") and entry.is_junction()
        ):
            # An alias would make this delete a different result.
            raise PathTraversalError(
                "Result name must not be a symbolic link or junction"
            )

        if not result_dir.exists():
            return False

        # Delete all files in the directory
        for file_path in result_dir.rglob("*"):
            if file_path.is_file():
                file_path.unlink()

        # Remove the directory
        result_dir.rmdir()
        return True

    def get_result_hash(self, result: OptimizationResult) -> str:
        """Generate hash for optimization result to detect duplicates.

        Args:
            result: Optimization result

        Returns:
            SHA256 hash of result key properties
        """
        function_name = getattr(result, "function_name", None)
        if not function_name:
            metadata = result.metadata or {}
            function_name = metadata.get("function_name") or metadata.get(
                "function_identifier", "unknown"
            )

        configuration_space = getattr(result, "configuration_space", None)
        if not configuration_space:
            configuration_space = (result.metadata or {}).get("configuration_space", {})

        if isinstance(configuration_space, dict):
            configuration_space_repr = dict(sorted(configuration_space.items()))
        else:
            configuration_space_repr = configuration_space

        # Create deterministic representation
        key_data = {
            "function_name": function_name,
            "algorithm": result.algorithm,
            "objectives": sorted(result.objectives),
            "configuration_space": configuration_space_repr,
            "trial_count": len(result.trials),
        }

        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()[:12]


class ResumableOptimization:
    """Enables resuming optimization from saved state."""

    def __init__(self, persistence_manager: PersistenceManager) -> None:
        """Initialize resumable optimization.

        Args:
            persistence_manager: Persistence manager instance
        """
        self.persistence_manager = persistence_manager

    def save_checkpoint(self, result: OptimizationResult, checkpoint_name: str) -> str:
        """Save optimization checkpoint.

        Args:
            result: Current optimization result
            checkpoint_name: Name for the checkpoint

        Returns:
            Path to saved checkpoint
        """
        return self.persistence_manager.save_result(
            result, f"checkpoint_{checkpoint_name}"
        )

    def load_checkpoint(self, checkpoint_name: str) -> OptimizationResult:
        """Load optimization checkpoint.

        Args:
            checkpoint_name: Name of the checkpoint

        Returns:
            Loaded optimization result
        """
        checkpoint_key = f"checkpoint_{checkpoint_name}"
        return self.persistence_manager.load_result(checkpoint_key)

    def can_resume(
        self, function_name: str, configuration_space: dict[str, Any]
    ) -> str | None:
        """Check if optimization can be resumed.

        Args:
            function_name: Name of the function being optimized
            configuration_space: Configuration space

        Returns:
            Name of resumable checkpoint, or None if not found
        """
        results = self.persistence_manager.list_results()

        for result_info in results:
            if (
                result_info["function_name"] == function_name
                and result_info["configuration_space"] == configuration_space
                and result_info["name"].startswith("checkpoint_")
            ):
                return cast(str | None, result_info["name"])

        return None
