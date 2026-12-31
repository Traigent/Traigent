"""Metadata construction helpers for trial and session results."""

# Traceability: CONC-Layer-Core CONC-Quality-Maintainability FUNC-ORCH-LIFECYCLE REQ-ORCH-003 SYNC-OptimizationFlow

import copy
import json
from collections.abc import Mapping
from typing import Any, cast

from traigent._version import get_version
from traigent.api.types import OptimizationResult, TrialResult, TrialStatus
from traigent.config.types import ExecutionMode, TraigentConfig
from traigent.utils.example_id import (
    SDK_MINTED_EXAMPLE_ID,
    TRIAL_ROW_INDICES_ATTR,
    compute_dataset_hash,
    resolve_wire_example_id,
)
from traigent.utils.example_manifest import (
    MAX_MANIFEST_ENTRIES,
    SPLIT_TEST,
    STATUS_FAILED,
    STATUS_MEASURED,
    STATUS_NOT_RUN,
    TRIAL_OWED_ROWS_ATTR,
    closed_example_manifest,
)
from traigent.utils.logging import get_logger
from traigent.utils.outcome_signals import (
    EXAMPLE_DIGEST_KEY,
    OUTPUT_DIGEST_KEY,
    SIGNAL_KEY_ID_KEY,
    VERIFIED_MATCH_KEY,
    _example_field,
    build_example_signals,
)
from traigent.utils.response_timing import reported_response_time_ms
from traigent.utils.validation import MEASURE_KEY_PATTERN
from traigent.utils.wire_text import (
    filter_summary_stats_metadata,
    filter_surrogate_evaluator,
)

logger = get_logger(__name__)

# Producer-side cap on the per-example ``measures[]`` array submitted to the
# backend on ``POST /sessions/{id}/results``. The backend enforces
# ``MAX_EXAMPLES_PER_RUN = 1000`` and, on overflow, rejects the WHOLE submission
# (returning an empty list) -- which silently loses ALL of a trial's measures.
# We mirror that cap here so the SDK never emits a payload the server rejects
# wholesale: keep the first ``MAX_EXAMPLES_PER_RUN`` measures and WARN loudly
# about what was dropped, rather than losing everything. Keep in sync with the
# backend ``MAX_EXAMPLES_PER_RUN`` and ``configuration_run_schema`` maxItems.
MAX_EXAMPLES_PER_RUN = 1000

# Byte budget for the ``measures[]`` array. The backend also caps the whole
# results request body at 1 MiB (1_048_576 bytes) and answers 413, which the
# SDK treats as permanent (the run falls back to local-only). With many metrics
# per example, 1000 items alone can exceed that, so measures get a budget that
# leaves headroom for the rest of the body (metrics, metadata, summary stats).
MAX_MEASURES_BYTES = 900_000


def _cap_measures_bytes(
    measures: list[dict[str, Any]], execution_mode: str
) -> list[dict[str, Any]]:
    """Keep the longest prefix of ``measures`` whose JSON fits the byte budget.

    Truncation is loud (WARNING) and never silent. A measure that cannot be
    serialized is counted as over budget, so unknown input is dropped rather
    than shipped unmeasured.
    """
    total = 2  # the enclosing "[]"
    kept = 0
    for measure in measures:
        try:
            size = len(
                json.dumps(measure, separators=(",", ":"), default=str).encode("utf-8")
            )
        except (TypeError, ValueError):
            break
        size += 1  # separating comma
        if total + size > MAX_MEASURES_BYTES:
            break
        total += size
        kept += 1

    if kept == len(measures):
        return measures

    logger.warning(
        "Per-example measures (%s) exceed the backend request-size budget of "
        "%s bytes for %s mode; truncating to the first %s and dropping %s. The "
        "backend rejects oversized submissions permanently, so the run would "
        "otherwise stop tracking after this trial. Fewer metrics or examples "
        "keep all of them.",
        len(measures),
        MAX_MEASURES_BYTES,
        execution_mode,
        kept,
        len(measures) - kept,
    )
    return measures[:kept]


def _cap_measures(
    measures: list[dict[str, Any]], execution_mode: str
) -> list[dict[str, Any]]:
    """Cap per-example measures to the backend limit with a loud warning.

    The backend rejects the entire submission when ``measures`` exceeds
    :data:`MAX_EXAMPLES_PER_RUN`, so an uncapped array would lose ALL measures
    for the trial. Truncate to the limit (keeping the first
    ``MAX_EXAMPLES_PER_RUN`` entries) and surface the truncation via a WARNING
    so the data loss is never silent.

    Args:
        measures: Per-example measure dicts (may exceed the backend cap).
        execution_mode: Execution mode label, for the warning message.

    Returns:
        The measures list, truncated to at most ``MAX_EXAMPLES_PER_RUN`` items.
    """
    measures = _cap_measures_bytes(measures, execution_mode)
    if len(measures) <= MAX_EXAMPLES_PER_RUN:
        return measures

    dropped = len(measures) - MAX_EXAMPLES_PER_RUN
    logger.warning(
        "Per-example measures (%s) exceed the backend cap of %s for %s mode; "
        "truncating to the first %s and dropping %s. The backend rejects the "
        "whole submission above this cap, so the trial would otherwise lose "
        "ALL measures. Set max_examples<=%s to control which examples are "
        "kept.",
        len(measures),
        MAX_EXAMPLES_PER_RUN,
        execution_mode,
        MAX_EXAMPLES_PER_RUN,
        dropped,
        MAX_EXAMPLES_PER_RUN,
    )
    return measures[:MAX_EXAMPLES_PER_RUN]


def _validate_example_id(measure: dict[str, Any], example_index: int) -> None:
    """Validate example_id field in measure dict."""
    if "example_id" not in measure:
        raise ValueError(
            f"Example {example_index}: Missing required 'example_id' field"
        )
    if not isinstance(measure["example_id"], str):
        raise ValueError(
            f"Example {example_index}: 'example_id' must be string, "
            f"got {type(measure['example_id']).__name__}"
        )


def _validate_metrics_field(measure: dict[str, Any], example_index: int) -> dict:
    """Validate metrics field exists and is a dict. Returns metrics dict."""
    if "metrics" not in measure:
        raise ValueError(f"Example {example_index}: Missing required 'metrics' field")
    if not isinstance(measure["metrics"], dict):
        raise ValueError(
            f"Example {example_index}: 'metrics' must be dict, "
            f"got {type(measure['metrics']).__name__}"
        )
    if not measure["metrics"]:
        raise ValueError(f"Example {example_index}: 'metrics' must not be empty")
    return measure["metrics"]


def _validate_metric_entry(key: str, value: Any, example_index: int) -> None:
    """Validate a single metric key-value pair."""
    if not MEASURE_KEY_PATTERN.fullmatch(key):
        error = ValueError(
            "Invalid metric key: metric names may contain only ASCII letters, digits "
            "and underscores and may not start with a digit, for example exact_match"
        )
        error.add_note(f"Example {example_index}")
        raise error
    if value is not None and not isinstance(value, (int, float)):
        raise ValueError(
            f"Example {example_index}: Metric '{key}' has invalid type "
            f"{type(value).__name__}, must be int, float, or None"
        )


def _validate_measure_dict(measure: dict[str, Any], example_index: int) -> None:
    """Validate measure against nested MeasuresDict format from TraigentSchema.

    Expected nested format:
        {
            "example_id": "ex_a3f4b2c8_0",
            "metrics": {"score": 0.85, "cost": 0.05, ...}
        }

    Constraints:
    1. Must have "example_id" (string) at top level
    2. Must have "metrics" (dict) at top level
    3. metrics keys must be valid Python identifiers (^[a-zA-Z_][a-zA-Z0-9_]*$)
    4. metrics values must be numeric (int, float) or None
    5. Max 50 keys in metrics

    Args:
        measure: Measure dict to validate (nested format)
        example_index: Index of the example (for error messages)

    Raises:
        ValueError: If validation fails
    """
    _validate_example_id(measure, example_index)
    metrics = _validate_metrics_field(measure, example_index)

    if len(metrics) > 50:
        raise ValueError(
            f"Example {example_index}: metrics has {len(metrics)} keys, "
            f"exceeds limit of 50"
        )

    for key, value in metrics.items():
        _validate_metric_entry(key, value, example_index)


def _get_session_summary(result: OptimizationResult) -> dict[str, Any] | None:
    """Extract session_summary dict from result metadata if available."""
    if not hasattr(result, "metadata") or not result.metadata:
        return None
    if "session_summary" not in result.metadata:
        return None
    session_sum = result.metadata["session_summary"]
    return session_sum if isinstance(session_sum, dict) else None


def _merge_metrics_with_prefix(
    session_metrics: dict[str, Any], result_metrics: dict[str, Any]
) -> None:
    """Merge result metrics into session metrics with 'run_' prefix."""
    for key, value in result_metrics.items():
        if not isinstance(value, (int, float)):
            continue
        prefixed_key = key if key.startswith("run_") else f"run_{key}"
        session_metrics[prefixed_key] = value


def merge_run_metrics_into_session_summary(result: OptimizationResult) -> None:
    """Merge optimization result metrics into session summary.

    Ensures session_summary includes aggregated metrics from the optimization run.
    This mutates result.metadata["session_summary"]["metrics"] in place.

    Args:
        result: OptimizationResult with metadata containing session_summary

    Side Effects:
        Mutates result.metadata["session_summary"]["metrics"] if present
    """
    try:
        session_sum = _get_session_summary(result)
        if session_sum is None:
            return

        session_metrics = session_sum.get("metrics", {})
        if not isinstance(session_metrics, dict):
            session_metrics = {}

        if isinstance(result.metrics, dict):
            _merge_metrics_with_prefix(session_metrics, result.metrics)

        session_sum["metrics"] = session_metrics
        result.metadata["session_summary"] = session_sum
    except (KeyError, TypeError, ValueError) as exc:
        logger.debug(
            "Failed to merge run metrics into session_summary: %s",
            exc,
        )


def _add_summary_stats(
    trial_metadata: dict[str, Any],
    trial_result: TrialResult,
    mode_enum: ExecutionMode,
) -> None:
    """Add summary stats to trial metadata for non-cloud modes."""
    summary_stats_available = (
        hasattr(trial_result, "summary_stats") and trial_result.summary_stats  # type: ignore[attr-defined]
    )
    if not summary_stats_available:
        return

    enhanced_summary_stats = copy.deepcopy(trial_result.summary_stats)  # type: ignore[attr-defined]
    # Closed key allowlist (#2241): free-form metadata never reaches the wire.
    enhanced_summary_stats["metadata"] = filter_summary_stats_metadata(
        enhanced_summary_stats.get("metadata") or {}
    )
    enhanced_summary_stats["metadata"]["aggregation_level"] = "trial"
    enhanced_summary_stats["metadata"]["sdk_version"] = get_version()
    trial_metadata["summary_stats"] = enhanced_summary_stats
    logger.debug(
        "Adding summary_stats for %s mode with aggregation_level=trial",
        mode_enum.value,
    )


def _add_measures_to_metadata(
    trial_metadata: dict[str, Any],
    example_results: list[Any] | None,
    primary_objective: str,
    dataset_name: str,
    privacy_on: bool,
    mode_enum: ExecutionMode,
    execution_mode: str,
) -> None:
    """Add measures to metadata based on privacy settings."""
    if not example_results:
        trial_metadata.pop("measures", None)
        return

    if not privacy_on:
        measures = _cap_measures(
            _build_measures_full(example_results, primary_objective, dataset_name),
            execution_mode,
        )
        if measures:
            trial_metadata["measures"] = measures
            logger.debug(
                "Collected %s per-example MeasureResults for %s mode",
                len(measures),
                execution_mode,
            )
            _log_measures_debug(measures)
        else:
            trial_metadata.pop("measures", None)
    else:
        measures = _cap_measures(
            _build_measures_privacy(example_results, primary_objective, dataset_name),
            execution_mode,
        )
        if measures:
            trial_metadata["measures"] = measures
            logger.debug(
                "Using sanitized MeasureResults for privacy mode: %s examples",
                len(measures),
            )
        else:
            trial_metadata.pop("measures", None)


def _log_measures_debug(measures: list[dict[str, Any]]) -> None:
    """Log measures content for debugging."""
    if not measures:
        return
    logger.debug("First measure content: %s", measures[0])
    try:
        logger.debug("All measures: %s", json.dumps(measures, indent=2))
    except (TypeError, ValueError):
        pass


def _add_aggregation_summary(
    trial_metadata: dict[str, Any],
    primary_objective: str,
    metrics: dict[str, Any] | None,
) -> None:
    """Add aggregation summary to summary_stats."""
    try:
        if "summary_stats" not in trial_metadata:
            return
        trial_aggregation_summary = {
            "primary_objective": primary_objective,
            "metrics": copy.deepcopy(metrics or {}),
            "sanitized": True,
        }
        summary_metadata = trial_metadata["summary_stats"].setdefault("metadata", {})
        summary_metadata["aggregation_summary"] = trial_aggregation_summary
    except (KeyError, TypeError, ValueError) as exc:
        logger.debug("Failed to add aggregation summary (trial): %s", exc)


def _metadata_string_sequence(metadata: dict[str, Any], key: str) -> tuple[str, ...]:
    value = metadata.get(key)
    if not isinstance(value, (list, tuple, set)):
        return ()
    return tuple(str(item) for item in value if item)


def _observation_comparability(trial_metadata: dict[str, Any]) -> dict[str, Any]:
    payload = trial_metadata.get("comparability")
    n = 0
    if isinstance(payload, dict):
        for key in ("n", "examples_with_primary_metric", "total_examples"):
            try:
                n = int(payload.get(key, 0))
            except (TypeError, ValueError):
                n = 0
            if n:
                break
    return {"scope": "trial", "n": max(0, n)}


def _add_tvar_observation(
    trial_metadata: dict[str, Any],
    trial_result: TrialResult,
    primary_objective: str,
    session_id: str | None,
) -> dict[str, Any]:
    effective_session_id = session_id or trial_metadata.get("session_id")
    if not effective_session_id:
        return trial_metadata

    try:
        source_metadata = getattr(trial_result, "metadata", {}) or {}
        if not isinstance(source_metadata, dict):
            source_metadata = {}
        from traigent.tuned_variables.observation import (
            build_tvar_observation,
            merge_tvar_observation_metadata,
        )

        observation = build_tvar_observation(
            session_id=str(effective_session_id),
            trial_id=str(trial_result.trial_id),
            config=getattr(trial_result, "config", {}) or {},
            metrics=trial_result.metrics or {},
            primary_metric=primary_objective,
            comparability=_observation_comparability(trial_metadata),
            catalog_entry_ids=_metadata_string_sequence(
                source_metadata, "catalog_entry_ids"
            ),
            agent_type=source_metadata.get("agent_type"),
            config_space_id=source_metadata.get("config_space_id"),
            effectuation_events=source_metadata.get("effectuation_events"),
        )
        return cast(
            dict[str, Any],
            merge_tvar_observation_metadata(trial_metadata, observation),
        )
    except Exception as exc:
        logger.debug(
            "Skipping TVAR observation metadata for trial %s: %s",
            getattr(trial_result, "trial_id", "<unknown>"),
            exc,
        )
        return trial_metadata


def build_backend_metadata(
    trial_result: TrialResult,
    primary_objective: str,
    traigent_config: TraigentConfig,
    dataset_name: str = "dataset",
    content_scores: dict[str, dict[int, float]] | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Build metadata dictionary for backend trial submission.

    Constructs comprehensive metadata payload including:
    - Basic trial info (duration, timestamp, execution mode)
    - Summary statistics (if available and not in cloud mode)
    - Per-example measures (respecting privacy settings)
    - Stable example IDs (format: ex_{hash}_{index})
    - Additional metrics beyond primary objective

    Args:
        trial_result: Completed trial result
        primary_objective: Primary optimization objective name
        traigent_config: Global configuration for execution mode and privacy
        dataset_name: Name of the dataset (used for stable example ID generation)
        content_scores: Deprecated and ignored. Content analytics are uploaded
            once per run via the dedicated feature-upload path.
        session_id: Optional backend session identifier for TVAR observation emission.

    Returns:
        Metadata dict ready for backend submission
    """
    _ = content_scores

    trial_metadata: dict[str, Any] = {
        "duration": trial_result.duration,
        "trial_id": trial_result.trial_id,
    }

    if not traigent_config.minimal_logging:
        trial_metadata["timestamp"] = trial_result.timestamp.isoformat()
        trial_metadata["all_metrics"] = _numeric_metrics_only(
            trial_result.metrics, where="metadata.all_metrics"
        )

    mode_enum = traigent_config.execution_mode_enum
    _add_summary_stats(trial_metadata, trial_result, mode_enum)

    comparability_payload = trial_result.metadata.get("comparability")
    if isinstance(comparability_payload, dict):
        trial_metadata["comparability"] = copy.deepcopy(comparability_payload)

    # Carry the surrogate (pre-screen) evaluator descriptor explicitly. This
    # metadata dict is rebuilt from scratch for submission, so without an explicit
    # copy the descriptor set on ``TrialResult.metadata`` by the trial lifecycle
    # would never reach the backend (feature dead on the wire). Only lands when a
    # surrogate is configured, so the no-surrogate payload stays byte-identical.
    surrogate_descriptor = trial_result.metadata.get("surrogate_evaluator")
    if isinstance(surrogate_descriptor, dict):
        trial_metadata["surrogate_evaluator"] = filter_surrogate_evaluator(
            surrogate_descriptor
        )

    privacy_on = getattr(traigent_config, "privacy_enabled", False)
    example_results = trial_result.metadata.get("example_results")

    # Content identity v1 (TraigentSchema docs/identity/content-identity-v1.md):
    # dataset/evaluated roots + members, the candidate agent build manifest and
    # observed provider versions, carried in the configuration-run ``metadata``
    # extension point until the Backend's run identity binding (milestone M3)
    # gives them a typed home. Digests, revisions, version strings and
    # project-relative file names only -- no content. Withheld entirely in
    # privacy mode: member lists, dataset sizes and project file names are
    # disclosures a privacy-mode run has not agreed to (spec section 14).
    content_identity = trial_result.metadata.get("content_identity")
    if isinstance(content_identity, dict) and not privacy_on:
        trial_metadata["content_identity"] = copy.deepcopy(content_identity)

    _add_measures_to_metadata(
        trial_metadata,
        example_results,
        primary_objective,
        dataset_name,
        privacy_on,
        mode_enum,
        cast(str, traigent_config.execution_mode),
    )

    # Add additional metrics (excluding primary objective). Same numeric-only
    # filter as ``all_metrics``: these flattened copies are the second way a
    # string metric reached the wire around the ``measures`` guard.
    if trial_result.metrics:
        flattened = _numeric_metrics_only(
            trial_result.metrics, where="trial metadata (flattened metric)"
        )
        for metric_key, metric_value in flattened.items():
            if metric_key != primary_objective:
                trial_metadata[metric_key] = metric_value

    _add_aggregation_summary(
        trial_metadata,
        primary_objective,
        _numeric_metrics_only(
            trial_result.metrics, where="summary_stats.metadata.aggregation_summary"
        ),
    )

    # Remove example_results in privacy mode
    if privacy_on and "example_results" in trial_metadata:
        trial_metadata.pop("example_results", None)

    return _add_tvar_observation(
        trial_metadata,
        trial_result,
        primary_objective,
        session_id,
    )


def _extract_score_from_metrics(
    eval_metrics: dict[str, Any], primary_objective: str
) -> float | None:
    """Extract score from evaluation metrics using priority order."""
    for candidate in (primary_objective, "score", "accuracy"):
        if candidate and candidate in eval_metrics:
            value = eval_metrics[candidate]
            if value is not None:
                return float(value)
    return None


_SIGNAL_KEYS = (
    EXAMPLE_DIGEST_KEY,
    OUTPUT_DIGEST_KEY,
    VERIFIED_MATCH_KEY,
    SIGNAL_KEY_ID_KEY,
)


def _example_signals(example_result: Any) -> dict[str, Any]:
    """The signal sibling keys for one example result.

    Trial-result construction (``trial_result_factory``) computes these from the
    raw ``ExampleResult`` *before* ``to_dict()``/redaction and attaches them onto
    the redacted dict payload, so example identity does not depend on redaction
    rewriting the content. When the payload already carries them, reuse those
    values rather than recomputing from (possibly redacted) fields. Falls back to
    computing here for callers that hand the measure builders an
    ``ExampleResult`` (or other non-mapping object) directly, bypassing
    ``trial_result_factory``.
    """
    if isinstance(example_result, Mapping):
        existing = {
            key: example_result[key] for key in _SIGNAL_KEYS if key in example_result
        }
        if EXAMPLE_DIGEST_KEY in existing:
            return existing
    return build_example_signals(example_result)


def _calculate_fallback_score(example_result: Any) -> float | None:
    """Calculate fallback score from expected vs actual output."""
    expected = _example_field(example_result, "expected_output")
    actual = _example_field(example_result, "actual_output")
    if expected is not None and actual is not None:
        return 1.0 if actual == expected else 0.0
    return None


def _add_execution_time_metrics(
    metrics_dict: dict[str, Any], example_result: Any
) -> None:
    """Add explicit and legacy timing metrics for compatibility.

    ``execution_time`` on example results is tracked internally in seconds. Its
    canonical optimization payload key is ``execution_time_ms``. The legacy
    ``response_time`` seconds key remains for one compatibility window.
    """
    execution_time = _example_field(example_result, "execution_time")
    reported_ms = reported_response_time_ms(example_result)
    if reported_ms is not None:
        metrics_dict["response_time_ms"] = reported_ms
    if execution_time is None or not isinstance(execution_time, (int, float)):
        return

    execution_time_seconds = float(execution_time)
    metrics_dict.setdefault("execution_time_ms", execution_time_seconds * 1000.0)
    metrics_dict["response_time"] = (
        execution_time_seconds if reported_ms is None else reported_ms / 1000.0
    )


def _is_measure_metric_value(value: Any) -> bool:
    """Return True for MeasuresDict metric values accepted by the SDK."""
    return value is None or (
        isinstance(value, (int, float)) and not isinstance(value, bool)
    )


def _numeric_metrics_only(
    metrics: Mapping[str, Any] | None, *, where: str
) -> dict[str, Any]:
    """Drop non-numeric trial metrics before they can reach the backend.

    ``MeasuresDict`` enforces the numeric-only metric contract on the
    ``measures`` array, but the trial metadata carried three unguarded copies of
    the same ``TrialResult.metrics`` dict -- ``metadata.all_metrics``, the
    flattened per-metric keys, and ``summary_stats.metadata.aggregation_summary``
    -- so an evaluator returning ``{"rationale": "<model's explanation>"}``
    shipped that text to the Traigent backend even though the primary guard
    rejects it. Metrics are numeric by contract precisely so that no text
    content ever leaves the machine, so a non-numeric value is dropped here (the
    primary guard has already raised for the metrics dict itself) and the drop
    is warned about by key, never silently sent.

    ``bool`` is excluded for parity with the wire contract, matching
    :func:`_is_measure_metric_value`.
    """
    if not metrics:
        return {}

    kept: dict[str, Any] = {}
    for key, value in metrics.items():
        if _is_measure_metric_value(value):
            kept[key] = copy.deepcopy(value)
            continue
        logger.warning(
            "Dropping non-numeric metric %r (%s) from %s: metrics are sent to "
            "the Traigent backend and are numeric-only by contract, so no text "
            "content ever leaves this machine. Return numbers only from "
            "evaluators and keep rationale/explanation text local.",
            key,
            type(value).__name__,
            where,
        )
    return kept


#: Re-exported from :mod:`traigent.utils.example_id` (shared with the example
#: content map so both sides key examples identically).
_SDK_MINTED_EXAMPLE_ID = SDK_MINTED_EXAMPLE_ID


def _resolve_measure_example_id(
    example_result: Any, idx: int, dataset_hash: str
) -> str:
    """Return an example id the SDK minted itself -- never the customer's.

    A dataset row id is CONTENT. Customers key rows by the question text, a
    support-ticket subject, a patient or account number; #1563 made the wire
    ``measures[].example_id`` prefer whatever string the row carried
    (``example_id`` / ``dataset_example_id`` / ``input_id``, then nested
    metadata ids), so those strings crossed to the Traigent backend verbatim on
    every online trial. Nothing derived from the customer's dataset may ride in
    an id field, so this resolver no longer reads one.

    The only value accepted from ``example_result`` is the SDK's own
    ``example_<idx>`` mint FOR THIS EXACT INDEX: its whole information content
    is the index, which the position in ``measures[]`` already carries, so zero
    customer bits cross. Keeping it (rather than switching every run to
    ``ex_<hash>_<idx>``) leaves the default wire byte-identical and preserves
    comparability with every example id already stored backend-side.

    Anything else -- a customer-authored id, an unrecognised shape, an index
    that does not line up -- falls back to the opaque, dataset-stable
    ``ex_<hash>_<idx>`` from :mod:`traigent.utils.example_id`. That id is
    deterministic from the dataset name and the row index, so a customer can
    recompute it locally to join backend insights back to their rows; their own
    id is untouched on ``ExampleResult`` and in the on-disk trial logs.
    """
    return resolve_wire_example_id(
        _example_field(example_result, "example_id"), dataset_hash, idx
    )


def _build_single_measure_full(
    example_result: Any,
    idx: int,
    dataset_hash: str,
    primary_objective: str,
) -> dict[str, Any] | None:
    """Build a single full measure for non-privacy mode."""
    example_id = _resolve_measure_example_id(example_result, idx, dataset_hash)
    metrics_dict: dict[str, Any] = {}
    eval_metrics = _example_field(example_result, "metrics") or {}

    if eval_metrics:
        logger.debug("Example %s metrics: %s", idx, eval_metrics)
        # Add all scalar metrics (numeric only per MeasuresDict constraints)
        for metric_key, metric_value in eval_metrics.items():
            if _is_measure_metric_value(metric_value):
                metrics_dict[metric_key] = metric_value

    # Extract or calculate score
    example_score = _extract_score_from_metrics(eval_metrics, primary_objective)
    if example_score is None:
        example_score = _calculate_fallback_score(example_result)
    if example_score is not None:
        metrics_dict["score"] = float(example_score)

    _add_execution_time_metrics(metrics_dict, example_result)

    if not metrics_dict:
        logger.debug("Skipping measure %s because it has no numeric metrics", idx)
        return None

    measure_result = {
        "example_id": example_id,
        "metrics": metrics_dict,
        **_example_signals(example_result),
    }
    _validate_measure_dict(measure_result, idx)
    logger.debug("Measure %s being sent: %s", idx, measure_result)
    return measure_result


def _build_measures_full(
    example_results: list[Any],
    primary_objective: str,
    dataset_name: str = "dataset",
) -> list[dict[str, Any]]:
    """Build full per-example measures with stable IDs (non-privacy mode).

    Returns nested format where example_id is at top level and all numeric
    metrics are in a 'metrics' sub-object:
        {
            "example_id": "ex_a3f4b2c8_0",
            "metrics": {"score": 0.85, "cost": 0.05, ...}
        }

    Args:
        example_results: List of example evaluation results
        primary_objective: Primary optimization objective name
        dataset_name: Name of the dataset (for stable example ID generation)
    Returns:
        List of nested measure dicts with example_id and metrics sub-object

    Raises:
        ValueError: If measures violate MeasuresDict constraints
    """
    dataset_hash = compute_dataset_hash(dataset_name)
    measures: list[dict[str, Any]] = []
    for idx, example_result in enumerate(example_results):
        measure = _build_single_measure_full(
            example_result, idx, dataset_hash, primary_objective
        )
        if measure is not None:
            measures.append(measure)
    return measures


_PRIVACY_TOKEN_KEYS = ("input_tokens", "output_tokens", "total_tokens")
_PRIVACY_COST_KEYS = ("input_cost", "output_cost", "total_cost")


def _add_privacy_safe_metrics(
    metrics_dict: dict[str, Any], eval_metrics: dict[str, Any]
) -> None:
    """Add token and cost metrics which are privacy-safe."""
    for token_key in _PRIVACY_TOKEN_KEYS:
        if token_key in eval_metrics and _is_measure_metric_value(
            eval_metrics[token_key]
        ):
            metrics_dict[token_key] = eval_metrics[token_key]
    for cost_key in _PRIVACY_COST_KEYS:
        if cost_key in eval_metrics and _is_measure_metric_value(
            eval_metrics[cost_key]
        ):
            metrics_dict[cost_key] = eval_metrics[cost_key]


def _build_single_measure_privacy(
    example_result: Any,
    idx: int,
    dataset_hash: str,
    primary_objective: str,
) -> dict[str, Any] | None:
    """Build a single sanitized measure for privacy mode."""
    example_id = _resolve_measure_example_id(example_result, idx, dataset_hash)
    metrics_dict: dict[str, Any] = {}
    eval_metrics = _example_field(example_result, "metrics") or {}

    # Extract or calculate score
    example_score = _extract_score_from_metrics(eval_metrics, primary_objective)
    if example_score is None:
        example_score = _calculate_fallback_score(example_result)
    if example_score is not None:
        metrics_dict["score"] = float(example_score)

    _add_execution_time_metrics(metrics_dict, example_result)

    # Add privacy-safe token and cost metrics
    if eval_metrics:
        _add_privacy_safe_metrics(metrics_dict, eval_metrics)

    # The surrogate (pre-screen) score is a content-free numeric — it carries no
    # output/expected content — so it is privacy-safe and rides alongside the
    # score in privacy mode, feeding the backend's per-evaluator score tensor.
    surrogate_value = eval_metrics.get("surrogate_score")
    if _is_measure_metric_value(surrogate_value):
        metrics_dict["surrogate_score"] = surrogate_value

    if not metrics_dict:
        logger.debug(
            "Skipping sanitized measure %s because it has no numeric metrics", idx
        )
        return None

    # NOT widened with the digest/match signals that `_build_single_measure_full`
    # carries: the privacy-mode per-example ``measures`` array they would ride
    # in never reaches the backend. `_log_trial_to_backend`
    # (backend_session_manager.py:2325-2333) returns early -- before any
    # submission -- whenever `privacy_enabled` is set, and the privacy path's
    # own remote-tracking route, `submit_summary_stats`
    # (trial_operations.py:1162-1182), sends only `metrics`/`summary_stats`,
    # never a `measures` key. Content-free or not, adding fields here has no
    # destination and is pure downside (payload size, validation surface).
    measure_result = {
        "example_id": example_id,
        "metrics": metrics_dict,
    }
    _validate_measure_dict(measure_result, idx)
    return measure_result


def _build_measures_privacy(
    example_results: list[Any],
    primary_objective: str,
    dataset_name: str = "dataset",
) -> list[dict[str, Any]]:
    """Build sanitized per-example measures with stable IDs (privacy mode).

    Returns nested format where example_id is at top level and privacy-safe
    metrics are in a 'metrics' sub-object:
        {
            "example_id": "ex_a3f4b2c8_0",
            "metrics": {"score": 0.85, "response_time_ms": 1200.0, ...}
        }

    Only includes in metrics:
    - Score, explicit response_time_ms, execution_time_ms, legacy response_time,
      tokens, and cost metrics

    Args:
        example_results: List of example evaluation results
        primary_objective: Primary optimization objective name
        dataset_name: Name of the dataset (for stable example ID generation)
    Returns:
        List of nested sanitized measure dicts

    Raises:
        ValueError: If measures violate MeasuresDict constraints
    """
    dataset_hash = compute_dataset_hash(dataset_name)
    measures: list[dict[str, Any]] = []
    for idx, example_result in enumerate(example_results):
        measure = _build_single_measure_privacy(
            example_result, idx, dataset_hash, primary_objective
        )
        if measure is not None:
            measures.append(measure)
    return measures


def build_example_manifest(
    trial_result: TrialResult,
    primary_objective: str,
    traigent_config: TraigentConfig,
    dataset_name: str = "dataset",
) -> dict[str, Any] | None:
    """Report which dataset rows the trial owed and what happened to each.

    Kept apart from ``measures``: it changes no metric. Returns ``None`` when no
    row can be named for certain, and never raises, so a problem here cannot
    cost a trial its results.
    """
    try:
        return _example_manifest(
            trial_result,
            primary_objective,
            bool(getattr(traigent_config, "privacy_enabled", False)),
            dataset_name,
        )
    except Exception as exc:
        # The class name only: the message could quote dataset content.
        logger.debug(
            "No row report for this trial (%s)", type(exc).__name__
        )  # no-echo-ok: exception class name only
        return None


def _attempted(trial_result: TrialResult) -> bool:
    """Whether the trial counted any example, even one it returned no result for."""
    return bool((trial_result.metadata or {}).get("examples_attempted"))


def _example_manifest(
    trial_result: TrialResult,
    primary_objective: str,
    privacy_on: bool,
    dataset_name: str,
) -> dict[str, Any] | None:
    owed_record = getattr(trial_result, TRIAL_OWED_ROWS_ATTR, None)
    positions = getattr(trial_result, TRIAL_ROW_INDICES_ATTR, None)
    results = (trial_result.metadata or {}).get("example_results")
    if owed_record is None:
        return None
    # A row with no result was not run only if the trial is known to have stopped.
    stopped = trial_result.status == TrialStatus.PRUNED or bool(
        (trial_result.metadata or {}).get("sample_budget_exhausted")
    )
    if stopped and not results and not _attempted(trial_result):
        positions, results = [], []
    # Without a row stamp on every result, which row is which is unknown.
    elif not positions or not isinstance(results, list):
        return None
    owed, row_count, split = owed_record
    if split == SPLIT_TEST:
        return None
    if len(positions) != len(results) or len(set(owed)) != len(owed):
        return None
    if any(position >= len(owed) for position in positions):
        return None

    build_measure = (
        _build_single_measure_privacy if privacy_on else _build_single_measure_full
    )
    dataset_hash = compute_dataset_hash(dataset_name)
    reported: dict[int, tuple[str, str | None]] = {}
    # ``index`` is the result's place in the list, which is what the measure ids
    # are made from; ``position`` is its row within the rows the trial was given.
    for index, (position, result) in enumerate(zip(positions, results, strict=True)):
        succeeded = (
            _example_field(result, "success") is not False
            and _example_field(result, "error_message") is None
        )
        measure = build_measure(result, index, dataset_hash, primary_objective)
        reported[owed[position]] = (
            STATUS_MEASURED if succeeded else STATUS_FAILED,
            measure["example_id"] if measure is not None else None,
        )

    entries: list[dict[str, Any]] = []
    complete = len(owed) <= MAX_MANIFEST_ENTRIES
    for row in owed:
        if len(entries) >= MAX_MANIFEST_ENTRIES:
            break
        if row in reported:
            status, example_id = reported[row]
        elif stopped:
            status, example_id = STATUS_NOT_RUN, None
        else:
            complete = False
            continue
        entries.append({"row": row, "status": status, "example_id": example_id})

    return closed_example_manifest(
        {
            "dataset_row_count": row_count,
            "split": split,
            "complete": complete,
            "entries": entries,
        }
    )
