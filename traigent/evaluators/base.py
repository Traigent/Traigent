"""Base classes for evaluation strategies."""

# Traceability: CONC-Layer-Core CONC-Quality-Reliability CONC-Quality-Maintainability FUNC-EVAL-METRICS REQ-EVAL-005 SYNC-OptimizationFlow

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import math
import os
import re
import secrets
import stat
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable, Iterator
from collections.abc import Mapping
from collections.abc import Mapping as CollectionsMapping
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from traigent.api.types import ExampleResult
from traigent.core.exception_handler import (
    function_call_failure_text,
    is_provider_api_key_failure,
    preserve_error_text,
)
from traigent.evaluators.dataset_registry import (
    DatasetRegistryEntry,
    resolve_dataset_reference,
)
from traigent.evaluators.metrics_tracker import (
    USER_METRIC_KEY_PATTERN,
    aggregate_user_custom_metrics,
    enforce_user_metric_ceiling,
    extract_llm_metrics,
    is_reserved_metric_key,
)
from traigent.identity.examples import result_identity_fields
from traigent.security.redaction import (
    redact_mapping_for_log,
    redact_sensitive_text,
)
from traigent.utils.env_config import is_truthy
from traigent.utils.error_handler import APIKeyError
from traigent.utils.error_handler import TraigentError as FriendlyTraigentError
from traigent.utils.example_id import stamp_row_index
from traigent.utils.exceptions import ConfigurationError, EvaluationError
from traigent.utils.exceptions import TraigentError as CoreTraigentError
from traigent.utils.exceptions import TrialPrunedError, ValidationError
from traigent.utils.function_identity import is_coroutine_callable
from traigent.utils.langchain_interceptor import (
    capture_owner,
    get_captured_response_by_key,
    mark_capture_incomplete,
)
from traigent.utils.logging import get_logger
from traigent.utils.metric_name_tokens import metric_name_tokens
from traigent.utils.removed_params import reject_removed_mock_parameters
from traigent.utils.response_model import resolve_pricing_model
from traigent.utils.response_timing import row_response_time_ms
from traigent.utils.trial_costs import (
    is_cost_unmeasured,
    known_spend_lower_bound,
    trial_cost_unknown,
)

if TYPE_CHECKING:
    from traigent.core.execution_budget import ExecutionBudget
    from traigent.core.sample_budget import SampleBudgetLease

_JSON_SUFFIX = ".json"

# Tracing utilities are imported lazily to avoid circular imports
# The actual import happens in _get_tracing_functions()
_tracing_functions_cache: dict[str, Any] | None = None


def _get_tracing_functions() -> tuple[Any, Any, bool]:
    """Lazily import tracing functions to avoid circular imports.

    Returns:
        Tuple of (example_evaluation_span, record_example_result, is_available)
    """
    global _tracing_functions_cache
    if _tracing_functions_cache is not None:
        return (
            _tracing_functions_cache.get("example_evaluation_span"),
            _tracing_functions_cache.get("record_example_result"),
            _tracing_functions_cache.get("available", False),
        )

    try:
        from traigent.core.tracing import example_evaluation_span as ees
        from traigent.core.tracing import record_example_result as rer

        _tracing_functions_cache = {
            "example_evaluation_span": ees,
            "record_example_result": rer,
            "available": True,
        }
        return ees, rer, True
    except Exception:
        _tracing_functions_cache = {"available": False}
        return None, None, False


# Legacy compatibility - these will be None, use _get_tracing_functions() instead
TRACING_AVAILABLE = False  # Will be checked dynamically
example_evaluation_span = None  # type: ignore
record_example_result = None  # type: ignore

logger = get_logger(__name__)

#: Error-message prefix recorded for an example that exceeded the per-example
#: limit (``example_timeout``). Such an example is recorded as a failed row
#: (quality 0.0, cost unknown), not as a ``None`` score.
EXAMPLE_TIMEOUT_ERROR_PREFIX = "Function call timed out after"

#: Error-message prefix for an example that was never run because every
#: evaluator worker lane is still held by timed-out (stuck) sync workers.  The
#: example did not fail on its own merits; a known stuck worker caused it, so it
#: is counted with the timeouts rather than as a generic failure (#2951).
EXAMPLE_LANE_UNAVAILABLE_ERROR_PREFIX = "Sync evaluator worker lane unavailable"

_TIMEOUT_CAUSED_ERROR_PREFIXES = (
    EXAMPLE_TIMEOUT_ERROR_PREFIX,
    EXAMPLE_LANE_UNAVAILABLE_ERROR_PREFIX,
)


class _SyncLane:
    """One admitted sync worker lane; released at most once (#2951)."""

    __slots__ = ("released", "retired", "timed_out")

    def __init__(self) -> None:
        self.released = False
        self.retired = False
        self.timed_out = False


# Row-metadata key listing custom metrics left unmeasured for that example
# (Traigent#2950). Optional: rows from older checkpoints do not carry it.
UNMEASURED_CUSTOM_KEYS_METADATA = "unmeasured_custom_keys"


def _stored_unmeasured_keys_metadata(stored: Mapping[str, Any]) -> dict[str, Any]:
    marker = (stored.get("metadata") or {}).get(UNMEASURED_CUSTOM_KEYS_METADATA)
    if isinstance(marker, (list, tuple)):
        return {
            UNMEASURED_CUSTOM_KEYS_METADATA: [k for k in marker if isinstance(k, str)]
        }
    return {}


_QUANTILE_NAME_TOKENS = {
    "p50": 0.50,
    "p90": 0.90,
    "p95": 0.95,
    "p99": 0.99,
    "max": 1.0,
}


def quantile_for_metric_name(metric_name: str) -> float | None:
    """Return the quantile a metric name asks for, or ``None`` for the mean.

    Only whole name tokens count (``p95_latency``, ``latency-p99``,
    ``max_latency``); a substring such as the ``95`` in ``step95_score`` does
    not select a percentile. ``max`` maps to the 1.0 quantile.
    """
    for token in metric_name_tokens(metric_name):
        if token in _QUANTILE_NAME_TOKENS:
            return _QUANTILE_NAME_TOKENS[token]
    return None


def count_timed_out_examples(example_results: Any) -> int:
    """Count example results whose error records a timeout-caused failure.

    That includes examples skipped because timed-out workers still hold every
    lane (:data:`EXAMPLE_LANE_UNAVAILABLE_ERROR_PREFIX`).
    """
    if not isinstance(example_results, list):
        return 0
    return sum(
        1
        for result in example_results
        if isinstance(getattr(result, "error_message", None), str)
        and result.error_message.startswith(_TIMEOUT_CAUSED_ERROR_PREFIXES)
    )


# Cost keys are measurements, not scores: a row that failed or did not report
# one has an UNKNOWN cost. Imputing 0.0 for it makes a trial look cheaper than
# it was and can let it win a cost objective (issue #2404).
MEASURED_ONLY_METRICS = frozenset({"cost", "input_cost", "output_cost", "total_cost"})

# Per-example metric that backs an SDK-measured objective whose trial-level name
# differs (trial ``cost`` <- per-example ``total_cost``). Single source for the
# aggregator and for primary-objective coverage (Traigent#3217). ``latency`` is
# deliberately absent: the trial score is the mean wall-clock ``execution_time``
# of the example results, not a per-example metric (see _compute_latency).
OBJECTIVE_SOURCE_METRICS: dict[str, tuple[str, ...]] = {
    "cost": ("total_cost",),
}


def failed_row_metrics(metric_names: Iterable[str]) -> dict[str, float]:
    """Metrics for a failed example: 0.0 quality, no fabricated cost."""
    return {name: 0.0 for name in metric_names if name not in MEASURED_ONLY_METRICS}


def _measured_value(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def aggregate_measured_metric(metric: str, all_metrics: list[dict[str, Any]]) -> float:
    """Mean of a cost metric over the rows that actually measured it.

    With partial coverage the mean of the measured rows is the estimate and a
    warning names the coverage. It does not raise: a failed trial has no cost,
    and under strict cost accounting the run-level spend check would then abort
    the whole run over one failed example. No coverage at all keeps the
    historical 0.0 and is left to the run-level no-usage handling.
    """
    measured = [
        number
        for row in all_metrics
        if row and (number := _measured_value(row.get(metric))) is not None
    ]
    if not measured:
        return 0.0
    if len(measured) < len(all_metrics):
        message = (
            f"'{metric}' was measured for only {len(measured)} of "
            f"{len(all_metrics)} examples; failed or unpriced examples have an "
            "unknown cost, so this trial's cost is a partial estimate"
        )
        logger.warning("%s.", message)
    return sum(measured) / len(measured)


class _TaskBoundaryInterrupt:
    """Carries a KeyboardInterrupt/SystemExit back across an asyncio Task boundary.

    Never returned to callers: the async and sync execution helpers unwrap it
    and re-raise the original exception in their own frame. It exists only so
    the exception travels as a *value* through an asyncio Future/Task instead
    of as a raise that CPython would re-throw out of the event loop. Not a
    dataclass or a NamedTuple, so it cannot be confused with any legitimate
    agent return value.
    """

    __slots__ = ("exc",)

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


class _SampleLeaseCleanupBoundary:
    """Coordinate cancellation cleanup with an optional running sync worker.

    A task that is cancelled while a synchronous user function is running in a
    thread must return immediately, but its admission cannot be refunded until
    that thread has stopped producing side effects.  The boundary is notified
    from both sides and performs cleanup exactly once after both cancellation
    and worker completion have been observed.
    """

    __slots__ = (
        "_sample_lease",
        "_execution_budget_lease",
        "_lock",
        "_worker_pending",
        "_worker_settled",
        "_cancelled",
        "_cleaned",
    )

    def __init__(
        self,
        sample_lease: SampleBudgetLease | None,
        execution_budget_lease: SampleBudgetLease | None,
    ) -> None:
        self._sample_lease = sample_lease
        self._execution_budget_lease = execution_budget_lease
        self._lock = threading.Lock()
        self._worker_pending = False
        self._worker_settled = False
        self._cancelled = False
        self._cleaned = False

    def worker_started(self) -> None:
        """Mark the point at which cancellation must wait for the worker."""
        with self._lock:
            self._worker_pending = True

    def worker_done(self) -> None:
        """Release the deferred cleanup boundary after the worker settles."""
        with self._lock:
            self._worker_pending = False
            self._worker_settled = True
            should_cleanup = self._cancelled and not self._cleaned
            if should_cleanup:
                self._cleaned = True
        if should_cleanup:
            BaseEvaluator._cleanup_sample_lease_on_cancel(
                self._sample_lease, self._execution_budget_lease
            )

    def cancel(self) -> None:
        """Request cleanup, deferring it only while a worker is live."""
        with self._lock:
            self._cancelled = True
            should_cleanup = not self._worker_pending and not self._cleaned
            if should_cleanup:
                self._cleaned = True
        if should_cleanup:
            BaseEvaluator._cleanup_sample_lease_on_cancel(
                self._sample_lease, self._execution_budget_lease
            )


#: A leading zero immediately followed by another digit: "007", "0012",
#: "-007". That shape is an identifier written with fixed width, never a
#: numeric label, so a string-string pair where either side looks like this is
#: compared literally rather than numerically. See ``_accuracy_values_match``.
_ZERO_PADDED_NUMERIC_RE = re.compile(r"^[+-]?0\d")

_ACCURACY_REL_TOL = 1e-9
_ACCURACY_ABS_TOL = 1e-12


def _coerce_json_container(
    actual: str, stripped: str, expected: Any
) -> tuple[Any, bool]:
    # A model that answers with a JSON string against a structured
    # (dict/list) expected value otherwise scores 0.0 in every trial,
    # across every config -- a config-independent ceiling (Traigent#1772).
    try:
        parsed = json.loads(stripped)
    except (ValueError, TypeError):
        return actual, False
    if isinstance(expected, dict) and isinstance(parsed, dict):
        return parsed, True
    if isinstance(expected, (list, tuple)) and isinstance(parsed, list):
        return parsed, True
    return actual, False


def _coerce_string_to_expected_type(actual: str, expected: Any) -> tuple[Any, bool]:
    """Coerce string outputs for scalar (and JSON-container) typed expected values."""
    stripped = actual.strip()
    if isinstance(expected, bool):
        lowered = stripped.lower()
        if lowered in {"true", "false"}:
            return lowered == "true", True
        return actual, False

    if isinstance(expected, (int, float)):
        # Same identifier guard as the string-string path (Traigent#1772): a
        # zero-padded string ("007") is an identifier, not the number 7. Also
        # refuse what float() tolerates but a numeric label never is: digit
        # separators ("1_000") and non-ASCII digits.
        if (
            _ZERO_PADDED_NUMERIC_RE.match(stripped)
            or not stripped.isascii()
            or "_" in stripped
        ):
            return actual, False
        try:
            return float(stripped), True
        except ValueError:
            return actual, False

    if isinstance(expected, (dict, list, tuple)):
        return _coerce_json_container(actual, stripped, expected)

    return actual, False


def _typed_accuracy_equality(actual: Any, expected: Any) -> bool:
    """Return direct equality, treating bool as distinct from plain numerics.

    Python's ``bool`` is an ``int`` subclass, so ``True == 1`` and ``False == 0``.
    For typed exact-match accuracy that conflation silently scores a numeric
    output as a boolean match (and vice versa). When exactly one side is a bool
    and the other is a non-bool number, the values do not match.
    """
    if isinstance(actual, bool) != isinstance(expected, bool):
        if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
            return False
    return cast(bool, actual == expected)


# Per-trial tally of exact-match string coercions (Traigent#2513, #2499).
# Inside a scope, coercions are counted and summarised once at WARNING with
# no content; outside a scope each coercion is reported on its own. Per-example
# detail is DEBUG and never includes output or expected content.
_COERCION_TALLY: ContextVar[dict[str, int] | None] = ContextVar(
    "traigent_accuracy_coercion_tally", default=None
)

# Resume support (#1697, #2541): completed example results of a partially-run
# prior trial. Bound by the orchestrator for the duration of a resumed run;
# ``None`` everywhere else, so every other evaluation is byte-identical.
_RESUME_PREFILL: ContextVar[Any | None] = ContextVar(
    "traigent_resume_prefill", default=None
)


# Per-row wall seconds of the non-detailed lane, which keeps no example rows.
# A context variable because evaluators are shared across concurrent trials.
_ROW_WALL_SECONDS: ContextVar[dict[int, float] | None] = ContextVar(
    "traigent_row_wall_seconds", default=None
)


@contextmanager
def row_wall_time_scope() -> Iterator[None]:
    """Collect each row's wall time for one evaluation."""
    token = _ROW_WALL_SECONDS.set({})
    try:
        yield
    finally:
        _ROW_WALL_SECONDS.reset(token)


def row_wall_seconds(index: int) -> float | None:
    """Wall seconds recorded for one row of the current evaluation."""
    return (_ROW_WALL_SECONDS.get() or {}).get(index)


def _record_row_wall_time(index: int, seconds: float) -> None:
    recorded = _ROW_WALL_SECONDS.get()
    if recorded is not None:
        recorded[index] = seconds


def bind_resume_prefill(prefill: Any) -> Any:
    """Bind a resume prefill for this context; returns the reset token."""
    return _RESUME_PREFILL.set(prefill)


def reset_resume_prefill(token: Any) -> None:
    """Undo :func:`bind_resume_prefill`."""
    _RESUME_PREFILL.reset(token)


def _report_coercion(kind: str, source_len: int) -> None:
    logger.debug(
        "Coercing string output (length %d) to %s for exact-match accuracy comparison",
        source_len,
        kind,
    )
    tally = _COERCION_TALLY.get()
    if tally is None:
        logger.warning(
            "Coercing string output to %s for exact-match accuracy comparison",
            kind,
        )
        return
    tally[kind] = tally.get(kind, 0) + 1


@contextmanager
def coercion_log_scope() -> Iterator[None]:
    """Summarise string coercions once for the enclosed trial (no content)."""
    if _COERCION_TALLY.get() is not None:
        yield
        return
    tally: dict[str, int] = {}
    token = _COERCION_TALLY.set(tally)
    try:
        yield
    finally:
        _COERCION_TALLY.reset(token)
        for kind, count in sorted(tally.items()):
            logger.warning(
                "Coercing string output to %s for exact-match accuracy "
                "comparison (%d examples this trial)",
                kind,
                count,
            )


def _string_pair_matches(actual: str, expected: str) -> bool:
    """Exact-match semantics for two strings, incl. numeric-string pairs."""
    if actual.strip().lower() == expected.strip().lower():
        return True
    # Numeric string-string pairs (e.g. the common JSONL habit of storing
    # numeric gold labels as strings) get zero coercion otherwise: the
    # existing coercion only fires when the EXPECTED side is typed
    # (Traigent#1772).
    #
    # But NOT when either side is zero-padded. A leading zero followed by
    # another digit is how identifiers are written -- zip codes, order
    # numbers, SKUs, phone extensions -- and never how a numeric label is.
    # Without this, "007" scores as a correct answer to "7": a false
    # positive in accuracy, which is the value the optimizer argmaxes, so
    # it would rank a config that returns the wrong identifier first.
    # Formatting differences that are NOT identifier-shaped still coerce:
    # "1.0"/"1", ".5"/"0.5", "1e5"/"100000".
    if _ZERO_PADDED_NUMERIC_RE.match(actual.strip()) or (
        _ZERO_PADDED_NUMERIC_RE.match(expected.strip())
    ):
        return False
    try:
        actual_num = float(actual.strip())
        expected_num = float(expected.strip())
    except ValueError:
        return False
    _report_coercion("numeric", len(actual))
    return math.isclose(
        actual_num,
        expected_num,
        rel_tol=_ACCURACY_REL_TOL,
        abs_tol=_ACCURACY_ABS_TOL,
    )


def _float_pair_matches(actual: Any, expected: Any) -> bool:
    """Tolerant comparison when either side is a float (bools excluded upstream)."""
    try:
        return math.isclose(
            float(actual),
            float(expected),
            rel_tol=_ACCURACY_REL_TOL,
            abs_tol=_ACCURACY_ABS_TOL,
        )
    except (TypeError, ValueError):
        return _typed_accuracy_equality(actual, expected)


def _dict_values_match(actual: dict[Any, Any], expected: dict[Any, Any]) -> bool:
    """Same keys and element-wise accuracy match on every value."""
    if set(actual.keys()) != set(expected.keys()):
        return False
    return all(_accuracy_values_match(actual[key], expected[key]) for key in expected)


def _sequence_values_match(
    actual: list[Any] | tuple[Any, ...], expected: list[Any] | tuple[Any, ...]
) -> bool:
    """Same length and element-wise accuracy match."""
    if len(actual) != len(expected):
        return False
    return all(
        _accuracy_values_match(a, e) for a, e in zip(actual, expected, strict=True)
    )


def _accuracy_values_match(actual: Any, expected: Any) -> bool:
    """Return whether two accuracy values match under SDK exact-match semantics."""
    original_actual = actual
    if isinstance(actual, str) and not isinstance(expected, str):
        actual, coerced = _coerce_string_to_expected_type(actual, expected)
        if coerced:
            _report_coercion(type(expected).__name__, len(original_actual))
        elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
            # A refused coercion (zero-padded identifier, digit separators,
            # non-ASCII digits) must not fall through to the float-tolerant
            # comparison below, which would re-parse the string via float().
            return False

    # Container elements get zero normalization otherwise: recurse the same
    # scalar rules element-wise (list/tuple) or value-wise (dict), keyed on
    # the (possibly just-JSON-coerced) expected shape (Traigent#1772).
    if isinstance(expected, dict) and isinstance(actual, dict):
        return _dict_values_match(actual, expected)

    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        return _sequence_values_match(actual, expected)

    if isinstance(actual, str) and isinstance(expected, str):
        return _string_pair_matches(actual, expected)

    if (
        (isinstance(actual, float) or isinstance(expected, float))
        and not isinstance(actual, bool)
        and not isinstance(expected, bool)
    ):
        return _float_pair_matches(actual, expected)

    return _typed_accuracy_equality(actual, expected)


_TRAIGENT_META_KEY = "__traigent_meta__"


def _unwrap_usage_envelope(output: Any) -> Any:
    """Return the value the agent passed to ``with_usage()``.

    Only a mapping carrying both the reserved ``__traigent_meta__`` key and a
    ``text`` entry is a wrapper. Everything else, including a plain
    ``{"text": ...}`` answer, is returned as-is. Call it once per value: the
    agent's own value may itself look like a wrapper (Traigent#2870).
    """
    if (
        isinstance(output, CollectionsMapping)
        and _TRAIGENT_META_KEY in output
        and "text" in output
    ):
        return output["text"]
    return output


def _normalize_output_for_accuracy_comparison(
    raw_output: Any, expected: Any = None
) -> Any:
    """Unwrap ``raw_output`` the same way the fully-processed detailed path
    already does, before it reaches an accuracy comparator (issue #1771).

    Two independent output-wrapping shapes can reach an accuracy comparator
    un-unwrapped on the non-detailed and live-progress paths, even though the
    fully-processed detailed per-example path (``_process_single_output`` /
    ``_evaluate_single_detailed``) already unwraps them before scoring:

    * the strict ``(output, metrics)`` 2-tuple contract
      (:meth:`BaseEvaluator._unpack_user_metrics`) -- element ``[0]`` is the
      real output, element ``[1]`` is per-example user metrics;
    * a ``{"text": ...}`` dict wrapper.

    Comparing the raw wrapper against a scalar ``expected_output`` always
    mismatches (a tuple or dict is never ``==`` a string), so a genuinely
    correct example silently scores as wrong. Applying this at every
    accuracy-comparison site (the registry ``_compute_accuracy``,
    ``_build_progress_accuracy_metrics``, and
    ``LocalEvaluator._compute_accuracy_aggregated``) keeps them from drifting
    out of sync with the per-example path again.

    **This is not idempotent, and must not be applied unconditionally.** An
    earlier version of this docstring claimed that unpacking an already-
    unpacked value is a no-op. It is not: a user output that is ITSELF a
    ``(value, dict)`` 2-tuple matches the unpack contract, so a second unpack
    splits it again. On the detailed path, where ``_unpack_user_metrics`` has
    already run at ``_evaluate_single_detailed``, that turned a correct answer
    into a wrong one -- measured, aggregate accuracy 1.0 -> 0.0. ``local.py``
    records the same hazard at its own carrier check. Callers therefore go
    through :func:`_accuracy_matches_after_unwrap`, which only reaches here
    when the direct comparison has already failed.

    The dict branch carries two narrowings, each from a measured defect:

    * it requires a ``text`` key. ``{"a": 1}.get("text")`` is ``None``, so an
      unconditional ``.get`` turned every non-wrapper dict output into ``None``
      before the comparison -- a correct structured answer scoring wrong.
    * it does not fire when ``expected`` is itself a mapping. Composed with the
      container and JSON-string coercion in #1772, a structured answer carrying
      BOTH a ``text`` field and real data had its real data discarded and its
      ``text`` re-parsed: measured, ``{"text": '{"id":"7"}', "id": "007"}``
      scored as a correct answer to ``{"id": "7"}``, with the wrong ``id``
      thrown away. Neither change produces that alone.

    The second rule is the general one: a mapping expected value is compared AS
    a mapping. Pulling one field out of the actual and comparing that against a
    whole structure is never the right question, whatever the field is called.
    Keying on the expected shape also keeps the real SDK response wrapper
    working -- ``{"text": ..., "raw_response": ...}`` against a string expected
    value is a wrapper, and `tests/unit/evaluators/test_litellm_integration.py`
    pins exactly that -- which a "text must be the only key" rule would have
    broken.
    """
    output, _ = BaseEvaluator._unpack_user_metrics(raw_output)
    if not isinstance(output, CollectionsMapping) or "text" not in output:
        return output
    # ``with_usage()`` marks its wrapper with the reserved ``__traigent_meta__``
    # key and carries the real output, of any type, under ``text``
    # (Traigent#2522). That marker makes it a wrapper whatever the expected
    # shape, so a structured answer wrapped by ``with_usage()`` is compared as
    # itself against a structured gold value (Traigent#2523).
    if _TRAIGENT_META_KEY in output:
        return _unwrap_usage_envelope(output)
    if not isinstance(expected, CollectionsMapping):
        return output["text"]
    return output


def _accuracy_value_for_example(actual: Any, expected: Any) -> float | None:
    """Per-example built-in accuracy, using the same comparison as the aggregate.

    The per-example paths used to unwrap every dict as a ``{"text": ...}``
    wrapper before comparing, so a correct structured answer such as
    ``{"category": "billing", "urgency": "high"}`` against the same structured
    gold became ``None`` (tracker path) or ``0.0`` (detailed path), while the
    aggregate -- which goes through :func:`_accuracy_matches_after_unwrap` --
    scored it 1.0 (Traigent#2523). Routing every site through one comparator
    keeps per-example evidence and the aggregate from disagreeing.

    Returns ``None`` when there is no gold value or no output to compare.
    """
    if expected is None or actual is None:
        return None
    return 1.0 if _accuracy_matches_after_unwrap(actual, expected) else 0.0


def _accuracy_matches_after_unwrap(actual: Any, expected: Any) -> bool:
    """Compare, and retry once against the unwrapped output (issue #1771).

    The direct comparison runs FIRST. Only if it fails is the output unwrapped
    and compared again, so this can turn a mismatch into a match but never the
    reverse -- which is the whole content of #1771 (a correct answer inside a
    wrapper scoring as wrong) without the regression that unwrapping
    unconditionally introduced on the already-unwrapped detailed path.

    Ordering matters rather than being a micro-optimization: it is what makes
    the transformation safe to apply at a call site without first knowing
    whether that site's output arrived wrapped.
    """
    if _accuracy_values_match(actual, expected):
        return True
    unwrapped = _normalize_output_for_accuracy_comparison(actual, expected)
    if unwrapped is actual or unwrapped == actual:
        return False
    return _accuracy_values_match(unwrapped, expected)


try:  # pragma: no cover - import guard for optional dependency
    from traigent.metrics.ragas_metrics import (
        POPULAR_RAGAS_METRICS,
        RAGAS_AVAILABLE,
        RagasConfig,
        RagasConfigurationError,
        RagasCoverageError,
        compute_ragas_metrics,
        layer_over_global_defaults,
        ragas_coverage_keys,
    )
except ImportError:  # pragma: no cover - executed only when module missing
    POPULAR_RAGAS_METRICS = ()
    RAGAS_AVAILABLE = False

    @dataclass(slots=True)
    class _FallbackRagasConfig:
        column_map: Mapping[str, str] | None = None
        llm: Any | None = None
        embeddings: Any | None = None
        min_scored_share: float | None = None

    RagasConfig = _FallbackRagasConfig  # type: ignore[misc, assignment]
    RagasConfigurationError = RuntimeError  # type: ignore[misc, assignment]
    RagasCoverageError = RuntimeError  # type: ignore[misc, assignment]
    compute_ragas_metrics = None  # type: ignore[assignment]

    def layer_over_global_defaults(config: Any) -> Any:  # type: ignore[misc]
        return config

    def ragas_coverage_keys(metric_name: str) -> tuple[str, str]:  # type: ignore[misc]
        return f"ragas_{metric_name}_rows_scored", f"ragas_{metric_name}_rows_total"


DATASET_ROOT_ENV = "TRAIGENT_DATASET_ROOT"


def _get_dataset_root() -> Path:
    """Return the trusted root directory for evaluation datasets."""

    env_value = os.getenv(DATASET_ROOT_ENV)
    if env_value:
        candidate = Path(env_value).expanduser()
        try:
            return candidate.resolve(strict=True)
        except FileNotFoundError as exc:  # pragma: no cover - defensive guard
            raise ValidationError(
                f"Configured dataset root does not exist: {candidate}"
            ) from exc
    return Path.cwd().resolve()


def _dataset_root_description(dataset_root: Path) -> str:
    """Describe how the dataset root was determined, for diagnostic messages."""

    env_value = os.getenv(DATASET_ROOT_ENV)
    if env_value:
        return f"{DATASET_ROOT_ENV}={env_value!r} (resolved to {dataset_root})"
    return (
        f"the current working directory ({dataset_root}); {DATASET_ROOT_ENV} is not set"
    )


def _dataset_not_found_message(
    *,
    source: str,
    resolved_reference: str,
    is_absolute_path: bool,
    dataset_root: Path,
    candidate: Path,
) -> str:
    """Build a self-explanatory not-found message naming the resolution rule.

    A bare ``f"Dataset file not found: {source}"`` gives no way to tell a
    relative path was joined against the wrong root (e.g. a
    ``TRAIGENT_DATASET_ROOT`` subdirectory doubling up with an already
    root-relative ``eval_dataset`` value). Spelling out the rule and the exact
    candidate path tried makes the mangled-path case self-diagnosing instead
    of a mysterious file-not-found.
    """

    if is_absolute_path:
        rule = "it is an absolute path, used as-is (no dataset root prepended)"
    else:
        rule = (
            "it is relative, so it was resolved against the dataset root "
            f"({_dataset_root_description(dataset_root)})"
        )
    lookup_note = (
        f" Dataset registry entry {source!r} resolved to path {resolved_reference!r}."
        if resolved_reference != source
        else ""
    )
    return (
        f"Dataset file not found: {source!r}.{lookup_note} Resolution rule: "
        f"{rule}. Tried: {candidate}"
    )


def _resolve_relative_to_cwd(
    *,
    path_obj: Path,
    dataset_root: Path,
) -> Path | None:
    """Resolve a relative dataset path against the cwd, staying inside the root.

    Fallback for the doubled-path case: when ``TRAIGENT_DATASET_ROOT`` points at
    a subdirectory and the caller passes the natural cwd-relative spelling that
    already names that subdirectory, joining it onto the root doubles the
    segment (``runs/runs/eval.jsonl``) and misses a file that is plainly there.

    Returns the fully resolved path only when the cwd-relative spelling both
    exists and is still contained by ``dataset_root``; otherwise ``None``, so
    the caller keeps raising its dataset-root diagnostic. Containment is checked
    on the symlink-resolved path, so this can never widen what may be read
    beyond the trusted root.

    This helper is strictly additive and must never raise: it is only ever
    reached after the dataset-root candidate already failed, and the caller owns
    the resulting diagnostic. ``resolve(strict=True)`` walks the *cwd* tree,
    which the caller did not choose, so it can fail for reasons beyond ENOENT -
    ENOTDIR when a path component is a file, EACCES when a component is
    unreadable, ELOOP on a symlink cycle. Every such failure means "the
    cwd-relative spelling is unusable", which is exactly ``None``; letting one
    escape would turn a structured ``ValidationError`` into a raw ``OSError``
    and break the callers that only catch ``ValidationError`` (the MCP
    ``validate_dataset`` tool and ``traigent validate``).
    """

    try:
        resolved = (Path.cwd() / path_obj).resolve(strict=True)
    except OSError:
        # FileNotFoundError (ENOENT) plus every other resolution failure in the
        # cwd tree: ENOTDIR, EACCES, ELOOP, ENAMETOOLONG.
        return None
    except RuntimeError:  # pragma: no cover - legacy symlink-loop signal
        return None

    try:
        resolved.relative_to(dataset_root)
    except ValueError:
        return None

    return resolved


def _resolve_dataset_source(
    source: str,
) -> tuple[Path, DatasetRegistryEntry | None]:
    """Resolve a dataset reference to an absolute path.

    A relative path the *caller* passed is resolved against the dataset root
    first; when that misses it is retried against the current working directory
    and accepted only if it still lands under the dataset root (see
    ``_resolve_relative_to_cwd``).

    Registry-resolved references are deliberately excluded from that retry. A
    registry is an admin-curated deployment artifact, so a given key must name
    the same file from every launch directory; letting the cwd participate would
    make an entry resolve from one directory and fail from another. Registry
    paths therefore keep the single, deterministic dataset-root join.

    Security: All dataset paths must reside under the configured dataset root.
    When TRAIGENT_DATASET_ROOT is not set, the current working directory is
    treated as the trusted root to prevent accidental traversal.
    """

    dataset_root = _get_dataset_root()
    resolved_reference, registry_entry = resolve_dataset_reference(source)
    path_obj = Path(resolved_reference)
    is_absolute_path = path_obj.is_absolute()
    candidate = path_obj if is_absolute_path else dataset_root / path_obj

    try:
        resolved_path = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        # The cwd retry applies only to a relative path the caller passed
        # directly. Absolute paths are used as-is, and registry entries must
        # resolve identically from every launch directory.
        use_cwd_fallback = not is_absolute_path and registry_entry is None
        fallback_path = (
            _resolve_relative_to_cwd(
                path_obj=path_obj,
                dataset_root=dataset_root,
            )
            if use_cwd_fallback
            else None
        )
        if fallback_path is None:
            raise ValidationError(
                _dataset_not_found_message(
                    source=source,
                    resolved_reference=resolved_reference,
                    is_absolute_path=is_absolute_path,
                    dataset_root=dataset_root,
                    candidate=candidate,
                )
            ) from exc
        resolved_path = fallback_path
    except RuntimeError as exc:  # pragma: no cover - symlink loops
        raise ValidationError(f"Invalid dataset path: {source}") from exc

    # Enforce dataset root constraint for both relative and absolute paths.
    # This prevents accidental access to files outside the intended dataset root
    # even when TRAIGENT_DATASET_ROOT is not explicitly set.
    try:
        resolved_path.relative_to(dataset_root)
    except ValueError as exc:
        raise ValidationError(
            f"Dataset path must reside under {dataset_root}: {resolved_path}. "
            "Hint: Dataset paths must reside under the current working "
            "directory or the path specified by TRAIGENT_DATASET_ROOT. Move "
            "the dataset under that root, pass a relative path from that root, "
            "or set TRAIGENT_DATASET_ROOT to the directory containing approved "
            "evaluation datasets."
        ) from exc

    if not resolved_path.is_file():
        raise ValidationError(f"Dataset path must be a file: {source}")

    return resolved_path, registry_entry


@contextmanager
def _maybe_restore_trial_context(trial_ctx: dict[str, Any] | None) -> Any:
    """Reapply an existing trial context when executing in a new scope."""

    if trial_ctx is None:
        yield
        return

    from traigent.config.context import set_trial_context, trial_context

    token = set_trial_context(trial_ctx)
    try:
        yield
    finally:
        trial_context.reset(token)


def _is_empty_expected_output(value: Any) -> bool:
    """Check if an expected output value is effectively empty.

    Returns True if the value is None, an empty string, or a string containing
    only whitespace. These cases cannot be used for meaningful accuracy computation.
    """
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _is_empty_input(value: Any) -> bool:
    """Check if an input value is effectively empty."""
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    if isinstance(value, CollectionsMapping) and not value:
        return True
    return False


def _warn_if_inputs_missing(examples: list[EvaluationExample], source: str) -> None:
    """Warn when examples have empty inputs."""
    missing_count = sum(1 for ex in examples if _is_empty_input(ex.input_data))
    if missing_count <= 0:
        return

    if missing_count == len(examples):
        logger.warning(
            "Dataset '%s' has no input values (input field missing or empty in all "
            "%d examples). Evaluation prompts may not be meaningful.",
            source,
            len(examples),
        )
        return

    logger.warning(
        "Dataset '%s' has %d/%d examples with missing or empty input values.",
        source,
        missing_count,
        len(examples),
    )


def _warn_if_expected_outputs_missing(
    examples: list[EvaluationExample], source: str
) -> None:
    """Warn when examples are missing expected outputs needed for accuracy."""
    missing_count = sum(
        1 for ex in examples if _is_empty_expected_output(ex.expected_output)
    )
    if missing_count <= 0:
        return

    if missing_count == len(examples):
        logger.warning(
            "Dataset '%s' has no expected outputs (output field missing or empty "
            "in all %d examples). Accuracy metrics will not be meaningful. "
            "Consider adding expected outputs or using metrics that don't require them.",
            source,
            len(examples),
        )
        return

    logger.warning(
        "Dataset '%s' has %d/%d examples with missing or empty expected outputs. "
        "Accuracy metrics will only be computed for examples with valid outputs.",
        source,
        missing_count,
        len(examples),
    )


def _build_dataset_metadata(
    resolved_path: Path,
    registry_entry: DatasetRegistryEntry | None,
    metadata_hint: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build dataset metadata, including source path and cache invalidation hash."""
    metadata = dict(metadata_hint or {})
    if registry_entry and registry_entry.metadata:
        metadata.update(registry_entry.metadata)

    metadata["source_path"] = str(resolved_path)

    try:
        stat_info = resolved_path.stat()
        metadata["dataset_hash"] = f"{stat_info.st_size}_{stat_info.st_mtime_ns}"
    except OSError:
        pass

    return metadata


def _build_dataset(
    cls: type[Dataset],
    *,
    examples: list[EvaluationExample],
    resolved_path: Path,
    source: str,
    registry_entry: DatasetRegistryEntry | None = None,
    name_hint: str | None = None,
    description_hint: str | None = None,
    metadata_hint: dict[str, Any] | None = None,
) -> Dataset:
    if not examples:
        raise ValidationError(f"No valid examples found in {source}")

    _warn_if_inputs_missing(examples, source)
    _warn_if_expected_outputs_missing(examples, source)
    metadata_out = _build_dataset_metadata(
        resolved_path,
        registry_entry,
        metadata_hint,
    )

    description = (
        registry_entry.description
        if registry_entry and registry_entry.description
        else description_hint or f"Dataset loaded from {source}"
    )
    name = registry_entry.name if registry_entry else name_hint or resolved_path.stem

    return cls(
        examples=examples,
        name=name,
        description=description,
        metadata=metadata_out or None,
    )


def _parse_jsonl_examples(resolved_path: Path, source: str) -> list[EvaluationExample]:
    examples: list[EvaluationExample] = []

    try:
        with resolved_path.open(encoding="utf-8-sig") as handle:
            for line_num, line in enumerate(handle, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    data = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValidationError(
                        f"Invalid JSON on line {line_num} in {source}: {exc}"
                    ) from exc

                input_data, expected_output, metadata = _coerce_dataset_example_mapping(
                    data,
                    source=source,
                    location=f"line {line_num}",
                )
                example = EvaluationExample(
                    input_data=input_data,
                    expected_output=expected_output,
                    metadata=metadata,
                )
                examples.append(example)
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(f"Error loading dataset from {source}: {exc}") from exc

    return examples


def _json_examples_envelope(
    data: dict[str, Any], source: str
) -> tuple[Iterable[tuple[int, Any]], str | None, str | None, dict[str, Any] | None]:
    metadata_hint: dict[str, Any] | None = None
    examples_field = data["examples"]
    if not isinstance(examples_field, list):
        raise ValidationError(f"'examples' field must be a list in {source}")
    iterable = enumerate(examples_field)
    raw_metadata = data.get("metadata")
    if raw_metadata is not None:
        if not isinstance(raw_metadata, dict):
            raise ValidationError(f"'metadata' field must be an object in {source}")
        metadata_hint = dict(raw_metadata)
    name_hint = data.get("name")
    if name_hint is not None and not isinstance(name_hint, str):
        raise ValidationError(f"'name' field must be a string in {source}")
    description_hint = data.get("description")
    if description_hint is not None and not isinstance(description_hint, str):
        raise ValidationError(f"'description' field must be a string in {source}")
    return iterable, name_hint, description_hint, metadata_hint


def _json_dataset_layout(
    data: Any, source: str
) -> tuple[Iterable[tuple[int, Any]], str | None, str | None, dict[str, Any] | None]:
    if isinstance(data, list):
        return enumerate(data), None, None, None
    if not isinstance(data, dict):
        raise ValidationError(f"JSON must be array or object in {source}")
    if "examples" in data:
        return _json_examples_envelope(data, source)
    if "input" in data:
        return [(0, data)], None, None, None
    raise ValidationError(f"Invalid JSON structure in {source}")


def _parse_json_dataset(
    resolved_path: Path, source: str
) -> tuple[list[EvaluationExample], str | None, str | None, dict[str, Any] | None]:
    try:
        with resolved_path.open(encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Invalid JSON in {source}: {exc}") from exc
    except Exception as exc:
        raise ValidationError(f"Error loading JSON from {source}: {exc}") from exc

    examples: list[EvaluationExample] = []
    iterable, name_hint, description_hint, metadata_hint = _json_dataset_layout(
        data, source
    )

    for index, item in iterable:
        input_data, expected_output, metadata = _coerce_dataset_example_mapping(
            item,
            source=source,
            location=f"example {index}",
        )
        example = EvaluationExample(
            input_data=input_data,
            expected_output=expected_output,
            metadata=metadata,
        )
        examples.append(example)

    return examples, name_hint, description_hint, metadata_hint


@dataclass
class EvaluationExample:
    """Single example from evaluation dataset."""

    input_data: dict[str, Any]
    expected_output: Any | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.metadata is None:
            self.metadata: dict[str, Any] = {}


_EXPECTED_OUTPUT_FIELDS = (
    "output",
    "expected",
    "expected_output",
    "answer",
    "target",
    "label",
)


def _coerce_dataset_example_mapping(
    item: Any,
    *,
    source: str,
    location: str,
) -> tuple[Any, Any | None, dict[str, Any]]:
    """Normalize a mapping-backed dataset example.

    Expected-output alias precedence is ``_EXPECTED_OUTPUT_FIELDS``, in order:
    ``output`` > ``expected`` > ``expected_output`` > ``answer`` > ``target``
    > ``label``. When a row carries more than one alias, the highest-
    precedence one wins and a single ``logger.warning`` names the winner and
    the loser(s) (issue #1768) -- every losing alias is DROPPED from the
    resolved example, never routed into ``example.metadata``, where it would
    otherwise masquerade as user metadata to metric functions that declare a
    ``metadata`` parameter.

    A row's own dict-valued ``metadata`` field is merged in as the example's
    metadata (matching the ``EvaluationExample`` dataclass shape used by
    JSONL rows and the JS SDK's ``Dataset`` class), instead of nesting under
    ``metadata["metadata"]``. That nesting previously hid an ``example_id``
    key inside the row's ``metadata`` dict from ``_example_correlation_key``,
    which reads ``example.metadata["example_id"]`` at the top level -- the
    example silently fell back to a positional ``example_N`` key. Any other
    top-level row keys are kept alongside it; on a name collision the row's
    explicit ``metadata`` dict wins (it is the user's deliberate metadata,
    not an incidental extra field).
    """
    if not isinstance(item, CollectionsMapping):
        raise ValidationError(f"{location} must be an object in {source}")

    input_key: str | None = None
    if "input" in item:
        input_key = "input"
    elif "input_data" in item:
        input_key = "input_data"

    if input_key is None:
        raise ValidationError(
            f"Missing 'input' (or 'input_data') field in {location} in {source}"
        )

    expected_candidates = [
        candidate for candidate in _EXPECTED_OUTPUT_FIELDS if candidate in item
    ]
    expected_key = expected_candidates[0] if expected_candidates else None
    if len(expected_candidates) > 1:
        losers = expected_candidates[1:]
        logger.warning(
            "%s in %s carries multiple expected-output aliases %s; using "
            "%r (alias precedence order %s) and dropping %s rather than "
            "leaking the losing alias(es) into example.metadata.",
            location,
            source,
            expected_candidates,
            expected_key,
            _EXPECTED_OUTPUT_FIELDS,
            losers,
        )

    metadata_keys = {input_key, "metadata"}
    metadata_keys.update(expected_candidates)

    extra_metadata = {k: v for k, v in item.items() if k not in metadata_keys}

    has_metadata_field = "metadata" in item
    row_metadata = item.get("metadata")
    if isinstance(row_metadata, CollectionsMapping):
        metadata = {**extra_metadata, **row_metadata}
    else:
        metadata = extra_metadata
        if has_metadata_field:
            # Non-dict "metadata" value: cannot merge as the metadata dict, so
            # keep it as an ordinary extra field rather than silently dropping
            # it. Keyed on PRESENCE, not on the value being non-None: `item.get`
            # cannot tell an absent field from an explicit `"metadata": null`,
            # and dropping the latter contradicts this function's own promise
            # to preserve a non-dict value. Measured against develop, which
            # reported {"metadata": None} for that row.
            metadata["metadata"] = row_metadata

    expected_output = item.get(expected_key) if expected_key is not None else None
    return item[input_key], expected_output, metadata


def _example_correlation_key(example: EvaluationExample, index: int) -> Any:
    """Return the key used to correlate captured LLM responses for an example.

    ``None``, ``""`` and booleans are not real ids (same absent-id rule as the
    hybrid lane, which also never accepts a bool as an id) and fall back to the
    positional key.
    """
    if example.metadata:
        explicit = example.metadata.get("example_id")
        if (
            explicit is not None
            and not isinstance(explicit, bool)
            and not (isinstance(explicit, str) and explicit == "")
        ):
            return explicit
    return f"example_{index}"


@dataclass
class Dataset:
    """Dataset for evaluation."""

    examples: list[EvaluationExample]
    name: str = "dataset"  # Default name instead of empty string
    description: str = "Traigent evaluation dataset"
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.metadata is None:
            self.metadata: dict[str, Any] = {}

        # Validate examples
        if not isinstance(self.examples, list):
            raise TypeError("Examples must be a list")

        for i, example in enumerate(self.examples):
            if not isinstance(example, EvaluationExample):
                raise TypeError(f"Example {i} must be an EvaluationExample instance")

        seen_example_ids: dict[Any, int] = {}
        for i, example in enumerate(self.examples):
            example_id = _example_correlation_key(example, i)
            try:
                previous_index = seen_example_ids.get(example_id)
            except TypeError as exc:
                raise ValidationError(
                    f"Example {i} in dataset '{self.name}' has an unhashable "
                    f"example_id {example_id!r}; example_id values must be "
                    "hashable and unique"
                ) from exc
            if previous_index is not None:
                raise ValidationError(
                    f"Duplicate example_id {example_id!r} in dataset "
                    f"'{self.name}' at examples {previous_index} and {i}; "
                    "example_id values must be unique"
                )
            seen_example_ids[example_id] = i

    @classmethod
    def from_jsonl(cls, file_path: str | os.PathLike[str]) -> Dataset:
        """Load dataset from JSONL file.

        Args:
            file_path: Path to JSONL file

        Returns:
            Dataset instance

        Raises:
            ValidationError: If file format is invalid
        """
        if not isinstance(file_path, (str, os.PathLike)):
            raise ValidationError(
                "file_path must be a str or os.PathLike, "
                f"got {type(file_path).__name__}"
            )
        file_path = os.fspath(file_path)
        resolved_path, registry_entry = _resolve_dataset_source(file_path)

        # Additional security: Check file extension
        if resolved_path.suffix.lower() not in [".jsonl", _JSON_SUFFIX]:
            raise ValidationError(
                f"Dataset must be JSONL or JSON file, got: {resolved_path.suffix}"
            )

        if resolved_path.suffix.lower() == _JSON_SUFFIX:
            examples, name_hint, description_hint, metadata_hint = _parse_json_dataset(
                resolved_path, file_path
            )
            return _build_dataset(
                cls,
                examples=examples,
                resolved_path=resolved_path,
                source=file_path,
                registry_entry=registry_entry,
                name_hint=name_hint,
                description_hint=description_hint,
                metadata_hint=metadata_hint,
            )

        examples = _parse_jsonl_examples(resolved_path, file_path)

        return _build_dataset(
            cls,
            examples=examples,
            resolved_path=resolved_path,
            source=file_path,
            registry_entry=registry_entry,
        )

    def __len__(self) -> int:
        """Get number of examples in dataset."""
        return len(self.examples)

    def __getitem__(self, index: int) -> EvaluationExample:
        """Get example by index."""
        return self.examples[index]

    def __iter__(self):
        """Iterate over examples."""
        return iter(self.examples)

    @property
    def size(self) -> int:
        """Get number of examples in dataset."""
        return len(self.examples)

    def add_example(self, example: EvaluationExample) -> None:
        """Add an example to the dataset."""
        if not isinstance(example, EvaluationExample):
            raise TypeError("Example must be an EvaluationExample instance")
        new_index = len(self.examples)
        new_example_id = _example_correlation_key(example, new_index)
        try:
            hash(new_example_id)
            for i, existing in enumerate(self.examples):
                if _example_correlation_key(existing, i) == new_example_id:
                    raise ValidationError(
                        f"Duplicate example_id {new_example_id!r} in dataset "
                        f"'{self.name}' at examples {i} and {new_index}; "
                        "example_id values must be unique"
                    )
        except TypeError as exc:
            raise ValidationError(
                f"Example {new_index} in dataset '{self.name}' has an "
                f"unhashable example_id {new_example_id!r}; example_id values "
                "must be hashable and unique"
            ) from exc
        self.examples.append(example)

    def to_jsonl(self, file_path: str | os.PathLike[str]) -> None:
        """Write the examples as JSONL that :meth:`from_jsonl` reads back.

        One row per example: ``{"input": ..., "expected_output": ...,
        "metadata": {...}}``, UTF-8, one trailing newline per row. Reloading
        with ``Dataset.from_jsonl`` yields equal ``input_data``,
        ``expected_output`` and ``metadata`` for every example. Dataset-level
        ``name``/``description``/``metadata`` are not part of the row-only
        JSONL format and are not written.

        Every row is serialized and checked before the destination is touched;
        the file is then written to a temporary sibling and atomically moved
        into place, so a failure never leaves a partial or replaced file.

        Raises:
            ValueError: When the dataset is empty (``from_jsonl`` rejects an
                empty file), or a value cannot be written as JSON without
                changing it (NaN/infinity, non-string mapping keys, tuples).
            TypeError: When a value is not JSON-serializable.
        """
        if not self.examples:
            raise ValueError(
                f"Dataset '{self.name}' has no examples; refusing to write an "
                "empty JSONL file that Dataset.from_jsonl would reject"
            )

        lines: list[str] = []
        for index, example in enumerate(self.examples):
            row = {
                "input": example.input_data,
                "expected_output": example.expected_output,
                "metadata": example.metadata or {},
            }
            # No ``default=str``: an unsupported value must fail, not be
            # silently rewritten into a different value.
            text = json.dumps(row, ensure_ascii=False, allow_nan=False)
            if json.loads(text) != row:
                raise ValueError(
                    f"Example {index} in dataset '{self.name}' does not round-trip "
                    "through JSON unchanged (non-string mapping keys or tuples); "
                    "refusing to write it"
                )
            lines.append(text + "\n")

        destination = Path(file_path)
        tmp_path = destination.with_name(
            f".{destination.name}.{secrets.token_hex(8)}.tmp"
        )
        # Permission bits match a plain ``open(..., "w")``: a new file gets
        # 0o666 filtered by the process umask (``tempfile.mkstemp`` would leave
        # it owner-only, 0o600), and an existing file keeps its mode bits, so
        # re-exporting over an owner-only file does not widen them. (Owner,
        # group and ACLs are those of a new file, as with any atomic replace.)
        try:
            existing_mode: int | None = stat.S_IMODE(os.stat(destination).st_mode)
        except FileNotFoundError:
            existing_mode = None
        # When replacing, create the temp owner-only so it is never wider than
        # the file it replaces, then set the exact existing mode below.
        create_mode = 0o666 if existing_mode is None else 0o600
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, create_mode)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                if existing_mode is not None and hasattr(os, "fchmod"):
                    # On the open descriptor, so no path swap can redirect it.
                    # Without ``fchmod`` (Windows before 3.13) mode bits are
                    # only the read-only flag, and a read-only destination
                    # cannot be replaced there anyway, so nothing is lost.
                    os.fchmod(fd, existing_mode)
                handle.writelines(lines)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, destination)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass
            raise


def load_inline_dataset(
    examples: Sequence[EvaluationExample | CollectionsMapping[str, Any]],
) -> Dataset:
    """Build a Dataset from inline example objects used directly in code."""
    normalized_examples: list[EvaluationExample] = []

    for index, item in enumerate(examples):
        if isinstance(item, EvaluationExample):
            normalized_examples.append(item)
            continue

        input_data, expected_output, metadata = _coerce_dataset_example_mapping(
            item,
            source="inline dataset",
            location=f"example {index}",
        )
        normalized_examples.append(
            EvaluationExample(
                input_data=input_data,
                expected_output=expected_output,
                metadata=metadata,
            )
        )

    return Dataset(
        examples=normalized_examples,
        name="inline_dataset",
        description="Dataset created from inline examples",
    )


@dataclass
class EvaluationResult:
    """Result of evaluating a function with a configuration."""

    config: dict[str, Any]
    example_results: list[Any] = field(default_factory=list)
    aggregated_metrics: dict[str, float] = field(default_factory=dict)
    total_examples: int = 0
    successful_examples: int = 0
    duration: float = 0.0
    summary_stats: dict[str, Any] | None = None

    # Sample budget tracking
    sample_budget_exhausted: bool = False
    examples_consumed: int = 0

    # ExecutionBudget fields are additive so direct baseline/holdout evaluation
    # can report the same cumulative stop reason as optimize().
    execution_budget_exhausted: bool = False
    stop_reason: str | None = None
    execution_budget: dict[str, object] | None = None

    # Legacy fields for backward compatibility
    metrics: dict[str, float] | None = None
    outputs: list[Any] | None = None
    errors: list[str | None] | None = None

    # Structured degradation records for metric functions that raised and
    # were NOT optimization objectives (objective failures instead raise
    # EvaluationError -- see BaseEvaluator.compute_metrics /
    # LocalEvaluator._invoke_metric_function -- so they never reach here as
    # a fabricated value). Each record is
    # ``{metric_name, example_id, example_index, error_type, error_message,
    # is_objective}``. Empty when every metric computed cleanly.
    metric_errors: list[dict[str, Any]] = field(default_factory=list)

    # Per-trial, per-model cost breakdown for multi-model/multi-step agents
    # (Traigent#1598), aggregated from every example's
    # ``__traigent_meta__["calls"]`` this trial reported (see
    # ``MetricsTracker.aggregate_call_breakdown``). Each entry is
    # ``{"model", "input_tokens", "output_tokens", "cost", "calls"}``. Empty
    # when no example reported a per-call breakdown.
    model_costs: list[dict[str, Any]] = field(default_factory=list)

    # Per-trial prompt-cache usage (Traigent#2069): ``cached_input_tokens`` and
    # ``cache_hit_rate`` (cached / total input tokens). Each is ``None`` when
    # the provider did not report cache usage for every measured example --
    # unknown, never a measured zero. Local-only; not a wire metric.
    cache_usage: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Backward compatibility mapping
        if self.metrics is None:
            self.metrics = self.aggregated_metrics
        if self.outputs is None:
            self.outputs = [
                result.actual_output if hasattr(result, "actual_output") else None
                for result in self.example_results
            ]
        if self.errors is None:
            self.errors = [
                result.error_message if hasattr(result, "error_message") else None
                for result in self.example_results
            ]

    @property
    def success_rate(self) -> float:
        """Get fraction of successful evaluations."""
        if self.total_examples == 0:
            return 1.0
        return self.successful_examples / self.total_examples

    @property
    def has_errors(self) -> bool:
        """Check if any evaluations failed."""
        return self.successful_examples < self.total_examples

    @property
    def timed_out_examples(self) -> int:
        """Number of examples that exceeded the per-example time limit."""
        return count_timed_out_examples(self.example_results)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        from traigent.utils.persistence import _safe_json_value

        return {
            "config": _safe_json_value(self.config),
            "example_results": [
                r.to_dict() if hasattr(r, "to_dict") else _safe_json_value(r)
                for r in self.example_results
            ],
            "aggregated_metrics": _safe_json_value(self.aggregated_metrics),
            "total_examples": self.total_examples,
            "successful_examples": self.successful_examples,
            "duration": self.duration,
            "summary_stats": _safe_json_value(self.summary_stats),
            "sample_budget_exhausted": self.sample_budget_exhausted,
            "examples_consumed": self.examples_consumed,
            "execution_budget_exhausted": self.execution_budget_exhausted,
            "stop_reason": self.stop_reason,
            "execution_budget": _safe_json_value(self.execution_budget),
            "metrics": _safe_json_value(self.metrics),
            "outputs": _safe_json_value(self.outputs),
            "errors": self.errors,
            "success_rate": self.success_rate,
            "has_errors": self.has_errors,
            "timed_out_examples": self.timed_out_examples,
            "metric_errors": _safe_json_value(self.metric_errors),
            "model_costs": _safe_json_value(self.model_costs),
            "cache_usage": _safe_json_value(self.cache_usage),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationResult:
        """Reconstruct EvaluationResult from a dictionary."""
        from traigent.api.types import ExampleResult

        # Rehydrate example_results if they are dicts
        example_results = []
        for r in data.get("example_results", []):
            if isinstance(r, dict) and "example_id" in r:
                example_results.append(ExampleResult.from_dict(r))
            else:
                example_results.append(r)

        return cls(
            config=data.get("config", {}),
            example_results=example_results,
            aggregated_metrics=data.get("aggregated_metrics", {}),
            total_examples=data.get("total_examples", 0),
            successful_examples=data.get("successful_examples", 0),
            duration=data.get("duration", 0.0),
            summary_stats=data.get("summary_stats"),
            sample_budget_exhausted=data.get("sample_budget_exhausted", False),
            examples_consumed=data.get("examples_consumed", 0),
            execution_budget_exhausted=data.get("execution_budget_exhausted", False),
            stop_reason=data.get("stop_reason"),
            execution_budget=data.get("execution_budget"),
            metrics=data.get("metrics"),
            outputs=data.get("outputs"),
            errors=data.get("errors"),
            metric_errors=data.get("metric_errors") or [],
            model_costs=data.get("model_costs") or [],
            cache_usage=data.get("cache_usage") or {},
        )


def prepare_call_arguments(
    func: Callable[..., Any],
    config: dict[str, Any],
    input_data: Any,
    *,
    injection_mode: Any = "context",
    should_expand: (
        Callable[[Callable[..., Any], CollectionsMapping[str, Any]], bool] | None
    ) = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Determine positional/keyword call arguments for ``func`` WITHOUT calling it.

    Extracted from :meth:`BaseEvaluator._prepare_call_arguments` so the exact
    argument-shaping rules (parameter-mode merge vs. context-mode dict
    expansion) can be reused by the no-execution evaluation-compatibility
    contract without instantiating an evaluator. The instance method delegates
    here with ``injection_mode = getattr(func, "_traigent_injection_mode",
    "context")`` so runtime behaviour is bit-identical.

    Args:
        func: Function whose signature drives the dict-expansion decision.
        config: Configuration parameters (only merged in parameter mode).
        input_data: Input payload for the function.
        injection_mode: Effective injection mode ("context" or "parameter").
            Note: real optimization injects config via a provider wrapper, so
            the production evaluator always resolves this to "context"; the
            compatibility contract passes the mode it independently resolved.
        should_expand: Predicate deciding whether a mapping input expands into
            keyword arguments. Defaults to
            :meth:`BaseEvaluator._should_expand_input_mapping`; the instance
            method passes the BOUND ``self._should_expand_input_mapping`` so a
            subclass override is honoured (true instance dispatch) whether the
            override is a ``@staticmethod`` or a regular method, while contract
            callers keep the default.

    Returns:
        Tuple of (positional_args, keyword_args).
    """
    if should_expand is None:
        should_expand = BaseEvaluator._should_expand_input_mapping
    if injection_mode == "parameter" and isinstance(input_data, CollectionsMapping):
        return (), {**input_data, **config}
    if injection_mode == "parameter":
        return (input_data,), dict(config)
    if isinstance(input_data, CollectionsMapping) and should_expand(func, input_data):
        return (), dict(input_data)
    return (input_data,), {}


class BaseEvaluator(ABC):
    """Base class for all evaluation strategies.

    This class defines the interface for evaluating functions with different
    configurations. It supports different evaluation metrics and error handling.

    New features:
    - Common function execution logic
    - Metric registry for custom metrics
    - Support for custom evaluation functions
    - Batch evaluation with concurrency
    """

    def __init__(
        self,
        metrics: list[str] | None = None,
        timeout: float | None = None,
        max_workers: int = 1,
        custom_eval_func: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize evaluator.

        Args:
            metrics: List of metric names to compute
            timeout: Timeout for individual evaluations (seconds)
            max_workers: Maximum number of concurrent evaluations
            custom_eval_func: Optional custom evaluation function
            **kwargs: Additional configuration
        """
        reject_removed_mock_parameters(kwargs)
        self.metrics = metrics or ["accuracy"]
        self.timeout = timeout
        self.max_workers = max_workers
        self.custom_eval_func = custom_eval_func
        self.config = kwargs
        # ``asyncio`` cancellation cannot interrupt a running user thread.
        # Keep a process-local lane count independent of task lifetime so a
        # timed-out/cancelled call still occupies one evaluator worker until
        # its underlying thread future settles.
        self._sync_worker_slots = threading.BoundedSemaphore(max_workers)
        # A timed-out sync call cannot be interrupted.  Its lane is retired
        # (freed for a fresh worker thread) so later examples are not poisoned,
        # but only up to ``max_stuck_workers`` threads may be left running at
        # once.  At that bound a stuck worker keeps its lane, and later
        # examples are reported as skipped (#2951).
        configured_stuck = kwargs.get("max_stuck_workers")
        self._max_stuck_workers = (
            max(0, int(configured_stuck))
            if configured_stuck is not None
            else max(2, max_workers)
        )
        self._stuck_workers = 0
        # Timed-out workers that could not be retired (bound hit) and so still
        # hold their lane; promoted to retired as retired workers settle.
        self._held_timed_out: list[_SyncLane] = []
        self._stuck_lock = threading.Lock()

        # Initialize metric registry with defaults
        self._metric_registry: dict[str, Any] = {
            "accuracy": self._compute_accuracy,
            "success_rate": self._compute_success_rate,
            "error_rate": self._compute_error_rate,
            "avg_output_length": self._compute_avg_output_length,
            "cost": self._compute_cost,
            "latency": self._compute_latency,
        }
        # The built-ins handle the ``with_usage()`` wrapper themselves; any
        # function registered later is a user scorer and gets unwrapped values.
        self._builtin_metric_funcs = dict(self._metric_registry)

        self._ragas_metric_names: set[str] = set(POPULAR_RAGAS_METRICS)

    @abstractmethod
    async def evaluate(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        dataset: Dataset,
        *,
        sample_lease: SampleBudgetLease | None = None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None = None,
        budget: ExecutionBudget | None = None,
    ) -> EvaluationResult:
        """Evaluate function with given configuration on dataset.

        Args:
            func: Function to evaluate
            config: Configuration parameters
            dataset: Evaluation dataset
            sample_lease: Optional sample budget lease controlling intra-trial consumption
            progress_callback: Optional callback invoked after each example with
                progress information. Receives ``(example_index, payload)``.
            budget: Optional shared cumulative budget. Pass the same instance to
                baseline/holdout ``evaluate()`` calls and ``optimize()`` calls.

        Returns:
            EvaluationResult with metrics and outputs

        Raises:
            EvaluationError: If evaluation fails
        """
        pass

    def _prepare_execution_budget_evaluation(
        self,
        budget: ExecutionBudget | None,
        config: dict[str, Any],
        sample_lease: SampleBudgetLease | None = None,
    ) -> tuple[SampleBudgetLease | None, EvaluationResult | None]:
        """Start a direct evaluation against ``budget`` and admit its examples.

        The optimizer treats each trial as one budgeted unit. A direct evaluator
        call is the corresponding unit for baseline and holdout workflows: it
        starts a run, refuses work when a dimension is already exhausted, and
        bounds its example pool to the shared remaining examples. Cost is debited
        after the observable evaluation result is available, just as the
        orchestrator debits a completed trial.
        """
        if budget is None:
            return None, None
        if sample_lease is not None:
            raise ValueError(
                "Pass either budget or sample_lease to evaluate(), not both; "
                "the execution budget must remain the sole example authority."
            )

        budget.begin_run()
        snapshot = budget.snapshot()
        if snapshot.exhausted_dimension is not None:
            logger.info(
                "Execution budget blocks direct evaluation (dimension=%s)",
                snapshot.exhausted_dimension,
            )
            return None, EvaluationResult(
                config=config,
                execution_budget_exhausted=True,
                stop_reason="execution_budget",
                execution_budget=snapshot.as_dict(),
            )

        if snapshot.remaining_examples == float("inf"):
            return None, None

        # The budget owns admission so concurrent direct evaluator calls cannot
        # each snapshot and spend the same remaining example pool independently.
        # Do not layer a second lease over an orchestrator-owned one; the
        # orchestrator already clamps that pool from this same budget.
        return budget._create_example_lease(), None

    @staticmethod
    def _new_sample_lease_cleanup_boundary(
        sample_lease: SampleBudgetLease | None,
        execution_budget_lease: SampleBudgetLease | None,
    ) -> _SampleLeaseCleanupBoundary:
        """Create a per-evaluation-operation cancellation boundary.

        Cleanup is attached to the operation rather than to
        ``asyncio.current_task()``.  This prevents callbacks from accumulating
        when one task performs many evaluator calls and lets a worker future
        defer cleanup past prompt task cancellation.
        """
        return _SampleLeaseCleanupBoundary(sample_lease, execution_budget_lease)

    async def _acquire_sync_worker_slot(self, timeout: float | None = None) -> bool:
        """Acquire a sync worker lane without blocking the event loop.

        A lane can remain occupied while a timed-out synchronous user function
        is still running.  Bound a subsequent admission wait when the public
        evaluator has a timeout so one wedged worker cannot turn that timeout
        into an unbounded evaluation hang.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else None
        while not self._sync_worker_slots.acquire(blocking=False):
            # Polling avoids creating a helper thread that could itself outlive
            # a cancelled caller.  The interval is short relative to evaluator
            # timeouts while keeping the uncontended path synchronous.
            if deadline is not None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return False
                await asyncio.sleep(min(0.001, remaining))
            else:
                await asyncio.sleep(0.001)
        return True

    @staticmethod
    def _abort_execution_budget_evaluation(
        execution_budget_lease: SampleBudgetLease | None,
    ) -> None:
        """Refund admitted examples when a direct evaluation is cancelled."""
        BaseEvaluator._cleanup_sample_lease_on_cancel(
            execution_budget_lease, execution_budget_lease
        )

    @staticmethod
    def _cleanup_sample_lease_on_cancel(
        sample_lease: SampleBudgetLease | None,
        execution_budget_lease: SampleBudgetLease | None,
    ) -> None:
        """Refund only uncompleted admissions at an evaluator cancellation boundary."""
        if sample_lease is not None:
            sample_lease.rollback_uncompleted()
        if execution_budget_lease is not None:
            execution_budget_lease.finalize()

    @staticmethod
    async def _await_with_sample_lease_cleanup[T](
        awaitable: Awaitable[T],
        sample_lease: SampleBudgetLease | None,
        execution_budget_lease: SampleBudgetLease | None,
        *,
        cleanup_on_cancel: bool = True,
    ) -> T:
        """Await one evaluator operation and clean up at its boundary."""
        try:
            return await awaitable
        except asyncio.CancelledError:
            if cleanup_on_cancel:
                BaseEvaluator._cleanup_sample_lease_on_cancel(
                    sample_lease, execution_budget_lease
                )
            raise

    @staticmethod
    def _execution_budget_cost(result: EvaluationResult) -> float | None:
        """Return an observed evaluation cost, or ``None`` when it is unknown.

        A result flagged ``cost_unmeasured`` yields its known spend floor
        (``None`` when nothing was reported); the caller keeps the flag visible
        by marking the debit untracked.
        """
        if is_cost_unmeasured(result.aggregated_metrics):
            floor = known_spend_lower_bound(result.aggregated_metrics)
            return floor if floor > 0 else None
        for key in ("cost", "total_cost"):
            value = result.aggregated_metrics.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric = float(value)
                if math.isfinite(numeric) and numeric >= 0.0:
                    return numeric
        return None

    @staticmethod
    def _finalize_execution_budget_evaluation(
        budget: ExecutionBudget | None,
        result: EvaluationResult,
        execution_budget_lease: SampleBudgetLease | None,
    ) -> EvaluationResult:
        """Debit one completed direct evaluation and surface the shared state."""
        if execution_budget_lease is not None:
            execution_budget_lease.mark_completed(result.examples_consumed)
            execution_budget_lease.finalize()
        if budget is None:
            return result

        cost = BaseEvaluator._execution_budget_cost(result)
        # An execution-budget lease accounts examples atomically at admission;
        # only externally supplied sample leases need the result debit here.
        examples = result.examples_consumed
        if execution_budget_lease is not None and execution_budget_lease.consumed:
            examples = 0
        budget.debit_trial(
            cost=cost,
            examples=examples,
            untracked=cost is None or is_cost_unmeasured(result.aggregated_metrics),
        )
        snapshot = budget.snapshot()
        result.execution_budget = snapshot.as_dict()
        if snapshot.exhausted_dimension is not None:
            result.execution_budget_exhausted = True
            result.stop_reason = "execution_budget"
        return result

    def register_metric(self, name: str, func: Callable[..., Any]) -> None:
        """Register a custom metric function.

        Args:
            name: Name of the metric
            func: Function that computes the metric
                 Signature: func(outputs, expected, errors, **context) -> float
        """
        self._metric_registry[name] = func
        logger.debug(f"Registered custom metric: {name}")

    def _get_ragas_config(self) -> RagasConfig:
        column_map = None
        if self.config.get("ragas_column_map"):
            mapping = self.config["ragas_column_map"]
            if isinstance(mapping, Mapping):
                column_map = mapping
        # Evaluator kwargs win field by field; globals from
        # configure_ragas_defaults() fill the gaps (Traigent#2473).
        return cast(
            RagasConfig,
            layer_over_global_defaults(
                RagasConfig(
                    column_map=column_map,
                    llm=self.config.get("ragas_llm"),
                    embeddings=self.config.get("ragas_embeddings"),
                    min_scored_share=self.config.get("ragas_min_scored_share"),
                )
            ),
        )

    def override_metric(self, name: str, func: Callable[..., Any]) -> None:
        """Override an existing metric implementation.

        Args:
            name: Name of the metric to override
            func: New function that computes the metric
        """
        if name in self._metric_registry:
            logger.debug(f"Overriding metric: {name}")
        self._metric_registry[name] = func

    def _evaluator_computable_metric_names(self) -> frozenset[str]:
        """Names this evaluator can compute itself, beyond the static reserved set.

        The static :data:`RESERVED_METRIC_KEYS` cannot enumerate metrics that are
        only known at runtime — three runtime sources the evaluator computes and
        writes into the trial metrics:

        * registered custom metrics (``_metric_registry``);
        * RAGAS metrics (``context_precision`` etc., tracked in
          ``_ragas_metric_names``);
        * user-passed custom metric functions (``self.metric_functions``, set on
          ``SimpleScoringEvaluator`` / ``LocalEvaluator``). These are NEVER
          registered into ``_metric_registry`` — they are invoked directly — so
          a name like ``f1`` would otherwise be invisible here. Omitting them let
          a user tuple key named ``f1`` overwrite the evaluator-computed ``f1``,
          and let the final-union cap treat the evaluator's own ``f1`` as a
          droppable user key under ceiling pressure.

        A user-supplied tuple key with one of these names must NOT overwrite the
        evaluator's computed value, so this set is threaded into every
        user-metric merge site (and the final factory cap) as ``extra_reserved``.
        We derive it at runtime rather than hand-copy names into a frozenset
        (which would drift).
        """
        names: set[str] = set(self._metric_registry)
        for ragas_name in getattr(self, "_ragas_metric_names", set()):
            names.add(ragas_name)
            names.update(ragas_coverage_keys(ragas_name))
        names.update(getattr(self, "metric_functions", None) or {})
        return frozenset(names)

    def _fail_or_record_metric_batch_error(
        self,
        exc: Exception,
        metric_names: list[str],
        metric_errors: list[dict[str, Any]] | None,
        *,
        log_message: str,
    ) -> dict[str, float]:
        """Handle a batch metric failure (e.g. one RAGAS call covering several
        metric names) without fabricating a score for an objective.

        A single exception here can affect several metric names at once. If
        any affected name is one of this evaluator's configured objectives
        (``self.metrics`` -- populated with the optimization's objectives at
        every real construction site), fail the trial closed by raising
        instead of substituting 0.0 for an objective. Purely informational
        names still get a 0.0 sentinel, but always paired with a structured
        degradation record so a caller can tell it apart from a real 0.0.
        """
        objective_names = [name for name in metric_names if name in self.metrics]
        if objective_names:
            error_record: dict[str, Any] = {
                "metric_name": ", ".join(objective_names),
                "affected_metrics": objective_names,
                "example_id": None,
                "example_index": None,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "is_objective": True,
            }
            raise EvaluationError(
                f"Objective metric(s) {objective_names} failed: "
                f"{type(exc).__name__}: {exc}. Refusing to substitute a "
                "fabricated 0.0 score for an optimization objective.",
                original_error=exc,
                details=error_record,
            ) from exc

        logger.warning(log_message, exc)
        if metric_errors is not None:
            for name in metric_names:
                metric_errors.append(
                    {
                        "metric_name": name,
                        "example_id": None,
                        "example_index": None,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "is_objective": False,
                    }
                )
        return dict.fromkeys(metric_names, 0.0)

    def compute_metrics(
        self,
        outputs: list[Any],
        expected_outputs: list[Any],
        errors: list[str | None],
        **context: Any,
    ) -> dict[str, float]:
        """Compute evaluation metrics using the metric registry.

        Args:
            outputs: Actual outputs from function
            expected_outputs: Expected outputs
            errors: Error messages (None for successful evaluations)
            **context: Additional context for metric computation.
                metrics_override: Optional list of metric names to compute
                    instead of self.metrics. Avoids mutating shared state
                    for thread-safety.
                metric_errors: Optional accumulator (list of dicts) for
                    structured degradation records from NON-objective metric
                    failures. Every name processed here comes from
                    ``self.metrics`` (or a metrics_override subset of it),
                    which IS this evaluator's configured objective list at
                    every real construction site, so a failure for any of
                    these names normally fails closed (raises
                    EvaluationError) rather than substituting 0.0; this
                    accumulator only fills in for the defensive case of a
                    metrics_override name outside self.metrics.

        Returns:
            Dictionary of metric name to value

        Raises:
            EvaluationError: If a metric that is one of this evaluator's
                configured objectives (``self.metrics``) raises. A
                fabricated 0.0 for an optimization objective would silently
                corrupt the search, so the trial fails closed instead.
        """
        metrics: dict[str, float] = {}
        metric_names = context.pop("metrics_override", None) or self.metrics
        metric_errors: list[dict[str, Any]] | None = context.pop("metric_errors", None)

        ragas_metric_names = [
            name for name in metric_names if name in self._ragas_metric_names
        ]
        ragas_results: dict[str, float] = {}

        if ragas_metric_names and compute_ragas_metrics is not None:
            ragas_results = self._compute_ragas_metric_batch(
                outputs, context, ragas_metric_names, metric_errors
            )

        for metric_name in metric_names:
            if metric_name in ragas_results:
                self._copy_ragas_metric(metrics, ragas_results, metric_name)
                continue

            if metric_name in self._metric_registry:
                self._compute_registry_metric(
                    metric_name,
                    metrics,
                    outputs,
                    expected_outputs,
                    errors,
                    context,
                    metric_errors,
                )
            else:
                logger.warning(f"Unknown metric: {metric_name}")

        return metrics

    def _compute_ragas_metric_batch(
        self,
        outputs: list[Any],
        context: dict[str, Any],
        ragas_metric_names: list[str],
        metric_errors: list[dict[str, Any]] | None,
    ) -> dict[str, float]:
        ragas_results: dict[str, float] = {}
        example_results = context.get("example_results") or []
        dataset_obj = context.get("dataset")
        dataset_examples: list[Any] | None = None
        if dataset_obj is not None and hasattr(dataset_obj, "examples"):
            dataset_examples = list(dataset_obj.examples)
        elif context.get("dataset_examples") is not None:
            dataset_examples = list(context["dataset_examples"])

        try:
            ragas_results = compute_ragas_metrics(
                example_results=example_results,
                metric_names=ragas_metric_names,
                dataset_examples=dataset_examples,
                outputs=outputs,
                config=self._get_ragas_config(),
            )
        except RagasCoverageError as exc:
            # Too few rows scored: the mean would hide the gap, so the
            # trial fails closed even for a non-objective metric (#2677).
            raise EvaluationError(
                f"RAGAS coverage below the minimum scored share: {exc}",
                original_error=exc,
            ) from exc
        except RagasConfigurationError as exc:
            ragas_results = self._fail_or_record_metric_batch_error(
                exc,
                ragas_metric_names,
                metric_errors,
                log_message="RAGAS metrics unavailable: %s",
            )
        except Exception as exc:  # pragma: no cover - defensive guard
            ragas_results = self._fail_or_record_metric_batch_error(
                exc,
                ragas_metric_names,
                metric_errors,
                log_message="Failed to compute ragas metrics: %s",
            )
        return ragas_results

    @staticmethod
    def _copy_ragas_metric(
        metrics: dict[str, float],
        ragas_results: dict[str, float],
        metric_name: str,
    ) -> None:
        metrics[metric_name] = ragas_results[metric_name]
        # Coverage counts (ints) travel with the score (#2677).
        for coverage_key in ragas_coverage_keys(metric_name):
            if coverage_key in ragas_results:
                metrics[coverage_key] = ragas_results[coverage_key]  # type: ignore[assignment]

    def _compute_registry_metric(
        self,
        metric_name: str,
        metrics: dict[str, float],
        outputs: list[Any],
        expected_outputs: list[Any],
        errors: list[str | None],
        context: dict[str, Any],
        metric_errors: list[dict[str, Any]] | None,
    ) -> None:
        metric_func = self._metric_registry[metric_name]
        if metric_func != self._builtin_metric_funcs.get(metric_name):
            outputs = [_unwrap_usage_envelope(output) for output in outputs]
        try:
            # Call metric function with all available data
            metric_value = metric_func(outputs, expected_outputs, errors, **context)
            if metric_value is None and metric_name == "cost":
                # Unknown cost stays unknown: no key, never 0.0 (#2517).
                return
            metrics[metric_name] = metric_value
        except Exception as e:
            is_objective = metric_name in self.metrics
            error_record = {
                "metric_name": metric_name,
                "example_id": None,
                "example_index": None,
                "error_type": type(e).__name__,
                "error_message": str(e),
                "is_objective": is_objective,
            }
            if is_objective:
                raise EvaluationError(
                    f"Objective metric '{metric_name}' raised "
                    f"{type(e).__name__}: {e}. Refusing to "
                    "substitute a fabricated 0.0 score for an "
                    "optimization objective.",
                    original_error=e,
                    details=error_record,
                ) from e
            logger.warning(f"Failed to compute metric {metric_name}: {e}")
            if metric_errors is not None:
                metric_errors.append(error_record)
            metrics[metric_name] = 0.0

    # Default metric implementations
    def _compute_accuracy(
        self,
        outputs: list[Any],
        expected: list[Any],
        errors: list[str | None],
        **kwargs,
    ) -> float:
        """Default accuracy metric (exact match).

        Note: Empty strings and whitespace-only strings in expected outputs
        are treated as missing (equivalent to None) and excluded from accuracy
        computation. This prevents misleading metrics when datasets lack proper
        expected outputs.

        An example whose provider call ERRORED still counts against the
        denominator (Traigent#1963): it is a real attempt with a real (missing)
        expected output, not a non-event. Excluding errored examples from BOTH
        numerator and denominator let a config that fails on half its inputs
        report a perfect score computed only over the surviving half -- exactly
        the number users optimize against.
        """
        if not expected:
            return 0.0

        correct = 0
        total = 0

        with coercion_log_scope():
            for output, exp, error in zip(outputs, expected, errors, strict=False):
                # Skip only when the expected output itself is missing/empty --
                # an error is not a reason to drop the example from the count.
                if _is_empty_expected_output(exp):
                    continue
                total += 1
                if error is None and _accuracy_matches_after_unwrap(output, exp):
                    correct += 1

        return correct / total if total > 0 else 0.0

    async def _apply_mock_delay_if_enabled(self) -> None:
        """Apply mock delay if TRAIGENT_MOCK_LLM and TRAIGENT_MOCK_DELAY_MS are set.

        This simulates realistic LLM latency in mock LLM mode to make parallel execution
        visible in traces. Uses asyncio.sleep to not block the event loop.
        """
        # Use the canonical truthy parser (accepts 1/true/yes/on,
        # case-insensitive) so this agrees with env_config.is_mock_llm();
        # the previous tuple omitted "on", silently dropping
        # TRAIGENT_MOCK_DELAY_MS for that spelling (issue #1766).
        if not is_truthy(os.environ.get("TRAIGENT_MOCK_LLM")):
            return

        delay_str = os.environ.get("TRAIGENT_MOCK_DELAY_MS", "")
        if not delay_str:
            return

        try:
            # Strip common suffixes like "ms" for user-friendliness
            delay_str_clean = delay_str.lower().rstrip("ms").strip()
            delay_ms = max(0, int(delay_str_clean))
        except ValueError:
            logger.warning(f"Invalid TRAIGENT_MOCK_DELAY_MS value '{delay_str}'")
            return

        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)

    @staticmethod
    def _should_expand_input_mapping(
        func: Callable[..., Any], payload: CollectionsMapping[str, Any]
    ) -> bool:
        """Decide whether to expand input mapping into keyword arguments."""

        try:
            signature = inspect.signature(func)
        except (TypeError, ValueError):
            return True

        parameters = list(signature.parameters.values())
        if not parameters:
            return False

        if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters):
            return True

        filtered = [
            param
            for param in parameters
            if param.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]

        if not filtered:
            return True

        if len(filtered) == 1:
            param = filtered[0]
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                return False
            return param.name in payload

        return True

    def _warn_context_mode_metadata_defaulted_params(
        self,
        func: Callable[..., Any],
        dataset: Dataset,
        *,
        force_expand_input_mapping: bool = False,
    ) -> None:
        """Warn when metadata/top-level fields will not bind defaulted params."""
        injection_mode = getattr(func, "_traigent_injection_mode", "context")
        if getattr(injection_mode, "value", injection_mode) != "context":
            return

        try:
            signature = inspect.signature(func)
        except (TypeError, ValueError):
            return

        defaulted_params = [
            param
            for param in signature.parameters.values()
            if param.default is not inspect.Parameter.empty
            and param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        if not defaulted_params:
            return

        expanded_examples = [
            example
            for example in dataset.examples
            if isinstance(example.input_data, CollectionsMapping)
            and (
                force_expand_input_mapping
                or self._should_expand_input_mapping(func, example.input_data)
            )
        ]
        if not expanded_examples:
            return

        input_keys = {
            key for example in expanded_examples for key in example.input_data.keys()
        }

        import warnings

        for param in defaulted_params:
            if param.name in input_keys:
                continue

            metadata_count = sum(
                1
                for example in expanded_examples
                if example.metadata and param.name in example.metadata
            )
            if metadata_count <= 0:
                continue

            default_repr = repr(param.default)
            if len(default_repr) > 120:
                default_repr = f"{default_repr[:117]}..."
            message = (
                f"Evaluation dataset field '{param.name}' is present as a "
                f"metadata/top-level row field in {metadata_count} example(s), "
                f"but function parameter '{param.name}' is absent from every "
                "input_data mapping used for context-mode dict expansion. The "
                f"function will use its signature default {default_repr} for "
                f"'{param.name}'. Move '{param.name}' inside the row's 'input' "
                "object to bind it to the function; keep a top-level copy only "
                "when metric functions need metadata."
            )
            warnings.warn(message, UserWarning, stacklevel=3)
            logger.warning("%s", message)

    def _compute_success_rate(
        self,
        outputs: list[Any],
        expected: list[Any],
        errors: list[str | None],
        **kwargs,
    ) -> float:
        """Default success rate metric."""
        if not errors:
            return 1.0

        success_count = sum(1 for error in errors if error is None)
        return success_count / len(errors)

    def _compute_error_rate(
        self,
        outputs: list[Any],
        expected: list[Any],
        errors: list[str | None],
        **kwargs,
    ) -> float:
        """Default error rate metric."""
        if not errors:
            return 0.0

        error_count = sum(1 for error in errors if error is not None)
        return error_count / len(errors)

    def _compute_avg_output_length(
        self,
        outputs: list[Any],
        expected: list[Any],
        errors: list[str | None],
        **kwargs,
    ) -> float:
        """Default average output length metric."""
        valid_outputs = [
            out
            for out, err in zip(outputs, errors, strict=False)
            if err is None and out is not None
        ]

        if not valid_outputs:
            return 0.0

        lengths = []
        for output in valid_outputs:
            if isinstance(output, str):
                lengths.append(len(output))
            elif hasattr(output, "__len__"):
                lengths.append(len(output))

        return sum(lengths) / len(lengths) if lengths else 0.0

    @staticmethod
    def _mean_example_cost(example_metrics: Any) -> float | None:
        total_cost = 0.0
        count = 0
        unmeasured_rows = 0
        for metrics in example_metrics:
            if (
                metrics
                and hasattr(metrics, "cost")
                and getattr(metrics, "measured", True)
            ):
                if getattr(metrics.cost, "unmeasured", False):
                    # No captured usage: unknown, not $0 (#2517).
                    unmeasured_rows += 1
                    continue
                total_cost += metrics.cost.total_cost
                count += 1
        if unmeasured_rows > 0:
            # Some row's cost is unknown: the mean of the rest is a
            # partial estimate, not the trial's cost (#2517).
            return None
        if count == 0:
            # Rows exist but none carries a cost measurement (e.g.
            # every example errored): unknown, not $0 (#2517).
            return None
        return total_cost / count

    def _compute_cost(
        self,
        outputs: list[Any],
        expected: list[Any],
        errors: list[str | None],
        **context,
    ) -> float | None:
        """Default cost metric - extracts average per-example cost from context.

        Returns ``None`` when every measured example lacks a cost measurement
        (no usage was captured): the cost is unknown and ``compute_metrics``
        leaves the key out rather than reporting ``0.0`` (Traigent#2517).

        Averaged over every example with a recorded cost MEASUREMENT
        (``ExampleMetrics.measured``, Traigent#2160 sol re-review) -- NOT
        "successful examples only" (the original Traigent#1964 bug) and NOT
        "every example, period" (a regression introduced while fixing
        #1964: ``hasattr(metrics, "cost")`` is true for every
        ``ExampleMetrics``, measured or not, since ``cost`` is a dataclass
        field with a zero default -- so that check counted unmeasured rows
        too). A provider call that ERRORED can still have burned real,
        billable tokens before failing -- the LLM call itself succeeded and
        incurred cost; something downstream (output parsing, a scoring
        function, the eval harness) raised afterward -- and such a row IS
        ``measured=True``, so it stays counted (the #1964 fix). But a row
        whose call raised before producing any output at all
        (``LocalEvaluator._extract_llm_metrics_for_output``'s ``output is
        None`` guard) never had anything extracted; its zero cost is the
        ABSENCE of a measurement, not a real zero, and averaging it in drags
        the mean down for every trial with such a row -- zero is not neutral
        in a mean. Excluding genuinely-measured errored examples from both
        the numerator and denominator understated the trial's true cost (the
        original #1964 bug); including genuinely-unmeasured ones does the
        same in the opposite direction. Both disagreed with
        ``_compute_latency`` below about which examples exist in the same
        trial. See ``ExampleMetrics.measured`` and the reconciliation note on
        ``_compute_latency`` below for why the two functions use different
        (but equivalent-in-intent) "was this measured" predicates -- they
        operate on different data structures (``ExampleMetrics`` vs.
        ``ExampleResult``).
        """
        # Extract cost information from context (set by metrics tracker)
        if "example_metrics" in context and context["example_metrics"]:
            return self._mean_example_cost(context["example_metrics"])

        # Fallback: look for cost in context directly
        if "cost" in context:
            return float(context["cost"])
        if "total_cost" in context:
            return float(context["total_cost"])

        return 0.0

    def _compute_latency(
        self,
        outputs: list[Any],
        expected: list[Any],
        errors: list[str | None],
        **context,
    ) -> float:
        """Compute average latency (response time) in MILLISECONDS.

        A row whose agent reported its own ``response_time_ms`` contributes that
        value, including ``0``. Otherwise returns the average execution time
        across every example with a
        recorded, positive ``execution_time`` -- converted to ms, the
        canonical unit for the bare ``latency`` metric on EVERY lane (#1855):
        the hybrid lane already aggregates per-result ``latency_ms`` into
        ``metrics["latency"]`` and mirrors it to ``response_time_ms``
        (hybrid_api.py), and the schema timing vocabulary treats ``_ms`` names
        as canonical. Before #1855 this builtin returned SECONDS, so a local
        run and a hybrid run disagreed 1000x under the same metric key and the
        results table could not label the unit truthfully. All inputs below
        are wall-clock seconds (``execution_time``; ``avg_response_time`` per
        ``avg_response_time_seconds``), hence the uniform conversion.

        NOTE (Traigent#1964): despite the name, this filter is NOT "successful
        examples" -- it is ``execution_time > 0``, independent of error status.
        An example that errored after real wall-clock time elapsed (e.g. the
        provider call itself succeeded and only a later step failed) still
        contributes its measured time, which is the behaviour actually wanted:
        that time was genuinely spent. ``_compute_cost`` above uses the same
        "did we get a real measurement" gate rather than an error-based one,
        so the two per-trial metrics now agree on which examples exist.

        RECONCILIATION (Traigent#2160 sol re-review): this function and
        ``_compute_cost`` above use two DIFFERENT-LOOKING "was this
        measured" predicates -- ``execution_time > 0`` here vs. the explicit
        ``ExampleMetrics.measured`` flag there -- but they express the SAME
        intent on two DIFFERENT data structures, and neither is a
        magnitude-based heuristic pretending to substitute for the other:

        * This function reads ``ExampleResult.execution_time`` (wall-clock
          time to run the example, set REGARDLESS of whether the call
          succeeded). The only zero-producing constructors are the
          ``_create_failed_example_result`` methods on ``BaseEvaluator`` and
          ``SimpleScoringEvaluator`` (a top-level concurrent-batch exception
          caught OUTSIDE the per-example timer), which hardcode
          ``execution_time=0.0`` specifically to mean "never timed" -- every
          other constructor passes a real, measured ``time.time() -
          start_time`` delta, which is essentially always positive. So
          ``execution_time > 0`` reliably means "this example was actually
          timed" for this data structure; it is not approximating anything.
        * ``_compute_cost`` reads ``ExampleMetrics.cost``, where a magnitude
          check would be WRONG: a genuinely free/self-hosted model can
          legitimately cost exactly ``0.0`` after a real measurement, so
          "cost > 0" would misclassify a true zero as unmeasured. Hence the
          explicit ``measured`` boolean instead of inferring it from
          magnitude.

        Both predicates answer "did we get a real measurement for this
        example," each in the way its own data model actually supports --
        which is exactly what keeps the two per-trial metrics agreeing on
        which examples exist, the property Traigent#1964 established.
        """
        if "example_results" in context:
            example_results = context["example_results"]
            if example_results:
                response_times = [
                    value
                    for r in example_results
                    if (value := row_response_time_ms(r)) is not None
                ]
                if response_times:
                    return float(sum(response_times) / len(response_times))

        # The non-detailed lane keeps no example rows; its per-row metrics hold
        # the reported value or, without one, the SDK's wall time.
        measured = [
            m.response.response_time_ms
            for m in context.get("example_metrics") or []
            if m.response.response_time_reported or m.response.response_time_ms > 0
        ]
        if measured and not context.get("example_results"):
            return float(sum(measured) / len(measured))

        # Fallback: look for latency in context directly (seconds; see above)
        if "latency" in context:
            return float(context["latency"]) * 1000.0
        if "avg_response_time" in context:
            return float(context["avg_response_time"]) * 1000.0

        return 0.0

    # Common evaluation methods to reduce duplication in subclasses

    @staticmethod
    def _first_invalid_user_metric(
        candidate: Mapping[Any, Any],
    ) -> tuple[Any, Any, bool] | None:
        """Return ``(key, value, key_invalid)`` for the first entry breaking the wire rule.

        ``key_invalid`` is True when the key is not a wire-valid metric name, False
        when the key is fine but the value is not a finite non-bool number.
        """
        for key, value in candidate.items():
            if not isinstance(key, str) or not USER_METRIC_KEY_PATTERN.fullmatch(key):
                return key, value, True
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                return key, value, False
        return None

    @staticmethod
    def _warn_rejected_user_metric(
        raw: Any, key: Any, value: Any, key_invalid: bool
    ) -> None:
        """Log the single near-miss warning for a rejected ``(output, metrics)`` tuple."""
        if key_invalid:
            logger.warning(
                "Return value %r looks like an (output, metrics) tuple but "
                "key %r is not a wire-valid metric name (must match "
                "%s, ASCII); the tuple was NOT treated as (output, metrics) "
                "and is passed through as raw output.",
                raw,
                key,
                USER_METRIC_KEY_PATTERN.pattern,
            )
            return
        logger.warning(
            "Return value %r looks like an (output, metrics) tuple but "
            "value %r for key %r is not a finite number (got %s); the "
            "tuple was NOT treated as (output, metrics) and is passed "
            "through as raw output.",
            raw,
            value,
            key,
            type(value).__name__,
        )

    @staticmethod
    def _unpack_user_metrics(
        raw: Any, *, warn: bool = True
    ) -> tuple[Any, dict[str, float] | None]:
        """Split a decorated function's return into (output, per-example metrics).

        Strict, conservative unpack rule (back-compat is absolute): the return
        is unpacked ONLY when ``raw`` is EXACTLY a length-2 ``tuple`` whose
        second element is a ``Mapping`` with all-wire-valid keys (every key is a
        ``str`` matching :data:`USER_METRIC_KEY_PATTERN`, the ASCII identifier
        pattern that exactly mirrors the ``MeasuresDict`` wire contract — NOT
        ``str.isidentifier()``, which accepts Unicode identifiers the wire
        rejects) and all-numeric (``int``/``float``, excluding ``bool``)
        values. In that case element ``[0]`` becomes the output used for ALL
        downstream purposes (accuracy comparison, ``actual_output`` storage,
        scoring functions) and element ``[1]`` becomes the per-example user
        metrics dict.

        EVERY other shape is left untouched and returned as raw output with no
        user metrics — longer/shorter tuples, a non-tuple, a ``[1]`` that is not
        a Mapping (e.g. a list), a Mapping with any non-``str`` key or any key
        rejected by :data:`USER_METRIC_KEY_PATTERN` (e.g. ``"bad-key"`` or the
        Unicode identifier ``"π_metric"``), or a Mapping with any non-numeric /
        ``bool``
        value. This makes the rule idempotent: an already-unpacked output (whose
        ``[0]`` is not itself such a 2-tuple) is a no-op, so calling this at more
        than one boundary is safe.

        NEAR-MISS warning (no behavior change): when ``raw`` IS a 2-tuple whose
        ``[1]`` is a Mapping but a key or value fails the strict rule (e.g.
        ``("YES", {"bad-key": 1.0})`` or a ``bool`` / non-numeric value), the
        user almost certainly meant ``(output, metrics)`` — leaving it raw
        silently poisons their accuracy. Exactly ONE ``WARNING`` is logged naming
        the FIRST offending key/value and stating the tuple was NOT treated as
        ``(output, metrics)`` and why. Shapes that are silent by design (a plain
        return, a 3-tuple, a tuple whose ``[1]`` is a list) carry no intent to
        ship metrics and are NOT warned — warning there would be noise.

        The numeric values are coerced to ``float`` so they aggregate by mean and
        satisfy the ``MeasuresDict`` numeric contract downstream.

        Args:
            raw: The raw value returned by the user's decorated function.

        Returns:
            ``(output, user_metrics)`` where ``user_metrics`` is ``None`` unless
            the strict 2-tuple shape matched.
        """
        if not (type(raw) is tuple and len(raw) == 2):
            return raw, None
        output, candidate = raw
        if not isinstance(candidate, Mapping):
            return raw, None
        # The shape is a NEAR-MISS: a 2-tuple whose [1] is a Mapping, i.e. the
        # user almost certainly intended (output, metrics). If any key/value
        # fails the strict wire rule the tuple is left as RAW output for absolute
        # back-compat — but that silently poisons the user's accuracy (the raw
        # tuple becomes the output) with zero signal. Surface exactly ONE warning
        # naming the FIRST offender and stating why; behavior is unchanged.
        violation = BaseEvaluator._first_invalid_user_metric(candidate)
        if violation is not None:
            if warn:
                BaseEvaluator._warn_rejected_user_metric(raw, *violation)
            return raw, None
        user_metrics = {key: float(value) for key, value in candidate.items()}
        return output, user_metrics

    def _merge_user_metrics(
        self,
        target: dict[str, Any],
        user_metrics: dict[str, float] | None,
        *,
        context: str,
        extra_reserved: frozenset[str] | None = None,
    ) -> None:
        """Merge per-example user metrics into ``target`` without overriding.

        User keys are first-class but NEVER override an evaluator-computed key.
        Guards, applied regardless of merge ordering or ``setdefault`` timing (so
        a reserved key is protected even when the evaluator writes it AFTER this
        merge):

        * a key in :data:`RESERVED_METRIC_KEYS` OR in ``extra_reserved`` is
          skipped and warning-logged — the user asked for a key they cannot have
          (e.g. ``success_rate``, ``latency``, ``examples_attempted``, or a
          runtime-only evaluator-computable name such as the RAGAS metric
          ``context_precision``). ``extra_reserved`` defaults to this evaluator's
          own metric-registry + RAGAS names;
        * a key already present in ``target`` is skipped (the evaluator's own
          value wins).

        Unlike the shared aggregator's DEBUG split, the reserved-key skip here
        WARNS: this method receives the GENUINELY user-supplied tuple dict, so a
        collision is a real user mistake worth surfacing.
        """
        if not user_metrics:
            return
        reserved_extra = (
            extra_reserved
            if extra_reserved is not None
            else self._evaluator_computable_metric_names()
        )
        for key, value in user_metrics.items():
            if is_reserved_metric_key(key) or key in reserved_extra:
                logger.warning(
                    "Skipping user metric %r (%s): %r is a reserved "
                    "evaluator-computed key and cannot be overwritten",
                    key,
                    context,
                    key,
                )
                continue
            if key in target:
                logger.debug(
                    "Skipping user metric %r (%s): evaluator already set it to %r",
                    key,
                    context,
                    target[key],
                )
                continue
            target[key] = value

    def _prepare_call_arguments(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        input_data: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Determine call arguments based on injection mode.

        Args:
            func: Function to call
            config: Configuration parameters
            input_data: Input data for the function

        Returns:
            Tuple of (positional_args, keyword_args)
        """
        injection_mode = getattr(func, "_traigent_injection_mode", "context")
        return prepare_call_arguments(
            func,
            config,
            input_data,
            injection_mode=injection_mode,
            # Pass the BOUND method so subclass dispatch is honoured for BOTH a
            # @staticmethod override (descriptor returns the plain (func, payload)
            # function) AND a regular-method override (descriptor binds ``self``,
            # leaving (func, payload) to fill). ``type(self)._should_expand_...``
            # would hand ``prepare_call_arguments`` an UNBOUND function, so a
            # regular-method override would receive ``func`` as ``self`` -> wrong
            # args / TypeError. The bound form is bit-identical for the current
            # staticmethod and correct for either override style.
            should_expand=self._should_expand_input_mapping,
        )

    async def _execute_async_with_timeout(
        self,
        func: Callable[..., Any],
        call_args: tuple[Any, ...],
        call_kwargs: dict[str, Any],
    ) -> Any:
        """Execute async function with optional timeout.

        Args:
            func: Async function to execute
            call_args: Positional arguments
            call_kwargs: Keyword arguments

        Returns:
            Function output
        """
        if not self.timeout:
            return await func(*call_args, **call_kwargs)

        # ``wait_for`` runs the user's coroutine in its OWN Task, and CPython's
        # Task step treats KeyboardInterrupt/SystemExit specially: it stores the
        # exception on the future *and re-raises it out of the step*. That
        # re-raise unwinds the event loop itself — ``_run_once`` →
        # ``run_forever`` → ``run_until_complete`` — past every awaiting frame.
        #
        # So a user pressing Ctrl-C inside an async agent function tore the loop
        # down from under the optimizer. The orchestrator's interrupt handler
        # still received its copy through the future and dutifully finalized a
        # partial result, but that result had nowhere left to be returned to.
        # The completed trials were on disk with no handle to reach them.
        #
        # Capture those two inside the Task and re-raise below, in a frame the
        # caller's handlers actually cover. ``CancelledError`` is deliberately
        # NOT captured: it must stay cooperative, and asyncio does not re-raise
        # it out of the loop the way it does these two.
        async def _contained() -> Any:
            try:
                return await func(*call_args, **call_kwargs)
            except (KeyboardInterrupt, SystemExit) as exc:
                return _TaskBoundaryInterrupt(exc)

        outcome = await asyncio.wait_for(_contained(), timeout=self.timeout)
        if type(outcome) is _TaskBoundaryInterrupt:
            raise outcome.exc
        return outcome

    @staticmethod
    def _call_with_trial_config(
        func: Callable[..., Any],
        config: dict[str, Any],
        call_args: tuple[Any, ...],
        call_kwargs: dict[str, Any],
        trial_ctx: Any | None,
    ) -> Any:
        from traigent.config.context import ConfigurationContext, set_trial_context
        from traigent.config.context import trial_context as trial_context_var

        # Re-establish the explicit trial context in the copied context.
        trial_token = None
        if trial_ctx is not None:
            trial_token = set_trial_context(trial_ctx)
        try:
            with ConfigurationContext(config):
                try:
                    return func(*call_args, **call_kwargs)
                except (KeyboardInterrupt, SystemExit) as exc:
                    # Keep BaseException-valued worker failures from
                    # crossing an asyncio Future/Task boundary.  The
                    # caller unwraps this marker in its own frame.
                    return _TaskBoundaryInterrupt(exc)
        finally:
            if trial_token is not None:
                trial_context_var.reset(trial_token)

    def _retire_stuck_lane(self, lane: _SyncLane) -> bool:
        """Free a timed-out worker's lane while its thread keeps running.

        Returns False (lane stays held, remembered for later promotion) once
        ``max_stuck_workers`` abandoned threads are already running, which
        bounds thread accumulation.
        """
        with self._stuck_lock:
            if lane.released:
                return False
            lane.timed_out = True
            if self._stuck_workers >= self._max_stuck_workers:
                self._held_timed_out.append(lane)
                return False
            self._mark_retired_locked(lane)
            stuck = self._stuck_workers
        self._release_semaphore()
        logger.warning(
            "Retired lane of a timed-out sync worker (%d/%d stuck workers)",
            stuck,
            self._max_stuck_workers,
        )
        return True

    def _mark_retired_locked(self, lane: _SyncLane) -> None:
        lane.retired = True
        lane.released = True
        self._stuck_workers += 1

    def _release_semaphore(self) -> None:
        try:
            self._sync_worker_slots.release()
        except ValueError:  # pragma: no cover - defensive guard
            logger.error("Sync evaluator worker lane released twice")

    def _release_sync_lane(self, lane: _SyncLane) -> None:
        """Release a lane once; settle stuck accounting for retired lanes."""
        release_slot = False
        with self._stuck_lock:
            if lane.retired:
                self._stuck_workers -= 1
                lane.retired = False
                # Capacity returned: a timed-out worker still holding its lane
                # can now be retired so later examples are not blocked.
                while self._held_timed_out:
                    held = self._held_timed_out.pop(0)
                    if not held.released:
                        self._mark_retired_locked(held)
                        release_slot = True
                        break
            elif not lane.released:
                lane.released = True
                if lane.timed_out and lane in self._held_timed_out:
                    self._held_timed_out.remove(lane)
                release_slot = True
        if release_slot:
            self._release_semaphore()

    def _lane_holding_timed_out_count(self) -> int:
        """Timed-out sync workers that still hold a lane (not retired)."""
        with self._stuck_lock:
            return len(self._held_timed_out)

    def _on_sync_worker_done(
        self,
        done_future: Any,
        worker_done_callback: Callable[[], None] | None,
        lane: _SyncLane,
    ) -> None:
        """Observe worker failures and release its evaluator lane."""
        try:
            done_future.exception()
        except (asyncio.CancelledError, concurrent.futures.CancelledError):
            # The result is observed here; callers that were still
            # awaiting the wrapped Future receive the same failure.
            pass
        self._release_sync_lane(lane)
        if worker_done_callback is not None:
            try:
                worker_done_callback()
            except BaseException:
                # Cleanup runs from the executor callback thread and
                # must never turn into an unobserved callback failure.
                logger.exception("Sync worker cleanup callback failed")

    @staticmethod
    def _consume_late_future_result(done_future: asyncio.Future[Any]) -> None:
        """Prevent a timed-out worker exception from becoming unobserved."""
        try:
            done_future.exception()
        except (asyncio.CancelledError, concurrent.futures.CancelledError):
            pass

    async def _await_sync_worker_output(
        self,
        future: Any,
        async_future: asyncio.Future[Any],
        apply_timeout: bool,
    ) -> tuple[Any, str | None]:
        """Await a shielded worker future; ``(None, message)`` on timeout."""
        # A timeout must not cancel a worker that is already running, and
        # task cancellation must not release its sample admission while
        # that worker can still execute.  Shielding the wrapped future
        # gives both paths an explicit ownership boundary.
        if not (apply_timeout and self.timeout):
            return await asyncio.shield(async_future), None
        try:
            output = await asyncio.wait_for(
                asyncio.shield(async_future), timeout=self.timeout
            )
        except TimeoutError:
            if not future.cancel() and not future.done():
                mark_capture_incomplete(future)
            # A running thread cannot be interrupted.  The worker
            # completion callback retains the lane and any sample
            # admission until it settles, while this caller gets
            # its timeout at the configured wall-clock boundary.
            error_msg = f"{EXAMPLE_TIMEOUT_ERROR_PREFIX} {self.timeout}s"
            logger.warning(error_msg)
            return None, error_msg
        return output, None

    async def _execute_sync_in_thread(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        call_args: tuple[Any, ...],
        call_kwargs: dict[str, Any],
        executor: Any | None,
        trial_ctx: Any | None,
        worker_started_callback: Callable[[], None] | None = None,
        worker_done_callback: Callable[[], None] | None = None,
        apply_timeout: bool = True,
        bound_lane_wait: bool = False,
    ) -> tuple[Any, str | None]:
        """Execute sync function in thread pool with context propagation.

        Args:
            func: Sync function to execute
            config: Configuration for context
            call_args: Positional arguments
            call_kwargs: Keyword arguments
            executor: Optional thread pool executor
            trial_ctx: Trial context to propagate to thread
            bound_lane_wait: Bound worker-lane admission for public evaluations

        Returns:
            Tuple of (output, error_message)
        """
        caller_context = copy_context()

        def call_with_config() -> Any:
            # Match ``asyncio.to_thread`` context propagation for every sync
            # callable, including custom evaluators.
            return caller_context.run(
                self._call_with_trial_config,
                func,
                config,
                call_args,
                call_kwargs,
                trial_ctx,
            )

        temporary_executor = None
        submit_executor = executor

        if submit_executor is None:
            from concurrent.futures import ThreadPoolExecutor

            temporary_executor = ThreadPoolExecutor(max_workers=1)
            submit_executor = temporary_executor

        slot_acquired = False
        try:
            lane_timeout = (
                self.timeout
                if bound_lane_wait and apply_timeout and self.timeout
                else None
            )
            slot_acquired = await self._acquire_sync_worker_slot(lane_timeout)
            if not slot_acquired:
                stuck = self._lane_holding_timed_out_count()
                if stuck:
                    error_msg = (
                        f"{EXAMPLE_LANE_UNAVAILABLE_ERROR_PREFIX} after "
                        f"{self.timeout}s: {stuck} timed-out "
                        "worker(s) still running"
                    )
                else:
                    # Plain contention (no timed-out worker involved) is not
                    # timeout-caused and must not be counted as one.
                    error_msg = f"Sync evaluator worker lane busy after {self.timeout}s"
                logger.warning(error_msg)
                return None, error_msg
            future = submit_executor.submit(call_with_config)
            if worker_started_callback is not None:
                worker_started_callback()

            lane = _SyncLane()

            def on_worker_done(done_future: Any) -> None:
                self._on_sync_worker_done(done_future, worker_done_callback, lane)

            future.add_done_callback(on_worker_done)
            slot_acquired = False
            async_future = asyncio.wrap_future(future)

            async_future.add_done_callback(self._consume_late_future_result)

            # A timeout must not cancel a worker that is already running, and
            # task cancellation must not release its sample admission while
            # that worker can still execute.  Shielding the wrapped future
            # gives both paths an explicit ownership boundary.
            # ``shield`` leaves the wrapped worker future alive.  Return
            # cancellation promptly; its completion callback owns lane
            # release and any deferred lease cleanup.
            output, timeout_error = await self._await_sync_worker_output(
                future, async_future, apply_timeout
            )
            if timeout_error is not None:
                if not future.done():
                    self._retire_stuck_lane(lane)
                return None, timeout_error

            if type(output) is _TaskBoundaryInterrupt:
                raise output.exc
            return output, None
        finally:
            if slot_acquired:
                self._sync_worker_slots.release()
            if temporary_executor is not None:
                temporary_executor.shutdown(wait=False, cancel_futures=True)

    def _check_api_key_error(self, error: Exception) -> None:
        """Check if exception is an API key error and raise APIKeyError if so.

        Args:
            error: The exception to check

        Raises:
            APIKeyError: If the error appears to be API key related
        """
        if is_provider_api_key_failure(error):
            raise APIKeyError.from_provider_error(error) from error

    async def _execute_function(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        input_data: dict[str, Any],
        executor: Any | None = None,
        worker_started_callback: Callable[[], None] | None = None,
        worker_done_callback: Callable[[], None] | None = None,
        bound_lane_wait: bool = False,
    ) -> tuple[Any, str | None]:
        """Run one example's agent call, attributing provider attempts to it.

        Attempts made inside belong to this example; if the agent
        reports its own total cost (``with_usage``) that report covers them.
        """
        from traigent.utils.langchain_interceptor import example_slot
        from traigent.utils.vendor_retry import mark_if_agent_reported_cost

        with example_slot() as slot:
            output, error = await self._execute_function_unattributed(
                func,
                config,
                input_data,
                executor,
                worker_started_callback,
                worker_done_callback,
                bound_lane_wait,
            )
            if error is None:
                # Same unwrap the evaluator applies later, so a supported
                # ``(with_usage(...), {metrics})`` return is recognised too.
                unwrapped, _ = self._unpack_user_metrics(output, warn=False)
                mark_if_agent_reported_cost(slot, unwrapped)
            return output, error

    def _log_function_failure(
        self, exc: BaseException, error_msg: str, config: dict[str, Any]
    ) -> None:
        """Log a user-function failure with its class and call stack (#3274).

        The stack is logged once per (trial, exception class) at WARNING;
        repeats for later examples of the same trial log one line at DEBUG so N
        failing examples do not produce N tracebacks. The stack lists file,
        line and function only -- never source lines, which can hold literals
        the pattern-based redactor cannot recognise -- and every text goes
        through the SDK redaction helper because exception messages come from
        user code and may carry customer data.
        """
        from traigent.config.context import get_trial_context

        trial_ctx = get_trial_context() or {}
        trial_id = trial_ctx.get("trial_id")
        if trial_id is None:
            # No trial scope: the config object handed to every example of one
            # evaluate() call identifies that call. The dict value keeps the
            # config alive so its id cannot be reused by a later call.
            trial_id = id(config)
        key = (trial_id, type(exc))
        seen = self.__dict__.setdefault("_logged_function_failures", {})
        if key in seen:
            logger.debug(redact_sensitive_text(error_msg))
            return
        seen[key] = config
        frames = "\n".join(
            f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}'
            for frame in traceback.extract_tb(exc.__traceback__)
        )
        logger.warning(
            "%s\nTraceback (most recent call last):\n%s",
            redact_sensitive_text(error_msg),
            redact_sensitive_text(frames),
        )

    async def _execute_function_unattributed(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        input_data: dict[str, Any],
        executor: Any | None = None,
        worker_started_callback: Callable[[], None] | None = None,
        worker_done_callback: Callable[[], None] | None = None,
        bound_lane_wait: bool = False,
    ) -> tuple[Any, str | None]:
        """Execute function with configuration context and timeout.

        This method encapsulates the common pattern of:
        1. Setting up configuration context
        2. Handling async vs sync functions
        3. Applying timeouts
        4. Error handling

        Args:
            func: Function to execute
            config: Configuration parameters
            input_data: Input data for the function
            executor: Optional thread pool executor for sync functions
            bound_lane_wait: Whether sync worker admission honors ``timeout``

        Returns:
            Tuple of (output, error_message)
        """
        try:
            from traigent.config.context import ConfigurationContext, get_trial_context

            trial_ctx = get_trial_context()
            call_args, call_kwargs = self._prepare_call_arguments(
                func, config, input_data
            )

            with ConfigurationContext(config):
                if is_coroutine_callable(func):
                    output = await self._execute_async_with_timeout(
                        func, call_args, call_kwargs
                    )
                else:
                    output, error = await self._execute_sync_in_thread(
                        func,
                        config,
                        call_args,
                        call_kwargs,
                        executor,
                        trial_ctx,
                        worker_started_callback,
                        worker_done_callback,
                        bound_lane_wait=bound_lane_wait,
                    )
                    if error:
                        return None, error

            await self._apply_mock_delay_if_enabled()
            return output, None

        except ConfigurationError:
            raise
        except TimeoutError:
            error_msg = f"{EXAMPLE_TIMEOUT_ERROR_PREFIX} {self.timeout}s"
            logger.warning(error_msg)
            return None, error_msg
        except (FriendlyTraigentError, CoreTraigentError):
            raise
        except Exception as e:
            self._check_api_key_error(e)
            error_msg = function_call_failure_text(
                e, f"Function call failed: {type(e).__name__}: {e}"
            )
            self._log_function_failure(e, error_msg, config)
            return None, error_msg

    async def _evaluate_single_non_detailed(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        example: EvaluationExample,
        index: int,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        sample_lease: SampleBudgetLease | None = None,
        execution_budget_lease: SampleBudgetLease | None = None,
    ) -> tuple[Any, str | None]:
        """Run one example inside its own capture-ownership scope (#2444)."""
        with capture_owner(index):
            return await self._evaluate_single_non_detailed_owned(
                func,
                config,
                example,
                index,
                progress_callback,
                sample_lease,
                execution_budget_lease,
            )

    async def _evaluate_single_non_detailed_owned(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        example: EvaluationExample,
        index: int,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        sample_lease: SampleBudgetLease | None = None,
        execution_budget_lease: SampleBudgetLease | None = None,
    ) -> tuple[Any, str | None]:
        """Evaluate a single example in non-detailed mode with tracing."""
        example_id = _example_correlation_key(example, index)
        start_time = time.time()
        cleanup_boundary = self._new_sample_lease_cleanup_boundary(
            sample_lease, execution_budget_lease
        )

        try:
            with self._example_trace_context(example_id, index, example) as span:
                output, error = await self._execute_function(
                    func,
                    config,
                    example.input_data,
                    executor=None,
                    worker_started_callback=cleanup_boundary.worker_started,
                    worker_done_callback=cleanup_boundary.worker_done,
                    bound_lane_wait=True,
                )
                execution_time = time.time() - start_time
                _record_row_wall_time(index, execution_time)

                if span is not None:
                    _, record_fn, available = _get_tracing_functions()
                    if available and record_fn is not None:
                        record_fn(
                            span,
                            success=(error is None),
                            actual_output=output,
                            error=error,
                            execution_time=execution_time,
                        )
        except asyncio.CancelledError:
            cleanup_boundary.cancel()
            raise

        if sample_lease:
            sample_lease.mark_completed()
        if progress_callback:
            progress_callback(
                index,
                self._build_non_detailed_progress_payload(
                    example, index, output, error
                ),
            )

        return output, error

    def _resume_prefilled_example(
        self,
        config: dict[str, Any],
        example: EvaluationExample,
        index: int,
        detailed: bool,
    ) -> ExampleResult | None:
        """A completed example result from a resumed prior trial, or None.

        Only in detailed mode, and only when the stored row's example id, input
        and expected output equal this row's (#2541). The row is not executed and
        takes no sample budget.
        """
        prefill = _RESUME_PREFILL.get()
        if prefill is None or not detailed:
            return None
        identity = result_identity_fields(example, f"example_{index}")
        stored = prefill.lookup(
            config, identity["example_id"], example.input_data, example.expected_output
        )
        if stored is None:
            return None
        return stamp_row_index(
            ExampleResult(
                **identity,
                input_data=example.input_data,
                expected_output=example.expected_output,
                actual_output=stored["actual_output"],
                metrics=dict(stored["metrics"]),
                execution_time=float(stored.get("execution_time") or 0.0),
                success=True,
                error_message=None,
                metadata={
                    **(example.metadata.copy() if example.metadata else {}),
                    "resumed_example_from_prior_run": True,
                    **_stored_unmeasured_keys_metadata(stored),
                },
            ),
            index,
        )

    async def _evaluate_batch_sequential(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        dataset: Dataset,
        sample_lease: SampleBudgetLease | None,
        detailed: bool,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        execution_budget_lease: SampleBudgetLease | None = None,
    ) -> tuple[list[Any], list[str | None], list[ExampleResult | None], int, bool]:
        """Evaluate dataset sequentially (max_workers=1)."""
        outputs: list[Any] = []
        errors: list[str | None] = []
        example_results: list[ExampleResult | None] = []
        consumed = 0
        exhausted = False

        try:
            for i, example in enumerate(dataset.examples):
                prefilled = self._resume_prefilled_example(config, example, i, detailed)
                if prefilled is not None:
                    example_results.append(prefilled)
                    outputs.append(prefilled.actual_output)
                    errors.append(None)
                    consumed += 1
                    continue
                if sample_lease and not sample_lease.try_take(1):
                    exhausted = True
                    break

                await self._evaluate_sequential_example(
                    func,
                    config,
                    example,
                    i,
                    dataset,
                    sample_lease,
                    detailed,
                    progress_callback,
                    execution_budget_lease,
                    outputs,
                    errors,
                    example_results,
                )

                consumed += 1
        except TrialPrunedError as e:
            # Attach partial results that were collected before pruning
            if detailed:
                collected_results = [r for r in example_results if r is not None]
                if collected_results or e.example_results:
                    e.example_results = collected_results + list(e.example_results)
            raise

        return outputs, errors, example_results, consumed, exhausted

    async def _evaluate_sequential_example(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        example: EvaluationExample,
        index: int,
        dataset: Dataset,
        sample_lease: SampleBudgetLease | None,
        detailed: bool,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        execution_budget_lease: SampleBudgetLease | None,
        outputs: list[Any],
        errors: list[str | None],
        example_results: list[ExampleResult | None],
    ) -> None:
        """Evaluate one example of the sequential path and record its outcome."""
        if detailed:
            result = await self._evaluate_single_detailed(
                func,
                config,
                example,
                index,
                dataset,
                executor=None,
                progress_callback=progress_callback,
                sample_lease=sample_lease,
                execution_budget_lease=execution_budget_lease,
            )
            example_results.append(result)
            outputs.append(result.actual_output)
            errors.append(result.error_message)
        else:
            output, error = await self._evaluate_single_non_detailed(
                func,
                config,
                example,
                index,
                progress_callback,
                sample_lease,
                execution_budget_lease,
            )
            outputs.append(output)
            errors.append(error)

    def _create_failed_example_result(
        self,
        example: EvaluationExample,
        index: int,
        error: Exception,
    ) -> ExampleResult:
        """Create ExampleResult for a failed concurrent evaluation."""
        return stamp_row_index(
            ExampleResult(
                **result_identity_fields(example, f"example_{index}"),
                input_data=example.input_data,
                expected_output=example.expected_output,
                actual_output=None,
                metrics={},
                execution_time=0.0,
                success=False,
                error_message=preserve_error_text(error),
                metadata=example.metadata.copy() if example.metadata else {},
            ),
            index,
        )

    def _process_concurrent_exception(
        self,
        result: Exception,
        index: int,
        dataset: Dataset,
        sample_lease: SampleBudgetLease | None,
        detailed: bool,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        outputs: list[Any],
        errors: list[str | None],
        example_results: list[ExampleResult | None],
    ) -> bool:
        """Process exception from concurrent evaluation. Returns True to skip."""
        if isinstance(result, asyncio.CancelledError):
            if sample_lease:
                sample_lease.rollback_uncompleted()
            if progress_callback:
                progress_callback(
                    index, {"success": False, "error": "sample_budget_cancelled"}
                )
            return True  # Skip this result

        if isinstance(result, (APIKeyError, FriendlyTraigentError, CoreTraigentError)):
            raise result

        if detailed:
            example = dataset.examples[index]
            failed_result = self._create_failed_example_result(example, index, result)
            example_results.append(failed_result)
        outputs.append(None)
        errors.append(preserve_error_text(result))
        if progress_callback:
            progress_callback(index, {"success": False, "error": str(result)})
        return False

    def _process_concurrent_success(
        self,
        result: Any,
        detailed: bool,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        index: int,
        example: EvaluationExample,
        outputs: list[Any],
        errors: list[str | None],
        example_results: list[ExampleResult | None],
    ) -> None:
        """Process successful result from concurrent evaluation."""
        if detailed:
            example_results.append(result)
            outputs.append(result.actual_output)
            errors.append(result.error_message)
        else:
            output, error = result
            outputs.append(output)
            errors.append(error)
            if progress_callback:
                progress_callback(
                    index,
                    self._build_non_detailed_progress_payload(
                        example, index, output, error
                    ),
                )

    async def _handle_task_result(
        self,
        task: asyncio.Task[Any],
        index: int,
        examples: list[EvaluationExample],
        detailed: bool,
        sample_lease: SampleBudgetLease | None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        outputs_by_index: dict[int, Any],
        errors_by_index: dict[int, str | None],
        example_results_by_index: dict[int, ExampleResult | None],
        pending_tasks: dict[asyncio.Task[Any], int],
    ) -> None:
        """Handle a completed task result, storing success or error appropriately."""
        try:
            result = task.result()
        except TrialPrunedError:
            await self._cancel_pending_tasks(pending_tasks, sample_lease)
            # The outer concurrent batch owns partial-row attachment. Attaching
            # here as well duplicates every completed row when it catches this.
            raise
        except asyncio.CancelledError:
            # S7497: CancelledError must be re-raised after cleanup
            if progress_callback:
                await self._safe_progress_callback(
                    progress_callback,
                    index,
                    {"success": False, "error": "sample_budget_cancelled"},
                    pending_tasks,
                    sample_lease,
                )
            raise  # Re-raise CancelledError to properly propagate cancellation
        except (FriendlyTraigentError, CoreTraigentError):
            await self._cancel_pending_tasks(pending_tasks, sample_lease)
            raise
        except Exception as exc:
            self._store_error_result(
                index,
                exc,
                examples,
                detailed,
                outputs_by_index,
                errors_by_index,
                example_results_by_index,
            )
            if sample_lease:
                sample_lease.mark_completed()
            if progress_callback:
                await self._safe_progress_callback(
                    progress_callback,
                    index,
                    {"success": False, "error": str(exc)},
                    pending_tasks,
                    sample_lease,
                )
            return  # Error stored, continue to next task

        # Success case.  The single-example executor marks the admission
        # before invoking progress callbacks; do not count it a second time.
        if sample_lease and not detailed:
            sample_lease.mark_completed()
        self._store_success_result(
            index,
            result,
            detailed,
            progress_callback,
            examples[index],
            outputs_by_index,
            errors_by_index,
            example_results_by_index,
            pending_tasks,
            sample_lease,
        )

    def _store_error_result(
        self,
        index: int,
        exc: Exception,
        examples: list[EvaluationExample],
        detailed: bool,
        outputs_by_index: dict[int, Any],
        errors_by_index: dict[int, str | None],
        example_results_by_index: dict[int, ExampleResult | None],
    ) -> None:
        """Store an error result in the result dictionaries."""
        if detailed:
            example = examples[index]
            example_results_by_index[index] = self._create_failed_example_result(
                example, index, exc
            )
        outputs_by_index[index] = None
        errors_by_index[index] = preserve_error_text(exc)

    def _store_success_result(
        self,
        index: int,
        result: Any,
        detailed: bool,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        example: EvaluationExample,
        outputs_by_index: dict[int, Any],
        errors_by_index: dict[int, str | None],
        example_results_by_index: dict[int, ExampleResult | None],
        pending_tasks: dict[asyncio.Task[Any], int],
        sample_lease: SampleBudgetLease | None,
    ) -> None:
        """Store a successful result in the result dictionaries."""
        if detailed:
            example_results_by_index[index] = result
            outputs_by_index[index] = result.actual_output
            errors_by_index[index] = result.error_message
        else:
            output, error = result
            outputs_by_index[index] = output
            errors_by_index[index] = error
            if progress_callback:
                # Note: This is sync in the original, we handle exceptions elsewhere
                progress_callback(
                    index,
                    self._build_non_detailed_progress_payload(
                        example, index, output, error
                    ),
                )

    async def _safe_progress_callback(
        self,
        progress_callback: Callable[[int, dict[str, Any]], Any],
        index: int,
        data: dict[str, Any],
        pending_tasks: dict[asyncio.Task[Any], int],
        sample_lease: SampleBudgetLease | None,
    ) -> None:
        """Call progress callback with exception handling."""
        try:
            progress_callback(index, data)
        except TrialPrunedError:
            await self._cancel_pending_tasks(pending_tasks, sample_lease)
            raise
        except Exception:
            await self._cancel_pending_tasks(pending_tasks, sample_lease)
            raise

    async def _cancel_pending_tasks(
        self,
        pending_tasks: dict[asyncio.Task[Any], int],
        sample_lease: SampleBudgetLease | None,
    ) -> None:
        """Cancel all pending tasks and rollback sample budget."""
        if not pending_tasks:
            return

        tasks_list = list(pending_tasks.keys())
        indices_list = list(pending_tasks.values())

        for task in tasks_list:
            task.cancel()

        results = await asyncio.gather(*tasks_list, return_exceptions=True)
        if sample_lease:
            for _index, result in zip(indices_list, results, strict=False):
                # Detailed executors and custom evaluators mark their own
                # terminal result before callbacks.  A non-detailed common
                # executor returns its tuple directly, so account for that
                # result here before returning all remaining admissions.
                if isinstance(result, tuple):
                    sample_lease.mark_completed()
            sample_lease.rollback_uncompleted()

    def _collect_partial_results(
        self,
        example_results_by_index: dict[int, ExampleResult | None],
    ) -> list[ExampleResult]:
        """Collect partial example results for pruned trials.

        Returns a list of non-None ExampleResult objects sorted by index.
        This is used to capture partial results when a trial is pruned early.
        """
        ordered_indices = sorted(example_results_by_index.keys())
        return [
            result
            for i in ordered_indices
            if (result := example_results_by_index[i]) is not None
        ]

    def _collect_ordered_results(
        self,
        outputs_by_index: dict[int, Any],
        errors_by_index: dict[int, str | None],
        example_results_by_index: dict[int, ExampleResult | None],
        detailed: bool,
    ) -> tuple[list[Any], list[str | None], list[ExampleResult | None]]:
        """Collect results in order by index."""
        ordered_indices = sorted(outputs_by_index.keys())
        outputs = [outputs_by_index[i] for i in ordered_indices]
        errors = [errors_by_index[i] for i in ordered_indices]
        if detailed:
            example_results = [example_results_by_index.get(i) for i in ordered_indices]
        else:
            example_results = []
        return outputs, errors, example_results

    async def _evaluate_batch(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        dataset: Dataset,
        *,
        sample_lease: SampleBudgetLease | None = None,
        detailed: bool = False,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None = None,
        execution_budget_lease: SampleBudgetLease | None = None,
    ) -> tuple[list[Any], list[str | None], list[ExampleResult | None], int, bool]:
        """Evaluate function on entire dataset with optional detailed tracking.

        This method implements the common pattern of:
        1. Sequential vs concurrent evaluation based on max_workers
        2. Optional detailed result tracking
        3. Error handling and result collection

        Args:
            func: Function to evaluate
            config: Configuration parameters
            dataset: Evaluation dataset
            detailed: Whether to create detailed ExampleResult objects

        Returns:
            Tuple of (outputs, errors, example_results)
            If detailed=False, example_results will be empty list
        """
        if sample_lease and sample_lease.remaining() <= 0:
            return [], [], [], 0, True

        if self.max_workers == 1:
            return await self._evaluate_batch_sequential(
                func,
                config,
                dataset,
                sample_lease,
                detailed,
                progress_callback,
                execution_budget_lease,
            )

        return await self._evaluate_batch_concurrent(
            func,
            config,
            dataset,
            sample_lease,
            detailed,
            progress_callback,
            execution_budget_lease,
        )

    async def _evaluate_batch_concurrent(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        dataset: Dataset,
        sample_lease: SampleBudgetLease | None,
        detailed: bool,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        execution_budget_lease: SampleBudgetLease | None = None,
    ) -> tuple[list[Any], list[str | None], list[ExampleResult | None], int, bool]:
        """Execute concurrent batch evaluation."""
        outputs_by_index: dict[int, Any] = {}
        errors_by_index: dict[int, str | None] = {}
        example_results_by_index: dict[int, ExampleResult | None] = {}
        examples = list(dataset.examples)
        semaphore = asyncio.Semaphore(self.max_workers)

        try:
            consumed, exhausted = await self._run_concurrent_tasks(
                func,
                config,
                dataset,
                examples,
                sample_lease,
                detailed,
                progress_callback,
                outputs_by_index,
                errors_by_index,
                example_results_by_index,
                semaphore,
                execution_budget_lease,
            )
        except TrialPrunedError as e:
            # Attach partial results that were collected before pruning
            if detailed:
                collected_results = self._collect_partial_results(
                    example_results_by_index
                )
                if collected_results or e.example_results:
                    e.example_results = collected_results + list(e.example_results)
            raise

        outputs, errors, example_results = self._collect_ordered_results(
            outputs_by_index, errors_by_index, example_results_by_index, detailed
        )

        if exhausted and progress_callback:
            progress_callback(
                consumed, {"success": None, "stop_reason": "sample_budget_exhausted"}
            )

        return outputs, errors, example_results, consumed, exhausted

    async def _handle_done_tasks(
        self,
        done: Any,
        examples: list[EvaluationExample],
        detailed: bool,
        sample_lease: SampleBudgetLease | None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        outputs_by_index: dict[int, Any],
        errors_by_index: dict[int, str | None],
        example_results_by_index: dict[int, ExampleResult | None],
        pending_tasks: dict[asyncio.Task[Any], int],
    ) -> int:
        handled = 0
        for task in done:
            index = pending_tasks.pop(task)
            await self._handle_task_result(
                task,
                index,
                examples,
                detailed,
                sample_lease,
                progress_callback,
                outputs_by_index,
                errors_by_index,
                example_results_by_index,
                pending_tasks,
            )
            handled += 1
        return handled

    @staticmethod
    def _store_prefilled_example(
        index: int,
        prefilled: Any,
        outputs_by_index: dict[int, Any],
        errors_by_index: dict[int, str | None],
        example_results_by_index: dict[int, ExampleResult | None],
    ) -> None:
        outputs_by_index[index] = prefilled.actual_output
        errors_by_index[index] = None
        example_results_by_index[index] = prefilled

    async def _evaluate_example_in_lane(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        dataset: Dataset,
        example: EvaluationExample,
        idx: int,
        *,
        detailed: bool,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        sample_lease: SampleBudgetLease | None,
        execution_budget_lease: SampleBudgetLease | None,
    ) -> Any:
        if detailed:
            return await self._evaluate_single_detailed(
                func,
                config,
                example,
                idx,
                dataset,
                executor=None,
                progress_callback=progress_callback,
                sample_lease=sample_lease,
                execution_budget_lease=execution_budget_lease,
            )
        cleanup_boundary = self._new_sample_lease_cleanup_boundary(
            sample_lease, execution_budget_lease
        )
        try:
            with capture_owner(idx):
                start_time = time.time()
                result = await self._execute_function(
                    func,
                    config,
                    example.input_data,
                    executor=None,
                    worker_started_callback=cleanup_boundary.worker_started,
                    worker_done_callback=cleanup_boundary.worker_done,
                    bound_lane_wait=True,
                )
                _record_row_wall_time(idx, time.time() - start_time)
                return result
        except asyncio.CancelledError:
            cleanup_boundary.cancel()
            raise

    async def _run_concurrent_tasks(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        dataset: Dataset,
        examples: list[EvaluationExample],
        sample_lease: SampleBudgetLease | None,
        detailed: bool,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        outputs_by_index: dict[int, Any],
        errors_by_index: dict[int, str | None],
        example_results_by_index: dict[int, ExampleResult | None],
        semaphore: asyncio.Semaphore,
        execution_budget_lease: SampleBudgetLease | None = None,
    ) -> tuple[int, bool]:
        """Run concurrent task scheduling and processing loop."""
        pending_tasks: dict[asyncio.Task[Any], int] = {}
        next_index = 0
        consumed = 0
        exhausted = False

        async def evaluate_with_semaphore(example: EvaluationExample, idx: int) -> Any:
            async with semaphore:
                return await self._evaluate_example_in_lane(
                    func,
                    config,
                    dataset,
                    example,
                    idx,
                    detailed=detailed,
                    progress_callback=progress_callback,
                    sample_lease=sample_lease,
                    execution_budget_lease=execution_budget_lease,
                )

        def schedule_more() -> bool:
            """Schedule more tasks. Returns True if budget exhausted."""
            nonlocal next_index, consumed
            while next_index < len(examples) and len(pending_tasks) < self.max_workers:
                prefilled = self._resume_prefilled_example(
                    config, examples[next_index], next_index, detailed
                )
                if prefilled is not None:
                    # Reused row (#2541): no execution, no sample budget.
                    self._store_prefilled_example(
                        next_index,
                        prefilled,
                        outputs_by_index,
                        errors_by_index,
                        example_results_by_index,
                    )
                    next_index += 1
                    consumed += 1
                    continue
                if sample_lease and not sample_lease.try_take(1):
                    return True
                example = examples[next_index]
                task = asyncio.create_task(evaluate_with_semaphore(example, next_index))
                pending_tasks[task] = next_index
                next_index += 1
            return False

        exhausted = schedule_more()

        try:
            while pending_tasks:
                done, _ = await asyncio.wait(
                    pending_tasks.keys(), return_when=asyncio.FIRST_COMPLETED
                )

                consumed += await self._handle_done_tasks(
                    done,
                    examples,
                    detailed,
                    sample_lease,
                    progress_callback,
                    outputs_by_index,
                    errors_by_index,
                    example_results_by_index,
                    pending_tasks,
                )

                if not exhausted:
                    exhausted = schedule_more()
        except asyncio.CancelledError:
            await self._cancel_pending_tasks(pending_tasks, sample_lease)
            raise

        return consumed, exhausted

    @staticmethod
    def _get_capture_key_context() -> Callable[[str], Any]:
        """Get capture_key context manager, with fallback noop if unavailable."""
        try:
            from traigent.utils.langchain_interceptor import capture_key

            return capture_key  # type: ignore[no-any-return]
        except Exception:
            from contextlib import contextmanager

            def noop_capture_key(_: str) -> Any:
                @contextmanager
                def _noop() -> Any:
                    yield

                return _noop()

            return noop_capture_key

    def _extract_original_prompt(self, input_data: Any) -> list[dict[str, Any]]:
        """Extract original prompt in messages format from input_data."""
        if isinstance(input_data, dict):
            if "messages" in input_data:
                return cast(list[dict[str, Any]], input_data["messages"])
            elif "text" in input_data:
                return [{"role": "user", "content": input_data["text"]}]
            else:
                return [{"role": "user", "content": str(input_data)}]
        return [{"role": "user", "content": str(input_data)}]

    def _extract_progress_call_metrics(
        self,
        example_id: str,
        example: EvaluationExample,
        result: ExampleResult,
        config: dict[str, Any],
        dataset: Dataset | None,
        example_index: int,
    ) -> Any:
        """Extract a progress measurement; local evaluation overrides ownership."""
        captured = get_captured_response_by_key(example_id)
        if captured is None:
            return None
        prompt_repr = (
            str(example.input_data)
            if not isinstance(example.input_data, dict)
            else str(example.input_data.get("text") or example.input_data)
        )
        return extract_llm_metrics(
            captured,
            model_name=config.get("model"),
            original_prompt=None,
            response_text=None,
            prompt_length=len(prompt_repr),
            response_length=(
                len(str(result.actual_output))
                if result.actual_output is not None
                else 0
            ),
        )

    def _extract_response_metrics(
        self,
        example_id: str,
        example: EvaluationExample,
        result: ExampleResult,
        config: dict[str, Any],
        *,
        dataset: Dataset | None = None,
        example_index: int = 0,
    ) -> tuple[dict[str, float], Any]:
        """Extract response metrics and return (metrics_payload_update, response_metrics)."""
        try:
            response_metrics = self._extract_progress_call_metrics(
                example_id, example, result, config, dataset, example_index
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to extract response metrics for example %s: %s", example_id, exc
            )
            return {}, None

        if response_metrics is None:
            return {}, None

        if not response_metrics.cost_measured:
            # Unknown cost (no usage, or usage no price covers): never write a
            # placeholder/partial number into the row or the progress payload;
            # carry the flag and the exact known floor only (#2444).
            from traigent.evaluators.metrics_tracker import (
                enforce_unknown_cost_invariant,
            )

            cost = response_metrics.cost
            floor = float(cost.known_cost) + (
                0.0 if cost.unmeasured else float(cost.total_cost)
            )
            result.metrics.update(
                {
                    "input_tokens": response_metrics.tokens.input_tokens,
                    "output_tokens": response_metrics.tokens.output_tokens,
                    "total_tokens": response_metrics.tokens.total_tokens,
                }
            )
            enforce_unknown_cost_invariant(result.metrics, unknown=True, floor=floor)
            update: dict[str, float] = {}
            enforce_unknown_cost_invariant(update, unknown=True, floor=floor)
            return update, response_metrics
        result.metrics.update(
            {
                "input_tokens": response_metrics.tokens.input_tokens,
                "output_tokens": response_metrics.tokens.output_tokens,
                "total_tokens": response_metrics.tokens.total_tokens,
                "input_cost": response_metrics.cost.input_cost,
                "output_cost": response_metrics.cost.output_cost,
                "total_cost": response_metrics.cost.total_cost,
            }
        )
        return {"total_cost": response_metrics.cost.total_cost}, response_metrics

    async def _run_custom_evaluator(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        example: EvaluationExample,
        example_id: str,
        worker_started_callback: Callable[[], None] | None = None,
        worker_done_callback: Callable[[], None] | None = None,
    ) -> ExampleResult:
        """Run custom evaluator function with proper context."""
        from traigent.config.context import ConfigurationContext, get_trial_context

        if self.custom_eval_func is None:
            raise RuntimeError("custom_eval_func must be set before evaluation")
        custom_eval_func = self.custom_eval_func

        trial_ctx = get_trial_context()
        capture_key = self._get_capture_key_context()
        with _maybe_restore_trial_context(trial_ctx):
            with ConfigurationContext(config):
                with capture_key(example_id):
                    if is_coroutine_callable(custom_eval_func):
                        result = await custom_eval_func(func, config, example)
                    else:

                        def run_custom_evaluator() -> Any:
                            # ``capture_key`` uses threading.local, which is
                            # not propagated by ``copy_context``.  Re-enter it
                            # in the worker so captured responses keep their
                            # per-example correlation key.
                            with capture_key(example_id):
                                return custom_eval_func(func, config, example)

                        result, error = await self._execute_sync_in_thread(
                            run_custom_evaluator,
                            config,
                            (),
                            {},
                            None,
                            trial_ctx,
                            worker_started_callback=worker_started_callback,
                            worker_done_callback=worker_done_callback,
                            apply_timeout=False,
                        )
                        if error is not None:
                            raise RuntimeError(error)

        if not isinstance(result, ExampleResult):
            raise ValueError(
                f"Custom evaluator must return ExampleResult, got {type(result)}"
            )
        return result

    def _build_progress_payload(
        self,
        example_id: str,
        example: EvaluationExample,
        result: ExampleResult,
        config: dict[str, Any],
        error: str | None,
        dataset: Dataset,
        example_index: int,
    ) -> dict[str, Any]:
        """Build progress callback payload with metrics."""
        metrics_update, _ = self._extract_response_metrics(
            example_id,
            example,
            result,
            config,
            dataset=dataset,
            example_index=example_index,
        )
        llm_metrics = dict(result.metrics or metrics_update)

        metrics_payload = self._build_progress_objective_metrics(
            example=example,
            result=result,
            config=config,
            error=error,
            dataset=dataset,
            example_index=example_index,
            llm_metrics=llm_metrics or None,
        )
        if not metrics_payload and not self._has_configured_progress_objective():
            metrics_payload = self._build_progress_accuracy_metrics(
                output=result.actual_output,
                expected_output=example.expected_output,
                error=error,
                example_id=example_id,
            )
        metrics_payload.update(metrics_update)
        # One emit-boundary rule: unknown-cost rows leave with no numeric cost.
        from traigent.evaluators.metrics_tracker import (
            enforce_unknown_cost_invariant,
        )

        enforce_unknown_cost_invariant(
            metrics_payload,
            unknown=bool(
                metrics_payload.get("cost_unmeasured")
                or (result.metrics or {}).get("cost_unmeasured")
            ),
            floor=(result.metrics or {}).get("cost_lower_bound"),
        )

        payload: dict[str, Any] = {
            "success": result.success,
            "error": result.error_message,
            "output": result.actual_output,
        }
        if metrics_payload:
            payload["metrics"] = metrics_payload
        return payload

    def _has_configured_progress_objective(self) -> bool:
        """Return True when callers configured a custom per-example objective."""
        return bool(
            getattr(self, "metric_functions", None)
            or getattr(self, "scoring_function", None)
        )

    def _build_progress_objective_metrics(
        self,
        *,
        example: EvaluationExample,
        result: ExampleResult,
        config: dict[str, Any],
        error: str | None,
        dataset: Dataset,
        example_index: int,
        llm_metrics: dict[str, Any] | None,
    ) -> dict[str, float]:
        """Return configured per-example objective metrics for detailed progress."""
        if error is not None:
            return {}

        metric_functions = getattr(self, "metric_functions", None) or {}
        if metric_functions:
            metrics = self._call_progress_metric_functions(
                metric_functions=metric_functions,
                output=result.actual_output,
                example=example,
                config=config,
                dataset=dataset,
                example_index=example_index,
                llm_metrics=llm_metrics,
            )
            if metrics:
                return metrics

        scoring_function = getattr(self, "scoring_function", None)
        if scoring_function is not None:
            metrics = self._call_progress_scoring_function(
                output=result.actual_output,
                example=example,
                config=config,
                dataset=dataset,
                example_index=example_index,
                llm_metrics=llm_metrics,
            )
            if metrics:
                return metrics

        return {}

    def _merge_progress_metric_value(
        self,
        metrics: dict[str, float],
        metric_name: str,
        value: Any,
        example: EvaluationExample,
        example_index: int,
    ) -> None:
        if inspect.isawaitable(value):
            if inspect.iscoroutine(value):
                value.close()
            logger.debug(
                "Skipping awaitable progress metric %s for example %s; "
                "the final async evaluator pass will compute it",
                metric_name,
                getattr(example, "example_id", None) or example_index,
            )
            return
        if isinstance(value, Mapping):
            metrics.update(self._coerce_progress_metrics(value))
        elif value is not None:
            try:
                metrics[metric_name] = float(value)
            except (TypeError, ValueError):
                logger.warning(
                    "Metric function %s returned non-numeric progress value "
                    "for example %s",
                    metric_name,
                    getattr(example, "example_id", None) or example_index,
                )

    def _call_progress_metric_functions(
        self,
        *,
        metric_functions: Mapping[str, Callable[..., Any]],
        output: Any,
        example: EvaluationExample,
        config: dict[str, Any],
        dataset: Dataset,
        example_index: int,
        llm_metrics: dict[str, Any] | None,
    ) -> dict[str, float]:
        """Call configured metric functions using the evaluator's scoring helper."""
        call_metric_functions = getattr(self, "_call_metric_functions", None)
        if callable(call_metric_functions):
            return self._coerce_progress_metrics(
                call_metric_functions(
                    output, example, config, dataset, example_index, llm_metrics
                )
            )

        invoke_metric = getattr(self, "_invoke_metric_function", None)
        if callable(invoke_metric):
            metrics: dict[str, float] = {}
            for metric_name, metric_func in metric_functions.items():
                value = invoke_metric(
                    metric_func,
                    metric_name,
                    output,
                    example,
                    config,
                    llm_metrics or {},
                    example_index,
                )
                self._merge_progress_metric_value(
                    metrics, metric_name, value, example, example_index
                )
            return metrics

        return {}

    def _call_progress_scoring_function(
        self,
        *,
        output: Any,
        example: EvaluationExample,
        config: dict[str, Any],
        dataset: Dataset,
        example_index: int,
        llm_metrics: dict[str, Any] | None,
    ) -> dict[str, float]:
        """Call configured scoring function using the evaluator's scoring helper."""
        compute_example_metrics = getattr(self, "_compute_example_metrics", None)
        if callable(compute_example_metrics):
            try:
                return self._coerce_progress_metrics(
                    compute_example_metrics(
                        output, example, config, dataset, example_index, llm_metrics
                    )
                )
            except TypeError:
                logger.debug(
                    "Evaluator _compute_example_metrics signature does not support "
                    "detailed progress scoring; trying scoring helper",
                    exc_info=True,
                )

        call_scoring_function = getattr(self, "_call_scoring_function", None)
        if callable(call_scoring_function):
            return self._coerce_progress_metrics(
                call_scoring_function(output, example, llm_metrics)
            )

        return {}

    @staticmethod
    def _coerce_progress_metrics(values: Mapping[str, Any] | None) -> dict[str, float]:
        """Keep only finite numeric metrics for the progress payload."""
        metrics: dict[str, float] = {}
        if not values:
            return metrics
        for name, value in values.items():
            if inspect.isawaitable(value):
                # A mapping sub-value can be awaitable; the final async
                # evaluator pass computes the real value. Close the coroutine
                # here so best-effort progress never leaks a
                # "coroutine was never awaited" warning.
                if inspect.iscoroutine(value):
                    value.close()
                continue
            if isinstance(value, bool) or value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                metrics[str(name)] = number
        return metrics

    def _build_progress_accuracy_metrics(
        self,
        *,
        output: Any,
        expected_output: Any,
        error: str | None,
        example_id: str,
    ) -> dict[str, float]:
        """Return per-example accuracy using the same comparator as aggregate accuracy."""
        if error is not None or _is_empty_expected_output(expected_output):
            return {}
        try:
            return {
                "accuracy": (
                    1.0
                    if _accuracy_matches_after_unwrap(output, expected_output)
                    else 0.0
                )
            }
        except Exception as exc:
            logger.warning(
                "Failed to compute accuracy metric for example %s: %s",
                example_id,
                exc,
            )
            return {}

    def _build_non_detailed_progress_payload(
        self,
        example: EvaluationExample,
        index: int,
        output: Any,
        error: str | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "success": error is None,
            "output": output,
            "error": error,
        }
        metrics_payload = self._build_progress_accuracy_metrics(
            output=output,
            expected_output=example.expected_output,
            error=error,
            example_id=_example_correlation_key(example, index),
        )
        if metrics_payload:
            payload["metrics"] = metrics_payload
        return payload

    def _record_example_trace(
        self,
        span: Any,
        result: ExampleResult,
    ) -> None:
        """Record example result to tracing span if tracing is available.

        Args:
            span: The tracing span (may be None)
            result: The example result to record
        """
        if span is None:
            return

        _, record_fn, available = _get_tracing_functions()
        if not available or record_fn is None:
            return

        record_fn(
            span,
            success=result.success,
            actual_output=None,
            metrics=result.metrics,
            error=result.error_message,
            execution_time=result.execution_time,
        )

    @contextmanager
    def _example_trace_context(
        self,
        example_id: str,
        example_index: int,
        example: EvaluationExample,
    ) -> Any:
        """Create example tracing context if tracing is available.

        Args:
            example_id: Unique example identifier
            example_index: Index of example in dataset
            example: The evaluation example

        Yields:
            Tracing span or None if tracing not available
        """
        span_fn, _, available = _get_tracing_functions()
        if not available or span_fn is None:
            yield None
            return

        with span_fn(
            example_id=example_id,
            example_index=example_index,
            input_data=None,
            expected_output=None,
        ) as span:
            yield span

    def _create_failure_result(
        self,
        example_id: str,
        example: EvaluationExample,
        execution_time: float,
        error: Exception,
    ) -> ExampleResult:
        """Create an ExampleResult for a failed evaluation."""
        return ExampleResult(
            **result_identity_fields(example, example_id),
            input_data=example.input_data,
            expected_output=example.expected_output,
            actual_output=None,
            metrics=failed_row_metrics(self.metrics),
            execution_time=execution_time,
            success=False,
            error_message=preserve_error_text(error),
            metadata=example.metadata.copy() if example.metadata else {},
        )

    async def _try_custom_evaluator(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        example: EvaluationExample,
        example_id: str,
        start_time: float,
        span: Any,
        example_index: int,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        sample_lease: SampleBudgetLease | None = None,
        execution_budget_lease: SampleBudgetLease | None = None,
    ) -> ExampleResult:
        """Try running the custom evaluator, handling exceptions appropriately."""
        # Exceptions that should be re-raised without handling
        passthrough_exceptions = (
            TrialPrunedError,
            asyncio.CancelledError,
            APIKeyError,
            FriendlyTraigentError,
            CoreTraigentError,
            ConfigurationError,
        )
        cleanup_boundary = self._new_sample_lease_cleanup_boundary(
            sample_lease, execution_budget_lease
        )
        try:
            result = await self._run_custom_evaluator(
                func,
                config,
                example,
                example_id,
                cleanup_boundary.worker_started,
                cleanup_boundary.worker_done,
            )
            self._record_example_trace(span, result)
            if sample_lease:
                sample_lease.mark_completed()
            if progress_callback:
                progress_callback(
                    example_index,
                    {
                        "success": result.success,
                        "error": result.error_message,
                        "metrics": result.metrics,
                        "output": result.actual_output,
                    },
                )
            return stamp_row_index(result, example_index)
        except asyncio.CancelledError:
            cleanup_boundary.cancel()
            raise
        except passthrough_exceptions:
            raise
        except Exception as e:
            execution_time = time.time() - start_time
            logger.warning(f"Custom evaluation failed for example {example_id}: {e}")
            result = self._create_failure_result(example_id, example, execution_time, e)
            self._record_example_trace(span, result)
            if sample_lease:
                sample_lease.mark_completed()
            return stamp_row_index(result, example_index)

    async def _evaluate_single_detailed(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        example: EvaluationExample,
        example_index: int,
        dataset: Dataset,
        executor: Any | None = None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None = None,
        sample_lease: SampleBudgetLease | None = None,
        execution_budget_lease: SampleBudgetLease | None = None,
    ) -> ExampleResult:
        """Run one example inside its own capture-ownership scope (#2444)."""
        with capture_owner(example_index):
            return await self._evaluate_single_detailed_owned(
                func,
                config,
                example,
                example_index,
                dataset,
                executor=executor,
                progress_callback=progress_callback,
                sample_lease=sample_lease,
                execution_budget_lease=execution_budget_lease,
            )

    async def _evaluate_single_detailed_owned(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        example: EvaluationExample,
        example_index: int,
        dataset: Dataset,
        executor: Any | None = None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None = None,
        sample_lease: SampleBudgetLease | None = None,
        execution_budget_lease: SampleBudgetLease | None = None,
    ) -> ExampleResult:
        """Evaluate function on single example with detailed tracking.

        Args:
            func: Function to evaluate
            config: Configuration parameters
            example: EvaluationExample to evaluate
            example_index: Index of example in dataset

        Returns:
            ExampleResult with detailed information
        """
        example_id = _example_correlation_key(example, example_index)
        start_time = time.time()

        logger.debug("Evaluating example %s: [content-free]", example_id)

        # Wrap example evaluation in tracing span
        with self._example_trace_context(example_id, example_index, example) as span:
            # Use custom evaluator if available
            if self.custom_eval_func:
                return await self._try_custom_evaluator(
                    func,
                    config,
                    example,
                    example_id,
                    start_time,
                    span,
                    example_index,
                    progress_callback,
                    sample_lease,
                    execution_budget_lease,
                )

            # Default evaluation with correlation key
            capture_key = self._get_capture_key_context()
            cleanup_boundary = self._new_sample_lease_cleanup_boundary(
                sample_lease, execution_budget_lease
            )
            try:
                with capture_key(example_id):
                    raw_output, error = await self._execute_function(
                        func,
                        config,
                        example.input_data,
                        executor,
                        worker_started_callback=cleanup_boundary.worker_started,
                        worker_done_callback=cleanup_boundary.worker_done,
                        bound_lane_wait=True,
                    )
            except asyncio.CancelledError:
                cleanup_boundary.cancel()
                raise
            execution_time = time.time() - start_time

            # Strict 2-tuple unpack: a (output, numeric-metrics) return becomes
            # output[0] for ALL downstream purposes (actual_output, accuracy,
            # scoring); the metrics ride to per-example custom metrics. Any other
            # shape is left untouched (back-compat).
            output, user_metrics = self._unpack_user_metrics(raw_output)

            result = ExampleResult(
                **result_identity_fields(example, example_id),
                input_data=example.input_data,
                expected_output=example.expected_output,
                actual_output=output,
                metrics={},
                execution_time=execution_time,
                success=(error is None),
                error_message=error,
                metadata=example.metadata.copy() if example.metadata else {},
                user_metrics=user_metrics,
            )
            stamp_row_index(result, example_index)

            # Record to tracing span
            self._record_example_trace(span, result)

            if sample_lease:
                sample_lease.mark_completed()
            if progress_callback:
                progress_payload = self._build_progress_payload(
                    example_id, example, result, config, error, dataset, example_index
                )
                try:
                    progress_callback(example_index, progress_payload)
                except TrialPrunedError as exc:
                    exc.example_results = list(exc.example_results) + [result]
                    raise

            if error is None:
                logger.debug(
                    f"Example {example_id} completed successfully in "
                    f"{execution_time:.2f}s"
                )
            return result

    def validate_function(self, func: Callable[..., Any]) -> None:
        """Validate that function is callable and has expected signature.

        Args:
            func: Function to validate

        Raises:
            EvaluationError: If function is invalid
        """
        if not callable(func):
            raise EvaluationError("Function must be callable") from None

        # Additional validation could be added here
        # (e.g., check function signature, annotations)

    def validate_config(self, config: dict[str, Any]) -> None:
        """Validate configuration parameters.

        Args:
            config: Configuration to validate

        Raises:
            EvaluationError: If configuration is invalid
        """
        if not isinstance(config, dict):
            raise EvaluationError("Configuration must be a dictionary")

        # Additional validation could be added here
        # (e.g., check required parameters, value ranges)


def load_dataset_from_file(file_path: str) -> Dataset:
    """Load dataset from file (supports JSONL and JSON formats).

    Args:
        file_path: Path to dataset file

    Returns:
        Dataset instance

    Raises:
        ValidationError: If file format is invalid or file not found
    """
    resolved_path, registry_entry = _resolve_dataset_source(file_path)
    suffix = resolved_path.suffix.lower()

    if suffix == ".jsonl":
        examples = _parse_jsonl_examples(resolved_path, file_path)
        return _build_dataset(
            Dataset,
            examples=examples,
            resolved_path=resolved_path,
            source=file_path,
            registry_entry=registry_entry,
        )

    if suffix == _JSON_SUFFIX:
        examples, name_hint, description_hint, metadata_hint = _parse_json_dataset(
            resolved_path, file_path
        )
        return _build_dataset(
            Dataset,
            examples=examples,
            resolved_path=resolved_path,
            source=file_path,
            registry_entry=registry_entry,
            name_hint=name_hint,
            description_hint=description_hint,
            metadata_hint=metadata_hint,
        )

    raise ValidationError(
        f"Unsupported file format for {file_path}. Supported formats: .jsonl, .json"
    )


def _load_json_dataset(file_path: str) -> Dataset:
    """Load dataset from JSON file.

    Args:
        file_path: Path to JSON file

    Returns:
        Dataset instance

    Raises:
        ValidationError: If file format is invalid
    """
    resolved_path, registry_entry = _resolve_dataset_source(file_path)
    if resolved_path.suffix.lower() != _JSON_SUFFIX:
        raise ValidationError(f"Dataset must be JSON file, got: {resolved_path.suffix}")

    examples, name_hint, description_hint, metadata_hint = _parse_json_dataset(
        resolved_path, file_path
    )

    return _build_dataset(
        Dataset,
        examples=examples,
        resolved_path=resolved_path,
        source=file_path,
        registry_entry=registry_entry,
        name_hint=name_hint,
        description_hint=description_hint,
        metadata_hint=metadata_hint,
    )


class SimpleScoringEvaluator(BaseEvaluator):
    """Evaluator that wraps simple scoring functions.

    This evaluator allows users to provide simple scoring functions instead of
    full evaluator implementations. The scoring function should accept:
    - output: The actual output from the function
    - expected: The expected output (optional)
    - llm_metrics: Automatically captured LLM metrics (optional)

    And return either:
    - A single score (float)
    - A dictionary of metric names to scores
    """

    def __init__(
        self,
        scoring_function: Callable[..., Any] | None = None,
        metric_functions: dict[str, Callable[..., Any]] | None = None,
        metrics: list[str] | None = None,
        timeout: float = 60.0,
        capture_llm_metrics: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialize simple scoring evaluator.

        Args:
            scoring_function: Function that takes (output, expected, llm_metrics) and returns score(s)
            metric_functions: Dictionary of metric name to scoring function
            metrics: List of metric names to compute
            timeout: Timeout for individual evaluations (seconds)
            capture_llm_metrics: Whether to automatically capture LLM metrics
            **kwargs: Additional configuration
        """
        # Determine metrics from provided functions
        if metric_functions:
            metrics = list(metric_functions.keys())
        elif metrics is None and scoring_function:
            metrics = ["score"]  # Default metric name for single scoring function

        super().__init__(metrics, timeout, **kwargs)
        self.scoring_function = scoring_function
        self.metric_functions = metric_functions or {}
        self.capture_llm_metrics = capture_llm_metrics

        # Import metrics tracking modules
        try:
            from traigent.evaluators.metrics_tracker import (
                MetricsTracker,
                extract_llm_metrics,
            )
            from traigent.utils.langchain_interceptor import (
                clear_captured_responses,
                get_all_captured_responses,
                patch_langchain_for_metadata_capture,
            )
            from traigent.utils.litellm_interceptor import (
                patch_litellm_for_metadata_capture,
            )

            self._metrics_tracker = MetricsTracker()
            self._extract_llm_metrics = extract_llm_metrics
            self._clear_captured_responses = clear_captured_responses
            self._get_all_captured_responses = get_all_captured_responses
            # Ensure LangChain and LiteLLM patches are applied
            patch_langchain_for_metadata_capture()
            patch_litellm_for_metadata_capture()
            self._metrics_available = True
        except ImportError:
            logger.warning(
                "Metrics tracking modules not available, LLM metrics capture disabled"
            )
            self._metrics_available = False
            self.capture_llm_metrics = False

    def _extract_response_text_from_output(self, output: Any) -> str | None:
        """Extract text content from various output types.

        Args:
            output: The output from function execution

        Returns:
            Extracted text string or None
        """
        if isinstance(output, str):
            return output
        if hasattr(output, "text"):
            return cast(str | None, output.text)
        if hasattr(output, "content"):
            if isinstance(output.content, str):
                return output.content
            if isinstance(output.content, list) and output.content:
                if hasattr(output.content[0], "text"):
                    return cast(str | None, output.content[0].text)
        return None

    def _build_llm_metrics_dict(
        self, metrics_obj: Any, model_name: str | None
    ) -> dict[str, Any]:
        """Build LLM metrics dictionary from metrics object.

        Args:
            metrics_obj: The extracted LLM metrics object
            model_name: Model name from config

        Returns:
            Dictionary of LLM metrics
        """
        cost = metrics_obj.cost
        unpriced = bool(getattr(cost, "unpriced", False))
        unmeasured = bool(getattr(cost, "unmeasured", False))
        known_cost = getattr(cost, "known_cost", 0.0)
        llm_metrics: dict[str, Any] = {
            "total_tokens": getattr(metrics_obj.tokens, "total_tokens", 0),
            "prompt_tokens": getattr(metrics_obj.tokens, "prompt_tokens", 0),
            "completion_tokens": getattr(metrics_obj.tokens, "completion_tokens", 0),
            # True when this example's cost could not be priced -- unknown
            # spend recorded as $0, not verified-free $0 (#1597). Threaded
            # through so per-trial aggregation can distinguish the two
            # (#1741, follow-up to #1597/#1407).
            # Numeric flag (1.0/0.0), never a Python bool: the wire-format
            # ``MeasuresDict`` rejects bool measures for JSON Schema parity
            # (``traigent.cloud.dtos.MeasuresDict._validate_dict``).
            "cost_unpriced": 1.0 if unpriced else 0.0,
            # No captured usage: the cost is unknown, not $0 (#2517).
            "cost_unmeasured": 1.0 if unmeasured else 0.0,
            "known_cost": known_cost,
            "response_time_ms": getattr(metrics_obj.response, "response_time_ms", 0),
            "tokens_per_second": getattr(metrics_obj.response, "tokens_per_second", 0),
            "model": model_name or "unknown",
            "_full_metrics": metrics_obj,
        }
        total_cost = getattr(cost, "total_cost", 0.0)
        if unmeasured or unpriced:
            # Unknown cost: the cost keys stay out so the scoring function and
            # progress callback never see a placeholder $0 as a measured
            # number; the exact known part is the floor (#2688).
            llm_metrics["known_cost"] = max(float(known_cost or 0.0), float(total_cost))
        else:
            llm_metrics["total_cost"] = total_cost
            llm_metrics["input_cost"] = getattr(cost, "input_cost", 0.0)
            llm_metrics["output_cost"] = getattr(cost, "output_cost", 0.0)
        return llm_metrics

    def _build_metric_kwargs(
        self,
        params: list[str],
        output: Any,
        example: Any,
        config: dict[str, Any],
        dataset: Dataset,
        example_index: int,
        llm_metrics: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Build kwargs dictionary for metric function calls.

        Args:
            params: Parameter names from function signature
            output: Function output
            example: Current example being evaluated
            config: Configuration dictionary
            dataset: Full dataset
            example_index: Index of current example
            llm_metrics: Captured LLM metrics (if any)

        Returns:
            Dictionary of kwargs to pass to metric function
        """
        kwargs = {}
        if "output" in params or "actual" in params:
            kwargs["output"] = output
        if "expected" in params:
            kwargs["expected"] = example.expected_output
        if "llm_metrics" in params and llm_metrics:
            kwargs["llm_metrics"] = llm_metrics
        if "example" in params:
            kwargs["example"] = example
        if "input_data" in params:
            kwargs["input_data"] = example.input_data
        if "metadata" in params:
            kwargs["metadata"] = example.metadata or {}
        if "config" in params:
            kwargs["config"] = config
        if "dataset" in params:
            kwargs["dataset"] = dataset
        if "example_index" in params:
            kwargs["example_index"] = example_index
        return kwargs

    def _call_metric_functions(
        self,
        output: Any,
        example: Any,
        config: dict[str, Any],
        dataset: Dataset,
        example_index: int,
        llm_metrics: dict[str, Any] | None,
    ) -> dict[str, float]:
        """Call all metric functions and collect results.

        Args:
            output: Function output
            example: Current example being evaluated
            config: Configuration dictionary
            dataset: Full dataset
            example_index: Index of current example
            llm_metrics: Captured LLM metrics (if any)

        Returns:
            Dictionary of metric name to score
        """
        import inspect

        output = _unwrap_usage_envelope(output)
        example_metrics = {}
        for metric_name, metric_func in self.metric_functions.items():
            try:
                sig = inspect.signature(metric_func)
                params = list(sig.parameters.keys())
                kwargs = self._build_metric_kwargs(
                    params, output, example, config, dataset, example_index, llm_metrics
                )
                score = metric_func(**kwargs)
                example_metrics[metric_name] = score
            except asyncio.CancelledError:
                raise
            except Exception as e:
                # A failed scorer is a failed example, never a measured 0.0
                # (#2653; same contract as compute_metrics, #1722).
                raise EvaluationError(
                    f"Metric function '{metric_name}' raised "
                    f"{type(e).__name__}: {e}. Refusing to substitute a "
                    "fabricated 0.0 score.",
                    original_error=e,
                ) from e
        return example_metrics

    def _call_scoring_function(
        self, output: Any, example: Any, llm_metrics: dict[str, Any] | None
    ) -> dict[str, float]:
        """Call single scoring function and return metrics.

        Args:
            output: Function output
            example: Current example being evaluated
            llm_metrics: Captured LLM metrics (if any)

        Returns:
            Dictionary of metric name to score
        """
        import inspect

        example_metrics = {}
        try:
            if self.scoring_function is None:
                return {}
            sig = inspect.signature(self.scoring_function)
            params = list(sig.parameters.keys())
            kwargs = {}
            if "output" in params or "actual" in params:
                kwargs["output"] = _unwrap_usage_envelope(output)
            if "expected" in params:
                kwargs["expected"] = example.expected_output
            if "llm_metrics" in params and llm_metrics:
                kwargs["llm_metrics"] = llm_metrics

            result = self.scoring_function(**kwargs)
            if isinstance(result, dict):
                example_metrics.update(result)
            else:
                example_metrics["score"] = float(result)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # A failed scorer is a failed example, never a measured 0.0 (#2653).
            raise EvaluationError(
                f"Scoring function raised {type(e).__name__}: {e}. Refusing "
                "to substitute a fabricated 0.0 score.",
                original_error=e,
            ) from e
        return example_metrics

    def _add_llm_metrics_to_example(
        self, example_metrics: dict[str, Any], llm_metrics: dict[str, Any]
    ) -> None:
        """Add captured LLM metrics to example metrics dictionary.

        Args:
            example_metrics: Dictionary to add metrics to (modified in place)
            llm_metrics: Captured LLM metrics
        """
        import os

        example_metrics["prompt_tokens"] = llm_metrics.get("prompt_tokens", 0)
        example_metrics["completion_tokens"] = llm_metrics.get("completion_tokens", 0)
        example_metrics["total_tokens"] = llm_metrics.get("total_tokens", 0)

        strict_nulls = is_truthy(os.environ.get("TRAIGENT_STRICT_METRICS_NULLS"))
        missing_default = None if strict_nulls else 0.0

        if llm_metrics.get("cost_unmeasured") or llm_metrics.get("cost_unpriced"):
            # Unknown cost (no usage, or usage that could not be priced): leave
            # the cost keys out; never record a placeholder 0.0 (#2517, #2688).
            example_metrics["cost_unmeasured"] = 1.0
            if llm_metrics.get("known_cost"):
                example_metrics["known_cost"] = llm_metrics["known_cost"]
        else:
            example_metrics["input_cost"] = llm_metrics.get(
                "input_cost", missing_default
            )
            example_metrics["output_cost"] = llm_metrics.get(
                "output_cost", missing_default
            )
            example_metrics["total_cost"] = llm_metrics.get(
                "total_cost", missing_default
            )
        example_metrics["cost_unpriced"] = (
            1.0 if llm_metrics.get("cost_unpriced", False) else 0.0
        )
        example_metrics["response_time_ms"] = llm_metrics.get(
            "response_time_ms", missing_default
        )

    @staticmethod
    def _compute_percentile(values: list[float], percentile: float) -> float:
        """Compute percentile for a list of floats with linear interpolation.

        Args:
            values: List of numeric values
            percentile: Percentile to compute (0.0 to 1.0)

        Returns:
            Computed percentile value
        """
        if not values:
            return 0.0
        if len(values) == 1:
            return float(values[0])

        ordered = sorted(values)
        index = (len(ordered) - 1) * percentile
        lower_idx = math.floor(index)
        upper_idx = math.ceil(index)
        if lower_idx == upper_idx:
            return float(ordered[int(index)])
        lower_val = ordered[lower_idx]
        upper_val = ordered[upper_idx]
        fraction = index - lower_idx
        return float(lower_val + (upper_val - lower_val) * fraction)

    def _aggregate_custom_metrics(
        self, all_metrics: list[dict[str, Any]]
    ) -> dict[str, float]:
        """Aggregate custom metrics across all examples.

        Args:
            all_metrics: List of metric dictionaries from each example

        Returns:
            Dictionary of aggregated metrics
        """
        aggregated: dict[str, Any] = {}
        for metric in self.metrics:
            if metric in MEASURED_ONLY_METRICS:
                self._aggregate_measured_only_metric(metric, all_metrics, aggregated)
                continue
            self._aggregate_plain_metric(metric, all_metrics, aggregated)
        return aggregated

    @staticmethod
    def _aggregate_measured_only_metric(
        metric: str,
        all_metrics: list[dict[str, Any]],
        aggregated: dict[str, Any],
    ) -> None:
        """Aggregate a cost-style metric that only counts measured rows."""
        if not any(
            row and _measured_value(row.get(metric)) is not None for row in all_metrics
        ):
            # Nothing measured this cost: it is unknown, never a
            # fabricated 0.0 (#2517). None under strict nulls.
            if is_truthy(os.environ.get("TRAIGENT_STRICT_METRICS_NULLS")):
                aggregated[metric] = None
            return
        aggregated[metric] = aggregate_measured_metric(metric, all_metrics)

    def _aggregate_plain_metric(
        self,
        metric: str,
        all_metrics: list[dict[str, Any]],
        aggregated: dict[str, Any],
    ) -> None:
        """Aggregate a score-style metric over the non-empty rows."""
        metric_values = [m.get(metric, 0.0) for m in all_metrics if m]
        if not metric_values:
            aggregated[metric] = 0.0
            return
        quantile = quantile_for_metric_name(metric)
        if quantile is not None:
            aggregated[metric] = self._compute_percentile(metric_values, quantile)
        else:
            aggregated[metric] = sum(metric_values) / len(metric_values)

    @staticmethod
    def _aggregate_llm_cost_metrics(
        aggregated: dict[str, Any],
        all_metrics: list[dict[str, Any]],
        example_results: list[Any],
    ) -> None:
        # Aggregate cost metrics (total, not average)
        strict_nulls_cost = is_truthy(os.environ.get("TRAIGENT_STRICT_METRICS_NULLS"))
        cost_metrics = ["input_cost", "output_cost", "total_cost"]
        # One shared classifier decides (traigent.utils.trial_costs): a flagged
        # row, a successful row with no cost, or a trial where no row measured
        # a cost (every example errored) all make the trial's cost unknown.
        successes = SimpleScoringEvaluator._example_successes(
            all_metrics, example_results
        )
        unmeasured_rows = trial_cost_unknown(all_metrics, successes)
        for metric in cost_metrics:
            metric_values = [
                m.get(metric, 0.0) for m in all_metrics if m and metric in m
            ]
            if metric_values and not unmeasured_rows:
                aggregated[metric] = sum(metric_values)
            elif unmeasured_rows:
                # Some row's cost is unknown: a sum would be a floor, not the
                # trial's cost. The key stays out (None under strict nulls),
                # never a fabricated 0.0 (#2517).
                if strict_nulls_cost:
                    aggregated[metric] = None
            else:
                aggregated[metric] = 0.0
        aggregated["cost_unmeasured"] = 1.0 if unmeasured_rows else 0.0
        if unmeasured_rows:
            lower_bound = SimpleScoringEvaluator._known_cost_lower_bound(all_metrics)
            if lower_bound > 0:
                aggregated["cost_lower_bound"] = lower_bound

    @staticmethod
    def _example_successes(
        all_metrics: list[dict[str, Any]], example_results: list[Any]
    ) -> list[bool] | None:
        if len(example_results) == len(all_metrics):
            return [bool(getattr(r, "is_successful", True)) for r in example_results]
        return None

    @staticmethod
    def _known_cost_lower_bound(all_metrics: list[dict[str, Any]]) -> float:
        return sum(
            float(m.get("total_cost", 0.0) or 0.0)
            + float(m.get("known_cost", 0.0) or 0.0)
            for m in all_metrics
            if m
        )

    @staticmethod
    def _aggregate_response_time(
        aggregated: dict[str, Any], example_results: list[Any]
    ) -> None:
        # Keep the explicit millisecond key canonical while preserving the
        # legacy seconds-based field during the compatibility window.
        response_times = [
            r.execution_time
            for r in example_results
            if hasattr(r, "execution_time") and r.execution_time > 0
        ]
        if response_times:
            avg_response_time_seconds = sum(response_times) / len(response_times)
            aggregated["avg_response_time_ms"] = avg_response_time_seconds * 1000.0
            aggregated["avg_response_time"] = avg_response_time_seconds

    def _aggregate_llm_metrics(
        self,
        all_metrics: list[dict[str, Any]],
        example_results: list[Any],
    ) -> dict[str, float]:
        """Aggregate LLM metrics across all examples.

        Args:
            all_metrics: List of metric dictionaries from each example
            example_results: List of ExampleResult objects

        Returns:
            Dictionary of aggregated LLM metrics
        """
        aggregated = {}

        # Aggregate token metrics (total, not average)
        token_metrics = ["prompt_tokens", "completion_tokens", "total_tokens"]
        for metric in token_metrics:
            metric_values = [
                m.get(metric, 0.0) for m in all_metrics if m and metric in m
            ]
            aggregated[metric] = sum(metric_values) if metric_values else 0.0

        self._aggregate_llm_cost_metrics(aggregated, all_metrics, example_results)

        # True iff ANY example's cost could not be priced -- unknown spend
        # recorded as $0, not verified-free $0 (#1597). Threaded through so
        # per-trial consumers (trial summary table, ``result.trials[i]``,
        # Pareto/cost-objective logic) can distinguish unknown spend from
        # verified-free instead of only seeing a bare $0 (#1741).
        aggregated["cost_unpriced"] = (
            1.0
            if any(bool(m.get("cost_unpriced", False)) for m in all_metrics if m)
            else 0.0
        )

        self._aggregate_response_time(aggregated, example_results)

        return aggregated

    def _aggregate_ragas_metrics(
        self,
        example_results: list[Any],
        aggregated_metrics: dict[str, Any],
    ) -> None:
        """Aggregate RAGAS metrics if applicable.

        Args:
            example_results: List of ExampleResult objects
            aggregated_metrics: Dictionary to add RAGAS metrics to (modified in place)
        """
        ragas_metric_names = [
            name
            for name in self.metrics
            if name in getattr(self, "_ragas_metric_names", set())
        ]
        if not ragas_metric_names or compute_ragas_metrics is None:
            return

        try:
            ragas_results = compute_ragas_metrics(
                example_results,
                ragas_metric_names,
                config=self._get_ragas_config(),
            )
            aggregated_metrics.update(ragas_results)
        except Exception as exc:
            # These are this evaluator's objectives: an unavailable or failed
            # judge is an error, never a substituted 0.0 (#2653).
            raise EvaluationError(
                f"RAGAS metrics {ragas_metric_names} could not be computed "
                f"({type(exc).__name__}: {exc}). Refusing to substitute a "
                "fabricated 0.0 score for an optimization objective.",
                original_error=exc,
            ) from exc

    async def _score_simple_example(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        dataset: Dataset,
        example: EvaluationExample,
        i: int,
        trial_ctx: Any,
        cleanup_boundary: _SampleLeaseCleanupBoundary,
    ) -> tuple[ExampleResult, Any, dict[str, Any], dict[str, Any] | None]:
        from traigent.config.context import ConfigurationContext

        # Clear any previous captured responses before evaluation
        if self.capture_llm_metrics and self._metrics_available:
            self._clear_captured_responses()

        # Track timing for this example
        example_start_time = time.time()
        # Execute function with configuration context
        try:
            with _maybe_restore_trial_context(trial_ctx):
                with ConfigurationContext(config):
                    # Preserve SimpleScoringEvaluator's historical
                    # contract: expand dataset fields as kwargs,
                    # execute sync callables in the caller task, and
                    # do not apply BaseEvaluator's dormant timeout.
                    if is_coroutine_callable(func):
                        raw_output = await func(**example.input_data)
                    else:
                        raw_output = func(**example.input_data)
        except asyncio.CancelledError:
            cleanup_boundary.cancel()
            raise

        # Strict 2-tuple unpack: a (output, numeric-metrics) return
        # becomes output[0] for ALL downstream purposes; the metrics
        # merge into this example's metrics (no-override). Any other
        # shape is left untouched (back-compat).
        output, user_metrics = self._unpack_user_metrics(raw_output)

        per_example_duration = time.time() - example_start_time

        # Capture LLM metrics after function execution
        llm_metrics = self._capture_llm_metrics_for_example(output, config, i)

        # Call scoring functions to compute metrics
        example_metrics = self._compute_example_metrics(
            output, example, config, dataset, i, llm_metrics
        )

        # Add LLM metrics if captured
        if llm_metrics:
            self._add_llm_metrics_to_example(example_metrics, llm_metrics)

        # Merge per-example user metrics (never overriding computed keys).
        self._merge_user_metrics(
            example_metrics, user_metrics, context="simple-scoring lane"
        )

        # Calculate execution time
        execution_time = per_example_duration
        if llm_metrics and llm_metrics.get("response_time_ms", 0) > 0:
            execution_time = llm_metrics["response_time_ms"] / 1000.0

        # Create ExampleResult
        example_result = ExampleResult(
            **result_identity_fields(example, f"example_{i}"),
            input_data=example.input_data,
            expected_output=example.expected_output,
            actual_output=output,
            metrics=example_metrics,
            execution_time=execution_time,
            success=True,
            error_message=None,
            metadata=example.metadata.copy() if example.metadata else {},
        )

        stamp_row_index(example_result, i)
        return example_result, output, example_metrics, llm_metrics

    @staticmethod
    def _report_failed_simple_example(
        failed_result: ExampleResult,
        i: int,
        e: Exception,
        sample_lease: SampleBudgetLease | None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
    ) -> None:
        if sample_lease:
            sample_lease.mark_completed()
        if progress_callback:
            progress_callback(
                i,
                {
                    "success": False,
                    "error": str(e),
                    "metrics": failed_result.metrics,
                    "output": None,
                },
            )

    def _merge_llm_aggregates(
        self,
        aggregated_metrics: dict[str, Any],
        all_metrics: list[dict[str, Any]],
        example_results: list[Any],
    ) -> None:
        llm_agg = self._aggregate_llm_metrics(all_metrics, example_results)
        aggregated_metrics.update(llm_agg)
        if llm_agg.get("cost_unmeasured"):
            # The custom-metric pass may have produced a partial sum for a
            # cost metric; an unknown trial cost is absent, not a floor.
            for metric in MEASURED_ONLY_METRICS:
                if metric not in llm_agg:
                    aggregated_metrics.pop(metric, None)

    def _aggregate_simple_evaluation_metrics(
        self,
        all_metrics: list[dict[str, Any]],
        example_results: list[Any],
    ) -> dict[str, Any]:
        # Aggregate metrics across all examples
        aggregated_metrics = self._aggregate_custom_metrics(all_metrics)

        # Then aggregate LLM metrics if captured
        if self.capture_llm_metrics and self._metrics_available:
            self._merge_llm_aggregates(aggregated_metrics, all_metrics, example_results)

        # Aggregate RAGAS metrics if applicable
        self._aggregate_ragas_metrics(example_results, aggregated_metrics)

        # Surface tuple-supplied user metrics on the trial result. The custom-,
        # LLM-, and RAGAS-aggregations above only cover keys the evaluator knows
        # about (``self.metrics`` / token / cost), so user keys reach
        # ``example_results[*].metrics`` but never ``result.metrics`` without
        # this. Uses the SAME shared helper as the local/tracker path: reserved
        # evaluator keys are skipped (warning-logged), already-present keys are
        # never clobbered, and the total is capped at the MeasuresDict ceiling
        # by truncating user keys only.
        successful_example_metrics = [
            metric
            for metric, ex_result in zip(all_metrics, example_results, strict=False)
            if metric and ex_result is not None and ex_result.is_successful
        ]
        aggregate_user_custom_metrics(
            aggregated_metrics,
            successful_example_metrics,
            context="simple-scoring trial aggregation",
            extra_reserved=self._evaluator_computable_metric_names(),
        )

        aggregated_metrics.setdefault("examples_attempted", len(example_results))

        # Authoritative final-union cap. ``aggregate_user_custom_metrics`` above
        # caps the union as it MERGES user keys, but reserved evaluator keys are
        # added to ``aggregated_metrics`` AFTER that (the custom/LLM/RAGAS
        # aggregations and ``examples_attempted`` here), so the per-merge cap
        # alone cannot bound the FINAL union. Re-apply the ceiling as the LAST
        # step before returning trial metrics so >50 flat metrics can never
        # escape; only user keys are dropped (evaluator keys are never
        # sacrificed), matching the local lane's enforce-ceiling call.
        enforce_user_metric_ceiling(
            aggregated_metrics,
            context="simple-scoring trial aggregation",
            extra_reserved=self._evaluator_computable_metric_names(),
        )
        return aggregated_metrics

    @staticmethod
    def _report_successful_simple_example(
        i: int,
        output: Any,
        example_metrics: dict[str, Any],
        llm_metrics: dict[str, Any] | None,
        sample_lease: SampleBudgetLease | None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
    ) -> None:
        if sample_lease:
            sample_lease.mark_completed()
        if progress_callback:
            progress_callback(
                i,
                {
                    "success": True,
                    "metrics": example_metrics,
                    "output": output,
                    "llm_metrics": llm_metrics,
                },
            )

    def _notify_sample_budget_exhausted(
        self,
        progress_callback: Callable[[int, dict[str, Any]], Any],
        consumed: int,
        sample_lease: SampleBudgetLease | None,
        execution_budget_lease: SampleBudgetLease | None,
    ) -> None:
        try:
            progress_callback(
                consumed,
                {"success": None, "stop_reason": "sample_budget_exhausted"},
            )
        except asyncio.CancelledError:
            self._cleanup_sample_lease_on_cancel(sample_lease, execution_budget_lease)
            raise

    async def _process_simple_example(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        dataset: Dataset,
        example: EvaluationExample,
        i: int,
        trial_ctx: Any,
        sample_lease: SampleBudgetLease | None,
        execution_budget_lease: SampleBudgetLease | None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None,
        example_results: list[ExampleResult],
        all_metrics: list[dict[str, Any]],
        outputs: list[Any],
        errors: list[str | None],
    ) -> None:
        cleanup_boundary = self._new_sample_lease_cleanup_boundary(
            sample_lease, execution_budget_lease
        )
        try:
            (
                example_result,
                output,
                example_metrics,
                llm_metrics,
            ) = await self._score_simple_example(
                func,
                config,
                dataset,
                example,
                i,
                trial_ctx,
                cleanup_boundary,
            )
            example_results.append(example_result)
            self._report_successful_simple_example(
                i,
                output,
                example_metrics,
                llm_metrics,
                sample_lease,
                progress_callback,
            )
            all_metrics.append(example_metrics)
            outputs.append(output)
            errors.append(None)

        except asyncio.CancelledError:
            # Scoring and metric callbacks run after admission and may
            # raise cancellation directly.  Clean up here as well as at
            # awaited-operation boundaries because an outer orchestrator
            # can catch this cancellation and return a partial result.
            cleanup_boundary.cancel()
            raise
        except TrialPrunedError as e:
            if example_results or e.example_results:
                e.example_results = list(example_results) + list(e.example_results)
            raise
        except Exception as e:
            logger.warning(f"Evaluation failed for example {i}: {e}")
            failed_result = self._create_failed_example_result(example, i, e)
            example_results.append(failed_result)
            self._report_failed_simple_example(
                failed_result, i, e, sample_lease, progress_callback
            )
            all_metrics.append(failed_result.metrics)
            outputs.append(None)
            errors.append(failed_result.error_message)

    async def evaluate(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        dataset: Dataset,
        *,
        sample_lease: SampleBudgetLease | None = None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None = None,
        budget: ExecutionBudget | None = None,
    ) -> EvaluationResult:
        """Evaluate function using scoring functions.

        Args:
            func: Function to evaluate
            config: Configuration parameters
            dataset: Evaluation dataset

        Returns:
            EvaluationResult with metrics and outputs

        Raises:
            EvaluationError: If evaluation fails
        """
        execution_budget_lease, blocked_result = (
            self._prepare_execution_budget_evaluation(
                budget, config, sample_lease=sample_lease
            )
        )
        if blocked_result is not None:
            return blocked_result
        if sample_lease is None:
            sample_lease = execution_budget_lease

        logger.info(  # no-echo-ok: local log; credentials masked
            f"Starting simple scoring evaluation with {len(dataset.examples)} examples, config: {redact_mapping_for_log(config)}"
        )

        self._warn_context_mode_metadata_defaulted_params(
            func, dataset, force_expand_input_mapping=True
        )

        start_time = time.time()

        # Initialize metrics tracker if capturing LLM metrics
        if self.capture_llm_metrics and self._metrics_available:
            self._metrics_tracker.start_tracking()

        from traigent.config.context import get_trial_context

        trial_ctx = get_trial_context()

        # Evaluate function on all examples
        example_results: list[ExampleResult] = []
        all_metrics: list[dict[str, Any]] = []
        outputs: list[Any] = []
        errors: list[str | None] = []
        budget_exhausted = False

        for i, example in enumerate(dataset.examples):
            if sample_lease and not sample_lease.try_take(1):
                budget_exhausted = True
                logger.info(
                    "Sample budget exhausted before processing example index %s",
                    i,
                )
                break
            await self._process_simple_example(
                func,
                config,
                dataset,
                example,
                i,
                trial_ctx,
                sample_lease,
                execution_budget_lease,
                progress_callback,
                example_results,
                all_metrics,
                outputs,
                errors,
            )

        if budget_exhausted and progress_callback:
            self._notify_sample_budget_exhausted(
                progress_callback,
                len(example_results),
                sample_lease,
                execution_budget_lease,
            )

        duration = time.time() - start_time

        # End metrics tracking if it was started
        if self.capture_llm_metrics and self._metrics_available:
            self._metrics_tracker.end_tracking()

        aggregated_metrics = self._aggregate_simple_evaluation_metrics(
            all_metrics, example_results
        )

        # Log results
        success_count = sum(1 for result in example_results if result.is_successful)
        logger.info(
            f"Simple scoring evaluation completed: {success_count}/{len(example_results)} successful, "
            f"duration: {duration:.2f}s, metrics: {aggregated_metrics}"
        )
        if budget_exhausted:
            logger.info(
                "Sample budget exhausted after %s examples (dataset size=%s)",
                len(example_results),
                len(dataset.examples),
            )

        # Return evaluation result
        result = EvaluationResult(
            config=config,
            example_results=example_results,
            aggregated_metrics=aggregated_metrics,
            total_examples=len(example_results),
            successful_examples=success_count,
            duration=duration,
            metrics=aggregated_metrics,
            outputs=outputs,
            errors=errors,
        )
        result.sample_budget_exhausted = budget_exhausted
        result.examples_consumed = len(example_results)
        return self._finalize_execution_budget_evaluation(
            budget, result, execution_budget_lease
        )

    @staticmethod
    def _model_of_captured_response(response: Any) -> str | None:
        """The model a captured response reports for itself, if any."""
        from traigent.utils.response_model import infer_response_model

        return infer_response_model(response)

    def _call_pricing_model(self, response: Any, config_model: Any) -> Any:
        """Model to price one captured call at: its own, else the configured one."""
        config_model_id = config_model if isinstance(config_model, str) else None
        return (
            resolve_pricing_model(
                self._model_of_captured_response(response), config_model_id
            )
            or config_model
        )

    @staticmethod
    def _call_metrics_unmeasured(call_metrics: Any) -> bool:
        return bool(
            getattr(call_metrics, "measured", True) is False
            or getattr(call_metrics.cost, "unmeasured", False)
        )

    def _accumulate_captured_calls(
        self,
        captured_responses: list[Any],
        config_model: Any,
        response_text: Any,
    ) -> tuple[Any, Any, float, float, bool, Any]:
        metrics_obj = None
        model_name = config_model
        measured_cost = 0.0
        unmeasured_known = 0.0
        any_unmeasured = False
        first_metrics = None
        for position, response in enumerate(captured_responses):
            call_model = self._call_pricing_model(response, config_model)
            call_metrics = self._extract_llm_metrics(
                response=response,
                model_name=call_model,
                original_prompt=None,
                response_text=response_text if position == 0 else None,
            )
            if call_metrics is None:
                any_unmeasured = True
                continue
            if first_metrics is None:
                first_metrics = call_metrics
            if self._call_metrics_unmeasured(call_metrics):
                any_unmeasured = True
                unmeasured_known += getattr(call_metrics.cost, "known_cost", 0.0)
                continue
            if metrics_obj is None:
                metrics_obj = call_metrics
                model_name = call_model
            else:
                self._merge_call_metrics(metrics_obj, call_metrics)
            measured_cost = metrics_obj.cost.total_cost
        return (
            metrics_obj,
            model_name,
            measured_cost,
            unmeasured_known,
            any_unmeasured,
            first_metrics,
        )

    def _capture_llm_metrics_for_example(
        self, output: Any, config: dict[str, Any], example_index: int
    ) -> dict[str, Any] | None:
        """Capture LLM metrics after function execution.

        Args:
            output: Function output
            config: Configuration dictionary
            example_index: Index of current example

        Returns:
            Dictionary of LLM metrics or None
        """
        if not (self.capture_llm_metrics and self._metrics_available):
            return None

        captured_responses = [r for r in self._get_all_captured_responses() if r]
        if not captured_responses:
            return None

        # Every call made while this example ran is charged, each at its own
        # model, not only the first (Traigent#2411). A call with no usage stays
        # unmeasured: it makes the example total a floor, never a $0.
        config_model = config.get("model")
        response_text = self._extract_response_text_from_output(output)
        (
            metrics_obj,
            model_name,
            measured_cost,
            unmeasured_known,
            any_unmeasured,
            first_metrics,
        ) = self._accumulate_captured_calls(
            captured_responses, config_model, response_text
        )

        if metrics_obj is None:
            # Nothing was measured: report the first call's own (unmeasured) shape.
            metrics_obj = first_metrics
            if metrics_obj is None:
                return None
        elif any_unmeasured:
            metrics_obj.cost.unmeasured = True
            metrics_obj.cost.known_cost = measured_cost + unmeasured_known

        llm_metrics = self._build_llm_metrics_dict(metrics_obj, model_name)

        logger.debug(
            f"Captured LLM metrics for example {example_index}: "
            f"tokens={llm_metrics['total_tokens']}, "
            + self._describe_captured_cost(llm_metrics)
        )

        return llm_metrics

    @staticmethod
    def _describe_captured_cost(llm_metrics: dict[str, Any]) -> str:
        if "total_cost" not in llm_metrics:
            return "cost=unmeasured"
        return f"cost=${llm_metrics['total_cost']:.8f}"

    @staticmethod
    def _merge_call_metrics(metrics_obj: Any, call_metrics: Any) -> None:
        metrics_obj.tokens.input_tokens += call_metrics.tokens.input_tokens
        metrics_obj.tokens.output_tokens += call_metrics.tokens.output_tokens
        metrics_obj.tokens.total_tokens += call_metrics.tokens.total_tokens
        metrics_obj.cost.input_cost += call_metrics.cost.input_cost
        metrics_obj.cost.output_cost += call_metrics.cost.output_cost
        metrics_obj.cost.total_cost += call_metrics.cost.total_cost
        metrics_obj.cost.unpriced = (
            metrics_obj.cost.unpriced or call_metrics.cost.unpriced
        )
        metrics_obj.cost.cache_rate_unknown = (
            metrics_obj.cost.cache_rate_unknown or call_metrics.cost.cache_rate_unknown
        )
        metrics_obj.response.response_time_ms += call_metrics.response.response_time_ms

    def _compute_example_metrics(
        self,
        output: Any,
        example: Any,
        config: dict[str, Any],
        dataset: Dataset,
        example_index: int,
        llm_metrics: dict[str, Any] | None,
    ) -> dict[str, float]:
        """Compute metrics for a single example.

        Args:
            output: Function output
            example: Current example being evaluated
            config: Configuration dictionary
            dataset: Full dataset
            example_index: Index of current example
            llm_metrics: Captured LLM metrics (if any)

        Returns:
            Dictionary of metric name to score
        """
        if self.metric_functions:
            return self._call_metric_functions(
                output, example, config, dataset, example_index, llm_metrics
            )
        elif self.scoring_function:
            return self._call_scoring_function(output, example, llm_metrics)
        return {}

    def _create_failed_example_result(
        self, example: EvaluationExample, index: int, error: Exception
    ) -> ExampleResult:
        """Create an ExampleResult for a failed evaluation.

        Args:
            example: The example that failed
            index: Index of the example
            error: The exception that occurred

        Returns:
            ExampleResult with failure information
        """
        return stamp_row_index(
            ExampleResult(
                **result_identity_fields(example, f"example_{index}"),
                input_data=example.input_data,
                expected_output=example.expected_output,
                actual_output=None,
                metrics=failed_row_metrics(self.metrics),
                execution_time=0.0,
                success=False,
                error_message=preserve_error_text(error),
                metadata=example.metadata.copy() if example.metadata else {},
            ),
            index,
        )
