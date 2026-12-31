"""Read-only client for backend optimization-results analytics.

This module powers the ``client.analytics`` read namespace and the
``traigent-analytics-mcp`` server. It is a **thin authenticated read client**:
the backend owns all analytics intelligence, so the SDK only

* sends the request with the user's existing credentials,
* validates that the response is the platform success envelope, unwraps ``data``
  (and, for the structured payloads, validates that the required payload keys
  are present), and
* returns the backend payload unchanged for aggregate readers, or a freshly
  projected allowlist for IP-sensitive per-example surfaces.

It deliberately reuses the SDK's existing credential plumbing
(:func:`traigent.cloud.auth._build_api_key_auth_headers`,
:meth:`traigent.config.backend_config.BackendConfig.get_backend_url`) rather
than adding a second API-key auth path. Tenancy is owned by the backend and
derived from the authenticated principal; this client never sends a
caller-supplied ``tenant_id``.

Wired analytics endpoints:

* ``GET /api/v1/projects/{project_id}/experiment-runs/{run_id}/results`` (run ref lookup)
* ``GET /api/v1/projects/{project_id}/experiment-runs/{experiment_run_ref}/report``
* ``GET /api/v1/projects/{project_id}/analytics/optimization-overview``
* ``POST /api/v1/optimization-comparisons``
* ``GET /api/v1/projects/{project_id}/experiment-runs/{experiment_run_ref}/decision-payload``
* ``GET /api/v1/projects/{project_id}/analytics/runs/{run_id}/pareto``
* ``GET /api/v1/projects/{project_id}/analytics/runs/{run_id}/correlations``
* ``GET /api/v1/projects/{project_id}/analytics/runs/{run_id}/leaderboard``
* ``GET /api/v1/projects/{project_id}/analytics/runs/{run_id}/parameter-insights``
* ``GET /api/v1/projects/{project_id}/analytics/runs/{run_id}/example-insights``
* ``GET /api/v1/projects/{project_id}/experiment-groups``
* ``GET /api/v1/projects/{project_id}/experiment-groups/{group_id}``
* ``GET /api/v1/projects/{project_id}/experiment-groups/{group_id}/configuration-runs``
* ``GET /api/v1/projects/{project_id}/experiment-groups/{group_id}/experiments``
* ``GET /api/v1beta/projects/{project_id}/observability/traces`` (safe projection)
* ``GET /api/v1beta/projects/{project_id}/observability/issues[/{issue_id}]``
* ``GET /api/v1beta/projects/{project_id}/observability/variants[/{variant_id}]``
* ``GET /api/v1beta/projects/{project_id}/observability/traces/{trace_id}/analysis``
* ``GET /api/v1beta/projects/{project_id}/observability/traces/{trace_id}/projection``
* ``GET /api/v1beta/projects/{project_id}/observability/traces/{trace_id}/lineage``
* ``GET /api/v1beta/projects/{project_id}/observability/analysis/tools``
* ``GET /api/v1beta/projects/{project_id}/observability/analysis/insights``
* ``POST /api/v1beta/projects/{project_id}/observability/analysis/compare``

Director (advisory-only):

* ``POST /api/v1/director/sessions``
* ``POST /api/v1/director/sessions/{session_id}/turn``
* ``GET /api/v1/director/sessions/{session_id}/state``
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote

from traigent.cloud.dtos import (
    ExperimentGroupDetailDTO,
    ExperimentGroupExperimentsPageDTO,
    ExperimentGroupsPageDTO,
    GroupedConfigurationRunsPageDTO,
)
from traigent.cloud.url_security import validate_cloud_base_url
from traigent.cloud.user_agent import get_sdk_user_agent
from traigent.config.project import read_optional_project_env
from traigent.labels.transport_gate import gate_session
from traigent.utils import optimization_only_egress as oo_egress
from traigent.utils.bounded_read import (
    capped_httpx_event_hooks,
    json_from_response,
)
from traigent.utils.logging import get_logger
from traigent.utils.url_segments import quote_path_segment

if TYPE_CHECKING:
    from traigent.observability.analytics_dtos import (
        ObservabilityAnalysisInsightsDTO,
        ObservabilityCohortComparisonDTO,
        ObservabilityIssueDetailDTO,
        ObservabilityIssueListDTO,
        ObservabilityLineageDTO,
        ObservabilityToolAnalysisDTO,
        ObservabilityTraceAnalysisDTO,
        ObservabilityTraceProjectionDTO,
        ObservabilityTraceSearchDTO,
        ObservabilityVariantDetailDTO,
        ObservabilityVariantListDTO,
    )

_AGENT_DECISION = "agent decision"
_LITERAL_00_00 = "+00:00"
_MALFORMED_AGENT_DECISION_RESPONSE = "Malformed agent decision response."

OBSERVABILITY_TRACE_SEARCH = "observability trace search"
DECISION_BRIEF = "decision brief"

logger = get_logger(__name__)

try:
    import httpx

    HTTPX_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when httpx is absent
    HTTPX_AVAILABLE = False
    httpx = None  # type: ignore[assignment]


SUPPORTED_DECISION_INTENTS: tuple[str, ...] = ("iterate", "deploy", "debug", "report")
_DEFAULT_DECISION_INTENT = "iterate"

# Required keys the SDK asserts before returning a payload. The
# backend may add fields; the SDK only fails closed when a required key is
# missing (a malformed/partial response must never look like success).
_DECISION_PAYLOAD_REQUIRED_KEYS = frozenset(
    {
        "run_id",
        "project_id",
        "intent",
        "headline",
        "confidence",
        "recommended_action",
        "evidence",
        "drilldowns",
        "warnings",
    }
)
# Optional first-party attribution block. Allowed-but-not-required: absent on
# degenerate/empty briefs; when present it must match the expected shape
# exactly and is surfaced unchanged on the returned payload.
_ATTRIBUTION_FIELDS = frozenset(
    {"source", "label", "headline", "why", "basis", "engine"}
)
_ATTRIBUTION_BASIS_TOKENS = frozenset(
    {
        "optimization_history",
        "run_comparison",
        "parameter_importance",
        "value_priors",
        "optimization_logic",
    }
)
_ATTRIBUTION_ENGINES = frozenset({"rules", "policy"})
_RUN_PARETO_REQUIRED_KEYS = frozenset(
    {
        "run_id",
        "project_id",
        "measures",
        "frontier",
        "dominated",
        "shape",
        "warnings",
    }
)
_RUN_CORRELATIONS_REQUIRED_KEYS = frozenset(
    {
        "run_id",
        "method",
        "sample_size",
        "measure_correlations",
        "parameter_correlations",
        "warnings",
    }
)
_RUN_LEADERBOARD_REQUIRED_KEYS = frozenset({"run_id", "ranking_basis", "configs"})
_RUN_PARAMETER_INSIGHTS_REQUIRED_KEYS = frozenset(
    {
        "run_id",
        "target_measure",
        "min_trials",
        "drivers",
        "interactions",
        "warnings",
    }
)
_RUN_EXAMPLE_INSIGHTS_REQUIRED_KEYS = frozenset(
    {
        "run_id",
        "privacy_mode",
        "summary",
        "example_rows",
        "cohorts",
        "recommendations",
        "redactions",
    }
)
_EXAMPLE_INSIGHT_REF_PATTERN = re.compile(r"^exref_[0-9a-f]{16}\Z")
_EXAMPLE_INSIGHT_MAX_SAFE_EXAMPLE_REFS = 50
_EXAMPLE_INSIGHTS_DATASET_QUALITIES = frozenset({"low", "medium", "high"})
_EXAMPLE_INSIGHT_REVIEW_PRIORITIES = frozenset({"critical", "high", "medium", "low"})
_EXAMPLE_INSIGHT_DIFFICULTY_BUCKETS = frozenset({"low", "medium", "high", "unknown"})
_EXAMPLE_INSIGHT_SUSPICIOUS_FLAGS = frozenset(
    {
        "low_agent_strength_correlation",
        "anomalous_low_success",
        "high_response_variance",
        "possible_mislabel",
        "redundant_pattern",
        "low_sample_support",
    }
)
_EXAMPLE_INSIGHT_RECOMMENDED_ACTIONS = frozenset(
    {
        "review_label",
        "clarify_expected_output",
        "increase_repetitions",
        "replace_or_rewrite",
        "keep_as_hard_case",
        "inspect_evaluator",
        # "remove_redundant" is retired: acting on removal advice derived from
        # observed results can bias the user's own measurements. A backend that
        # still emits it is rejected by the allowlist check below.
    }
)

# Allowlists for nested aggregate fields in get_example_insights() — derived from
# BackendAnalyticsClient's RunExampleInsights Pydantic schema (ExampleInsightsSummary,
# ExampleInsightsCohort, ExampleInsightsRecommendation, ExampleInsightsRedactions in
# shared_infrastructure/schemas/run_analytics.py) and from the extended fixture in
# tests/unit/cloud/test_analytics_client.py (which documents count keys that the backend
# schema will expose in subsequent releases). All fields are coarse-aggregated, backend-
# redacted, and contain no proprietary per-example signals.
_EXAMPLE_INSIGHTS_SUMMARY_KEYS: frozenset[str] = frozenset(
    {
        "example_count",
        "weak_example_count",
        "unstable_example_count",
        "suspicious_example_count",
        "notable_example_count",
        "stable_example_count",
        "dataset_quality",
    }
)
_EXAMPLE_INSIGHTS_COHORT_KEYS: frozenset[str] = frozenset(
    {"kind", "count", "impact", "safe_example_refs", "recommendation"}
)
_EXAMPLE_INSIGHTS_RECOMMENDATION_KEYS: frozenset[str] = frozenset({"action", "reason"})
_EXAMPLE_INSIGHTS_REDACTIONS_KEYS: frozenset[str] = frozenset(
    {"raw_proprietary_signals_hidden", "raw_prompt_text_hidden_by_default"}
)

# MCP-visible observability responses use endpoint-specific, nesting-specific
# reconstruction below. A shared recursive key vocabulary is intentionally not
# used: an otherwise safe key at the wrong nesting must fail closed.
_OBSERVABILITY_TRACE_STATUSES = frozenset(
    {"running", "completed", "failed", "rejected"}
)
# Read side only: the server may report ``unknown`` for traces whose final
# state cannot be determined. Never an outbound (write-side) status, and never
# part of the required ``status_counts`` key set (#2588).
_OBSERVABILITY_TRACE_READ_STATUSES = _OBSERVABILITY_TRACE_STATUSES | frozenset(
    {"unknown"}
)
_OBSERVABILITY_TRACE_STATUS_ALIASES = {
    "success": "completed",
    "error": "failed",
    "timeout": "failed",
    "cancelled": "rejected",
}
_OBSERVABILITY_OBSERVATION_KINDS = frozenset(
    {
        "span",
        "generation",
        "event",
        "tool_call",
        "agent",
        "chain",
        "tool",
        "retriever",
        "evaluator",
        "embedding",
        "guardrail",
    }
)
_OBSERVABILITY_EXECUTION_CONTEXT_KEYS = frozenset(
    {
        "schema_version",
        "agent_id",
        "agent_version",
        "release_id",
        "deployment_id",
        "code_revision",
        "configuration_id",
        "configuration_version",
        "prompt_id",
        "prompt_version",
        "toolset_id",
        "toolset_version",
        "evaluator_id",
        "evaluator_version",
        "dataset_id",
        "dataset_version",
        "experiment_run_id",
        "configuration_run_id",
        "optimization_run_id",
        "intervention_id",
    }
)
_OBSERVABILITY_HASH_PATTERN = re.compile(r"^[a-f0-9]{64}$")

_OBSERVABILITY_MAX_PAGE_SIZE = 100
_OBSERVABILITY_MAX_TRACE_SLICE = 500
_OBSERVABILITY_MAX_WINDOW = timedelta(days=31)
# Trace-search filter vocabulary and bounds, shared with the analytics MCP tool.
# Model and tag lengths match the server's own limits (255 characters each),
# and the outcome kinds are the server's closed outcome vocabulary. The tag
# count is SDK policy: tags AND together and a trace carries at most 64, so 20
# keeps the repeated-key query string bounded.
OBSERVABILITY_OUTCOME_KINDS: tuple[str, ...] = (
    "conversion",
    "resolution",
    "csat",
    "custom",
)
OBSERVABILITY_MAX_MODEL_LENGTH = 255
OBSERVABILITY_MAX_TAG_LENGTH = 255
OBSERVABILITY_MAX_TAGS = 20
_OBSERVABILITY_ISSUE_LIST_REQUIRED_KEYS = frozenset(
    {"items", "page", "per_page", "total", "generated_at"}
)
_OBSERVABILITY_ISSUE_DETAIL_REQUIRED_KEYS = frozenset(
    {
        "issue",
        "occurrences",
        "occurrence_page",
        "occurrences_per_page",
        "total_occurrences",
        "variant_ids",
        "generated_at",
    }
)
_OBSERVABILITY_VARIANT_LIST_REQUIRED_KEYS = _OBSERVABILITY_ISSUE_LIST_REQUIRED_KEYS
_OBSERVABILITY_VARIANT_DETAIL_REQUIRED_KEYS = frozenset(
    {
        "variant",
        "traces",
        "trace_page",
        "traces_per_page",
        "total_traces",
        "generated_at",
    }
)
_OBSERVABILITY_TRACE_ANALYSIS_REQUIRED_KEYS = frozenset(
    {
        "project_id",
        "trace_id",
        "analysis_status",
        "failure_code",
        "fingerprint",
        "variant_id",
        "critical_path",
        "repeat_groups",
        "tool_summaries",
        "issue_ids",
        "derivation",
    }
)
_OBSERVABILITY_TRACE_PROJECTION_REQUIRED_KEYS = frozenset(
    {
        "project_id",
        "trace_id",
        "projection_mode",
        "content_included",
        "items",
        "next_cursor",
        "has_more",
        "generated_at",
    }
)
_OBSERVABILITY_TOOL_ANALYSIS_REQUIRED_KEYS = frozenset(
    {"project_id", "start_time", "end_time", "items", "generated_at"}
)
_OBSERVABILITY_COHORT_COMPARISON_REQUIRED_KEYS = frozenset(
    {
        "project_id",
        "reference",
        "comparison",
        "matched_pair_count",
        "deltas",
        "generated_at",
    }
)
_OBSERVABILITY_LINEAGE_REQUIRED_KEYS = frozenset(
    {"project_id", "trace_id", "execution_context", "links", "generated_at"}
)
_OBSERVABILITY_ANALYSIS_INSIGHTS_REQUIRED_KEYS = frozenset(
    {
        "project_id",
        "start_time",
        "end_time",
        "content_included",
        "conformance",
        "recommendations",
        "limitations",
        "generated_at",
    }
)
_OBSERVABILITY_CONFORMANCE_REQUIRED_KEYS = frozenset(
    {
        "baseline_type",
        "baseline_variant_id",
        "analyzed_trace_count",
        "sampled_trace_count",
        "total_trace_count",
        "analysis_coverage",
        "sample_coverage",
        "conforming_trace_count",
        "conformance_rate",
        "alternate_trace_count",
        "alternate_rate",
        "alternate_variant_count",
        "deviations",
        "sample_truncated",
        "interpretation",
    }
)
_OBSERVABILITY_DEVIATION_REQUIRED_KEYS = frozenset(
    {
        "variant_id",
        "trace_count",
        "failed_trace_count",
        "representative_trace_id",
        "evidence_trace_ids",
        "share",
    }
)
_OBSERVABILITY_RECOMMENDATION_REQUIRED_KEYS = frozenset(
    {
        "id",
        "category",
        "priority",
        "confidence",
        "subject",
        "evidence",
        "suggested_action",
        "measurement",
    }
)
_OBSERVABILITY_MEASUREMENT_REQUIRED_KEYS = frozenset(
    {"comparison", "metrics", "intervention_context_key"}
)
_OBSERVABILITY_RECOMMENDATION_EVIDENCE_KEYS = frozenset(
    {
        "normalized_tool_id",
        "trace_count",
        "attempt_count",
        "issue_ids",
        "failure_count",
        "failure_rate",
        "retry_count",
        "retry_rate",
        "fallback_count",
        "fallback_rate",
        "issue_id",
        "detector_family",
        "occurrence_count",
        "affected_trace_count",
        "baseline_variant_id",
        "analyzed_trace_count",
        "sampled_trace_count",
        "alternate_trace_count",
        "alternate_rate",
        "alternate_variant_count",
    }
)
_OBSERVABILITY_RECOMMENDATION_CATEGORIES = frozenset(
    {
        "tool_reliability",
        "retry_policy",
        "tool_routing",
        "recurring_issue",
        "behavioral_variation",
    }
)
_OBSERVABILITY_RECOMMENDATION_PRIORITIES = frozenset({"high", "medium", "low"})
_OBSERVABILITY_DETECTOR_FAMILIES = frozenset(
    {"explicit_error", "loop", "retry", "fallback", "dead_end"}
)
_OBSERVABILITY_SAFE_IDENTIFIER_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:@/+~-]{0,127}$"
)
_OBSERVABILITY_COHORT_METRICS = frozenset(
    {
        "quality_score",
        "cost_usd",
        "latency_ms",
        "error_rate",
        "retry_rate",
        "fallback_rate",
        "input_tokens",
        "output_tokens",
    }
)


class AnalyticsClientError(RuntimeError):
    """Raised when the analytics backend returns a malformed response.

    Transport errors (connection failures, non-2xx status) are surfaced as the
    underlying :class:`httpx.HTTPError` so callers can distinguish "the backend
    said no" from "the backend lied about the shape".

    ``status_code`` carries the HTTP status when one is known. It is a closed
    integer field, so the message text can stay a constant (no response body
    or request detail is echoed).
    """

    def __init__(self, message: str = "", *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _require_object(payload: Any, *, what: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise AnalyticsClientError(
            f"Malformed {what} response: expected a JSON object."
        )
    return cast(dict[str, Any], payload)


def _unwrap_success_data(payload: Any, *, what: str) -> dict[str, Any]:
    envelope = _require_object(payload, what=what)
    if envelope.get("success") is not True or "data" not in envelope:
        raise AnalyticsClientError(
            f"Malformed {what} response: expected Traigent success envelope with data."
        )
    return _require_object(envelope["data"], what=what)


def _parse_response(payload: Any, *, what: str, envelope: bool) -> dict[str, Any]:
    """Unwrap the analytics ``{success, data}`` envelope, or read a bare object.

    The Director endpoints do NOT use the envelope: they return bare response
    objects (for example ``session_id`` at the top level), so they are read
    without the envelope check.
    """
    if envelope:
        return _unwrap_success_data(payload, what=what)
    return _require_object(payload, what=what)


def _require_keys(
    payload: dict[str, Any], required: frozenset[str], *, what: str
) -> None:
    missing = sorted(required - payload.keys())
    if missing:
        raise AnalyticsClientError(
            f"Malformed {what} response: missing required key(s): {', '.join(missing)}."
        )


def _validate_attribution(value: Any, *, what: str) -> None:
    """Validate the optional first-party attribution block, failing closed.

    Absent is legal (degenerate/empty responses omit it). When present, the
    block must match the expected shape exactly: a Traigent-sourced label,
    non-empty headline/why strings, a non-empty basis drawn from the known
    token set, and a rules|policy engine. A malformed block fails closed the
    same way other malformed sub-objects do.
    """
    if not isinstance(value, dict) or set(value) != _ATTRIBUTION_FIELDS:
        raise AnalyticsClientError(
            f"Malformed {what} response: attribution fields are invalid."
        )
    if value.get("source") != "traigent" or value.get("label") != "Traigent":
        raise AnalyticsClientError(
            f"Malformed {what} response: attribution must be first-party Traigent."
        )
    text_limits = {"headline": 500, "why": 1000}
    for field, max_length in text_limits.items():
        text = value.get(field)
        if not isinstance(text, str) or not text.strip() or len(text) > max_length:
            raise AnalyticsClientError(
                f"Malformed {what} response: attribution.{field} must be a "
                f"non-blank string of at most {max_length} characters."
            )
    basis = value.get("basis")
    if (
        not isinstance(basis, list)
        or not basis
        or any(
            not isinstance(token, str) or token not in _ATTRIBUTION_BASIS_TOKENS
            for token in basis
        )
        or len(basis) > 5
        or len(set(basis)) != len(basis)
    ):
        raise AnalyticsClientError(
            f"Malformed {what} response: attribution.basis must be a non-empty "
            "list of at most five unique known basis tokens."
        )
    engine = value.get("engine")
    if not isinstance(engine, str) or engine not in _ATTRIBUTION_ENGINES:
        raise AnalyticsClientError(
            f"Malformed {what} response: attribution.engine must be 'rules' or "
            "'policy'."
        )


def _project_example_insight_row(row: Any, *, index: int) -> dict[str, Any]:
    prefix = f"Malformed example insights response: example_rows[{index}]"
    if not isinstance(row, dict):
        raise AnalyticsClientError(f"{prefix} must be an object.")

    safe_example_ref = row.get("safe_example_ref")
    if not isinstance(safe_example_ref, str) or not _EXAMPLE_INSIGHT_REF_PATTERN.match(
        safe_example_ref
    ):
        raise AnalyticsClientError(
            f"{prefix}.safe_example_ref must match ^exref_[0-9a-f]{{16}}$."
        )

    review_priority = row.get("review_priority")
    if review_priority not in _EXAMPLE_INSIGHT_REVIEW_PRIORITIES:
        raise AnalyticsClientError(
            f"{prefix}.review_priority must be one of: "
            f"{', '.join(sorted(_EXAMPLE_INSIGHT_REVIEW_PRIORITIES))}."
        )

    difficulty_bucket = row.get("difficulty_bucket")
    if difficulty_bucket not in _EXAMPLE_INSIGHT_DIFFICULTY_BUCKETS:
        raise AnalyticsClientError(
            f"{prefix}.difficulty_bucket must be one of: "
            f"{', '.join(sorted(_EXAMPLE_INSIGHT_DIFFICULTY_BUCKETS))}."
        )

    suspicious_flags = row.get("suspicious_flags")
    if not isinstance(suspicious_flags, list):
        raise AnalyticsClientError(f"{prefix}.suspicious_flags must be a list.")
    invalid_flags = [
        flag
        for flag in suspicious_flags
        if flag not in _EXAMPLE_INSIGHT_SUSPICIOUS_FLAGS
    ]
    if invalid_flags:
        raise AnalyticsClientError(
            f"{prefix}.suspicious_flags contains unsupported value(s): "
            f"{', '.join(str(flag) for flag in invalid_flags)}."
        )

    recommended_action = row.get("recommended_action")
    if recommended_action not in _EXAMPLE_INSIGHT_RECOMMENDED_ACTIONS:
        raise AnalyticsClientError(
            f"{prefix}.recommended_action must be one of: "
            f"{', '.join(sorted(_EXAMPLE_INSIGHT_RECOMMENDED_ACTIONS))}."
        )

    # Optional client-owned example identifier: the id
    # the caller submitted in the evaluation dataset, enabling a local content
    # join. Identity only — the same identity already crosses on /scores keys
    # and GuidancePlan seed_ref. Shape-checked fail-closed: anything but a
    # non-empty string of at most 255 chars (e.g. a number, which could be a
    # covert signal channel) is rejected, not passed through.
    example_id = row.get("example_id")
    if example_id is not None and (
        not isinstance(example_id, str)
        or not example_id.strip()
        or len(example_id) > 255
    ):
        raise AnalyticsClientError(
            f"{prefix}.example_id must be a non-empty string of at most "
            "255 characters when present."
        )

    projected: dict[str, Any] = {
        "safe_example_ref": safe_example_ref,
        "review_priority": review_priority,
        "difficulty_bucket": difficulty_bucket,
        "suspicious_flags": list(suspicious_flags),
        "recommended_action": recommended_action,
    }
    if example_id is not None:
        projected["example_id"] = example_id
    return projected


def _project_aggregate(data: Any, keys: frozenset[str], *, what: str) -> dict[str, Any]:
    """Project a mapping to its known-safe keys, dropping unknown/raw keys.

    Unknown nested keys can carry proprietary signals or raw backend state.
    This function is the nested-aggregate counterpart of the per-row construction
    in :func:`_project_example_insight_row`: both rebuild output by allowlist so
    nothing unknown can pass through regardless of what the backend sends. Note
    that this allowlists by *key* only — callers whose values carry a specific
    contract (e.g. ``summary.dataset_quality``, ``cohorts[].safe_example_refs``)
    must additionally validate those values themselves (see
    :func:`_project_example_insights_summary` and
    :func:`_project_example_insights_cohort`); an unvalidated value allowlisted
    by key alone could still smuggle raw/proprietary content through.
    """
    if not isinstance(data, dict):
        raise AnalyticsClientError(
            f"Malformed example insights response: {what} must be an object."
        )
    return {k: v for k, v in data.items() if k in keys}


def _assert_allowed_string(value: Any, allowed: frozenset[str], *, what: str) -> str:
    """Validate that ``value`` is one of a fixed set of enum strings.

    Mirrors the JS SDK's ``assertAllowedString`` to close the same
    value-validation gap for cross-SDK parity.
    """
    if not isinstance(value, str) or value not in allowed:
        raise AnalyticsClientError(
            f"Malformed example insights response: {what} must be one of: "
            f"{', '.join(sorted(allowed))}."
        )
    return value


def _assert_safe_example_refs(value: Any, *, what: str) -> list[str]:
    """Validate a cohort's ``safe_example_refs`` list.

    Each element must be an opaque ``exref_`` reference matching the backend
    contract (``run_analytics_service._safe_example_refs``), and the list must
    not exceed the backend's cap. Mirrors the JS SDK's
    ``assertSafeExampleRefs`` for cross-SDK parity.
    """
    if not isinstance(value, list):
        raise AnalyticsClientError(
            f"Malformed example insights response: {what} must be a list."
        )
    if len(value) > _EXAMPLE_INSIGHT_MAX_SAFE_EXAMPLE_REFS:
        raise AnalyticsClientError(
            f"Malformed example insights response: {what} must contain at most "
            f"{_EXAMPLE_INSIGHT_MAX_SAFE_EXAMPLE_REFS} refs."
        )
    for ref in value:
        if not isinstance(ref, str) or not _EXAMPLE_INSIGHT_REF_PATTERN.match(ref):
            raise AnalyticsClientError(
                f"Malformed example insights response: {what} must only contain "
                "refs matching ^exref_[0-9a-f]{16}$."
            )
    return list(value)


def _project_example_insights_summary(data: Any) -> dict[str, Any]:
    """Project + value-validate the ``summary`` aggregate.

    ``dataset_quality`` is required and must be one of the fixed
    ``Literal["low", "medium", "high"]`` enum values; a backend regression
    emitting a raw/unexpected value must fail closed rather than pass through.
    """
    summary = _project_aggregate(data, _EXAMPLE_INSIGHTS_SUMMARY_KEYS, what="summary")
    summary["dataset_quality"] = _assert_allowed_string(
        summary.get("dataset_quality"),
        _EXAMPLE_INSIGHTS_DATASET_QUALITIES,
        what="summary.dataset_quality",
    )
    return summary


def _project_example_insights_cohort(cohort: Any, *, index: int) -> dict[str, Any]:
    """Project + value-validate one ``cohorts[]`` aggregate.

    ``safe_example_refs`` is optional per cohort, but when present each element
    must be a well-formed opaque ref within the backend's cap — a backend
    regression placing raw prompt text/emails in this list must not pass
    through the SDK.
    """
    projected = _project_aggregate(
        cohort, _EXAMPLE_INSIGHTS_COHORT_KEYS, what=f"cohorts[{index}]"
    )
    if "safe_example_refs" in projected:
        projected["safe_example_refs"] = _assert_safe_example_refs(
            projected["safe_example_refs"],
            what=f"cohorts[{index}].safe_example_refs",
        )
    return projected


def _exact_observability_object(
    payload: Any,
    *,
    keys: frozenset[str],
    what: str,
    require_all: bool = True,
    required: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Closed-key check; ``required`` (subset of ``keys``) makes the rest optional."""
    source = _require_object(payload, what=what)
    if required is not None:
        _require_keys(source, required, what=what)
        _require_exact_keys(source, keys, what=what, require_all=False)
    else:
        _require_exact_keys(source, keys, what=what, require_all=require_all)
    return source


_OBSERVABILITY_COST_STATUSES = frozenset(
    {"priced", "unpriced", "partial", "not_applicable"}
)


_TRACE_SEARCH_SAFE_ITEM_KEYS = frozenset(
    {
        "id",
        "status",
        "environment",
        "release",
        "started_at",
        "ended_at",
        "observation_count",
        "total_input_tokens",
        "total_output_tokens",
        "total_tokens",
        "total_cost_usd",
        "total_latency_ms",
        "cost_status",
        "priced_cost_usd",
        "unpriced_observation_count",
    }
)
_TRACE_SEARCH_KNOWN_CONTENT_KEYS = frozenset(
    {
        "tenant_id",
        "project_id",
        "session_id",
        "name",
        "user_id",
        "custom_trace_id",
        "tags",
        "metadata",
        "execution_context",
        "input_data",
        "output_data",
        "is_bookmarked",
        "bookmarked_at",
        "bookmarked_by",
        "is_published",
        "published_at",
        "published_by",
        "otel_trace_id",
        "otel_parent_span_id",
        "root_observation_count",
        "created_at",
        "updated_at",
        "sum_observation_latency_ms",
        "wall_clock_latency_ms",
        "user_display_name",
        "bookmarked_by_display_name",
        "published_by_display_name",
    }
)


def _normalize_trace_search_status(item: dict[str, Any], index: int) -> dict[str, Any]:
    if "status" not in item:
        return item
    raw_status = item["status"]
    item_status = (
        _OBSERVABILITY_TRACE_STATUS_ALIASES.get(raw_status, raw_status)
        if isinstance(raw_status, str)
        else raw_status
    )
    _require_observability_enum(
        item_status,
        _OBSERVABILITY_TRACE_READ_STATUSES,
        what=f"items[{index}].status",
    )
    item = {**item, "status": item_status}
    return item


def _validate_trace_search_item_fields(item: dict[str, Any], index: int) -> None:
    if "environment" in item:
        _require_safe_observability_identifier(
            item["environment"],
            what=f"items[{index}].environment",
            nullable=True,
            maximum=64,
        )
    if "release" in item:
        _require_safe_observability_identifier(
            item["release"], what=f"items[{index}].release", nullable=True
        )
    for field in ("started_at", "ended_at"):
        if field in item and item[field] is not None:
            _require_observability_datetime(item[field], what=f"items[{index}].{field}")
    for field in (
        "observation_count",
        "total_input_tokens",
        "total_output_tokens",
        "total_tokens",
        "total_latency_ms",
    ):
        if field in item:
            _require_observability_integer(item[field], what=f"items[{index}].{field}")
    # Null total_cost_usd means unknown cost (unpriced/partial); reject only
    # negatives and non-numbers.
    for field in ("total_cost_usd", "priced_cost_usd"):
        if field in item and item[field] is not None:
            _require_non_negative_observability_number(
                item[field], what=f"items[{index}].{field}"
            )
    if "cost_status" in item:
        _require_observability_enum(
            item["cost_status"],
            _OBSERVABILITY_COST_STATUSES,
            what=f"items[{index}].cost_status",
        )
    if item.get("unpriced_observation_count") is not None:
        _require_observability_integer(
            item["unpriced_observation_count"],
            what=f"items[{index}].unpriced_observation_count",
        )


def _project_trace_search_item(value: Any, index: int) -> dict[str, Any]:
    item = _require_object(value, what=f"observability trace search items[{index}]")
    unsupported = sorted(
        set(item).difference(
            _TRACE_SEARCH_SAFE_ITEM_KEYS | _TRACE_SEARCH_KNOWN_CONTENT_KEYS
        )
    )
    if unsupported:
        raise AnalyticsClientError(
            "Malformed observability trace search response: an unsupported key "
            f"is present in items[{index}]."
        )
    if "id" not in item:
        raise AnalyticsClientError(
            f"Malformed observability trace search items[{index}] response: "
            "missing required key(s): id."
        )
    _require_safe_observability_identifier(item["id"], what=f"items[{index}].id")
    item = _normalize_trace_search_status(item, index)
    _validate_trace_search_item_fields(item, index)
    return {key: item[key] for key in _TRACE_SEARCH_SAFE_ITEM_KEYS if key in item}


def _project_observability_trace_search(payload: Any) -> dict[str, Any]:
    """Rebuild the safe subset of the ordinary trace-summary response."""
    source = _require_object(payload, what=OBSERVABILITY_TRACE_SEARCH)
    allowed_top = frozenset(
        {"items", "pagination", "page", "per_page", "total", "has_more"}
    )
    _require_exact_keys(
        source, allowed_top, what=OBSERVABILITY_TRACE_SEARCH, require_all=False
    )
    items = _require_bounded_list(
        source.get("items"), what="observability trace search items", maximum=100
    )
    projected_items: list[dict[str, Any]] = [
        _project_trace_search_item(value, index) for index, value in enumerate(items)
    ]

    pagination = source.get("pagination")
    if pagination is not None:
        page_info = _exact_observability_object(
            pagination,
            keys=frozenset(
                {"page", "per_page", "total", "total_pages", "has_next", "has_prev"}
            ),
            what="observability trace search pagination",
            require_all=False,
        )
    else:
        page_info = source
    page = page_info.get("page", 1)
    per_page = page_info.get("per_page", len(items) or 1)
    total = page_info.get("total", len(items))
    has_more = page_info.get("has_next", source.get("has_more", False))
    _require_observability_integer(page, what="trace search page", minimum=1)
    _require_observability_integer(per_page, what="trace search per_page", minimum=1)
    _require_observability_integer(total, what="trace search total")
    if "total_pages" in page_info:
        _require_observability_integer(
            page_info["total_pages"], what="trace search total_pages", minimum=1
        )
    for field in ("has_next", "has_prev"):
        if field in page_info and not isinstance(page_info[field], bool):
            raise AnalyticsClientError(
                f"Malformed observability trace search response: {field} must be a boolean."
            )
    if not isinstance(has_more, bool):
        raise AnalyticsClientError(
            "Malformed observability trace search response: has_more must be a boolean."
        )
    return {
        "items": projected_items,
        "page": page,
        "per_page": per_page,
        "total": total,
        "has_more": has_more,
    }


def _project_observability_issue(payload: Any, *, what: str) -> dict[str, Any]:
    keys = frozenset(
        {
            "id",
            "project_id",
            "detector_family",
            "problem_signature",
            "signature_spec_version",
            "state",
            "severity",
            "occurrence_count",
            "affected_trace_count",
            "reopen_count",
            "first_seen_at",
            "last_seen_at",
            "created_at",
            "updated_at",
            "state_changed_at",
            "superseded_by_issue_id",
            "version",
        }
    )
    source = _exact_observability_object(payload, keys=keys, what=what)
    for field in ("id", "project_id"):
        _require_safe_observability_identifier(source[field], what=f"{what}.{field}")
    _require_safe_observability_identifier(
        source["signature_spec_version"],
        what=f"{what}.signature_spec_version",
        maximum=64,
    )
    _require_observability_enum(
        source["detector_family"],
        _OBSERVABILITY_DETECTOR_FAMILIES,
        what=f"{what}.detector_family",
    )
    _require_observability_hash(
        source["problem_signature"], what=f"{what}.problem_signature"
    )
    _require_observability_enum(
        source["state"],
        frozenset({"open", "acknowledged", "resolved", "ignored"}),
        what=f"{what}.state",
    )
    _require_observability_enum(
        source["severity"],
        frozenset({"info", "warning", "error", "critical"}),
        what=f"{what}.severity",
    )
    for field, minimum in (
        ("occurrence_count", 1),
        ("affected_trace_count", 1),
        ("reopen_count", 0),
        ("version", 1),
    ):
        _require_observability_integer(
            source[field], what=f"{what}.{field}", minimum=minimum
        )
    for field in (
        "first_seen_at",
        "last_seen_at",
        "created_at",
        "updated_at",
        "state_changed_at",
    ):
        _require_observability_datetime(source[field], what=f"{what}.{field}")
    _require_safe_observability_identifier(
        source["superseded_by_issue_id"],
        what=f"{what}.superseded_by_issue_id",
        nullable=True,
    )
    return {key: source[key] for key in keys}


def _project_observability_fingerprint(payload: Any, *, what: str) -> dict[str, Any]:
    keys = frozenset(
        {
            "value",
            "algorithm",
            "fingerprint_spec_version",
            "canonical_event_count",
            "root_count",
        }
    )
    source = _exact_observability_object(payload, keys=keys, what=what)
    _require_observability_hash(source["value"], what=f"{what}.value")
    if source["algorithm"] != "sha256":
        raise AnalyticsClientError(
            f"Malformed {what} response: algorithm must be sha256."
        )
    _require_safe_observability_identifier(
        source["fingerprint_spec_version"],
        what=f"{what}.fingerprint_spec_version",
        maximum=64,
    )
    for field in ("canonical_event_count", "root_count"):
        _require_observability_integer(source[field], what=f"{what}.{field}")
    return {key: source[key] for key in keys}


def _project_observability_derivation(payload: Any, *, what: str) -> dict[str, Any]:
    keys = frozenset(
        {
            "derivation_run_id",
            "deriver",
            "deriver_version",
            "input_revision",
            "input_digest",
            "derived_at",
        }
    )
    source = _exact_observability_object(payload, keys=keys, what=what)
    _require_safe_observability_identifier(
        source["derivation_run_id"], what=f"{what}.derivation_run_id"
    )
    _require_safe_observability_identifier(
        source["deriver_version"], what=f"{what}.deriver_version", maximum=64
    )
    _require_observability_enum(
        source["deriver"],
        frozenset(
            {
                "structural_analysis",
                "variant_assignment",
                "issue_detection",
                "lineage_projection",
                "cohort_analysis",
            }
        ),
        what=f"{what}.deriver",
    )
    _require_observability_integer(
        source["input_revision"], what=f"{what}.input_revision", minimum=1
    )
    _require_observability_hash(source["input_digest"], what=f"{what}.input_digest")
    _require_observability_datetime(source["derived_at"], what=f"{what}.derived_at")
    return {key: source[key] for key in keys}


def _project_observability_issue_evidence(payload: Any, *, what: str) -> dict[str, Any]:
    keys = frozenset(
        {
            "evidence_type",
            "trace_id",
            "observation_id",
            "start_observation_id",
            "end_observation_id",
            "start_sequence_index",
            "end_sequence_index",
            "repeat_count",
            "error_category",
        }
    )
    source = _exact_observability_object(payload, keys=keys, what=what)
    evidence_type = _require_observability_enum(
        source["evidence_type"],
        frozenset(
            {
                "explicit_error",
                "repeated_subsequence",
                "retry_sequence",
                "fallback_transition",
                "terminal_dead_end",
            }
        ),
        what=f"{what}.evidence_type",
    )
    _require_safe_observability_identifier(source["trace_id"], what=f"{what}.trace_id")
    for field in ("observation_id", "start_observation_id", "end_observation_id"):
        _require_safe_observability_identifier(
            source[field], what=f"{what}.{field}", nullable=True
        )
    for field in ("start_sequence_index", "end_sequence_index"):
        if source[field] is not None:
            _require_observability_integer(
                source[field], what=f"{what}.{field}", minimum=0, maximum=1_000_000
            )
    if source["repeat_count"] is not None:
        _require_observability_integer(
            source["repeat_count"],
            what=f"{what}.repeat_count",
            minimum=2,
            maximum=1_000_000,
        )
    if source["error_category"] is not None:
        _require_observability_enum(
            source["error_category"],
            frozenset(
                {
                    "authentication",
                    "authorization",
                    "timeout",
                    "rate_limit",
                    "validation",
                    "model",
                    "tool",
                    "dependency",
                    "cancelled",
                    "unknown",
                }
            ),
            what=f"{what}.error_category",
        )
    if (
        evidence_type in {"explicit_error", "terminal_dead_end"}
        and source["observation_id"] is None
    ):
        raise AnalyticsClientError(
            f"Malformed {what} response: observation_id is required for {evidence_type}."
        )
    if evidence_type in {
        "repeated_subsequence",
        "retry_sequence",
        "fallback_transition",
    }:
        required_coordinates = (
            "start_observation_id",
            "end_observation_id",
            "start_sequence_index",
            "end_sequence_index",
        )
        if any(source[field] is None for field in required_coordinates):
            raise AnalyticsClientError(
                f"Malformed {what} response: structural evidence coordinates are required."
            )
    if evidence_type == "repeated_subsequence" and source["repeat_count"] is None:
        raise AnalyticsClientError(
            f"Malformed {what} response: repeat_count is required for repeated_subsequence."
        )
    return {key: source[key] for key in keys}


def _project_observability_issue_occurrence(
    payload: Any, *, index: int
) -> dict[str, Any]:
    what = f"observability issue occurrences[{index}]"
    keys = frozenset(
        {
            "id",
            "issue_id",
            "project_id",
            "trace_id",
            "variant_id",
            "detector_rule_version",
            "detected_at",
            "fingerprint",
            "derivation",
            "evidence",
        }
    )
    source = _exact_observability_object(payload, keys=keys, what=what)
    for field in ("id", "issue_id", "project_id", "trace_id"):
        _require_safe_observability_identifier(source[field], what=f"{what}.{field}")
    _require_safe_observability_identifier(
        source["detector_rule_version"],
        what=f"{what}.detector_rule_version",
        maximum=64,
    )
    _require_safe_observability_identifier(
        source["variant_id"], what=f"{what}.variant_id", nullable=True
    )
    _require_observability_datetime(source["detected_at"], what=f"{what}.detected_at")
    evidence = _require_bounded_list(
        source["evidence"], what=f"{what}.evidence", maximum=16
    )
    if not evidence:
        raise AnalyticsClientError(
            f"Malformed {what} response: evidence must not be empty."
        )
    return {
        "id": source["id"],
        "issue_id": source["issue_id"],
        "project_id": source["project_id"],
        "trace_id": source["trace_id"],
        "variant_id": source["variant_id"],
        "detector_rule_version": source["detector_rule_version"],
        "detected_at": source["detected_at"],
        "fingerprint": _project_observability_fingerprint(
            source["fingerprint"], what=f"{what}.fingerprint"
        ),
        "derivation": _project_observability_derivation(
            source["derivation"], what=f"{what}.derivation"
        ),
        "evidence": [
            _project_observability_issue_evidence(
                value, what=f"{what}.evidence[{evidence_index}]"
            )
            for evidence_index, value in enumerate(evidence)
        ],
    }


def _project_observability_issue_list(payload: Any) -> dict[str, Any]:
    source = _exact_observability_object(
        payload,
        keys=_OBSERVABILITY_ISSUE_LIST_REQUIRED_KEYS,
        what="observability issues",
    )
    items = _require_bounded_list(
        source["items"], what="observability issue items", maximum=100
    )
    page = _require_observability_integer(source["page"], what="issues.page", minimum=1)
    per_page = _require_observability_integer(
        source["per_page"], what="issues.per_page", minimum=1, maximum=100
    )
    total = _require_observability_integer(source["total"], what="issues.total")
    _require_observability_datetime(source["generated_at"], what="issues.generated_at")
    return {
        "items": [
            _project_observability_issue(
                value, what=f"observability issue items[{index}]"
            )
            for index, value in enumerate(items)
        ],
        "page": page,
        "per_page": per_page,
        "total": total,
        "generated_at": source["generated_at"],
    }


def _project_observability_issue_detail(payload: Any) -> dict[str, Any]:
    source = _exact_observability_object(
        payload,
        keys=_OBSERVABILITY_ISSUE_DETAIL_REQUIRED_KEYS,
        what="observability issue",
    )
    occurrences = _require_bounded_list(
        source["occurrences"], what="observability issue occurrences", maximum=100
    )
    occurrence_page = _require_observability_integer(
        source["occurrence_page"], what="issue.occurrence_page", minimum=1
    )
    occurrences_per_page = _require_observability_integer(
        source["occurrences_per_page"],
        what="issue.occurrences_per_page",
        minimum=1,
        maximum=100,
    )
    total_occurrences = _require_observability_integer(
        source["total_occurrences"], what="issue.total_occurrences"
    )
    variant_ids = _require_bounded_list(
        source["variant_ids"], what="issue.variant_ids", maximum=100
    )
    _require_unique_observability_identifiers(variant_ids, what="issue.variant_ids")
    _require_observability_datetime(source["generated_at"], what="issue.generated_at")
    return {
        "issue": _project_observability_issue(
            source["issue"], what="observability issue.issue"
        ),
        "occurrences": [
            _project_observability_issue_occurrence(value, index=index)
            for index, value in enumerate(occurrences)
        ],
        "occurrence_page": occurrence_page,
        "occurrences_per_page": occurrences_per_page,
        "total_occurrences": total_occurrences,
        "variant_ids": list(variant_ids),
        "generated_at": source["generated_at"],
    }


def _project_observability_variant(payload: Any, *, what: str) -> dict[str, Any]:
    keys = frozenset(
        {
            "id",
            "project_id",
            "display_label",
            "fingerprint",
            "trace_count",
            "first_seen_at",
            "last_seen_at",
            "representative_trace_id",
            "boundary_trace_ids",
            "status_counts",
            "derivation",
        }
    )
    source = _exact_observability_object(payload, keys=keys, what=what)
    for field in ("id", "project_id", "representative_trace_id"):
        _require_safe_observability_identifier(source[field], what=f"{what}.{field}")
    if not isinstance(source["display_label"], str) or not re.fullmatch(
        r"Variant [A-F0-9]{8}", source["display_label"]
    ):
        raise AnalyticsClientError(
            f"Malformed {what} response: display_label is invalid."
        )
    _require_observability_integer(
        source["trace_count"], what=f"{what}.trace_count", minimum=1
    )
    for field in ("first_seen_at", "last_seen_at"):
        _require_observability_datetime(source[field], what=f"{what}.{field}")
    boundary_ids = _require_bounded_list(
        source["boundary_trace_ids"], what=f"{what}.boundary_trace_ids", maximum=4
    )
    _require_unique_observability_identifiers(
        boundary_ids, what=f"{what}.boundary_trace_ids"
    )
    status_counts = _exact_observability_object(
        source["status_counts"],
        keys=_OBSERVABILITY_TRACE_READ_STATUSES,
        required=_OBSERVABILITY_TRACE_STATUSES,
        what=f"{what}.status_counts",
    )
    for field in _OBSERVABILITY_TRACE_READ_STATUSES:
        if field in status_counts:
            _require_observability_integer(
                status_counts[field], what=f"{what}.status_counts.{field}"
            )
    return {
        "id": source["id"],
        "project_id": source["project_id"],
        "display_label": source["display_label"],
        "fingerprint": _project_observability_fingerprint(
            source["fingerprint"], what=f"{what}.fingerprint"
        ),
        "trace_count": source["trace_count"],
        "first_seen_at": source["first_seen_at"],
        "last_seen_at": source["last_seen_at"],
        "representative_trace_id": source["representative_trace_id"],
        "boundary_trace_ids": list(boundary_ids),
        "status_counts": {
            key: status_counts[key]
            for key in sorted(_OBSERVABILITY_TRACE_READ_STATUSES)
            if key in status_counts
        },
        "derivation": _project_observability_derivation(
            source["derivation"], what=f"{what}.derivation"
        ),
    }


def _project_observability_variant_list(payload: Any) -> dict[str, Any]:
    source = _exact_observability_object(
        payload,
        keys=_OBSERVABILITY_VARIANT_LIST_REQUIRED_KEYS,
        what="observability variants",
    )
    items = _require_bounded_list(
        source["items"], what="observability variant items", maximum=100
    )
    page = _require_observability_integer(
        source["page"], what="variants.page", minimum=1
    )
    per_page = _require_observability_integer(
        source["per_page"], what="variants.per_page", minimum=1, maximum=100
    )
    total = _require_observability_integer(source["total"], what="variants.total")
    _require_observability_datetime(
        source["generated_at"], what="variants.generated_at"
    )
    return {
        "items": [
            _project_observability_variant(value, what=f"variants.items[{index}]")
            for index, value in enumerate(items)
        ],
        "page": page,
        "per_page": per_page,
        "total": total,
        "generated_at": source["generated_at"],
    }


def _project_observability_variant_detail(payload: Any) -> dict[str, Any]:
    source = _exact_observability_object(
        payload,
        keys=_OBSERVABILITY_VARIANT_DETAIL_REQUIRED_KEYS,
        what="observability variant",
    )
    traces = _require_bounded_list(
        source["traces"], what="observability variant traces", maximum=100
    )
    trace_keys = frozenset(
        {"trace_id", "status", "started_at", "is_representative", "is_boundary"}
    )
    projected_traces: list[dict[str, Any]] = []
    for index, value in enumerate(traces):
        what = f"variant.traces[{index}]"
        trace = _exact_observability_object(value, keys=trace_keys, what=what)
        _require_safe_observability_identifier(
            trace["trace_id"], what=f"{what}.trace_id"
        )
        _require_observability_enum(
            trace["status"], _OBSERVABILITY_TRACE_READ_STATUSES, what=f"{what}.status"
        )
        if trace["started_at"] is not None:
            _require_observability_datetime(
                trace["started_at"], what=f"{what}.started_at"
            )
        for field in ("is_representative", "is_boundary"):
            if not isinstance(trace[field], bool):
                raise AnalyticsClientError(
                    f"Malformed {what} response: {field} must be a boolean."
                )
        projected_traces.append({key: trace[key] for key in trace_keys})
    trace_page = _require_observability_integer(
        source["trace_page"], what="variant.trace_page", minimum=1
    )
    traces_per_page = _require_observability_integer(
        source["traces_per_page"],
        what="variant.traces_per_page",
        minimum=1,
        maximum=100,
    )
    total_traces = _require_observability_integer(
        source["total_traces"], what="variant.total_traces"
    )
    _require_observability_datetime(source["generated_at"], what="variant.generated_at")
    return {
        "variant": _project_observability_variant(
            source["variant"], what="observability variant.variant"
        ),
        "traces": projected_traces,
        "trace_page": trace_page,
        "traces_per_page": traces_per_page,
        "total_traces": total_traces,
        "generated_at": source["generated_at"],
    }


def _project_observability_trace_analysis(payload: Any) -> dict[str, Any]:
    source = _exact_observability_object(
        payload,
        keys=_OBSERVABILITY_TRACE_ANALYSIS_REQUIRED_KEYS,
        what="observability trace analysis",
    )
    for field in ("project_id", "trace_id"):
        _require_safe_observability_identifier(
            source[field], what=f"trace_analysis.{field}"
        )
    _require_observability_enum(
        source["analysis_status"],
        frozenset({"pending", "running", "completed", "failed", "stale"}),
        what="trace_analysis.analysis_status",
    )
    if source["failure_code"] is not None:
        _require_observability_enum(
            source["failure_code"],
            frozenset(
                {
                    "trace_too_large",
                    "invalid_structure",
                    "derivation_timeout",
                    "internal_error",
                }
            ),
            what="trace_analysis.failure_code",
        )
    _require_safe_observability_identifier(
        source["variant_id"], what="trace_analysis.variant_id", nullable=True
    )
    critical_path = _exact_observability_object(
        source["critical_path"],
        keys=frozenset({"observation_ids", "duration_ms", "observation_count"}),
        what="observability trace analysis critical_path",
    )
    observation_ids = _require_bounded_list(
        critical_path["observation_ids"],
        what="trace_analysis.critical_path.observation_ids",
        maximum=2000,
    )
    _require_unique_observability_identifiers(
        observation_ids, what="trace_analysis.critical_path.observation_ids"
    )
    _require_observability_integer(
        critical_path["duration_ms"], what="trace_analysis.critical_path.duration_ms"
    )
    _require_observability_integer(
        critical_path["observation_count"],
        what="trace_analysis.critical_path.observation_count",
        maximum=2000,
    )
    repeat_groups = _require_bounded_list(
        source["repeat_groups"], what="trace_analysis.repeat_groups", maximum=500
    )
    repeat_keys = frozenset(
        {
            "id",
            "parent_observation_id",
            "start_sequence_index",
            "end_sequence_index",
            "sequence_fingerprint",
            "iteration_count",
            "observation_count_per_iteration",
            "collapsed_observation_count",
        }
    )
    projected_repeat_groups: list[dict[str, Any]] = []
    for index, value in enumerate(repeat_groups):
        what = f"trace_analysis.repeat_groups[{index}]"
        group = _exact_observability_object(value, keys=repeat_keys, what=what)
        _require_safe_observability_identifier(group["id"], what=f"{what}.id")
        _require_safe_observability_identifier(
            group["parent_observation_id"],
            what=f"{what}.parent_observation_id",
            nullable=True,
        )
        for field in ("start_sequence_index", "end_sequence_index"):
            _require_observability_integer(
                group[field], what=f"{what}.{field}", maximum=1_000_000
            )
        _require_observability_hash(
            group["sequence_fingerprint"], what=f"{what}.sequence_fingerprint"
        )
        _require_observability_integer(
            group["iteration_count"],
            what=f"{what}.iteration_count",
            minimum=2,
            maximum=1_000_000,
        )
        _require_observability_integer(
            group["observation_count_per_iteration"],
            what=f"{what}.observation_count_per_iteration",
            minimum=1,
            maximum=2000,
        )
        _require_observability_integer(
            group["collapsed_observation_count"],
            what=f"{what}.collapsed_observation_count",
            minimum=2,
            maximum=1_000_000,
        )
        projected_repeat_groups.append({key: group[key] for key in repeat_keys})

    tool_summaries = _require_bounded_list(
        source["tool_summaries"], what="trace_analysis.tool_summaries", maximum=256
    )
    tool_keys = frozenset(
        {
            "normalized_tool_id",
            "attempt_count",
            "success_count",
            "failure_count",
            "retry_count",
            "fallback_count",
            "total_latency_ms",
            "total_cost_usd",
        }
    )
    projected_tools: list[dict[str, Any]] = []
    for index, value in enumerate(tool_summaries):
        what = f"trace_analysis.tool_summaries[{index}]"
        tool = _exact_observability_object(value, keys=tool_keys, what=what)
        _require_safe_observability_identifier(
            tool["normalized_tool_id"], what=f"{what}.normalized_tool_id"
        )
        _require_observability_integer(
            tool["attempt_count"], what=f"{what}.attempt_count", minimum=1
        )
        for field in (
            "success_count",
            "failure_count",
            "retry_count",
            "fallback_count",
            "total_latency_ms",
        ):
            _require_observability_integer(tool[field], what=f"{what}.{field}")
        _require_non_negative_observability_number(
            tool["total_cost_usd"], what=f"{what}.total_cost_usd"
        )
        projected_tools.append({key: tool[key] for key in tool_keys})

    issue_ids = _require_bounded_list(
        source["issue_ids"], what="trace_analysis.issue_ids", maximum=100
    )
    _require_unique_observability_identifiers(
        issue_ids, what="trace_analysis.issue_ids"
    )
    fingerprint = (
        None
        if source["fingerprint"] is None
        else _project_observability_fingerprint(
            source["fingerprint"], what="trace_analysis.fingerprint"
        )
    )
    derivation = (
        None
        if source["derivation"] is None
        else _project_observability_derivation(
            source["derivation"], what="trace_analysis.derivation"
        )
    )
    return {
        "project_id": source["project_id"],
        "trace_id": source["trace_id"],
        "analysis_status": source["analysis_status"],
        "failure_code": source["failure_code"],
        "fingerprint": fingerprint,
        "variant_id": source["variant_id"],
        "critical_path": {
            "observation_ids": list(observation_ids),
            "duration_ms": critical_path["duration_ms"],
            "observation_count": critical_path["observation_count"],
        },
        "repeat_groups": projected_repeat_groups,
        "tool_summaries": projected_tools,
        "issue_ids": list(issue_ids),
        "derivation": derivation,
    }


def _project_observability_trace_slice_items(
    items: list[Any], item_keys: frozenset[str]
) -> list[dict[str, Any]]:
    projected_items: list[dict[str, Any]] = []
    for index, value in enumerate(items):
        what = f"trace_slice.items[{index}]"
        item = _exact_observability_object(value, keys=item_keys, what=what)
        _require_safe_observability_identifier(
            item["observation_id"], what=f"{what}.observation_id"
        )
        for field in (
            "parent_observation_id",
            "normalized_tool_id",
            "normalized_model_id",
            "repeat_group_id",
        ):
            _require_safe_observability_identifier(
                item[field], what=f"{what}.{field}", nullable=True
            )
        _require_observability_enum(
            item["semantic_kind"],
            _OBSERVABILITY_OBSERVATION_KINDS,
            what=f"{what}.semantic_kind",
        )
        _require_observability_enum(
            item["status"], _OBSERVABILITY_TRACE_READ_STATUSES, what=f"{what}.status"
        )
        _require_observability_integer(
            item["sequence_index"], what=f"{what}.sequence_index", maximum=1_000_000
        )
        _require_observability_integer(
            item["depth"], what=f"{what}.depth", maximum=2000
        )
        if item["duration_ms"] is not None:
            _require_observability_integer(
                item["duration_ms"], what=f"{what}.duration_ms"
            )
        for field in ("input_tokens", "output_tokens"):
            _require_observability_integer(item[field], what=f"{what}.{field}")
        _require_non_negative_observability_number(
            item["cost_usd"], what=f"{what}.cost_usd"
        )
        if not isinstance(item["is_critical_path"], bool):
            raise AnalyticsClientError(
                f"Malformed {what} response: is_critical_path must be a boolean."
            )
        projected_items.append({key: item[key] for key in item_keys})
    return projected_items


def _project_observability_trace_slice(payload: Any) -> dict[str, Any]:
    source = _exact_observability_object(
        payload,
        keys=_OBSERVABILITY_TRACE_PROJECTION_REQUIRED_KEYS,
        what="observability trace slice",
    )
    for field in ("project_id", "trace_id"):
        _require_safe_observability_identifier(
            source[field], what=f"trace_slice.{field}"
        )
    if (
        source["projection_mode"] != "content_free"
        or source["content_included"] is not False
    ):
        raise AnalyticsClientError(
            "Malformed observability trace slice response: content-free markers are required."
        )
    items = _require_bounded_list(
        source["items"], what="observability trace slice items", maximum=500
    )
    item_keys = frozenset(
        {
            "observation_id",
            "parent_observation_id",
            "semantic_kind",
            "status",
            "sequence_index",
            "depth",
            "duration_ms",
            "normalized_tool_id",
            "normalized_model_id",
            "input_tokens",
            "output_tokens",
            "cost_usd",
            "is_critical_path",
            "repeat_group_id",
        }
    )
    projected_items = _project_observability_trace_slice_items(items, item_keys)
    next_cursor = source["next_cursor"]
    if next_cursor is not None:
        if (
            not isinstance(next_cursor, str)
            or not next_cursor
            or len(next_cursor) > 512
        ):
            raise AnalyticsClientError(
                "Malformed observability trace slice response: next_cursor must be null or a non-empty string of at most 512 characters."
            )
    if not isinstance(source["has_more"], bool):
        raise AnalyticsClientError(
            "Malformed observability trace slice response: has_more must be a boolean."
        )
    _require_observability_datetime(
        source["generated_at"], what="trace_slice.generated_at"
    )
    return {
        "project_id": source["project_id"],
        "trace_id": source["trace_id"],
        "projection_mode": "content_free",
        "content_included": False,
        "items": projected_items,
        "next_cursor": next_cursor,
        "has_more": source["has_more"],
        "generated_at": source["generated_at"],
    }


def _validate_observability_tool_analysis_cost(
    item: dict[str, Any], *, what: str
) -> None:
    # Unknown cost is null, never 0 (documented API behaviour).
    for field in ("total_cost_usd", "priced_cost_usd"):
        if item.get(field) is not None:
            _require_non_negative_observability_number(
                item[field], what=f"{what}.{field}"
            )
    if "cost_status" in item:
        _require_observability_enum(
            item["cost_status"],
            _OBSERVABILITY_COST_STATUSES,
            what=f"{what}.cost_status",
        )
    if "unpriced_attempt_count" in item:
        _require_observability_integer(
            item["unpriced_attempt_count"],
            what=f"{what}.unpriced_attempt_count",
        )


def _project_observability_tool_analysis_items(
    items: list[Any], item_keys: frozenset[str], optional_item_keys: frozenset[str]
) -> list[dict[str, Any]]:
    projected_items: list[dict[str, Any]] = []
    for index, value in enumerate(items):
        what = f"tool_analysis.items[{index}]"
        item = _exact_observability_object(
            value, keys=item_keys | optional_item_keys, what=what, required=item_keys
        )
        _require_safe_observability_identifier(
            item["normalized_tool_id"], what=f"{what}.normalized_tool_id"
        )
        for field in ("trace_count", "attempt_count"):
            _require_observability_integer(
                item[field], what=f"{what}.{field}", minimum=1
            )
        for field in (
            "success_count",
            "failure_count",
            "retry_count",
            "fallback_count",
        ):
            _require_observability_integer(item[field], what=f"{what}.{field}")
        for field in ("failure_rate", "retry_rate", "fallback_rate"):
            _require_observability_number(
                item[field], what=f"{what}.{field}", minimum=0, maximum=1
            )
        for field in ("p50_latency_ms", "p95_latency_ms"):
            _require_non_negative_observability_number(
                item[field], what=f"{what}.{field}"
            )
        _validate_observability_tool_analysis_cost(item, what=what)
        issue_ids = _require_bounded_list(
            item["issue_ids"], what=f"{what}.issue_ids", maximum=100
        )
        _require_unique_observability_identifiers(issue_ids, what=f"{what}.issue_ids")
        projected_items.append(
            {
                **{key: item[key] for key in item_keys if key != "issue_ids"},
                **{key: item[key] for key in optional_item_keys if key in item},
                "issue_ids": list(issue_ids),
            }
        )
    return projected_items


def _project_observability_tool_analysis(payload: Any) -> dict[str, Any]:
    source = _exact_observability_object(
        payload,
        keys=_OBSERVABILITY_TOOL_ANALYSIS_REQUIRED_KEYS,
        what="observability tool analysis",
    )
    _require_safe_observability_identifier(
        source["project_id"], what="tool_analysis.project_id"
    )
    for field in ("start_time", "end_time", "generated_at"):
        _require_observability_datetime(source[field], what=f"tool_analysis.{field}")
    items = _require_bounded_list(
        source["items"], what="observability tool analysis items", maximum=100
    )
    item_keys = frozenset(
        {
            "normalized_tool_id",
            "trace_count",
            "attempt_count",
            "success_count",
            "failure_count",
            "retry_count",
            "fallback_count",
            "failure_rate",
            "retry_rate",
            "fallback_rate",
            "p50_latency_ms",
            "p95_latency_ms",
            "total_cost_usd",
            "issue_ids",
        }
    )
    optional_item_keys = frozenset(
        {"cost_status", "priced_cost_usd", "unpriced_attempt_count"}
    )
    projected_items = _project_observability_tool_analysis_items(
        items, item_keys, optional_item_keys
    )
    return {
        "project_id": source["project_id"],
        "start_time": source["start_time"],
        "end_time": source["end_time"],
        "items": projected_items,
        "generated_at": source["generated_at"],
    }


def _project_observability_cohort_summary(payload: Any, *, what: str) -> dict[str, Any]:
    source = _exact_observability_object(
        payload, keys=frozenset({"trace_count", "metrics"}), what=what
    )
    trace_count = _require_observability_integer(
        source["trace_count"], what=f"{what}.trace_count"
    )
    metrics = _require_bounded_list(
        source["metrics"], what=f"{what}.metrics", maximum=8
    )
    metric_keys = frozenset({"metric", "sample_count", "mean", "median", "p95"})
    optional_metric_keys = frozenset({"unknown_count", "cost_status"})
    projected_metrics: list[dict[str, Any]] = []
    seen_metrics: set[str] = set()
    for index, value in enumerate(metrics):
        metric_what = f"{what}.metrics[{index}]"
        metric = _exact_observability_object(
            value,
            keys=metric_keys | optional_metric_keys,
            what=metric_what,
            required=metric_keys,
        )
        name = _require_observability_enum(
            metric["metric"],
            _OBSERVABILITY_COHORT_METRICS,
            what=f"{metric_what}.metric",
        )
        if name in seen_metrics:
            raise AnalyticsClientError(
                f"Malformed {what} response: metrics must be unique."
            )
        seen_metrics.add(name)
        _require_observability_integer(
            metric["sample_count"], what=f"{metric_what}.sample_count"
        )
        for field in ("mean", "median", "p95"):
            if metric[field] is not None:
                _require_finite_observability_number(
                    metric[field], what=f"{metric_what}.{field}"
                )
        if "unknown_count" in metric:
            _require_observability_integer(
                metric["unknown_count"], what=f"{metric_what}.unknown_count"
            )
        if "cost_status" in metric:
            _require_observability_enum(
                metric["cost_status"],
                _OBSERVABILITY_COST_STATUSES,
                what=f"{metric_what}.cost_status",
            )
        projected_metrics.append(
            {
                key: metric[key]
                for key in metric_keys | optional_metric_keys
                if key in metric
            }
        )
    return {"trace_count": trace_count, "metrics": projected_metrics}


def _project_observability_cohort_comparison(payload: Any) -> dict[str, Any]:
    source = _exact_observability_object(
        payload,
        keys=_OBSERVABILITY_COHORT_COMPARISON_REQUIRED_KEYS,
        what="observability cohort comparison",
    )
    _require_safe_observability_identifier(
        source["project_id"], what="cohort_comparison.project_id"
    )
    matched_pair_count = _require_observability_integer(
        source["matched_pair_count"], what="cohort_comparison.matched_pair_count"
    )
    deltas = _require_bounded_list(
        source["deltas"], what="cohort_comparison.deltas", maximum=8
    )
    delta_keys = frozenset({"metric", "absolute_delta", "relative_delta", "assessment"})
    projected_deltas: list[dict[str, Any]] = []
    seen_metrics: set[str] = set()
    for index, value in enumerate(deltas):
        what = f"cohort_comparison.deltas[{index}]"
        delta = _exact_observability_object(value, keys=delta_keys, what=what)
        metric = _require_observability_enum(
            delta["metric"], _OBSERVABILITY_COHORT_METRICS, what=f"{what}.metric"
        )
        if metric in seen_metrics:
            raise AnalyticsClientError(
                "Malformed observability cohort comparison response: delta metrics must be unique."
            )
        seen_metrics.add(metric)
        for field in ("absolute_delta", "relative_delta"):
            if delta[field] is not None:
                _require_finite_observability_number(
                    delta[field], what=f"{what}.{field}"
                )
        _require_observability_enum(
            delta["assessment"],
            frozenset({"improved", "worse", "unchanged", "inconclusive"}),
            what=f"{what}.assessment",
        )
        projected_deltas.append({key: delta[key] for key in delta_keys})
    _require_observability_datetime(
        source["generated_at"], what="cohort_comparison.generated_at"
    )
    return {
        "project_id": source["project_id"],
        "reference": _project_observability_cohort_summary(
            source["reference"], what="cohort_comparison.reference"
        ),
        "comparison": _project_observability_cohort_summary(
            source["comparison"], what="cohort_comparison.comparison"
        ),
        "matched_pair_count": matched_pair_count,
        "deltas": projected_deltas,
        "generated_at": source["generated_at"],
    }


def _project_observability_execution_context(payload: Any) -> dict[str, Any]:
    source = _exact_observability_object(
        payload,
        keys=_OBSERVABILITY_EXECUTION_CONTEXT_KEYS,
        what="observability lineage execution_context",
        require_all=False,
    )
    if source.get("schema_version") != "1.0":
        raise AnalyticsClientError(
            "Malformed observability lineage response: execution_context.schema_version must be 1.0."
        )
    for field in _OBSERVABILITY_EXECUTION_CONTEXT_KEYS - {"schema_version"}:
        if field in source:
            _require_safe_observability_identifier(
                source[field], what=f"lineage.execution_context.{field}", nullable=True
            )
    return {
        key: source[key]
        for key in _OBSERVABILITY_EXECUTION_CONTEXT_KEYS
        if key in source
    }


def _project_observability_lineage(payload: Any) -> dict[str, Any]:
    source = _exact_observability_object(
        payload,
        keys=_OBSERVABILITY_LINEAGE_REQUIRED_KEYS,
        what="observability related changes",
    )
    for field in ("project_id", "trace_id"):
        _require_safe_observability_identifier(source[field], what=f"lineage.{field}")
    links = _require_bounded_list(
        source["links"], what="observability lineage links", maximum=32
    )
    link_keys = frozenset(
        {"resource_type", "resource_id", "resource_version", "relationship"}
    )
    resource_types = frozenset(
        {
            "agent",
            "release",
            "deployment",
            "code_revision",
            "configuration",
            "prompt",
            "toolset",
            "evaluator",
            "dataset",
            "experiment_run",
            "configuration_run",
            "optimization_run",
            "intervention",
        }
    )
    relationships = frozenset(
        {
            "executed_by",
            "released_as",
            "deployed_as",
            "built_from",
            "configured_by",
            "used_prompt",
            "used_toolset",
            "evaluated_by",
            "sourced_from",
            "measured_in",
            "optimized_in",
            "changed_by",
        }
    )
    projected_links: list[dict[str, Any]] = []
    for index, value in enumerate(links):
        what = f"lineage.links[{index}]"
        link = _exact_observability_object(value, keys=link_keys, what=what)
        _require_observability_enum(
            link["resource_type"], resource_types, what=f"{what}.resource_type"
        )
        _require_safe_observability_identifier(
            link["resource_id"], what=f"{what}.resource_id"
        )
        _require_safe_observability_identifier(
            link["resource_version"], what=f"{what}.resource_version", nullable=True
        )
        _require_observability_enum(
            link["relationship"], relationships, what=f"{what}.relationship"
        )
        projected_links.append({key: link[key] for key in link_keys})
    _require_observability_datetime(source["generated_at"], what="lineage.generated_at")
    return {
        "project_id": source["project_id"],
        "trace_id": source["trace_id"],
        "execution_context": _project_observability_execution_context(
            source["execution_context"]
        ),
        "links": projected_links,
        "generated_at": source["generated_at"],
    }


def _quote_segment(value: str, *, field: str) -> str:
    """URL-encode a path segment, rejecting empty values up front.

    The MCP tool layer requires an explicit ``project_id`` / ``run_id`` (no
    implicit "latest run"), so an empty identifier here is a programming error
    rather than user input — surface it loudly instead of building a request
    against ``.../projects//overview``.
    """
    text = (value or "").strip()
    if not text:
        raise ValueError(f"{field} must be a non-empty string.")
    if text in {".", ".."}:
        # ``quote`` keeps dots, and URL normalisation would then drop or climb a
        # path segment.
        raise ValueError(
            f"{field} is not a valid identifier."
        )  # no-echo-ok: own field name only, never the value
    return quote(text, safe="")


def _project_run_path(project_id: str, run_id: str, tail: str) -> str:
    """Return the project address of a per-run analytics read."""
    return (
        "/api/v1/projects/"
        f"{_quote_segment(project_id, field='project_id')}/analytics/runs/"
        f"{_quote_segment(run_id, field='run_id')}/{tail}"
    )


_EXPERIMENT_RUN_REF_RE = re.compile(r"experiment_run_[0-9a-f]{32}")


def require_experiment_run_ref(value: object) -> str:
    """Return ``value`` if it is a public experiment run ref, else raise ``ValueError``.

    The run report and decision brief are addressed by the public
    ``experiment_run_`` + 32 lowercase hex reference (``experiment_run_ref``),
    never by an internal run id. Get it from a run id with
    :meth:`BackendAnalyticsClient.get_experiment_run_ref`. A missing reference
    (``None``: a run that predates references) is refused here, before any
    request is sent. The message never echoes the value.
    """
    if not isinstance(value, str) or not _EXPERIMENT_RUN_REF_RE.fullmatch(value):
        raise ValueError(
            "experiment_run_ref must be a public run reference "
            "('experiment_run_' followed by 32 lowercase hex characters); get it "
            "from a run id with get_experiment_run_ref."
        )
    return value


def _experiment_run_path(project_id: str, experiment_run_ref: str, tail: str) -> str:
    """Return the project address of a run report or decision-payload read."""
    return (
        "/api/v1/projects/"
        f"{_quote_segment(project_id, field='project_id')}/experiment-runs/"
        f"{require_experiment_run_ref(experiment_run_ref)}/{tail}"
    )


def _experiment_run_results_path(project_id: str, run_id: str) -> str:
    """Return the project address of one run's results.

    ``.`` and ``..`` survive URL encoding and would change the address, so they
    are refused.
    """
    segments = [
        _quote_segment(project_id, field="project_id"),
        _quote_segment(run_id, field="run_id"),
    ]
    if {".", ".."} & set(segments):
        raise ValueError("project_id and run_id must not be '.' or '..'.")
    return f"/api/v1/projects/{segments[0]}/experiment-runs/{segments[1]}/results"


def _experiment_groups_path(project_id: str) -> str:
    """Return the project address of the experiment group collection."""
    project = quote_path_segment(
        _require_non_empty(project_id, field="project_id"), field="project_id"
    )
    return f"/api/v1/projects/{project}/experiment-groups"


def _experiment_group_path(project_id: str, group_id: str, tail: str = "") -> str:
    """Return the project address of one experiment group (or a child of it)."""
    group = quote_path_segment(
        _require_non_empty(group_id, field="group_id"), field="group_id"
    )
    return f"{_experiment_groups_path(project_id)}/{group}{tail}"


def _cursor_page_params(cursor: str | None, limit: int) -> dict[str, str]:
    """Query of a cursor-paged read; refuses bad values before anything is sent."""
    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= _GROUP_MAX_PAGE_LIMIT
    ):
        raise ValueError("limit must be between 1 and 100.")
    params = {"limit": str(limit)}
    if cursor is not None:
        if not isinstance(cursor, str) or not cursor:
            raise ValueError("cursor must be a non-empty string.")
        params["cursor"] = cursor
    return params


def _exact_agent_id_segment(agent_id: str) -> str:
    """URL-encode an agent id as one path segment, byte-for-byte as given.

    The backend compares ids verbatim, so nothing is stripped; an id that URL normalisation
    would change or drop (surrounding whitespace, ``.``, ``..``) is rejected without echo.
    """
    if (
        not isinstance(agent_id, str)
        or not agent_id
        or agent_id != agent_id.strip()
        or agent_id in {".", ".."}
    ):
        raise ValueError("agent_id is not a valid agent identifier.")
    return quote(agent_id, safe="")


def _json_object_query_value(
    value: Mapping[str, object] | str | None, *, field: str
) -> str | None:
    """Serialize a leaderboard JSON-object query value."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    try:
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be JSON-object serializable.") from exc


def _without_none(params: dict[str, str | None]) -> dict[str, str]:
    return {key: value for key, value in params.items() if value is not None}


def normalize_decision_intent(intent: str | None = None) -> str:
    """Return a supported decision-payload intent or raise ``ValueError``."""
    normalized = (intent or "").strip() or _DEFAULT_DECISION_INTENT
    if normalized not in SUPPORTED_DECISION_INTENTS:
        allowed = ", ".join(SUPPORTED_DECISION_INTENTS)
        raise ValueError(f"intent must be one of: {allowed}.")
    return normalized


# === Director v0 (advisory-only) ===
#
# Three thin pass-throughs to the advisory Director endpoints. The request
# shapes below carry no client-composed free text -- every field is an enum,
# an integer, or a server-issued identifier. `intent`, `report`, and
# `client_report` are the only content fields `director_turn` accepts.
DIRECTOR_WORKFLOW_KINDS: tuple[str, ...] = ("optimization_run_advisory",)
DIRECTOR_INTENTS: tuple[str, ...] = ("ask_next_step", "report_progress")
_DEFAULT_DIRECTOR_INTENT = "ask_next_step"
DIRECTOR_REPORT_STATUSES: tuple[str, ...] = ("done", "blocked", "skipped", "failed")
# client_report.validity_checks[].check / .status / .confidence_label closed
# vocabularies.
DIRECTOR_VALIDITY_CHECKS: tuple[str, ...] = (
    "scorer_discrimination",
    "split_integrity",
)
DIRECTOR_VALIDITY_STATUSES: tuple[str, ...] = ("passed", "failed", "missing")
DIRECTOR_CONFIDENCE_LABELS: tuple[str, ...] = ("low", "medium", "high", "unknown")
_DIRECTOR_VALIDITY_CHECKS_MAX_ITEMS = 20

# --- Agent decision (host-prompt) channel ---------------------------------------------------
# Closed vocabularies pinned to the TraigentSchema ``agent_decision`` contract. Nothing here is
# free text: ids, enums, digests and server-issued versions only.
AGENT_DECISION_KINDS: tuple[str, ...] = ("PREPARE_BASELINE_EVALUATION",)
AGENT_DECISION_ANSWERS: tuple[str, ...] = ("YES", "NOT_NOW")
AGENT_DECISION_OPTIONS_VERSIONS: tuple[str, ...] = ("1",)
AGENT_DECISION_POLICY_VERSIONS: tuple[str, ...] = ("1",)
AGENT_DECISION_ERROR_REASONS: tuple[str, ...] = (
    "DECISION_NOT_FOUND",
    "DECISION_EXPIRED",
    "DECISION_SUPERSEDED",
    "DECISION_ALREADY_ANSWERED",
    "STALE_BASIS",
    "VERSION_MISMATCH",
    "NOT_ELIGIBLE",
    "REPLAY_MISMATCH",
    "INVALID_REQUEST",
    "POLICY_UNAVAILABLE",
    "UNAUTHENTICATED",
    "FORBIDDEN",
    "RATE_LIMITED",
    "AGENT_NOT_FOUND",
)
_AGENT_DECISION_STATUSES = frozenset({"OPEN", "ANSWERED", "EXPIRED", "SUPERSEDED"})
_AGENT_DECISION_EXECUTION_STATUSES = frozenset(
    {"NOT_APPLICABLE", "AWAITING_PREFLIGHT", "STARTED", "COMPLETED", "FAILED"}
)
_AGENT_DECISION_NEXT_ACTIONS = frozenset({"ASK_BUILDER", "RUN_PREFLIGHT", "NONE"})
_AGENT_DECISION_KEYS = frozenset(
    {
        "decision_id",
        "kind",
        "prompt",
        "options_version",
        "policy_version",
        "basis_digest",
        "status",
        "answer",
        "answered_at",
        "answered_via",
        "answered_principal_type",
        "human_responder",
        "execution_status",
        "execution_ref",
        "next_action",
        "issued_at",
        "expires_at",
    }
)
AGENT_DECISION_ID_RE = re.compile(r"^dr_[0-9a-f]{32}$")
AGENT_DECISION_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
AGENT_DECISION_NONCE_RE = re.compile(r"^rn_[0-9a-f]{32}$")
AGENT_DECISION_EXECUTION_REF_RE = re.compile(r"^xr_[0-9a-f]{32}$")
AGENT_DECISION_TIMESTAMP_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,6})?Z$"
)
_AGENT_DECISION_ANSWERED_VIA = frozenset({"AGENT_HOST_PROMPT"})
_AGENT_DECISION_PRINCIPAL_TYPES = frozenset({"API_KEY", "USER_SESSION"})
_AGENT_DECISION_HUMAN_RESPONDERS = frozenset({"UNKNOWN"})
# Fixed, backend-authored prompt for PREPARE_BASELINE_EVALUATION at options_version 1.
_AGENT_DECISION_PROMPT: dict[str, Any] = {
    "question": "Prepare the baseline evaluation for this agent now?",
    "options": [
        {"code": "YES", "label": "Yes, prepare it"},
        {"code": "NOT_NOW", "label": "Not now"},
    ],
}

# Required keys of the session-create response.
_DIRECTOR_SESSION_REQUIRED_KEYS = frozenset(
    {
        "session_id",
        "workflow_kind",
        "owner_scope",
        "status",
        "revision",
        "advisory_only",
        "evidence",
        "evidence_state",
        "created_at",
    }
)
# Required keys of the turn response.
_DIRECTOR_TURN_REQUIRED_KEYS = frozenset(
    {
        "turn_id",
        "session_id",
        "session_revision",
        "advisory_only",
        "guidance_status",
        "reason_code",
        "evidence",
        "blockers",
        "replayed",
    }
)
# Required keys of the state response.
_DIRECTOR_STATE_REQUIRED_KEYS = frozenset(
    {
        "session_id",
        "workflow_kind",
        "owner_scope",
        "status",
        "revision",
        "advisory_only",
        "evidence_state",
        "evidence",
        "open_instruction",
        "last_turn",
        "created_at",
        "updated_at",
    }
)


def normalize_director_intent(intent: str | None = None) -> str:
    """Return a supported director-turn ``intent`` or raise ``ValueError``."""
    normalized = (intent or "").strip() or _DEFAULT_DIRECTOR_INTENT
    if normalized not in DIRECTOR_INTENTS:
        allowed = ", ".join(DIRECTOR_INTENTS)
        raise ValueError(f"intent must be one of: {allowed}.")
    return normalized


def _canonical_json(value: Mapping[str, Any]) -> str:
    """Stable JSON encoding for Idempotency-Key derivation (sorted keys, no
    whitespace variance) -- two logically-identical bodies must encode
    byte-identically or they hash differently."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _derive_director_idempotency_key(*parts: str) -> str:
    """Derive a stable Idempotency-Key from request content.

    Deriving the key from the request content (rather than minting a random
    one per call) means a network retry of the exact same request replays the
    original answer instead of being treated as a new request.

    The key is a hash over request content, not a string the client's agent
    composes. An explicit caller-supplied
    ``idempotency_key`` still wins over this derivation.
    """
    raw = "|".join(parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"dk_{digest[:32]}"


_OBSERVABILITY_ANALYSIS_INSIGHTS = "observability analysis insights"
_GROUP_DEFAULT_PAGE_LIMIT = 20
_GROUP_MAX_PAGE_LIMIT = 100


class BackendAnalyticsClient:
    """Async-first read client for backend optimization-results analytics.

    Thread Safety: safe for concurrent use (``httpx.AsyncClient`` is
    thread-safe).
    """

    def __init__(
        self,
        backend_url: str | None = None,
        api_key: str | None = None,
        jwt_token: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        """Initialize the analytics read client.

        Args:
            backend_url: Backend origin URL. Defaults to the SDK's resolved
                backend URL (env / stored CLI credentials / cloud default).
            api_key: Explicit API key. When ``None`` the SDK's existing
                credential resolution is used (``TRAIGENT_API_KEY`` /
                stored CLI credentials / dev-mode key).
            jwt_token: Explicit JWT bearer token. If ``api_key`` is also
                provided, ``api_key`` wins to match the JS SDK header builder.
                API-key values are never treated as JWTs based on string shape.
            timeout: Per-request timeout in seconds.

        Raises:
            ImportError: If ``httpx`` is not installed.
        """
        if not HTTPX_AVAILABLE:
            raise ImportError(
                "httpx is required for BackendAnalyticsClient. "
                "Install with: pip install 'traigent[hybrid]'"
            )

        # Import lazily to avoid import cycles through the cloud package.
        from traigent.config.backend_config import (
            BackendConfig,
            get_no_credentials_hint,
        )

        resolved_url = backend_url or BackendConfig.get_backend_url()
        resolved_url = resolved_url.rstrip("/")
        self.backend_url = validate_cloud_base_url(
            resolved_url, purpose="analytics request"
        )
        self.timeout = timeout

        self.api_key = api_key if api_key is not None else None
        self.jwt_token = jwt_token
        if self.api_key is None and self.jwt_token is None:
            self.api_key = self._resolve_api_key()
        if not self.api_key and not self.jwt_token:
            logger.warning(
                "No API key or JWT found for BackendAnalyticsClient. %s",
                get_no_credentials_hint(),
            )

        self._client: httpx.AsyncClient | None = None

    @staticmethod
    def _resolve_api_key() -> str | None:
        """Resolve the API key through the SDK's existing credential path."""
        from traigent.cloud.credential_manager import CredentialManager

        # CredentialManager.get_api_key() honors env vars, stored CLI
        # credentials, and (only in explicit dev mode) TRAIGENT_DEV_API_KEY.
        return cast("str | None", CredentialManager.get_api_key())

    def _auth_headers(self) -> dict[str, str]:
        """Build auth headers using the canonical credential helper.

        Reuses :func:`traigent.cloud.auth._build_api_key_auth_headers`, the same
        API-key header builder used by ``AuthManager`` and other analytics
        clients. API keys always route to ``X-API-Key`` and win when both
        credential types are present; JWTs are explicit and route to
        ``Authorization: Bearer``.
        """
        from traigent.cloud.auth import _build_api_key_auth_headers

        api_key_headers: dict[str, str] = _build_api_key_auth_headers(self.api_key)
        if api_key_headers:
            return api_key_headers
        if self.jwt_token:
            return {"Authorization": f"Bearer {self.jwt_token}"}
        return {}

    def _get_client(self) -> httpx.AsyncClient:
        """Get or create the async HTTP client, failing closed when offline."""
        from traigent.utils.env_config import raise_if_backend_offline

        raise_if_backend_offline("BackendAnalyticsClient request")
        if self._client is None:
            from traigent.cloud.auth import _strip_trace_context_headers

            headers = self._auth_headers()
            headers.setdefault("User-Agent", get_sdk_user_agent())
            # The cached client is long-lived: never freeze trace-context
            # headers (traceparent/tracestate) into its defaults -- they would
            # outlive the span and go stale. Trace context rides per-request
            # via _request_headers(). Strip defensively to enforce the
            # invariant even if a future _auth_headers() ever leaked one.
            self._client = gate_session(
                httpx.AsyncClient(
                    base_url=self.backend_url,
                    headers=_strip_trace_context_headers(headers),
                    timeout=self.timeout,
                    follow_redirects=False,
                    event_hooks=capped_httpx_event_hooks(),
                )
            )
        return self._client

    def _optimization_only_policy(
        self, client: Any, request_headers: dict[str, str]
    ) -> oo_egress.Policy:
        """Policy inputs for one request: the client's default headers carry the credential."""
        if not oo_egress.scope_required(None):
            return oo_egress.Policy()
        try:
            merged = {**dict(client.headers), **request_headers}
        except Exception:  # noqa: BLE001 - silent-ok: unattributable, env/explicit only
            merged = dict(request_headers)
        return oo_egress.Policy(
            None, oo_egress.credential_scope(self.backend_url, merged)
        )

    def _request_headers(self, headers: dict[str, str] | None = None) -> dict[str, str]:
        """Build a fresh per-request header dict carrying the active trace context.

        Trace context (``traceparent``/``tracestate``) must ride on per-request
        headers, never on the cached client's long-lived default headers (that
        would freeze one span's context onto every later request). When no
        OpenTelemetry span is active -- or the ``tracing`` extra is not
        installed -- injection is a no-op and the returned dict is byte-for-byte
        the caller's headers. See
        :func:`traigent.cloud.auth._inject_trace_context`.
        """
        from traigent.cloud.auth import _inject_trace_context

        request_headers = dict(headers or {})
        _inject_trace_context(request_headers)
        return request_headers

    async def close(self) -> None:
        """Close the HTTP client and release resources."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> BackendAnalyticsClient:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.close()

    @staticmethod
    def _project_headers(project_id: str) -> dict[str, str]:
        return {"X-Project-Id": _require_non_empty(project_id, field="project_id")}

    async def _get_json(
        self,
        path: str,
        *,
        what: str,
        headers: dict[str, str] | None = None,
        params: Mapping[str, str | list[str]] | None = None,
        envelope: bool = True,
    ) -> dict[str, Any]:
        client = self._get_client()
        response = await client.get(
            path, headers=self._request_headers(headers), params=params
        )
        response.raise_for_status()
        return _parse_response(
            json_from_response(response), what=what, envelope=envelope
        )

    async def _post_json(
        self,
        path: str,
        *,
        what: str,
        json_body: dict[str, Any],
        headers: dict[str, str] | None = None,
        envelope: bool = True,
    ) -> dict[str, Any]:
        client = self._get_client()
        final_headers = self._request_headers(headers)
        policy = self._optimization_only_policy(client, final_headers)
        if path.startswith("/api/v1/director/"):
            # The Director advisory route is the one hosted operation an
            # optimization_only workspace keeps, but only with the backend's own closed
            # request shape (nested allowlist): nothing else is sent.
            oo_egress.assert_director_request(path, json_body, explicit=policy)
        else:
            oo_egress.assert_closed_body(
                json_body, "analytics_request", explicit=policy
            )
        response = await client.post(path, headers=final_headers, json=json_body)
        response.raise_for_status()
        return _parse_response(
            json_from_response(response), what=what, envelope=envelope
        )

    # === Read methods (the client.analytics surface) ===

    async def get_experiment_run_ref(self, project_id: str, run_id: str) -> str:
        """Return a run's public ``experiment_run_ref`` from its run id.

        One ``GET .../experiment-runs/{run_id}/results?per_page=1``; only the
        reference is read from the answer. The returned reference is what
        :meth:`get_run_report` and :meth:`get_run_decision_brief` take.

        Args:
            project_id: Owning project identifier (explicit).
            run_id: The run id.

        Returns:
            ``experiment_run_`` + 32 lowercase hex.

        Raises:
            AnalyticsClientError: the run has no reference (it predates
                references), or the answer is malformed.
        """
        payload = await self._get_json(
            _experiment_run_results_path(project_id, run_id),
            what="run results",
            headers=self._project_headers(project_id),
            params={"per_page": "1"},
            envelope=False,
        )
        if "experiment_run_ref" in payload and payload["experiment_run_ref"] is None:
            raise AnalyticsClientError(
                "This run has no experiment_run_ref: it predates run references, "
                "so it has no run report or decision brief."
            )
        try:
            return require_experiment_run_ref(payload.get("experiment_run_ref"))
        except ValueError:
            raise AnalyticsClientError(
                "Malformed run results response: no valid experiment_run_ref."
            ) from None

    async def get_run_report(
        self, project_id: str, experiment_run_ref: str
    ) -> dict[str, Any]:
        """Return the backend's full analytics report for one run.

        Args:
            project_id: Owning project identifier (explicit; no implicit
                "latest").
            experiment_run_ref: The run's public reference
                (``experiment_run_`` + 32 lowercase hex), from
                :meth:`get_experiment_run_ref`. Anything else raises
                ``ValueError`` before a request is made.

        Returns:
            The backend report payload (returned unchanged).
        """
        path = _experiment_run_path(project_id, experiment_run_ref, "report")
        return await self._get_json(
            path,
            what="run report",
            headers=self._project_headers(project_id),
        )

    async def get_project_overview(self, project_id: str) -> dict[str, Any]:
        """Return the backend's cross-run overview for a project.

        Args:
            project_id: Project identifier (explicit).

        Returns:
            The backend overview payload (returned unchanged).
        """
        path = (
            "/api/v1/projects/"
            f"{_quote_segment(project_id, field='project_id')}/analytics/optimization-overview"
        )
        return await self._get_json(
            path,
            what="project overview",
            headers=self._project_headers(project_id),
        )

    async def compare_runs(
        self, project_id: str, run_ids: Sequence[str]
    ) -> dict[str, Any]:
        """Compare two or more runs within a project.

        Args:
            project_id: Project identifier (explicit).
            run_ids: Run identifiers to compare (at least two).

        Returns:
            The backend comparison payload (returned unchanged).
        """
        cleaned = [str(run_id).strip() for run_id in run_ids]
        cleaned = [run_id for run_id in cleaned if run_id]
        if len(cleaned) < 2:
            raise ValueError("compare_runs requires at least two run_ids.")

        path = "/api/v1/optimization-comparisons"
        client = self._get_client()
        final_headers = self._request_headers(self._project_headers(project_id))
        oo_egress.assert_closed_body(
            {"run_ids": cleaned},
            "analytics_request",
            explicit=self._optimization_only_policy(client, final_headers),
        )
        response = await client.post(
            path,
            json={"run_ids": cleaned},
            headers=final_headers,
        )
        response.raise_for_status()
        return _unwrap_success_data(json_from_response(response), what="run comparison")

    async def get_run_decision_brief(
        self,
        project_id: str,
        experiment_run_ref: str,
        intent: str = _DEFAULT_DECISION_INTENT,
    ) -> dict[str, Any]:
        """Return the backend's decision brief (decision_payload v0) for a run.

        Endpoint: ``GET /api/v1/projects/{project_id}/experiment-runs/{experiment_run_ref}/decision-payload``.

        The ``decision_payload`` required keys are asserted before the
        payload is returned: a partial/malformed brief must never be presented
        as a confident recommendation.

        Args:
            project_id: Project identifier (explicit). Sent via
                ``X-Project-Id`` so the backend can scope/validate against the
                run's owning project.
            experiment_run_ref: The run's public reference
                (``experiment_run_`` + 32 lowercase hex), from
                :meth:`get_experiment_run_ref`; anything else raises
                ``ValueError`` before a request is made.
            intent: One of ``iterate`` / ``deploy`` / ``debug`` / ``report``.

        Returns:
            The decision_payload v0 dict (returned unchanged on success).
        """
        normalized_intent = normalize_decision_intent(intent)
        path = _experiment_run_path(project_id, experiment_run_ref, "decision-payload")
        payload = await self._get_json(
            path,
            what=DECISION_BRIEF,
            headers=self._project_headers(project_id),
            params={"intent": normalized_intent},
        )
        _require_keys(payload, _DECISION_PAYLOAD_REQUIRED_KEYS, what=DECISION_BRIEF)
        if "attribution" in payload:
            _validate_attribution(payload["attribution"], what=DECISION_BRIEF)
        return payload

    async def get_single_run_pareto(
        self,
        project_id: str,
        run_id: str,
        *,
        x_measure: str = "cost",
        y_measure: str = "quality",
        request_count: int = 1,
    ) -> dict[str, Any]:
        """Return the backend's run_pareto v0 payload for one run."""
        path = _project_run_path(project_id, run_id, "pareto")
        payload = await self._get_json(
            path,
            what="single-run Pareto",
            headers=self._project_headers(project_id),
            params={
                "x_measure": str(x_measure),
                "y_measure": str(y_measure),
                "request_count": str(request_count),
            },
        )
        _require_keys(payload, _RUN_PARETO_REQUIRED_KEYS, what="single-run Pareto")
        return payload

    async def get_correlation_matrix(
        self,
        project_id: str,
        run_id: str,
        *,
        method: str = "pearson",
        min_sample: int = 3,
    ) -> dict[str, Any]:
        """Return the backend's run_correlations v0 payload for one run."""
        path = _project_run_path(project_id, run_id, "correlations")
        payload = await self._get_json(
            path,
            what="correlation matrix",
            headers=self._project_headers(project_id),
            params={
                "method": str(method),
                "min_sample": str(min_sample),
            },
        )
        _require_keys(
            payload, _RUN_CORRELATIONS_REQUIRED_KEYS, what="correlation matrix"
        )
        return payload

    async def get_run_leaderboard(
        self,
        project_id: str,
        run_id: str,
        *,
        objective: str = "weighted",
        weights: Mapping[str, object] | str | None = None,
        constraints: Mapping[str, object] | str | None = None,
        request_count: int = 1,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Return the backend's run_leaderboard v0 payload for one run."""
        path = _project_run_path(project_id, run_id, "leaderboard")
        payload = await self._get_json(
            path,
            what="run leaderboard",
            headers=self._project_headers(project_id),
            params=_without_none(
                {
                    "objective": str(objective),
                    "weights": _json_object_query_value(weights, field="weights"),
                    "constraints": _json_object_query_value(
                        constraints, field="constraints"
                    ),
                    "request_count": str(request_count),
                    "limit": str(limit),
                }
            ),
        )
        _require_keys(payload, _RUN_LEADERBOARD_REQUIRED_KEYS, what="run leaderboard")
        return payload

    async def get_parameter_insights(
        self,
        project_id: str,
        run_id: str,
        *,
        target_measure: str = "quality",
        min_trials: int = 10,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Return the backend's run_parameter_insights v0 payload for one run."""
        path = _project_run_path(project_id, run_id, "parameter-insights")
        payload = await self._get_json(
            path,
            what="parameter insights",
            headers=self._project_headers(project_id),
            params={
                "target_measure": str(target_measure),
                "min_trials": str(min_trials),
                "top_k": str(top_k),
            },
        )
        _require_keys(
            payload,
            _RUN_PARAMETER_INSIGHTS_REQUIRED_KEYS,
            what="parameter insights",
        )
        return payload

    async def get_example_insights(
        self,
        project_id: str,
        run_id: str,
    ) -> dict[str, Any]:
        """Return allowlisted privacy-bounded example insights for one run.

        The payload is freshly constructed after validating the stable top-level
        contract. ``example_rows`` is the only per-example surface and is rebuilt
        from projected safe fields so raw signals cannot pass through even on a
        backend regression. Each row may carry the optional client-owned
        ``example_id`` — identity the caller already owns,
        shape-checked so a non-string value cannot ride the field as a covert
        signal channel. ``summary``, ``cohorts``, ``recommendations``, and
        ``redactions`` are backend-redacted, templated, canary-enforced safe
        aggregate guidance, projected by key allowlist. ``summary.dataset_quality``
        and ``cohorts[].safe_example_refs`` additionally get per-value shape
        validation (enum / opaque-ref-pattern + length cap): a backend regression
        placing raw content in those two value families must fail closed rather
        than pass through. This reader deliberately allowlists by
        construction, unlike the other thin pass-through readers in this module,
        because it is the IP-sensitive per-example endpoint.
        """
        path = _project_run_path(project_id, run_id, "example-insights")
        payload = await self._get_json(
            path,
            what="example insights",
            headers=self._project_headers(project_id),
        )
        _require_keys(
            payload,
            _RUN_EXAMPLE_INSIGHTS_REQUIRED_KEYS,
            what="example insights",
        )
        rows = payload["example_rows"]
        if not isinstance(rows, list):
            raise AnalyticsClientError(
                "Malformed example insights response: example_rows must be a list."
            )
        if len(rows) > 100:
            raise AnalyticsClientError(
                "Malformed example insights response: example_rows must contain "
                "at most 100 rows."
            )
        cohorts_raw = payload["cohorts"]
        if not isinstance(cohorts_raw, list):
            raise AnalyticsClientError(
                "Malformed example insights response: cohorts must be a list."
            )
        recommendations_raw = payload["recommendations"]
        if not isinstance(recommendations_raw, list):
            raise AnalyticsClientError(
                "Malformed example insights response: recommendations must be a list."
            )

        return {
            "run_id": payload["run_id"],
            "privacy_mode": payload["privacy_mode"],
            "summary": _project_example_insights_summary(payload["summary"]),
            "example_rows": [
                _project_example_insight_row(row, index=index)
                for index, row in enumerate(rows)
            ],
            "cohorts": [
                _project_example_insights_cohort(cohort, index=i)
                for i, cohort in enumerate(cohorts_raw)
            ],
            "recommendations": [
                _project_aggregate(
                    rec,
                    _EXAMPLE_INSIGHTS_RECOMMENDATION_KEYS,
                    what=f"recommendations[{i}]",
                )
                for i, rec in enumerate(recommendations_raw)
            ],
            "redactions": _project_aggregate(
                payload["redactions"],
                _EXAMPLE_INSIGHTS_REDACTIONS_KEYS,
                what="redactions",
            ),
        }

    # === Content-free observability analysis readers ===

    async def search_observability_traces(
        self,
        project_id: str,
        *,
        start_time: str,
        end_time: str,
        page: int = 1,
        per_page: int = 50,
        status: str | None = None,
        environment: str | None = None,
        release: str | None = None,
        model: str | None = None,
        tags: list[str] | None = None,
        outcome_kind: str | None = None,
        has_outcome: bool | None = None,
    ) -> ObservabilityTraceSearchDTO:
        """Return a bounded, content-free projection of matching trace summaries.

        Optional filters (all validated before any request is sent; invalid
        values raise ``ValueError``):

        * ``model`` -- exact match on the model name of any observation in the
          trace, at most ``OBSERVABILITY_MAX_MODEL_LENGTH`` characters.
        * ``tags`` -- exact tag values that must all be present (AND); at most
          ``OBSERVABILITY_MAX_TAGS`` unique, non-empty tags of at most
          ``OBSERVABILITY_MAX_TAG_LENGTH`` characters each. Sent as repeated
          ``tags`` query keys so a tag containing a comma is never split.
        * ``outcome_kind`` -- one of ``OBSERVABILITY_OUTCOME_KINDS``
          (case-sensitive): traces with a business outcome of that kind.
        * ``has_outcome`` -- ``True`` for traces with any business outcome,
          ``False`` for traces with none. Combining ``outcome_kind`` with
          ``has_outcome=False`` can never match and is rejected.

        Free-text ``search``, ``user_id`` and ``session_id`` filters are
        deliberately unsupported pending a review of the content-free reader
        contract. Matched tags are still excluded from returned summaries.
        """
        _validate_observability_page(page, per_page)
        start_time, end_time = _validate_observability_time_window(start_time, end_time)
        model, clean_tags, outcome_kind, has_outcome_param = (
            _validate_observability_trace_filters(
                model=model,
                tags=tags,
                outcome_kind=outcome_kind,
                has_outcome=has_outcome,
            )
        )
        params: dict[str, str | list[str]] = dict(
            _without_none(
                {
                    "start_time_from": start_time,
                    "start_time_to": end_time,
                    "page": str(page),
                    "per_page": str(per_page),
                    "status": status,
                    "environment": environment,
                    "release": release,
                    "model": model,
                    "outcome_kind": outcome_kind,
                    "has_outcome": has_outcome_param,
                }
            )
        )
        if clean_tags:
            params["tags"] = clean_tags
        payload = await self._get_json(
            f"{_observability_path(project_id)}/traces",
            what=OBSERVABILITY_TRACE_SEARCH,
            params=params,
        )
        return cast(
            "ObservabilityTraceSearchDTO",
            _project_observability_trace_search(payload),
        )

    async def list_observability_issues(
        self,
        project_id: str,
        *,
        page: int = 1,
        per_page: int = 50,
        state: str | None = None,
        detector_family: str | None = None,
        severity: str | None = None,
    ) -> ObservabilityIssueListDTO:
        """Return a bounded page of durable, content-free issue summaries."""
        _validate_observability_page(page, per_page)
        payload = await self._get_json(
            f"{_observability_path(project_id)}/issues",
            what="observability issues",
            params=_without_none(
                {
                    "page": str(page),
                    "per_page": str(per_page),
                    "state": state,
                    "detector_family": detector_family,
                    "severity": severity,
                }
            ),
        )
        return cast(
            "ObservabilityIssueListDTO",
            _project_observability_issue_list(payload),
        )

    async def get_observability_issue(
        self,
        project_id: str,
        issue_id: str,
        *,
        occurrence_page: int = 1,
        occurrences_per_page: int = 50,
    ) -> ObservabilityIssueDetailDTO:
        """Return one issue and bounded immutable occurrence evidence."""
        _validate_observability_page(occurrence_page, occurrences_per_page)
        payload = await self._get_json(
            f"{_observability_path(project_id)}/issues/"
            f"{_quote_segment(issue_id, field='issue_id')}",
            what="observability issue",
            params={
                "occurrence_page": str(occurrence_page),
                "occurrences_per_page": str(occurrences_per_page),
            },
        )
        return cast(
            "ObservabilityIssueDetailDTO",
            _project_observability_issue_detail(payload),
        )

    async def list_observability_variants(
        self,
        project_id: str,
        *,
        page: int = 1,
        per_page: int = 50,
    ) -> ObservabilityVariantListDTO:
        """Return exact structural trace variants for a project."""
        _validate_observability_page(page, per_page)
        payload = await self._get_json(
            f"{_observability_path(project_id)}/variants",
            what="observability variants",
            params={"page": str(page), "per_page": str(per_page)},
        )
        return cast(
            "ObservabilityVariantListDTO",
            _project_observability_variant_list(payload),
        )

    async def get_observability_variant(
        self,
        project_id: str,
        variant_id: str,
        *,
        trace_page: int = 1,
        traces_per_page: int = 50,
    ) -> ObservabilityVariantDetailDTO:
        """Return one exact structural variant and bounded trace references."""
        _validate_observability_page(trace_page, traces_per_page)
        payload = await self._get_json(
            f"{_observability_path(project_id)}/variants/"
            f"{_quote_segment(variant_id, field='variant_id')}",
            what="observability variant",
            params={
                "trace_page": str(trace_page),
                "traces_per_page": str(traces_per_page),
            },
        )
        return cast(
            "ObservabilityVariantDetailDTO",
            _project_observability_variant_detail(payload),
        )

    async def get_observability_trace_analysis(
        self, project_id: str, trace_id: str
    ) -> ObservabilityTraceAnalysisDTO:
        """Return server-derived content-free structural analysis for one trace."""
        payload = await self._get_json(
            f"{_observability_path(project_id)}/traces/"
            f"{_quote_segment(trace_id, field='trace_id')}/analysis",
            what="observability trace analysis",
        )
        return cast(
            "ObservabilityTraceAnalysisDTO",
            _project_observability_trace_analysis(payload),
        )

    async def get_observability_trace_slice(
        self,
        project_id: str,
        trace_id: str,
        *,
        cursor: str | None = None,
        limit: int = 200,
    ) -> ObservabilityTraceProjectionDTO:
        """Return a bounded content-free observation projection for one trace."""
        if not 1 <= limit <= _OBSERVABILITY_MAX_TRACE_SLICE:
            raise ValueError(
                f"limit must be between 1 and {_OBSERVABILITY_MAX_TRACE_SLICE}."
            )
        payload = await self._get_json(
            f"{_observability_path(project_id)}/traces/"
            f"{_quote_segment(trace_id, field='trace_id')}/projection",
            what="observability trace slice",
            params=_without_none({"cursor": cursor, "limit": str(limit)}),
        )
        return cast(
            "ObservabilityTraceProjectionDTO",
            _project_observability_trace_slice(payload),
        )

    async def get_observability_tool_analysis(
        self,
        project_id: str,
        *,
        start_time: str,
        end_time: str,
        limit: int = 50,
    ) -> ObservabilityToolAnalysisDTO:
        """Return bounded tool execution aggregates without semantic claims."""
        if not 1 <= limit <= _OBSERVABILITY_MAX_PAGE_SIZE:
            raise ValueError(
                f"limit must be between 1 and {_OBSERVABILITY_MAX_PAGE_SIZE}."
            )
        start_time, end_time = _validate_observability_time_window(start_time, end_time)
        payload = await self._get_json(
            f"{_observability_path(project_id)}/analysis/tools",
            what="observability tool analysis",
            params={
                "start_time": start_time,
                "end_time": end_time,
                "limit": str(limit),
            },
        )
        return cast(
            "ObservabilityToolAnalysisDTO",
            _project_observability_tool_analysis(payload),
        )

    async def get_observability_analysis_insights(
        self,
        project_id: str,
        *,
        start_time: str,
        end_time: str,
        limit: int = 20,
    ) -> ObservabilityAnalysisInsightsDTO:
        """Return bounded structural conformance facts and non-causal guidance."""
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 100
        ):
            raise ValueError("limit must be between 1 and 100.")
        start_time, end_time = _validate_observability_time_window(start_time, end_time)
        payload = await self._get_json(
            f"{_observability_path(project_id)}/analysis/insights",
            what=_OBSERVABILITY_ANALYSIS_INSIGHTS,
            params={
                "start_time": start_time,
                "end_time": end_time,
                "limit": str(limit),
            },
        )
        return cast(
            "ObservabilityAnalysisInsightsDTO",
            _project_observability_analysis_insights(payload),
        )

    async def compare_observability_cohorts(
        self,
        project_id: str,
        *,
        reference: Mapping[str, object],
        comparison: Mapping[str, object],
        metrics: Sequence[str],
    ) -> ObservabilityCohortComparisonDTO:
        """Compare two validated, bounded trace cohorts using aggregate metrics."""
        clean_reference = _validate_observability_cohort(reference, field="reference")
        clean_comparison = _validate_observability_cohort(
            comparison, field="comparison"
        )
        clean_metrics = [str(metric).strip() for metric in metrics]
        if not 1 <= len(clean_metrics) <= 8 or len(set(clean_metrics)) != len(
            clean_metrics
        ):
            raise ValueError("metrics must contain 1 to 8 unique values.")
        unsupported = sorted(
            set(clean_metrics).difference(_OBSERVABILITY_COHORT_METRICS)
        )
        if unsupported:
            raise ValueError(
                "metrics contains unsupported value(s): " + ", ".join(unsupported)
            )
        payload = await self._post_json(
            f"{_observability_path(project_id)}/analysis/compare",
            what="observability cohort comparison",
            json_body={
                "reference": clean_reference,
                "comparison": clean_comparison,
                "metrics": clean_metrics,
            },
        )
        return cast(
            "ObservabilityCohortComparisonDTO",
            _project_observability_cohort_comparison(payload),
        )

    async def get_observability_related_changes(
        self, project_id: str, trace_id: str
    ) -> ObservabilityLineageDTO:
        """Return content-free lineage links; links are not causal attribution."""
        payload = await self._get_json(
            f"{_observability_path(project_id)}/traces/"
            f"{_quote_segment(trace_id, field='trace_id')}/lineage",
            what="observability related changes",
        )
        return cast(
            "ObservabilityLineageDTO",
            _project_observability_lineage(payload),
        )

    async def list_experiment_groups(
        self,
        project_id: str,
        *,
        agent_id: str | None = None,
        dataset_id: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> ExperimentGroupsPageDTO:
        """Return the experiment groups/cohorts of one project."""
        payload = await self._get_json(
            _experiment_groups_path(project_id),
            what="experiment groups",
            headers=self._project_headers(project_id),
            params=_without_none(
                {
                    "agent_id": str(agent_id) if agent_id is not None else None,
                    "dataset_id": str(dataset_id) if dataset_id is not None else None,
                    "page": str(page),
                    "per_page": str(page_size),
                }
            ),
        )
        return ExperimentGroupsPageDTO.from_dict(payload)

    async def get_experiment_group(
        self,
        group_id: str,
        project_id: str,
    ) -> ExperimentGroupDetailDTO:
        """Return one experiment group/cohort and its column manifest."""
        payload = await self._get_json(
            _experiment_group_path(project_id, group_id),
            what="experiment group",
            headers=self._project_headers(project_id),
        )
        if not isinstance(payload.get("group"), dict) or not isinstance(
            payload.get("column_manifest"), dict
        ):
            raise AnalyticsClientError("experiment group: malformed response")
        return ExperimentGroupDetailDTO.from_dict(payload)

    async def list_experiment_group_configuration_runs(
        self,
        group_id: str,
        project_id: str,
        *,
        cursor: str | None = None,
        limit: int = _GROUP_DEFAULT_PAGE_LIMIT,
    ) -> GroupedConfigurationRunsPageDTO:
        """Return one cursor page of source-preserving configuration rows.

        ``limit`` is 1..100. Pass ``next_cursor`` back unchanged as ``cursor``
        to read the following page while ``has_more`` is true.
        """
        payload = await self._get_group_page(
            group_id,
            project_id,
            "/configuration-runs",
            what="experiment group configuration runs",
            cursor=cursor,
            limit=limit,
        )
        return GroupedConfigurationRunsPageDTO.from_dict(payload)

    async def list_experiment_group_experiments(
        self,
        group_id: str,
        project_id: str,
        *,
        cursor: str | None = None,
        limit: int = _GROUP_DEFAULT_PAGE_LIMIT,
    ) -> ExperimentGroupExperimentsPageDTO:
        """Return one cursor page of the group's source experiments.

        ``limit`` and ``cursor`` work as in
        :meth:`list_experiment_group_configuration_runs`.
        """
        payload = await self._get_group_page(
            group_id,
            project_id,
            "/experiments",
            what="experiment group experiments",
            cursor=cursor,
            limit=limit,
        )
        return ExperimentGroupExperimentsPageDTO.from_dict(payload)

    async def _get_group_page(
        self,
        group_id: str,
        project_id: str,
        tail: str,
        *,
        what: str,
        cursor: str | None,
        limit: int,
    ) -> dict[str, Any]:
        payload = await self._get_json(
            _experiment_group_path(project_id, group_id, tail),
            what=what,
            headers=self._project_headers(project_id),
            params=_cursor_page_params(cursor, limit),
        )
        pagination = payload.get("pagination")
        if (
            not isinstance(payload.get("items"), list)
            or not isinstance(pagination, dict)
            or not isinstance(pagination.get("has_more"), bool)
            or (pagination["has_more"] and not pagination.get("next_cursor"))
        ):
            raise AnalyticsClientError("experiment group page: malformed response")
        return payload

    # === Director (advisory-only) ===

    async def director_start(
        self,
        project_id: str,
        *,
        workflow_kind: str = "optimization_run_advisory",
        run_ids: Sequence[str] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Open an advisory Director session.

        Endpoint: ``POST /api/v1/director/sessions``.

        ``project_id`` is a JSON body field here (not an ``X-Project-Id``
        header). The only header this call sends is ``Idempotency-Key``;
        when the caller does not supply one, it is derived from the request
        body rather than randomly generated, so a
        genuine retry of the same request replays instead of minting a new
        key that can never match.

        Args:
            project_id: Project identifier (explicit); validated by the
                backend against the credential's scope.
            workflow_kind: Closed vocabulary; v0 ships exactly
                ``optimization_run_advisory``.
            run_ids: At most one run id to attach at create time (optional).
            idempotency_key: Caller-stable idempotency key. Derived
                deterministically from the request body when omitted -- this
                is transport plumbing, not a value a client agent composes.

        Returns:
            The session-create response (returned unchanged after the
            required-key contract check).
        """
        pid = _require_non_empty(project_id, field="project_id")
        if workflow_kind not in DIRECTOR_WORKFLOW_KINDS:
            allowed = ", ".join(DIRECTOR_WORKFLOW_KINDS)
            raise ValueError(f"workflow_kind must be one of: {allowed}.")

        body: dict[str, Any] = {"project_id": pid, "workflow_kind": workflow_kind}
        if run_ids:
            cleaned = [str(run_id).strip() for run_id in run_ids]
            cleaned = [run_id for run_id in cleaned if run_id]
            if len(cleaned) > 1:
                raise ValueError(
                    "director_start accepts at most one run_id in slice 1."
                )
            if cleaned:
                body["run_ids"] = cleaned

        key = idempotency_key or _derive_director_idempotency_key(_canonical_json(body))
        payload = await self._post_json(
            "/api/v1/director/sessions",
            what="director session",
            envelope=False,
            json_body=body,
            headers={"Idempotency-Key": key},
        )
        _require_keys(payload, _DIRECTOR_SESSION_REQUIRED_KEYS, what="director session")
        return payload

    async def director_turn(
        self,
        session_id: str,
        session_revision: int,
        *,
        intent: str = "ask_next_step",
        report: Mapping[str, Any] | None = None,
        client_report: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Advance an advisory Director session by one turn.

        Endpoint: ``POST /api/v1/director/sessions/{session_id}/turn``.

        This request carries no client-composed free text. ``intent`` is a closed enum; ``report`` and ``client_report``
        (when present) are typed objects of server-issued/enum fields only --
        there is no prose field anywhere on this call.

        Args:
            session_id: The Director session id.
            session_revision: The revision the caller believes is current
                (echoed back on ``409 stale_revision``).
            intent: ``ask_next_step`` | ``report_progress``.
            report: Optional ``{instruction_id, status, run_id?}`` closing the
                instruction loop. Forwarded verbatim; the backend
                validates ``instruction_id`` ownership and ``run_id`` scope.
            client_report: Optional ``{validity_checks: [{check, status,
                confidence_label?}]}``, the outcome of local validity checks.
                Forwarded verbatim; the caller (MCP tool layer)
                validates every element against the closed vocabularies
                before this method is called.
            idempotency_key: Caller-stable idempotency key (required by
                the service). When omitted, derived deterministically from
                ``session_id``, ``session_revision``, and the rest of the
                body -- not randomly generated, so a genuine retry of the
                same request replays instead of surfacing
                ``409 stale_revision``.

        Returns:
            The turn response (returned unchanged after the required-key
            contract check). A ``409 stale_revision`` or other conflict is
            raised by the transport as ``httpx.HTTPStatusError`` -- the MCP
            tool layer normalizes that into a structured, recoverable result
            rather than letting it surface as a generic failure.
        """
        normalized_intent = normalize_director_intent(intent)
        if (
            not isinstance(session_revision, int)
            or isinstance(session_revision, bool)
            or session_revision < 1
        ):
            raise ValueError("session_revision must be an integer of at least 1.")

        sid = _quote_segment(session_id, field="session_id")
        body: dict[str, Any] = {
            "session_revision": session_revision,
            "intent": normalized_intent,
        }
        if report is not None:
            body["report"] = dict(report)
        if client_report is not None:
            body["client_report"] = dict(client_report)

        if idempotency_key is not None:
            key = idempotency_key
        else:
            # session_revision is excluded from the canonicalized body and
            # instead hashed as its own raw component:
            # a genuine retry resends the identical session_revision value
            # it originally computed, so the derived key is unchanged even
            # though the *session*'s current revision may have since
            # advanced server-side.
            body_without_revision = {
                key_: value
                for key_, value in body.items()
                if key_ != "session_revision"
            }
            key = _derive_director_idempotency_key(
                session_id,
                str(session_revision),
                _canonical_json(body_without_revision),
            )
        payload = await self._post_json(
            f"/api/v1/director/sessions/{sid}/turn",
            what="director turn",
            envelope=False,
            json_body=body,
            headers={"Idempotency-Key": key},
        )
        _require_keys(payload, _DIRECTOR_TURN_REQUIRED_KEYS, what="director turn")
        return payload

    async def director_state(self, session_id: str) -> dict[str, Any]:
        """Read the current state of an advisory Director session.

        Endpoint: ``GET /api/v1/director/sessions/{session_id}/state``. Pure
        read: never advances ``revision``, no idempotency header needed.

        Args:
            session_id: The Director session id.

        Returns:
            The state response (returned unchanged after the required-key
            contract check).
        """
        sid = _quote_segment(session_id, field="session_id")
        payload = await self._get_json(
            f"/api/v1/director/sessions/{sid}/state",
            what="director state",
            envelope=False,
        )
        _require_keys(payload, _DIRECTOR_STATE_REQUIRED_KEYS, what="director state")
        return payload

    # === Run snapshot links ===

    async def get_run_snapshot_links(
        self, project_id: str, experiment_run_ref: str
    ) -> dict[str, Any]:
        """Read which execution snapshots belong to a run (the raw answer).

        Endpoint: ``GET /api/v1/projects/{project_id}/experiment-runs/{ref}/snapshot-links``.
        Validate with :func:`traigent.cloud.run_snapshot_links.parse_run_snapshot_links`.
        """
        project = _quote_segment(project_id, field="project_id")
        run = _quote_segment(experiment_run_ref, field="experiment_run_ref")
        return await self._get_json(
            f"/api/v1/projects/{project}/experiment-runs/{run}/snapshot-links",
            what="run snapshot links",
            envelope=False,
        )

    # === Agent decision (host-prompt) channel ===

    @staticmethod
    def _agent_decision_path(project_id: str | None, agent_id: str, suffix: str) -> str:
        """Project-level decision path; the project is never sent as ``X-Project-Id``.

        ``/api/v1/projects/{project_id}/agents/{agent_ref}/decisions/{suffix}``. The
        project is ``project_id`` or the project environment variable; without one the
        call fails closed before any request is made.
        """
        project = (project_id or read_optional_project_env() or "").strip()
        if not project:
            raise ValueError(
                "project_id is required (argument or TRAIGENT_PROJECT_ID)."
            )
        return (
            f"/api/v1/projects/{quote(project, safe='')}"
            f"/agents/{_exact_agent_id_segment(agent_id)}/decisions/{suffix}"
        )

    async def agent_decision_ensure(
        self,
        agent_id: str,
        *,
        kind: str = "PREPARE_BASELINE_EVALUATION",
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Ask the backend for the OPEN decision on an agent (or ``{"decision": None}``).

        Endpoint: ``POST /api/v1/projects/{project_id}/agents/{agent_ref}/decisions/ensure``.
        The body is the closed ``{"kind": ...}`` object; the project is in the path
        (``project_id`` or ``TRAIGENT_PROJECT_ID``; required, never a header).
        """
        if kind not in AGENT_DECISION_KINDS:
            raise ValueError("kind must be a supported agent decision kind.")
        path = self._agent_decision_path(project_id, agent_id, "ensure")
        payload = await self._post_json(
            path,
            what=_AGENT_DECISION,
            envelope=False,
            json_body={"kind": kind},
        )
        return _validated_agent_decision_response(payload, endpoint="ensure")

    async def agent_decision_latest(
        self, agent_id: str, *, project_id: str | None = None
    ) -> dict[str, Any]:
        """Read the latest decision on an agent in any status (read-only).

        Endpoint: ``GET /api/v1/projects/{project_id}/agents/{agent_ref}/decisions/latest``.
        """
        path = self._agent_decision_path(project_id, agent_id, "latest")
        payload = await self._get_json(
            path,
            what=_AGENT_DECISION,
            envelope=False,
        )
        return _validated_agent_decision_response(payload, endpoint="latest")

    async def agent_decision_answer(
        self,
        agent_id: str,
        decision_id: str,
        *,
        answer: str,
        options_version: str,
        policy_version: str,
        basis_digest: str,
        retry_nonce: str,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Record the human's closed answer.

        Endpoint: ``POST /api/v1/projects/{project_id}/agents/{agent_ref}/decisions/{decision_id}/answer``.
        Idempotency is
        carried by ``retry_nonce`` in the body (fresh per attempt, reused only to retry that
        attempt); the contract has no ``Idempotency-Key`` header.
        """
        if not isinstance(decision_id, str) or not AGENT_DECISION_ID_RE.fullmatch(
            decision_id
        ):
            raise ValueError("decision_id is not a valid decision id.")
        if answer not in AGENT_DECISION_ANSWERS:
            raise ValueError("answer must be one of the offered options.")
        if options_version not in AGENT_DECISION_OPTIONS_VERSIONS:
            raise ValueError("options_version is not supported.")
        if policy_version not in AGENT_DECISION_POLICY_VERSIONS:
            raise ValueError("policy_version is not supported.")
        if not isinstance(basis_digest, str) or not AGENT_DECISION_DIGEST_RE.fullmatch(
            basis_digest
        ):
            raise ValueError("basis_digest is not a valid digest.")
        if not isinstance(retry_nonce, str) or not AGENT_DECISION_NONCE_RE.fullmatch(
            retry_nonce
        ):
            raise ValueError("retry_nonce is not a valid retry nonce.")
        path = self._agent_decision_path(project_id, agent_id, f"{decision_id}/answer")
        payload = await self._post_json(
            path,
            what=_AGENT_DECISION,
            envelope=False,
            json_body={
                "answer": answer,
                "options_version": options_version,
                "policy_version": policy_version,
                "basis_digest": basis_digest,
                "retry_nonce": retry_nonce,
            },
        )
        return _validated_agent_decision_response(payload, endpoint="answer")


def _valid_agent_decision_timestamp(value: Any, *, nullable: bool) -> bool:
    if value is None:
        return nullable
    if not (
        isinstance(value, str)
        and len(value) <= 27
        and AGENT_DECISION_TIMESTAMP_RE.fullmatch(value) is not None
    ):
        return False
    try:  # the shape is right; the date and time must also exist (always UTC, "Z")
        datetime.fromisoformat(value[:-1] + _LITERAL_00_00)
    except ValueError:  # silent-ok: unparseable timestamp fails contract validation; caller returns a fixed error
        return False
    return True


def _agent_decision_lifecycle_ok(decision: dict[str, Any]) -> bool:
    """Lifecycle invariants of the contract's decision object (status/answer coupling)."""
    status = decision["status"]
    answer = decision["answer"]
    answer_fields = (
        decision["answer"],
        decision["answered_at"],
        decision["answered_via"],
        decision["answered_principal_type"],
        decision["human_responder"],
    )
    if status != "ANSWERED":
        return (
            all(value is None for value in answer_fields)
            and decision["execution_status"] == "NOT_APPLICABLE"
            and decision["execution_ref"] is None
            and decision["next_action"]
            == ("ASK_BUILDER" if status == "OPEN" else "NONE")
        )
    if any(value is None for value in answer_fields):
        return False
    if decision["answered_via"] == "AGENT_HOST_PROMPT" and (
        decision["human_responder"] != "UNKNOWN"
    ):
        return False
    if answer == "NOT_NOW":
        return (
            decision["execution_ref"] is None
            and decision["execution_status"] == "NOT_APPLICABLE"
            and decision["next_action"] == "NONE"
        )
    execution_status = decision["execution_status"]
    return (
        isinstance(decision["execution_ref"], str)
        and execution_status != "NOT_APPLICABLE"
        and decision["next_action"]
        == ("RUN_PREFLIGHT" if execution_status == "AWAITING_PREFLIGHT" else "NONE")
    )


def _check_agent_decision(decision: Any, endpoint: str) -> None:
    """Raise AnalyticsClientError unless ``decision`` satisfies the endpoint contract."""
    if not isinstance(decision, dict) or set(decision) != _AGENT_DECISION_KEYS:
        raise AnalyticsClientError(_MALFORMED_AGENT_DECISION_RESPONSE)
    try:
        ok = (
            isinstance(decision["decision_id"], str)
            and AGENT_DECISION_ID_RE.fullmatch(decision["decision_id"]) is not None
            and decision["kind"] in AGENT_DECISION_KINDS
            and decision["status"] in _AGENT_DECISION_STATUSES
            and decision["answer"] in (*AGENT_DECISION_ANSWERS, None)
            and decision["answered_via"] in (*_AGENT_DECISION_ANSWERED_VIA, None)
            and decision["answered_principal_type"]
            in (*_AGENT_DECISION_PRINCIPAL_TYPES, None)
            and decision["human_responder"] in (*_AGENT_DECISION_HUMAN_RESPONDERS, None)
            and decision["execution_status"] in _AGENT_DECISION_EXECUTION_STATUSES
            and decision["next_action"] in _AGENT_DECISION_NEXT_ACTIONS
            and decision["options_version"] in AGENT_DECISION_OPTIONS_VERSIONS
            and decision["policy_version"] in AGENT_DECISION_POLICY_VERSIONS
            and isinstance(decision["basis_digest"], str)
            and AGENT_DECISION_DIGEST_RE.fullmatch(decision["basis_digest"]) is not None
            and decision["prompt"] == _AGENT_DECISION_PROMPT
            and (
                decision["execution_ref"] is None
                or (
                    isinstance(decision["execution_ref"], str)
                    and AGENT_DECISION_EXECUTION_REF_RE.fullmatch(
                        decision["execution_ref"]
                    )
                    is not None
                )
            )
            and _valid_agent_decision_timestamp(decision["answered_at"], nullable=True)
            and _valid_agent_decision_timestamp(decision["issued_at"], nullable=False)
            and _valid_agent_decision_timestamp(decision["expires_at"], nullable=False)
            and _agent_decision_lifecycle_ok(decision)
            and (endpoint != "ensure" or decision["status"] == "OPEN")
            and (endpoint != "answer" or decision["status"] == "ANSWERED")
        )
    except TypeError:  # unhashable value in a set-membership check
        ok = False

    if not ok:
        raise AnalyticsClientError(_MALFORMED_AGENT_DECISION_RESPONSE)


def _validated_agent_decision_response(
    payload: dict[str, Any], *, endpoint: str = "latest"
) -> dict[str, Any]:
    """Check an agent-decision response against the whole endpoint contract.

    ``endpoint`` is ``"ensure"`` (the decision is null or OPEN), ``"answer"`` (the decision
    is always present and ANSWERED) or ``"latest"`` (any status, or null). Nothing is
    rewritten. Any body outside the contract raises :class:`AnalyticsClientError` with a
    fixed message (the offending value is never echoed).
    """
    if not isinstance(payload, dict) or set(payload) != {"decision"}:
        raise AnalyticsClientError(_MALFORMED_AGENT_DECISION_RESPONSE)
    decision = payload["decision"]
    if decision is None:
        if endpoint == "answer":
            raise AnalyticsClientError(_MALFORMED_AGENT_DECISION_RESPONSE)
    else:
        _check_agent_decision(decision, endpoint)
    return payload


def _require_non_empty(value: str, *, field: str) -> str:
    text = (value or "").strip()
    if not text:
        raise ValueError(f"{field} must be a non-empty string.")
    return text


def _observability_path(project_id: str) -> str:
    return (
        "/api/v1beta/projects/"
        f"{_quote_segment(project_id, field='project_id')}/observability"
    )


def _validate_observability_page(page: int, per_page: int) -> None:
    if page < 1:
        raise ValueError("page must be at least 1.")
    if not 1 <= per_page <= _OBSERVABILITY_MAX_PAGE_SIZE:
        raise ValueError(
            f"per_page must be between 1 and {_OBSERVABILITY_MAX_PAGE_SIZE}."
        )


def _require_bounded_list(value: Any, *, what: str, maximum: int) -> list[Any]:
    if not isinstance(value, list):
        raise AnalyticsClientError(f"Malformed {what} response: expected a list.")
    if len(value) > maximum:
        raise AnalyticsClientError(
            f"Malformed {what} response: expected at most {maximum} items."
        )
    return value


def _validate_observability_insights_conformance(
    payload: dict[str, Any], *, what: str, for_mcp: bool
) -> None:
    conformance = _require_object(
        payload.get("conformance"), what=f"{what} conformance"
    )
    required_conformance_keys = _OBSERVABILITY_CONFORMANCE_REQUIRED_KEYS - (
        frozenset({"interpretation"}) if for_mcp else frozenset()
    )
    _require_keys(conformance, required_conformance_keys, what=f"{what} conformance")
    _require_exact_keys(
        conformance,
        _OBSERVABILITY_CONFORMANCE_REQUIRED_KEYS,
        what=f"{what} conformance",
        require_all=False,
    )
    if conformance.get("baseline_type") != "observed_dominant_variant":
        raise AnalyticsClientError(
            "Malformed observability analysis insights response: "
            "baseline_type must be observed_dominant_variant."
        )
    _require_safe_observability_identifier(
        conformance.get("baseline_variant_id"),
        what="conformance.baseline_variant_id",
        nullable=True,
    )
    for field in (
        "analyzed_trace_count",
        "sampled_trace_count",
        "total_trace_count",
        "conforming_trace_count",
        "alternate_trace_count",
        "alternate_variant_count",
    ):
        _require_observability_integer(
            conformance.get(field), what=f"conformance.{field}"
        )
    for field in ("analysis_coverage", "sample_coverage"):
        _require_observability_number(
            conformance.get(field), what=f"conformance.{field}", minimum=0, maximum=1
        )
    for field in ("conformance_rate", "alternate_rate"):
        value = conformance.get(field)
        if value is not None:
            _require_observability_number(
                value, what=f"conformance.{field}", minimum=0, maximum=1
            )
    if not isinstance(conformance.get("sample_truncated"), bool):
        raise AnalyticsClientError(
            "Malformed observability analysis insights response: "
            "conformance.sample_truncated must be a boolean."
        )
    if "interpretation" in conformance:
        _require_observability_text(
            conformance["interpretation"],
            what="conformance.interpretation",
            maximum=512,
        )
    deviations = _require_bounded_list(
        conformance.get("deviations"), what=f"{what} deviations", maximum=100
    )
    for index, value in enumerate(deviations):
        deviation = _require_object(value, what=f"{what} deviations[{index}]")
        _require_exact_keys(
            deviation,
            _OBSERVABILITY_DEVIATION_REQUIRED_KEYS,
            what=f"{what} deviations[{index}]",
        )
        _require_safe_observability_identifier(
            deviation.get("variant_id"), what=f"deviations[{index}].variant_id"
        )
        _require_observability_integer(
            deviation.get("trace_count"),
            what=f"deviations[{index}].trace_count",
            minimum=1,
        )
        _require_observability_integer(
            deviation.get("failed_trace_count"),
            what=f"deviations[{index}].failed_trace_count",
        )
        _require_safe_observability_identifier(
            deviation.get("representative_trace_id"),
            what=f"deviations[{index}].representative_trace_id",
        )
        evidence_trace_ids = _require_bounded_list(
            deviation.get("evidence_trace_ids"),
            what=f"{what} deviations[{index}] evidence_trace_ids",
            maximum=3,
        )
        _require_unique_observability_identifiers(
            evidence_trace_ids, what=f"deviations[{index}].evidence_trace_ids"
        )
        _require_observability_number(
            deviation.get("share"),
            what=f"deviations[{index}].share",
            minimum=0,
            maximum=1,
        )


def _validate_observability_insights_recommendations(
    payload: dict[str, Any], *, what: str, for_mcp: bool
) -> None:
    recommendations = _require_bounded_list(
        payload.get("recommendations"), what=f"{what} recommendations", maximum=100
    )
    for index, value in enumerate(recommendations):
        recommendation = _require_object(value, what=f"{what} recommendations[{index}]")
        required_recommendation_keys = _OBSERVABILITY_RECOMMENDATION_REQUIRED_KEYS - (
            frozenset({"suggested_action"}) if for_mcp else frozenset()
        )
        _require_keys(
            recommendation,
            required_recommendation_keys,
            what=f"{what} recommendations[{index}]",
        )
        _require_exact_keys(
            recommendation,
            _OBSERVABILITY_RECOMMENDATION_REQUIRED_KEYS,
            what=f"{what} recommendations[{index}]",
            require_all=False,
        )
        _require_safe_observability_identifier(
            recommendation.get("id"), what=f"recommendations[{index}].id"
        )
        _require_observability_enum(
            recommendation.get("category"),
            _OBSERVABILITY_RECOMMENDATION_CATEGORIES,
            what=f"recommendations[{index}].category",
        )
        _require_observability_enum(
            recommendation.get("priority"),
            _OBSERVABILITY_RECOMMENDATION_PRIORITIES,
            what=f"recommendations[{index}].priority",
        )
        _require_observability_number(
            recommendation.get("confidence"),
            what=f"recommendations[{index}].confidence",
            minimum=0,
            maximum=1,
        )
        _require_safe_observability_identifier(
            recommendation.get("subject"), what=f"recommendations[{index}].subject"
        )
        if "suggested_action" in recommendation:
            _require_observability_text(
                recommendation["suggested_action"],
                what=f"recommendations[{index}].suggested_action",
                maximum=512,
            )
        evidence = _require_object(
            recommendation.get("evidence"),
            what=f"{what} recommendations[{index}] evidence",
        )
        _require_exact_keys(
            evidence,
            _OBSERVABILITY_RECOMMENDATION_EVIDENCE_KEYS,
            what=f"{what} recommendations[{index}] evidence",
            require_all=False,
        )
        _validate_observability_recommendation_evidence(evidence, index=index)
        measurement = _require_object(
            recommendation.get("measurement"),
            what=f"{what} recommendations[{index}] measurement",
        )
        _require_exact_keys(
            measurement,
            _OBSERVABILITY_MEASUREMENT_REQUIRED_KEYS,
            what=f"{what} recommendations[{index}] measurement",
        )
        if (
            measurement.get("comparison") != "before_after_cohorts"
            or measurement.get("intervention_context_key") != "intervention_id"
        ):
            raise AnalyticsClientError(
                "Malformed observability analysis insights response: "
                "recommendation measurement constants are invalid."
            )
        metrics = _require_bounded_list(
            measurement.get("metrics"),
            what=f"{what} recommendations[{index}] metrics",
            maximum=8,
        )
        if (
            not metrics
            or any(not isinstance(metric, str) for metric in metrics)
            or set(metrics).difference(_OBSERVABILITY_COHORT_METRICS)
        ):
            raise AnalyticsClientError(
                "Malformed observability analysis insights response: "
                "recommendation metrics must contain supported values."
            )
        if len(set(metrics)) != len(metrics):
            raise AnalyticsClientError(
                "Malformed observability analysis insights response: "
                "recommendation metrics must contain unique values."
            )


def _validate_observability_analysis_insights_payload(
    payload: dict[str, Any],
    *,
    for_mcp: bool = False,
) -> None:
    what = _OBSERVABILITY_ANALYSIS_INSIGHTS
    required_payload_keys = _OBSERVABILITY_ANALYSIS_INSIGHTS_REQUIRED_KEYS - (
        frozenset({"limitations"}) if for_mcp else frozenset()
    )
    _require_keys(payload, required_payload_keys, what=what)
    _require_exact_keys(
        payload,
        _OBSERVABILITY_ANALYSIS_INSIGHTS_REQUIRED_KEYS,
        what=what,
        require_all=False,
    )
    _require_safe_observability_identifier(payload.get("project_id"), what="project_id")
    _require_observability_datetime(payload.get("start_time"), what="start_time")
    _require_observability_datetime(payload.get("end_time"), what="end_time")
    _require_observability_datetime(payload.get("generated_at"), what="generated_at")
    if payload.get("content_included") is not False:
        raise AnalyticsClientError(
            "Malformed observability analysis insights response: "
            "content_included must be false."
        )

    _validate_observability_insights_conformance(payload, what=what, for_mcp=for_mcp)

    _validate_observability_insights_recommendations(
        payload, what=what, for_mcp=for_mcp
    )

    if "limitations" in payload:
        limitations = _require_bounded_list(
            payload["limitations"], what=f"{what} limitations", maximum=8
        )
        if not limitations:
            raise AnalyticsClientError(
                "Malformed observability analysis insights response: "
                "limitations must contain non-empty strings."
            )
        for index, limitation in enumerate(limitations):
            _require_observability_text(
                limitation, what=f"limitations[{index}]", maximum=512
            )


def _require_exact_keys(
    payload: dict[str, Any],
    allowed: frozenset[str],
    *,
    what: str,
    require_all: bool = True,
) -> None:
    if require_all:
        _require_keys(payload, allowed, what=what)
    extra = sorted(payload.keys() - allowed)
    if extra:
        raise AnalyticsClientError(
            f"Malformed {what} response: unsupported key(s) are present."
        )


def _require_safe_observability_identifier(
    value: Any,
    *,
    what: str,
    nullable: bool = False,
    maximum: int = 128,
) -> str | None:
    if value is None and nullable:
        return None
    if (
        not isinstance(value, str)
        or not _OBSERVABILITY_SAFE_IDENTIFIER_PATTERN.fullmatch(value)
        or len(value) > maximum
    ):
        raise AnalyticsClientError(
            "Malformed observability analysis insights response: "
            f"{what} must be a content-free identifier of at most {maximum} characters."
        )
    return value


def _require_observability_datetime(value: Any, *, what: str) -> str:
    if not isinstance(value, str):
        raise AnalyticsClientError(
            "Malformed observability analysis insights response: "
            f"{what} must be an ISO 8601 date-time."
        )
    try:
        parsed = datetime.fromisoformat(value.replace("Z", _LITERAL_00_00))
    except ValueError as exc:
        raise AnalyticsClientError(
            "Malformed observability analysis insights response: "
            f"{what} must be an ISO 8601 date-time."
        ) from exc
    if parsed.utcoffset() is None:
        raise AnalyticsClientError(
            "Malformed observability analysis insights response: "
            f"{what} must include a UTC offset."
        )
    return value


def _require_observability_integer(
    value: Any, *, what: str, minimum: int = 0, maximum: int | None = None
) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        upper = "" if maximum is None else f" and at most {maximum}"
        raise AnalyticsClientError(
            "Malformed observability response: "
            f"{what} must be an integer greater than or equal to {minimum}{upper}."
        )
    return value


def _require_observability_number(
    value: Any, *, what: str, minimum: float, maximum: float
) -> int | float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or not minimum <= value <= maximum
    ):
        raise AnalyticsClientError(
            "Malformed observability analysis insights response: "
            f"{what} must be a finite number between {minimum} and {maximum}."
        )
    return value


def _require_finite_observability_number(value: Any, *, what: str) -> int | float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise AnalyticsClientError(
            f"Malformed observability response: {what} must be a finite number."
        )
    return value


def _require_non_negative_observability_number(value: Any, *, what: str) -> int | float:
    number = _require_finite_observability_number(value, what=what)
    if number < 0:
        raise AnalyticsClientError(
            f"Malformed observability response: {what} must be non-negative."
        )
    return number


def _require_observability_hash(value: Any, *, what: str) -> str:
    if not isinstance(value, str) or not _OBSERVABILITY_HASH_PATTERN.fullmatch(value):
        raise AnalyticsClientError(
            f"Malformed observability response: {what} must be a lowercase sha256 digest."
        )
    return value


def _require_observability_text(value: Any, *, what: str, maximum: int) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise AnalyticsClientError(
            "Malformed observability analysis insights response: "
            f"{what} must be a non-empty string of at most {maximum} characters."
        )
    return value


def _require_observability_enum(
    value: Any, allowed: frozenset[str], *, what: str
) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise AnalyticsClientError(
            "Malformed observability analysis insights response: "
            f"{what} must be one of: {', '.join(sorted(allowed))}."
        )
    return value


def _require_unique_observability_identifiers(values: list[Any], *, what: str) -> None:
    identifiers = [
        _require_safe_observability_identifier(value, what=f"{what}[{index}]")
        for index, value in enumerate(values)
    ]
    if len(set(identifiers)) != len(identifiers):
        raise AnalyticsClientError(
            "Malformed observability analysis insights response: "
            f"{what} must contain unique values."
        )


def _validate_observability_recommendation_evidence(
    evidence: dict[str, Any], *, index: int
) -> None:
    prefix = f"recommendations[{index}].evidence"
    for field in ("normalized_tool_id", "issue_id"):
        if field in evidence:
            _require_safe_observability_identifier(
                evidence[field], what=f"{prefix}.{field}"
            )
    if "baseline_variant_id" in evidence:
        _require_safe_observability_identifier(
            evidence["baseline_variant_id"],
            what=f"{prefix}.baseline_variant_id",
            nullable=True,
        )
    if "issue_ids" in evidence:
        issue_ids = _require_bounded_list(
            evidence["issue_ids"], what=f"{prefix}.issue_ids", maximum=100
        )
        _require_unique_observability_identifiers(issue_ids, what=f"{prefix}.issue_ids")
    for field in (
        "trace_count",
        "attempt_count",
        "failure_count",
        "retry_count",
        "fallback_count",
        "occurrence_count",
        "affected_trace_count",
        "analyzed_trace_count",
        "sampled_trace_count",
        "alternate_trace_count",
        "alternate_variant_count",
    ):
        if field in evidence:
            _require_observability_integer(evidence[field], what=f"{prefix}.{field}")
    for field in ("failure_rate", "retry_rate", "fallback_rate", "alternate_rate"):
        if field in evidence:
            _require_observability_number(
                evidence[field], what=f"{prefix}.{field}", minimum=0, maximum=1
            )
    if "detector_family" in evidence:
        _require_observability_enum(
            evidence["detector_family"],
            _OBSERVABILITY_DETECTOR_FAMILIES,
            what=f"{prefix}.detector_family",
        )


def _project_observability_analysis_insights(
    payload: Any, *, for_mcp: bool = False
) -> dict[str, Any]:
    """Validate and rebuild analysis insights according to their exact nesting."""
    source = _require_object(payload, what=_OBSERVABILITY_ANALYSIS_INSIGHTS)
    _validate_observability_analysis_insights_payload(source, for_mcp=for_mcp)
    conformance = cast(dict[str, Any], source["conformance"])
    deviations = cast(list[dict[str, Any]], conformance["deviations"])
    projected_conformance = {
        key: conformance[key]
        for key in _OBSERVABILITY_CONFORMANCE_REQUIRED_KEYS
        if key not in {"deviations", "interpretation"}
    }
    projected_conformance["deviations"] = [
        {
            **{
                key: deviation[key]
                for key in _OBSERVABILITY_DEVIATION_REQUIRED_KEYS
                if key != "evidence_trace_ids"
            },
            "evidence_trace_ids": list(deviation["evidence_trace_ids"]),
        }
        for deviation in deviations
    ]
    if not for_mcp:
        projected_conformance["interpretation"] = conformance["interpretation"]

    projected_recommendations: list[dict[str, Any]] = []
    for recommendation in cast(list[dict[str, Any]], source["recommendations"]):
        evidence = cast(dict[str, Any], recommendation["evidence"])
        measurement = cast(dict[str, Any], recommendation["measurement"])
        projected = {
            key: recommendation[key]
            for key in (
                "id",
                "category",
                "priority",
                "confidence",
                "subject",
            )
        }
        projected["evidence"] = {
            key: (list(value) if isinstance(value, list) else value)
            for key, value in evidence.items()
        }
        projected["measurement"] = {
            "comparison": measurement["comparison"],
            "metrics": list(measurement["metrics"]),
            "intervention_context_key": measurement["intervention_context_key"],
        }
        if not for_mcp:
            projected["suggested_action"] = recommendation["suggested_action"]
        projected_recommendations.append(projected)

    projected_payload = {
        "project_id": source["project_id"],
        "start_time": source["start_time"],
        "end_time": source["end_time"],
        "content_included": False,
        "conformance": projected_conformance,
        "recommendations": projected_recommendations,
        "generated_at": source["generated_at"],
    }
    if not for_mcp:
        projected_payload["limitations"] = list(source["limitations"])
    return projected_payload


def _parse_observability_time(value: str, *, field: str) -> datetime:
    text = _require_non_empty(value, field=field)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", _LITERAL_00_00))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO 8601 date-time.") from exc
    if parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a UTC offset.")
    return parsed


def _validate_observability_time_window(
    start_time: str, end_time: str
) -> tuple[str, str]:
    start = _parse_observability_time(start_time, field="start_time")
    end = _parse_observability_time(end_time, field="end_time")
    if end <= start:
        raise ValueError("end_time must be later than start_time.")
    if end - start > _OBSERVABILITY_MAX_WINDOW:
        raise ValueError("observability time windows cannot exceed 31 days.")
    return start_time.strip(), end_time.strip()


def _validate_observability_trace_filters(
    *,
    model: object,
    tags: object,
    outcome_kind: object,
    has_outcome: object,
) -> tuple[str | None, list[str], str | None, str | None]:
    """Normalize the optional trace-search filters or raise ``ValueError``.

    Returns ``(model, tags, outcome_kind, has_outcome)`` ready for the query
    string: blank text and empty tag lists become absent, and ``has_outcome``
    is encoded as ``"true"``/``"false"`` (``False`` is kept, ``None`` omitted).
    """
    clean_model = _clean_observability_model_filter(model)
    clean_tags = _clean_observability_tags_filter(tags)
    clean_outcome_kind = _clean_observability_outcome_kind_filter(outcome_kind)

    has_outcome_param: str | None = None
    if has_outcome is not None:
        if not isinstance(has_outcome, bool):
            raise ValueError("has_outcome must be a boolean.")
        if clean_outcome_kind is not None and not has_outcome:
            raise ValueError(
                "outcome_kind cannot be combined with has_outcome=False; "
                "no trace can match both."
            )
        has_outcome_param = "true" if has_outcome else "false"

    return clean_model, clean_tags, clean_outcome_kind, has_outcome_param


def _clean_observability_model_filter(model: object) -> str | None:
    if model is None:
        return None
    if not isinstance(model, str):
        raise ValueError("model must be a string.")
    clean_model = model.strip() or None
    if clean_model is not None and len(clean_model) > OBSERVABILITY_MAX_MODEL_LENGTH:
        raise ValueError(
            f"model must be at most {OBSERVABILITY_MAX_MODEL_LENGTH} characters."
        )
    return clean_model


def _clean_observability_tags_filter(tags: object) -> list[str]:
    clean_tags: list[str] = []
    if tags is None:
        return clean_tags
    if not isinstance(tags, Sequence) or isinstance(tags, (str, bytes)):
        raise ValueError("tags must be a list of strings.")
    if len(tags) > OBSERVABILITY_MAX_TAGS:
        raise ValueError(f"tags must contain at most {OBSERVABILITY_MAX_TAGS} values.")
    for tag in tags:
        if not isinstance(tag, str):
            raise ValueError("tags values must be strings.")
        text = tag.strip()
        if not text:
            raise ValueError("tags values must be non-empty strings.")
        if len(text) > OBSERVABILITY_MAX_TAG_LENGTH:
            raise ValueError(
                f"tags values must be at most {OBSERVABILITY_MAX_TAG_LENGTH} "
                "characters."
            )
        clean_tags.append(text)
    if len(set(clean_tags)) != len(clean_tags):
        raise ValueError("tags values must be unique.")
    return clean_tags


def _clean_observability_outcome_kind_filter(outcome_kind: object) -> str | None:
    if outcome_kind is None:
        return None
    if not isinstance(outcome_kind, str):
        raise ValueError("outcome_kind must be a string.")
    clean_outcome_kind = outcome_kind.strip() or None
    if (
        clean_outcome_kind is not None
        and clean_outcome_kind not in OBSERVABILITY_OUTCOME_KINDS
    ):
        allowed = ", ".join(OBSERVABILITY_OUTCOME_KINDS)
        raise ValueError(f"outcome_kind must be one of: {allowed}.")
    return clean_outcome_kind


def _validate_identifier_list(value: object, *, field: str) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field} must be a list.")
    result = [str(item).strip() for item in value]
    if len(result) > 100 or len(set(result)) != len(result):
        raise ValueError(f"{field} must contain at most 100 unique identifiers.")
    if any(not item or len(item) > 128 for item in result):
        raise ValueError(f"{field} contains an invalid identifier.")
    return result


def _validate_observability_execution_context(
    execution_context: object, *, field: str
) -> dict[str, object]:
    if not isinstance(execution_context, Mapping):
        raise ValueError(f"{field}.execution_context must be an object.")
    allowed_context = {
        "schema_version",
        "agent_id",
        "agent_version",
        "release_id",
        "deployment_id",
        "code_revision",
        "configuration_id",
        "configuration_version",
        "prompt_id",
        "prompt_version",
        "toolset_id",
        "toolset_version",
        "evaluator_id",
        "evaluator_version",
        "dataset_id",
        "dataset_version",
        "experiment_run_id",
        "configuration_run_id",
        "optimization_run_id",
        "intervention_id",
    }
    context_extra = sorted(set(execution_context).difference(allowed_context))
    if context_extra:
        raise ValueError(
            f"{field}.execution_context contains unsupported field(s): "
            + ", ".join(context_extra)
            + "."
        )
    clean_context: dict[str, object] = {"schema_version": "1.0"}
    for key, value in execution_context.items():
        if key == "schema_version":
            if value != "1.0":
                raise ValueError(
                    f"{field}.execution_context.schema_version must be '1.0'."
                )
            continue
        if value is not None and (
            not isinstance(value, str) or not value.strip() or len(value.strip()) > 128
        ):
            raise ValueError(
                f"{field}.execution_context.{key} must be null or a bounded identifier."
            )
        clean_context[key] = value.strip() if isinstance(value, str) else None
    return clean_context


def _validate_observability_cohort(
    cohort: Mapping[str, object], *, field: str
) -> dict[str, object]:
    allowed = {
        "start_time",
        "end_time",
        "execution_context",
        "trace_statuses",
        "variant_ids",
        "issue_ids",
        "environment",
        "sample_limit",
    }
    extra = sorted(set(cohort).difference(allowed))
    if extra:
        raise ValueError(f"{field} contains unsupported field(s): {', '.join(extra)}.")
    start_time, end_time = _validate_observability_time_window(
        str(cohort.get("start_time") or ""), str(cohort.get("end_time") or "")
    )
    statuses = _validate_identifier_list(
        cohort.get("trace_statuses", []), field=f"{field}.trace_statuses"
    )
    if len(statuses) > 4 or set(statuses).difference(
        _OBSERVABILITY_TRACE_READ_STATUSES
    ):
        raise ValueError(
            f"{field}.trace_statuses must use "
            "running/completed/failed/rejected/unknown."
        )
    sample_limit = cohort.get("sample_limit", 5000)
    if not isinstance(sample_limit, int) or isinstance(sample_limit, bool):
        raise ValueError(f"{field}.sample_limit must be an integer.")
    if not 1 <= sample_limit <= 5000:
        raise ValueError(f"{field}.sample_limit must be between 1 and 5000.")
    environment = cohort.get("environment")
    if environment is not None and (
        not isinstance(environment, str)
        or not environment.strip()
        or len(environment.strip()) > 64
    ):
        raise ValueError(f"{field}.environment must be null or 1 to 64 characters.")

    result: dict[str, object] = {
        "start_time": start_time,
        "end_time": end_time,
        "trace_statuses": statuses,
        "variant_ids": _validate_identifier_list(
            cohort.get("variant_ids", []), field=f"{field}.variant_ids"
        ),
        "issue_ids": _validate_identifier_list(
            cohort.get("issue_ids", []), field=f"{field}.issue_ids"
        ),
        "environment": environment.strip() if isinstance(environment, str) else None,
        "sample_limit": sample_limit,
    }
    execution_context = cohort.get("execution_context")
    if execution_context is not None:
        result["execution_context"] = _validate_observability_execution_context(
            execution_context, field=field
        )
    return result
