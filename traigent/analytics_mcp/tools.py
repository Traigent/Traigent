"""Tool implementations for the agent-facing Traigent analytics MCP server.

These tools are a **thin authenticated client** over the backend analytics
endpoints (via :class:`traigent.cloud.analytics_client.BackendAnalyticsClient`)
plus a local chart-render helper
(:func:`traigent.analytics.render.render_chart`).

Design rules enforced here:

* Every cloud tool requires an explicit ``project_id`` (and ``run_id`` where
  relevant) — there is no implicit "latest run".
* The MCP never trusts a caller-supplied ``tenant_id``; tenancy is owned by the
  backend and derived from the authenticated principal. No tool accepts a
  tenant argument.
* Tools really call the client (no fake completion). HTTP is only ever mocked in
  tests, never here.
* Credentials and backend transport errors are reported as structured failures,
  never raised into the MCP payload (an error message could embed a response
  body or URL).
"""

# Traceability: CONC-Layer-Infra CONC-Security FUNC-ANALYTICS

from __future__ import annotations

import math
import os
import re
import stat
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

from traigent.cloud.analytics_client import (
    AGENT_DECISION_ANSWERS,
    AGENT_DECISION_DIGEST_RE,
    AGENT_DECISION_ERROR_REASONS,
    AGENT_DECISION_ID_RE,
    AGENT_DECISION_NONCE_RE,
    AGENT_DECISION_OPTIONS_VERSIONS,
    AGENT_DECISION_POLICY_VERSIONS,
    AnalyticsClientError,
    _project_observability_analysis_insights,
    _project_observability_cohort_comparison,
    _project_observability_issue_detail,
    _project_observability_issue_list,
    _project_observability_lineage,
    _project_observability_tool_analysis,
    _project_observability_trace_analysis,
    _project_observability_trace_search,
    _project_observability_trace_slice,
    _validate_observability_trace_filters,
    normalize_decision_intent,
    require_experiment_run_ref,
)
from traigent.utils.bounded_read import json_from_response
from traigent.utils.logging import get_logger

_AGENT_DECISION = "agent decision"

try:
    import httpx
except ImportError:  # pragma: no cover - BackendAnalyticsClient reports this first
    _HTTP_STATUS_ERRORS: tuple[type[BaseException], ...] = ()
    _HTTP_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = ()
else:
    _HTTP_STATUS_ERRORS = (httpx.HTTPStatusError,)
    _HTTP_TRANSPORT_ERRORS = (httpx.TransportError,)

logger = get_logger(__name__)

# Read-side filter values; ``unknown`` is returned by servers but never written.
_TRACE_STATUS_FILTER_VALUES = frozenset(
    {"running", "completed", "failed", "rejected", "unknown"}
)

ANALYTICS_TOOL_NAMES: tuple[str, ...] = (
    "health_check",
    "auth_status",
    "analytics_get_experiment_run_ref",
    "analytics_get_run_report",
    "analytics_get_project_overview",
    "analytics_compare_runs",
    "analytics_get_run_decision_brief",
    "analytics_get_single_run_pareto",
    "analytics_get_correlation_matrix",
    "analytics_get_run_leaderboard",
    "analytics_get_parameter_insights",
    "analytics_get_example_insights",
    "analytics_render_chart",
    "observability_search_traces",
    "observability_list_issues",
    "observability_get_issue",
    "observability_get_trace_slice",
    "observability_get_tool_analysis",
    "observability_get_analysis_insights",
    "observability_compare_cohorts",
    "observability_get_related_changes",
    "observability_build_change_brief",
    "director_start",
    "director_turn",
    "director_state",
    "agent_decision_ensure",
    "agent_decision_latest",
    "agent_decision_answer",
    "analytics_list_experiment_groups",
    "analytics_get_experiment_group",
    "analytics_list_experiment_group_configuration_runs",
)

_SUPPORTED_CHART_KINDS: tuple[str, ...] = ("run_pareto", "run_correlations")
_OBSERVABILITY_MAX_WINDOW = timedelta(days=31)
_OBSERVABILITY_METRICS = frozenset(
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
_AGGREGATE_RECOMMENDATION_RATIONALES = {
    "tool_reliability": "Measured tool failures indicate a reliability change should be tested.",
    "retry_policy": "Measured retry behavior indicates a bounded retry-policy change should be tested.",
    "tool_routing": "Measured tool outcomes indicate a routing change should be tested.",
    "recurring_issue": "Repeated issue evidence indicates a targeted remediation should be tested.",
    "behavioral_variation": "Observed structural variation indicates a control change should be tested.",
}


def _failure(
    message: str,
    *,
    code: str = "invalid_input",
    http_status: int | None = None,
    backend_url: str | None = None,
) -> dict[str, Any]:
    return {
        "ok": False,
        "code": code,
        "message": message,
        "http_status": http_status,
        "backend_url": (
            backend_url if backend_url is not None else _resolved_backend_url()
        ),
    }


def _auth_failure(*, backend_url: str | None = None) -> dict[str, Any]:
    return _failure(
        "Analytics authentication failed; configure valid Traigent credentials.",
        code="authentication_failed",
        backend_url=backend_url,
    )


def _require_identifier(value: str | None, *, field: str) -> str:
    text = (value or "").strip()
    if not text:
        raise _ToolInputError(f"{field} is required and must be a non-empty string.")
    return text


def _bounded_identifier(value: str | None, *, field: str) -> str:
    text = _require_identifier(value, field=field)
    if len(text) > 128:
        raise _ToolInputError(f"{field} must be at most 128 characters.")
    return text


def _bounded_page(page: int, per_page: int) -> tuple[int, int]:
    if not isinstance(page, int) or isinstance(page, bool) or page < 1:
        raise _ToolInputError("page must be an integer of at least 1.")
    if (
        not isinstance(per_page, int)
        or isinstance(per_page, bool)
        or not 1 <= per_page <= 100
    ):
        raise _ToolInputError("per_page must be an integer between 1 and 100.")
    return page, per_page


def _bounded_limit(limit: int, *, maximum: int) -> int:
    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= maximum
    ):
        raise _ToolInputError(f"limit must be an integer between 1 and {maximum}.")
    return limit


def _parse_window_time(value: str | None, *, field: str) -> datetime:
    text = _require_identifier(value, field=field)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise _ToolInputError(f"{field} must be an ISO 8601 date-time.") from exc
    if parsed.utcoffset() is None:
        raise _ToolInputError(f"{field} must include a UTC offset.")
    return parsed


def _bounded_time_window(start_time: str, end_time: str) -> tuple[str, str]:
    start = _parse_window_time(start_time, field="start_time")
    end = _parse_window_time(end_time, field="end_time")
    if end <= start:
        raise _ToolInputError("end_time must be later than start_time.")
    if end - start > _OBSERVABILITY_MAX_WINDOW:
        raise _ToolInputError("observability time windows cannot exceed 31 days.")
    return start_time.strip(), end_time.strip()


def _bounded_optional_text(
    value: str | None, *, field: str, maximum: int
) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) > maximum:
        raise _ToolInputError(f"{field} must be at most {maximum} characters.")
    return text


class _ToolInputError(ValueError):
    """Raised for user-correctable analytics MCP tool input errors."""


# === Director v0 (advisory-only) input validation ===
#
# The Director tools accept no client-composed free text. Every field
# validated below is an enum, an integer, or an identifier pattern.
_DIRECTOR_INSTRUCTION_ID_PATTERN = re.compile(r"^di_[0-9a-f]{32}\Z")


def _validate_workflow_kind(value: str) -> str:
    from traigent.cloud.analytics_client import DIRECTOR_WORKFLOW_KINDS

    text = _require_identifier(value, field="workflow_kind")
    if text not in DIRECTOR_WORKFLOW_KINDS:
        allowed = ", ".join(DIRECTOR_WORKFLOW_KINDS)
        raise _ToolInputError(f"workflow_kind must be one of: {allowed}.")
    return text


def _validate_director_run_ids(value: list[str] | None) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise _ToolInputError("run_ids must be a list of run identifiers.")
    if len(value) > 1:
        raise _ToolInputError("run_ids accepts at most one run id in slice 1.")
    return [_bounded_identifier(run_id, field="run_ids") for run_id in value]


def _validate_director_intent(value: str) -> str:
    from traigent.cloud.analytics_client import DIRECTOR_INTENTS

    text = _require_identifier(value, field="intent")
    if text not in DIRECTOR_INTENTS:
        allowed = ", ".join(DIRECTOR_INTENTS)
        raise _ToolInputError(f"intent must be one of: {allowed}.")
    return text


def _validate_director_report(
    value: dict[str, Any] | None,
) -> dict[str, Any] | None:
    from traigent.cloud.analytics_client import DIRECTOR_REPORT_STATUSES

    if value is None:
        return None
    if not isinstance(value, dict):
        raise _ToolInputError("report must be an object.")
    allowed_fields = {"instruction_id", "status", "run_id"}
    extra = sorted(set(value).difference(allowed_fields))
    if extra:
        raise _ToolInputError(
            f"report contains unsupported field(s): {', '.join(extra)}."
        )
    instruction_id = value.get("instruction_id")
    if not isinstance(
        instruction_id, str
    ) or not _DIRECTOR_INSTRUCTION_ID_PATTERN.match(instruction_id):
        raise _ToolInputError(
            "report.instruction_id must match 'di_' followed by 32 hex characters."
        )
    status = value.get("status")
    if status not in DIRECTOR_REPORT_STATUSES:
        allowed = ", ".join(DIRECTOR_REPORT_STATUSES)
        raise _ToolInputError(f"report.status must be one of: {allowed}.")
    clean: dict[str, Any] = {"instruction_id": instruction_id, "status": status}
    run_id = value.get("run_id")
    if run_id is not None:
        clean["run_id"] = _bounded_identifier(str(run_id), field="report.run_id")
    return clean


_DIRECTOR_VALIDITY_CHECKS_MAX_ITEMS = 20


def _validate_director_validity_check(index: int, item: object) -> dict[str, Any]:
    """Validate one ``client_report.validity_checks`` element."""
    from traigent.cloud.analytics_client import (
        DIRECTOR_CONFIDENCE_LABELS,
        DIRECTOR_VALIDITY_CHECKS,
        DIRECTOR_VALIDITY_STATUSES,
    )

    allowed_item_fields = {"check", "status", "confidence_label"}
    if not isinstance(item, dict):
        raise _ToolInputError(
            f"client_report.validity_checks[{index}] must be an object."
        )
    item_extra = sorted(set(item).difference(allowed_item_fields))
    if item_extra:
        raise _ToolInputError(
            f"client_report.validity_checks[{index}] contains unsupported "
            f"field(s): {', '.join(item_extra)}."
        )
    check = item.get("check")
    if check not in DIRECTOR_VALIDITY_CHECKS:
        allowed = ", ".join(DIRECTOR_VALIDITY_CHECKS)
        raise _ToolInputError(
            f"client_report.validity_checks[{index}].check must be one of: {allowed}."
        )
    status = item.get("status")
    if status not in DIRECTOR_VALIDITY_STATUSES:
        allowed = ", ".join(DIRECTOR_VALIDITY_STATUSES)
        raise _ToolInputError(
            f"client_report.validity_checks[{index}].status must be one of: {allowed}."
        )
    clean_item: dict[str, Any] = {"check": check, "status": status}
    confidence_label = item.get("confidence_label")
    if confidence_label is not None:
        if confidence_label not in DIRECTOR_CONFIDENCE_LABELS:
            allowed = ", ".join(DIRECTOR_CONFIDENCE_LABELS)
            raise _ToolInputError(
                f"client_report.validity_checks[{index}].confidence_label "
                f"must be one of: {allowed}."
            )
        clean_item["confidence_label"] = confidence_label
    return clean_item


def _validate_director_client_report(
    value: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Validate the optional ``client_report`` block.

    ``client_report.validity_checks`` reports the outcome of local validity
    checks. Every element is validated field-by-field against closed enums:
    there is no ``detail``/``notes`` field anywhere on this object, and an
    unknown key on either the outer object or an individual check is rejected
    outright.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise _ToolInputError("client_report must be an object.")
    allowed_fields = {"validity_checks"}
    extra = sorted(set(value).difference(allowed_fields))
    if extra:
        raise _ToolInputError(
            f"client_report contains unsupported field(s): {', '.join(extra)}."
        )

    checks = value.get("validity_checks")
    if checks is None:
        return {}
    if not isinstance(checks, list):
        raise _ToolInputError("client_report.validity_checks must be a list.")
    if len(checks) > _DIRECTOR_VALIDITY_CHECKS_MAX_ITEMS:
        raise _ToolInputError(
            "client_report.validity_checks must contain at most "
            f"{_DIRECTOR_VALIDITY_CHECKS_MAX_ITEMS} items."
        )

    clean_checks: list[dict[str, Any]] = []
    for index, item in enumerate(checks):
        clean_checks.append(_validate_director_validity_check(index, item))
    return {"validity_checks": clean_checks}


def _bounded_identifier_list(value: object, *, field: str, maximum: int) -> list[str]:
    if not isinstance(value, list):
        raise _ToolInputError(f"{field} must be a list.")
    if len(value) > maximum:
        raise _ToolInputError(f"{field} must contain at most {maximum} values.")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise _ToolInputError(f"{field} values must be strings.")
        cleaned.append(_bounded_identifier(item, field=field))
    if len(set(cleaned)) != len(cleaned):
        raise _ToolInputError(f"{field} values must be unique.")
    return cleaned


_EXECUTION_CONTEXT_FIELDS = {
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


def _check_cohort_sample_limit(sample_limit: object, *, field: str) -> None:
    if (
        not isinstance(sample_limit, int)
        or isinstance(sample_limit, bool)
        or not 1 <= sample_limit <= 5000
    ):
        raise _ToolInputError(
            f"{field}.sample_limit must be an integer between 1 and 5000."
        )


def _bounded_execution_context(context: object, *, field: str) -> dict[str, object]:
    if not isinstance(context, dict):
        raise _ToolInputError(f"{field}.execution_context must be an object.")
    context_extra = sorted(set(context).difference(_EXECUTION_CONTEXT_FIELDS))
    if context_extra:
        raise _ToolInputError(
            f"{field}.execution_context contains unsupported field(s): "
            + ", ".join(context_extra)
            + "."
        )
    clean_context: dict[str, object] = {"schema_version": "1.0"}
    for key, context_value in context.items():
        if key == "schema_version":
            if context_value != "1.0":
                raise _ToolInputError(
                    f"{field}.execution_context.schema_version must be '1.0'."
                )
            continue
        if context_value is None:
            clean_context[key] = None
            continue
        if not isinstance(context_value, str):
            raise _ToolInputError(
                f"{field}.execution_context.{key} must be an identifier or null."
            )
        clean_context[key] = _bounded_identifier(
            context_value, field=f"{field}.execution_context.{key}"
        )
    return clean_context


def _bounded_cohort(value: object, *, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise _ToolInputError(f"{field} must be an object.")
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
    extra = sorted(set(value).difference(allowed))
    if extra:
        raise _ToolInputError(
            f"{field} contains unsupported field(s): {', '.join(extra)}."
        )
    start_time, end_time = _bounded_time_window(
        str(value.get("start_time") or ""), str(value.get("end_time") or "")
    )
    statuses = _bounded_identifier_list(
        value.get("trace_statuses", []), field=f"{field}.trace_statuses", maximum=4
    )
    if set(statuses).difference(_TRACE_STATUS_FILTER_VALUES):
        raise _ToolInputError(f"{field}.trace_statuses contains an unsupported status.")
    sample_limit = value.get("sample_limit", 5000)
    _check_cohort_sample_limit(sample_limit, field=field)
    clean: dict[str, object] = {
        "start_time": start_time,
        "end_time": end_time,
        "trace_statuses": statuses,
        "variant_ids": _bounded_identifier_list(
            value.get("variant_ids", []),
            field=f"{field}.variant_ids",
            maximum=100,
        ),
        "issue_ids": _bounded_identifier_list(
            value.get("issue_ids", []),
            field=f"{field}.issue_ids",
            maximum=100,
        ),
        "environment": _bounded_optional_text(
            cast(str | None, value.get("environment")),
            field=f"{field}.environment",
            maximum=64,
        ),
        "sample_limit": sample_limit,
    }
    context = value.get("execution_context")
    if context is not None:
        clean["execution_context"] = _bounded_execution_context(context, field=field)
    return clean


async def _new_analytics_client() -> Any:
    """Construct a backend analytics read client using SDK credentials.

    Reuses the same AuthManager-backed analytics credential resolver as
    ``client.analytics`` before constructing the low-level read client.
    """
    from traigent.cloud.analytics_auth import resolve_analytics_read_client_credentials
    from traigent.cloud.analytics_client import BackendAnalyticsClient

    credential_kwargs = await resolve_analytics_read_client_credentials()
    return BackendAnalyticsClient(
        api_key=credential_kwargs.get("api_key"),
        jwt_token=credential_kwargs.get("jwt_token"),
    )


def _resolved_backend_url(client: Any | None = None) -> str | None:
    candidate = getattr(client, "backend_url", None)
    if not candidate:
        try:
            from traigent.config.backend_config import (
                BackendConfig,
                EndpointNotConfiguredError,
                endpoint_missing_message,
            )

            candidate = BackendConfig.get_backend_url()
        except EndpointNotConfiguredError:
            logger.warning(endpoint_missing_message("backend URL lookup"))
            return None
        except Exception:  # pragma: no cover - defensive structured fallback
            return None
    return _sanitize_url(str(candidate))


def _response_payload(response: Any | None) -> Any:
    if response is None:
        return None
    try:
        return json_from_response(response)
    except Exception:
        return None


def _iter_payload_text(payload: Any) -> Any:
    if isinstance(payload, dict):
        for value in payload.values():
            yield from _iter_payload_text(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from _iter_payload_text(value)
    elif isinstance(payload, str):
        yield payload


def _signals_not_ready(response: Any | None) -> bool:
    payload = _response_payload(response)
    for text in _iter_payload_text(payload):
        normalized = text.lower().replace("_", " ").replace("-", " ")
        if (
            "not ready" in normalized
            or "not yet computed" in normalized
            or "not computed" in normalized
            or "not yet available" in normalized
            or "compute to trigger" in normalized
            or "analytics pending" in normalized
        ):
            return True
    return False


def _error_object(response: Any | None) -> dict[str, Any] | None:
    payload = _response_payload(response)
    error = payload.get("error") if isinstance(payload, dict) else None
    return error if isinstance(error, dict) else None


def _not_found_failure(
    response: Any | None, *, what: str, backend_url: str | None
) -> dict[str, Any]:
    if _signals_not_ready(response):
        return _failure(
            f"The backend found the run, but {what} analytics are not ready yet.",
            code="not_ready",
            http_status=404,
            backend_url=backend_url,
        )
    return _failure(
        f"The requested {what} was not found on the configured backend.",
        code="not_found",
        http_status=404,
        backend_url=backend_url,
    )


def _conflict_failure(
    response: Any | None, *, what: str, backend_url: str | None
) -> dict[str, Any]:
    # A stale-revision or idempotency conflict is a normal, recoverable
    # outcome -- never a generic failure. Surface the error code (and, for
    # stale_revision, the current revision so the caller can re-read
    # state and retry) instead of collapsing it into backend_unavailable.
    error = _error_object(response)
    code = error.get("code") if error is not None else None
    message = error.get("message") if error is not None else None
    recognized_codes = {
        "stale_revision",
        "idempotency_key_reuse",
        "turn_in_flight",
    }
    result = _failure(
        message or f"The {what} request conflicts with the session's current state.",
        code=code if code in recognized_codes else "conflict",
        http_status=409,
        backend_url=backend_url,
    )
    if error is not None and isinstance(error.get("current_revision"), int):
        result["current_revision"] = error["current_revision"]
    return result


def _bad_request_failure(
    response: Any | None, *, what: str, backend_url: str | None
) -> dict[str, Any]:
    error = _error_object(response)
    message = error.get("message") if error is not None else None
    return _failure(
        message or f"The {what} request was rejected as invalid.",
        code="validation_error",
        http_status=400,
        backend_url=backend_url,
    )


def _http_status_failure(
    exc: BaseException,
    *,
    what: str,
    backend_url: str | None,
) -> dict[str, Any]:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    status = int(status) if isinstance(status, int) else None

    if status == 401:
        return _failure(
            "Analytics authentication failed; configure valid Traigent credentials.",
            code="authentication_failed",
            http_status=status,
            backend_url=backend_url,
        )
    if status == 403:
        return _failure(
            "Analytics request was forbidden by the backend; check project permissions "
            "or whether a WAF/Cloudflare rule is blocking the request.",
            code="forbidden",
            http_status=status,
            backend_url=backend_url,
        )
    if status == 404:
        return _not_found_failure(response, what=what, backend_url=backend_url)
    if status == 409:
        return _conflict_failure(response, what=what, backend_url=backend_url)
    if status == 400:
        return _bad_request_failure(response, what=what, backend_url=backend_url)

    return _failure(
        f"Could not retrieve {what} from the backend.",
        code="backend_unavailable",
        http_status=status,
        backend_url=backend_url,
    )


async def _call_backend(
    coro_factory: Any, *, what: str, http_error_mapper: Any | None = None
) -> dict[str, Any]:
    """Run a backend read coroutine and normalize failures to structured output.

    ``coro_factory`` is a callable that takes the opened client and returns the
    awaitable. Transport / auth / contract errors become ``ok=False`` payloads
    with a generic message — raw exception text (which may embed URLs or
    response bodies) never reaches the caller.
    """
    from traigent.cloud.analytics_client import AnalyticsClientError
    from traigent.cloud.auth import InvalidCredentialsError

    client = None
    try:
        client = await _new_analytics_client()
    except ImportError as exc:
        return _failure(str(exc), code="dependency_missing")
    except InvalidCredentialsError as exc:
        logger.debug(
            "Analytics %s authentication failed (%s)", what, type(exc).__name__
        )
        return _auth_failure()

    backend_url = _resolved_backend_url(client)
    try:
        async with client as reader:
            data = await coro_factory(reader)
    except AnalyticsClientError:
        return _failure(
            f"The backend returned a malformed {what} response.",
            code="malformed_response",
            backend_url=backend_url,
        )
    except InvalidCredentialsError as exc:
        logger.debug(
            "Analytics %s authentication failed (%s)", what, type(exc).__name__
        )
        return _auth_failure(backend_url=backend_url)
    except _HTTP_STATUS_ERRORS as exc:
        logger.debug(
            "Analytics %s request returned HTTP status %s",
            what,
            getattr(getattr(exc, "response", None), "status_code", None),
        )
        if http_error_mapper is not None:
            mapped = http_error_mapper(exc, backend_url)
            if mapped is not None:
                return cast("dict[str, Any]", mapped)
        return _http_status_failure(exc, what=what, backend_url=backend_url)
    except _HTTP_TRANSPORT_ERRORS as exc:
        logger.debug("Analytics %s transport failed (%s)", what, type(exc).__name__)
        return _failure(
            f"Could not retrieve {what} from the backend.",
            code="backend_unavailable",
            backend_url=backend_url,
        )
    except Exception as exc:  # noqa: BLE001 - normalize all transport failures
        # Exception text can contain backend URLs, auth headers, or response
        # bodies. Retain only the exception class for operator diagnostics.
        logger.debug("Analytics %s request failed (%s)", what, type(exc).__name__)
        return _failure(
            f"Could not retrieve {what} from the backend.",
            code="backend_unavailable",
            backend_url=backend_url,
        )

    return {"ok": True, what.replace(" ", "_"): _to_plain_payload(data)}


async def _call_observability_backend(
    coro_factory: Any, *, what: str, projector: Any
) -> dict[str, Any]:
    """Call a reader and revalidate its exact endpoint contract at the MCP edge."""
    result = await _call_backend(coro_factory, what=what)
    if result.get("ok") is not True:
        return result
    key = what.replace(" ", "_")
    try:
        projected = projector(result.get(key))
    except AnalyticsClientError:
        return _failure(
            f"The backend returned a malformed {what} response.",
            code="malformed_response",
        )
    return {"ok": True, key: projected}


def _to_plain_payload(data: Any) -> Any:
    to_dict = getattr(data, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return data


async def health_check_tool() -> dict[str, Any]:
    """Report whether the analytics MCP can reach its dependencies (no network).

    Reports SDK/import readiness and resolved (sanitized) backend URL. Does NOT
    make a network call or return any credential material.
    """
    from traigent.config.backend_config import (
        BackendConfig,
        EndpointNotConfiguredError,
    )

    httpx_ready = False
    try:
        from traigent.cloud.analytics_client import HTTPX_AVAILABLE

        httpx_ready = bool(HTTPX_AVAILABLE)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("analytics_client import failed during health_check: %s", exc)

    matplotlib_ready = False
    try:
        import importlib.util

        matplotlib_ready = importlib.util.find_spec("matplotlib") is not None
    except Exception:  # pragma: no cover - defensive
        matplotlib_ready = False

    endpoint_not_configured = False
    try:
        backend_url = _sanitize_url(BackendConfig.get_backend_url())
    except EndpointNotConfiguredError:
        logger.warning(
            "Skipping backend URL lookup: no Traigent backend endpoint is configured. "
            "Set TRAIGENT_BACKEND_URL (or TRAIGENT_API_URL); strict-endpoint "
            "(self-hosted) mode has no default."
        )
        backend_url = None
        endpoint_not_configured = True
    return {
        "ok": True,
        "service": "traigent-analytics-mcp",
        "backend_url": backend_url,
        "endpoint_not_configured": endpoint_not_configured,
        "httpx_available": httpx_ready,
        "chart_rendering_available": matplotlib_ready,
        "supported_chart_kinds": list(_SUPPORTED_CHART_KINDS),
    }


def _sanitize_url(url: str | None) -> str | None:
    """Strip userinfo and query material from a URL before returning it."""
    if not url:
        return url
    from urllib.parse import urlsplit, urlunsplit

    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.username or parts.password:
        host = parts.hostname or ""
        if parts.port is not None:
            host = f"{host}:{parts.port}"
        parts = parts._replace(netloc=host)
    return urlunsplit(parts._replace(query="", fragment=""))


def _mask_api_key(api_key: str | None) -> dict[str, Any]:
    if not api_key:
        return {"present": False, "prefix": None, "last4": None}
    prefix = api_key[:4]
    last4 = api_key[-4:] if len(api_key) > 8 else None
    return {"present": True, "prefix": prefix, "last4": last4}


def _usable_stored_jwt(jwt_token: Any) -> Any:
    if jwt_token is not None and not isinstance(jwt_token, str):
        return None
    if isinstance(jwt_token, str) and not jwt_token.strip():
        return None
    return jwt_token


async def _jwt_credential_authenticated() -> bool:
    from traigent.cloud.analytics_auth import (
        resolve_analytics_read_client_credentials,
    )
    from traigent.cloud.auth import InvalidCredentialsError

    try:
        credential_kwargs = await resolve_analytics_read_client_credentials()
    except InvalidCredentialsError as exc:
        logger.debug(
            "Analytics JWT credential validation failed (%s)",
            type(exc).__name__,
        )
        return False
    return bool(credential_kwargs.get("jwt_token"))


async def auth_status_tool() -> dict[str, Any]:
    """Report local auth posture for the analytics MCP (masked; no network).

    API key material is masked to prefix and last4 only.
    """
    import os

    from traigent.cloud.credential_manager import CredentialManager

    credentials = CredentialManager.get_credentials()
    api_key = credentials.get("api_key")
    if api_key is not None and not isinstance(api_key, str):
        api_key = None
    jwt_token = _usable_stored_jwt(credentials.get("jwt_token"))

    credential_source = credentials.get("source") or "none"
    if not api_key:
        # Environment first (SDK #2227): an env JWT beats a stored JWT.
        env_jwt_token = os.getenv("TRAIGENT_JWT_TOKEN")
        if env_jwt_token:
            jwt_token = env_jwt_token
            credential_source = "environment"

    credential_present = bool(api_key or jwt_token)
    authenticated = bool(api_key)
    if jwt_token and not api_key:
        authenticated = await _jwt_credential_authenticated()

    if api_key:
        auth_type = "api_key"
    elif jwt_token:
        auth_type = "jwt"
    else:
        auth_type = "none"

    return {
        "ok": True,
        "authenticated": authenticated,
        "credential_present": credential_present,
        "credential_source": credential_source if credential_present else "none",
        "auth_type": auth_type,
        "api_key": _mask_api_key(api_key),
        "backend_url": _sanitize_url(credentials.get("backend_url")),
    }


def _require_run_ref(value: str | None) -> str:
    try:
        return require_experiment_run_ref(value)
    except ValueError as exc:
        # The message is the validator's fixed text; it never holds the value.
        raise _ToolInputError(str(exc)) from exc  # no-echo-ok: fixed text


async def analytics_get_experiment_run_ref_tool(
    project_id: str, run_id: str
) -> dict[str, Any]:
    """Fetch a run's public experiment_run_ref from its run id."""
    try:
        pid = _require_identifier(project_id, field="project_id")
        rid = _require_identifier(run_id, field="run_id")
    except _ToolInputError as exc:
        return _failure(str(exc))

    refusals: list[str] = []

    async def _read(reader: Any) -> str:
        try:
            return cast(str, await reader.get_experiment_run_ref(pid, rid))
        except AnalyticsClientError as exc:
            # The client raises fixed texts only; none holds the run id.
            refusals.append(str(exc))  # no-echo-ok: fixed text
            raise

    result = await _call_backend(_read, what="experiment run ref")
    if refusals:
        result["message"] = refusals[0]
    return result


async def analytics_get_run_report_tool(
    project_id: str, experiment_run_ref: str
) -> dict[str, Any]:
    """Fetch the backend's full analytics report for one run."""
    try:
        pid = _require_identifier(project_id, field="project_id")
        rid = _require_run_ref(experiment_run_ref)
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.get_run_report(pid, rid), what="run report"
    )


async def analytics_get_project_overview_tool(project_id: str) -> dict[str, Any]:
    """Fetch the backend's cross-run overview for a project."""
    try:
        pid = _require_identifier(project_id, field="project_id")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.get_project_overview(pid), what="project overview"
    )


async def analytics_compare_runs_tool(
    project_id: str, run_ids: list[str]
) -> dict[str, Any]:
    """Compare two or more runs within a project."""
    try:
        pid = _require_identifier(project_id, field="project_id")
    except _ToolInputError as exc:
        return _failure(str(exc))

    if not isinstance(run_ids, list):
        return _failure("run_ids must be a list of run identifiers.")
    cleaned = [str(rid).strip() for rid in run_ids if str(rid).strip()]
    if len(cleaned) < 2:
        return _failure("compare_runs requires at least two run_ids.")

    return await _call_backend(
        lambda reader: reader.compare_runs(pid, cleaned), what="run comparison"
    )


async def analytics_get_run_decision_brief_tool(
    project_id: str,
    experiment_run_ref: str,
    intent: str = "iterate",
) -> dict[str, Any]:
    """Fetch the backend's decision brief (decision_payload v0) for a run."""
    try:
        pid = _require_identifier(project_id, field="project_id")
        rid = _require_run_ref(experiment_run_ref)
    except _ToolInputError as exc:
        return _failure(str(exc))
    try:
        normalized_intent = normalize_decision_intent(intent)
    except ValueError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.get_run_decision_brief(pid, rid, normalized_intent),
        what="decision brief",
    )


async def analytics_get_single_run_pareto_tool(
    project_id: str,
    run_id: str,
    x_measure: str = "cost",
    y_measure: str = "quality",
    request_count: int = 1,
) -> dict[str, Any]:
    """Fetch the backend's Pareto frontier (run_pareto v0) for one run."""
    try:
        pid = _require_identifier(project_id, field="project_id")
        rid = _require_identifier(run_id, field="run_id")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.get_single_run_pareto(
            pid,
            rid,
            x_measure=x_measure,
            y_measure=y_measure,
            request_count=request_count,
        ),
        what="single run pareto",
    )


async def analytics_get_correlation_matrix_tool(
    project_id: str,
    run_id: str,
    method: str = "pearson",
    min_sample: int = 3,
) -> dict[str, Any]:
    """Fetch the backend's correlation matrix (run_correlations v0)."""
    try:
        pid = _require_identifier(project_id, field="project_id")
        rid = _require_identifier(run_id, field="run_id")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.get_correlation_matrix(
            pid,
            rid,
            method=method,
            min_sample=min_sample,
        ),
        what="correlation matrix",
    )


async def analytics_get_run_leaderboard_tool(
    project_id: str,
    run_id: str,
    objective: str = "weighted",
    weights: dict[str, object] | str | None = None,
    constraints: dict[str, object] | str | None = None,
    request_count: int = 1,
    limit: int = 50,
) -> dict[str, Any]:
    """Fetch the backend's ranked configuration leaderboard for one run."""
    try:
        pid = _require_identifier(project_id, field="project_id")
        rid = _require_identifier(run_id, field="run_id")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.get_run_leaderboard(
            pid,
            rid,
            objective=objective,
            weights=weights,
            constraints=constraints,
            request_count=request_count,
            limit=limit,
        ),
        what="run leaderboard",
    )


async def analytics_get_parameter_insights_tool(
    project_id: str,
    run_id: str,
    target_measure: str = "quality",
    min_trials: int = 10,
    top_k: int = 10,
) -> dict[str, Any]:
    """Fetch the backend's parameter-importance insights for one run."""
    try:
        pid = _require_identifier(project_id, field="project_id")
        rid = _require_identifier(run_id, field="run_id")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.get_parameter_insights(
            pid,
            rid,
            target_measure=target_measure,
            min_trials=min_trials,
            top_k=top_k,
        ),
        what="parameter insights",
    )


async def analytics_get_example_insights_tool(
    project_id: str,
    run_id: str,
) -> dict[str, Any]:
    """Fetch the backend's privacy-bounded example insights for one run.

    This is a pass-through surface for the backend payload. Responses may
    include coarse "examples to review" rows with opaque refs, enum-only
    review metadata, and — when the backend can resolve the row — the
    client-owned ``example_id`` as submitted in the evaluation dataset
    (identity only, for a local content join), but never raw signal values
    or scores.
    """
    try:
        pid = _require_identifier(project_id, field="project_id")
        rid = _require_identifier(run_id, field="run_id")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.get_example_insights(pid, rid),
        what="example insights",
    )


CHART_DIR_ENV = "TRAIGENT_CHART_DIR"


def _chart_output_root() -> str | None:
    """Configured chart directory (resolved) or None (cwd); see the pinned form."""
    pinned = _chart_output_root_pinned()
    return None if pinned is None else pinned[0]


def _chart_output_root_pinned() -> tuple[str, tuple[int, int]] | None:
    """Configured chart directory plus its ``(st_dev, st_ino)``, or None (cwd).

    The returned path is already resolved and its identity was checked against
    the ``lstat`` that passed the ownership/mode checks, so the writer can
    refuse a directory swapped in afterwards.

    Created ``0700`` when absent. Refused when it is a symlink, not a
    directory, uncreatable, or (existing) not owned by this user or
    group/world-writable, matching the demo token cache. Messages name the
    setting and the error class only.
    """
    configured = os.environ.get(CHART_DIR_ENV, "").strip()
    if not configured:
        return None
    chart_dir = Path(configured).expanduser()
    if chart_dir.is_symlink():
        raise ChartDirError(
            f"{CHART_DIR_ENV} must not be a symlink."
        )  # no-echo-ok: own env var name only
    try:
        chart_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        # lstat: never follow a link swapped in after the is_symlink() check.
        info = chart_dir.lstat()
    except OSError as exc:
        raise ChartDirError(  # no-echo-ok: own env var name and exception class name only
            f"{CHART_DIR_ENV} cannot be used ({type(exc).__name__}); point it at "
            "a directory you can create or write."
        ) from exc
    if stat.S_ISLNK(info.st_mode):
        raise ChartDirError(
            f"{CHART_DIR_ENV} must not be a symlink."
        )  # no-echo-ok: own env var name only
    if not stat.S_ISDIR(info.st_mode):
        raise ChartDirError(
            f"{CHART_DIR_ENV} is not a directory."
        )  # no-echo-ok: own env var name only
    if hasattr(os, "geteuid") and (info.st_uid != os.geteuid() or info.st_mode & 0o022):
        raise ChartDirError(  # no-echo-ok: own env var name only
            f"{CHART_DIR_ENV} must be owned by you and not group/world-writable."
        )
    try:
        real = chart_dir.resolve()
        real_info = os.stat(real)
    except OSError as exc:
        raise ChartDirError(  # no-echo-ok: own env var name and exception class name only
            f"{CHART_DIR_ENV} cannot be used ({type(exc).__name__}); point it at "
            "a directory you can create or write."
        ) from exc
    if (real_info.st_dev, real_info.st_ino) != (info.st_dev, info.st_ino):
        raise ChartDirError(
            f"{CHART_DIR_ENV} changed while it was being checked."
        )  # no-echo-ok: own env var name only
    return str(real), (info.st_dev, info.st_ino)


class ChartDirError(OSError):
    """The configured chart directory is unusable."""


def analytics_render_chart_tool(
    payload: dict[str, Any],
    kind: str,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Render a canonical analytics payload to an image file; return its path.

    The payload must be a backend-produced ``run_pareto`` or
    ``run_correlations`` document. Pixels are rendered from the payload's
    numbers; no analytics are recomputed.
    """
    if kind not in _SUPPORTED_CHART_KINDS:
        return _failure(
            f"kind must be one of {list(_SUPPORTED_CHART_KINDS)}.",
        )
    if not isinstance(payload, dict):
        return _failure(
            "payload must be a JSON object (the canonical analytics document)."
        )

    from traigent.analytics.render import ChartRenderError, render_chart

    try:
        pinned = _chart_output_root_pinned()
        path = render_chart(
            payload,
            cast(Any, kind),
            output_path,
            output_root=None if pinned is None else pinned[0],
            output_root_id=None if pinned is None else pinned[1],
        )
    except ChartDirError as exc:
        return _failure(str(exc), code="render_failed")
    except ChartRenderError as exc:
        return _failure(str(exc), code="render_failed")
    except Exception as exc:  # noqa: BLE001 - defensive; surface as structured failure
        logger.debug("Chart render failed: %s", exc)
        return _failure("Chart rendering failed.", code="render_failed")

    return {"ok": True, "kind": kind, "chart_path": path}


async def analytics_list_experiment_groups_tool(
    project_id: str,
    agent_id: str | None = None,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    """List experiment groups/cohorts for a project.

    A cohort is a **source-preserving grouped view** keyed by
    ``(agent_id + dataset_id)``. Rows remain individual source runs (join on
    ``experiment_run_id`` / ``configuration_run_id`` / ``experiment_id``, never
    on config hash). Grouping is NOT a merged analytics run.
    """
    try:
        pid = _require_identifier(project_id, field="project_id")
    except _ToolInputError as exc:
        return _failure(str(exc))

    aid = str(agent_id).strip() if agent_id is not None else None
    did = str(dataset_id).strip() if dataset_id is not None else None
    if aid == "":
        aid = None
    if did == "":
        did = None

    return await _call_backend(
        lambda reader: reader.list_experiment_groups(
            pid,
            agent_id=aid,
            dataset_id=did,
        ),
        what="experiment groups",
    )


async def analytics_get_experiment_group_tool(
    project_id: str,
    group_id: str,
) -> dict[str, Any]:
    """Fetch one experiment group/cohort detail.

    A cohort is a **source-preserving grouped view** keyed by
    ``(agent_id + dataset_id)``. Rows remain individual source runs (join on
    ``experiment_run_id`` / ``configuration_run_id`` / ``experiment_id``, never
    on config hash). Grouping is NOT a merged analytics run.
    """
    try:
        pid = _require_identifier(project_id, field="project_id")
        gid = _require_identifier(group_id, field="group_id")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.get_experiment_group(gid, pid),
        what="experiment group",
    )


async def analytics_list_experiment_group_configuration_runs_tool(
    project_id: str,
    group_id: str,
    cursor: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """List configuration runs for one experiment group/cohort.

    A cohort is a **source-preserving grouped view** keyed by
    ``(agent_id + dataset_id)``. Rows remain individual source runs (join on
    ``experiment_run_id`` / ``configuration_run_id`` / ``experiment_id``, never
    on config hash). Grouping is NOT a merged analytics run.

    This returns the "one aggregated multi-run table": one row per
    configuration-run with ``configuration`` + ``measures`` + source ids.
    It returns one page of ``limit`` (1..100) rows; while ``has_more`` is true,
    pass ``next_cursor`` back unchanged as ``cursor``.
    """
    try:
        pid = _require_identifier(project_id, field="project_id")
        gid = _require_identifier(group_id, field="group_id")
        page_limit = _bounded_limit(limit, maximum=100)
        if cursor is not None and (not isinstance(cursor, str) or not cursor):
            raise _ToolInputError("cursor must be a non-empty string.")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.list_experiment_group_configuration_runs(
            gid, pid, cursor=cursor, limit=page_limit
        ),
        what="experiment group configuration runs",
    )


async def observability_search_traces_tool(
    project_id: str,
    start_time: str,
    end_time: str,
    page: int = 1,
    per_page: int = 50,
    status: str | None = None,
    environment: str | None = None,
    release: str | None = None,
    *,
    model: str | None = None,
    tags: list[str] | None = None,
    outcome_kind: str | None = None,
    has_outcome: bool | None = None,
) -> dict[str, Any]:
    """Search trace summaries through a bounded, content-free projection.

    ``model``/``tags``/``outcome_kind``/``has_outcome`` are validated against
    the reader's own vocabulary and bounds before the reader is called.
    """
    try:
        pid = _bounded_identifier(project_id, field="project_id")
        start, end = _bounded_time_window(start_time, end_time)
        page, per_page = _bounded_page(page, per_page)
        clean_status = _bounded_optional_text(status, field="status", maximum=32)
        if clean_status is not None and clean_status not in _TRACE_STATUS_FILTER_VALUES:
            raise _ToolInputError("status contains an unsupported trace status.")
        clean_environment = _bounded_optional_text(
            environment, field="environment", maximum=64
        )
        clean_release = _bounded_optional_text(release, field="release", maximum=128)
        if tags is not None and not isinstance(tags, list):
            raise _ToolInputError("tags must be a list of strings.")
        try:
            clean_model, clean_tags, clean_outcome_kind, _ = (
                _validate_observability_trace_filters(
                    model=model,
                    tags=tags,
                    outcome_kind=outcome_kind,
                    has_outcome=has_outcome,
                )
            )
        except ValueError as exc:
            raise _ToolInputError(str(exc)) from exc
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_observability_backend(
        lambda reader: reader.search_observability_traces(
            pid,
            start_time=start,
            end_time=end,
            page=page,
            per_page=per_page,
            status=clean_status,
            environment=clean_environment,
            release=clean_release,
            model=clean_model,
            tags=clean_tags or None,
            outcome_kind=clean_outcome_kind,
            has_outcome=has_outcome,
        ),
        what="observability trace search",
        projector=_project_observability_trace_search,
    )


async def observability_list_issues_tool(
    project_id: str,
    page: int = 1,
    per_page: int = 50,
    state: str | None = None,
    detector_family: str | None = None,
    severity: str | None = None,
) -> dict[str, Any]:
    """List durable recurring issues without raw trace content."""
    try:
        pid = _bounded_identifier(project_id, field="project_id")
        page, per_page = _bounded_page(page, per_page)
        clean_state = _bounded_optional_text(state, field="state", maximum=32)
        clean_detector = _bounded_optional_text(
            detector_family, field="detector_family", maximum=32
        )
        clean_severity = _bounded_optional_text(severity, field="severity", maximum=16)
        if clean_state not in {None, "open", "acknowledged", "resolved", "ignored"}:
            raise _ToolInputError("state contains an unsupported issue state.")
        if clean_detector not in {
            None,
            "explicit_error",
            "loop",
            "retry",
            "fallback",
            "dead_end",
        }:
            raise _ToolInputError(
                "detector_family contains an unsupported detector family."
            )
        if clean_severity not in {None, "info", "warning", "error", "critical"}:
            raise _ToolInputError("severity contains an unsupported severity.")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_observability_backend(
        lambda reader: reader.list_observability_issues(
            pid,
            page=page,
            per_page=per_page,
            state=clean_state,
            detector_family=clean_detector,
            severity=clean_severity,
        ),
        what="observability issues",
        projector=_project_observability_issue_list,
    )


async def observability_get_issue_tool(
    project_id: str,
    issue_id: str,
    occurrence_page: int = 1,
    occurrences_per_page: int = 50,
) -> dict[str, Any]:
    """Get one issue and bounded immutable occurrence evidence."""
    try:
        pid = _bounded_identifier(project_id, field="project_id")
        iid = _bounded_identifier(issue_id, field="issue_id")
        occurrence_page, occurrences_per_page = _bounded_page(
            occurrence_page, occurrences_per_page
        )
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_observability_backend(
        lambda reader: reader.get_observability_issue(
            pid,
            iid,
            occurrence_page=occurrence_page,
            occurrences_per_page=occurrences_per_page,
        ),
        what="observability issue",
        projector=_project_observability_issue_detail,
    )


async def observability_get_trace_slice_tool(
    project_id: str,
    trace_id: str,
    cursor: str | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    """Get a cursor-bounded content-free trace projection."""
    try:
        pid = _bounded_identifier(project_id, field="project_id")
        tid = _bounded_identifier(trace_id, field="trace_id")
        clean_cursor = _bounded_optional_text(cursor, field="cursor", maximum=512)
        limit = _bounded_limit(limit, maximum=500)
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_observability_backend(
        lambda reader: reader.get_observability_trace_slice(
            pid, tid, cursor=clean_cursor, limit=limit
        ),
        what="observability trace slice",
        projector=_project_observability_trace_slice,
    )


async def observability_get_tool_analysis_tool(
    project_id: str,
    start_time: str,
    end_time: str,
    limit: int = 50,
) -> dict[str, Any]:
    """Get bounded tool execution aggregates without correctness claims."""
    try:
        pid = _bounded_identifier(project_id, field="project_id")
        start, end = _bounded_time_window(start_time, end_time)
        limit = _bounded_limit(limit, maximum=100)
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_observability_backend(
        lambda reader: reader.get_observability_tool_analysis(
            pid, start_time=start, end_time=end, limit=limit
        ),
        what="observability tool analysis",
        projector=_project_observability_tool_analysis,
    )


async def observability_get_analysis_insights_tool(
    project_id: str,
    start_time: str,
    end_time: str,
    limit: int = 20,
) -> dict[str, Any]:
    """Get bounded content-free conformance facts and non-causal guidance."""
    try:
        pid = _bounded_identifier(project_id, field="project_id")
        start, end = _bounded_time_window(start_time, end_time)
        limit = _bounded_limit(limit, maximum=100)
    except _ToolInputError as exc:
        return _failure(str(exc))

    return await _call_observability_backend(
        lambda reader: reader.get_observability_analysis_insights(
            pid, start_time=start, end_time=end, limit=limit
        ),
        what="observability analysis insights",
        projector=lambda payload: _project_observability_analysis_insights(
            payload, for_mcp=True
        ),
    )


async def observability_compare_cohorts_tool(
    project_id: str,
    reference: dict[str, object],
    comparison: dict[str, object],
    metrics: list[str],
) -> dict[str, Any]:
    """Compare bounded reference and comparison cohorts using aggregate metrics."""
    try:
        pid = _bounded_identifier(project_id, field="project_id")
        clean_reference = _bounded_cohort(reference, field="reference")
        clean_comparison = _bounded_cohort(comparison, field="comparison")
        clean_metrics = _bounded_identifier_list(metrics, field="metrics", maximum=8)
        if not clean_metrics:
            raise _ToolInputError("metrics must contain at least one value.")
        unsupported = sorted(set(clean_metrics).difference(_OBSERVABILITY_METRICS))
        if unsupported:
            raise _ToolInputError(
                "metrics contains unsupported value(s): " + ", ".join(unsupported)
            )
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_observability_backend(
        lambda reader: reader.compare_observability_cohorts(
            pid,
            reference=clean_reference,
            comparison=clean_comparison,
            metrics=clean_metrics,
        ),
        what="observability cohort comparison",
        projector=_project_observability_cohort_comparison,
    )


async def observability_get_related_changes_tool(
    project_id: str,
    trace_id: str,
) -> dict[str, Any]:
    """Get content-free lineage links related to a trace, without causal claims."""
    try:
        pid = _bounded_identifier(project_id, field="project_id")
        tid = _bounded_identifier(trace_id, field="trace_id")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_observability_backend(
        lambda reader: reader.get_observability_related_changes(pid, tid),
        what="observability related changes",
        projector=_project_observability_lineage,
    )


def _evidence_count(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return 0
    return max(0, int(value))


def _guidance_analysis_completeness(
    analysis: dict[str, Any],
    hypotheses: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
) -> None:
    analysis_status = analysis.get("analysis_status")
    if analysis_status == "completed":
        return
    hypotheses.append(
        {
            "category": "analysis_completeness",
            "assessment": "unverified",
            "statement": "Trace derivation is incomplete; structural conclusions may be missing.",
            "evidence": {
                "analysis_status": analysis_status,
                "failure_code": analysis.get("failure_code"),
            },
        }
    )
    recommendations.append(
        {
            "action": "restore_trace_derivation",
            "rationale": "Complete structural evidence is required before attributing a failure.",
            "verification": "Re-run this brief after analysis_status becomes completed.",
        }
    )


def _guidance_tool_reliability(
    analysis: dict[str, Any],
    hypotheses: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
) -> None:
    tool_summaries = analysis.get("tool_summaries")
    if not isinstance(tool_summaries, list):
        return
    for summary in tool_summaries[:20]:
        if not isinstance(summary, dict):
            continue
        failures = _evidence_count(summary.get("failure_count"))
        retries = _evidence_count(summary.get("retry_count"))
        fallbacks = _evidence_count(summary.get("fallback_count"))
        if failures + retries + fallbacks == 0:
            continue
        tool_id = summary.get("normalized_tool_id")
        hypotheses.append(
            {
                "category": "tool_execution_reliability",
                "assessment": "unverified",
                "statement": "A tool execution pattern may contribute to this trace's failure or recovery path.",
                "evidence": {
                    "normalized_tool_id": tool_id,
                    "attempt_count": _evidence_count(summary.get("attempt_count")),
                    "failure_count": failures,
                    "retry_count": retries,
                    "fallback_count": fallbacks,
                },
            }
        )
        recommendations.append(
            {
                "action": "test_tool_contract_change",
                "target_id": tool_id,
                "rationale": "The trace contains measured tool failures, retries, or fallbacks.",
                "verification": "Compare error_rate, retry_rate, fallback_rate, latency_ms, and cost_usd before and after the change.",
            }
        )


def _guidance_loops_and_issues(
    analysis: dict[str, Any],
    hypotheses: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
) -> None:
    repeat_groups = analysis.get("repeat_groups")
    if isinstance(repeat_groups, list) and repeat_groups:
        hypotheses.append(
            {
                "category": "loop_control",
                "assessment": "unverified",
                "statement": "Repeated structural subsequences may indicate ineffective retry or planning control.",
                "evidence": {
                    "repeat_group_ids": [
                        group.get("id")
                        for group in repeat_groups[:20]
                        if isinstance(group, dict)
                    ]
                },
            }
        )
        recommendations.append(
            {
                "action": "test_loop_guard",
                "rationale": "The trace contains server-derived repeated subsequences.",
                "verification": "Compare retry_rate, latency_ms, cost_usd, and quality_score on matched cohorts.",
            }
        )

    issue_ids = analysis.get("issue_ids")
    if isinstance(issue_ids, list) and issue_ids:
        recommendations.append(
            {
                "action": "inspect_recurring_issues",
                "target_ids": issue_ids[:20],
                "rationale": "Durable issue occurrences connect this trace to repeated behavior.",
                "verification": "Use observability_get_issue for immutable occurrence evidence before changing code.",
            }
        )


def _guidance_change_attribution(
    evidence: dict[str, Any], hypotheses: list[dict[str, Any]]
) -> None:
    lineage = evidence.get("related_changes")
    links = lineage.get("links") if isinstance(lineage, dict) else None
    if not (isinstance(links, list) and links):
        return
    hypotheses.append(
        {
            "category": "change_attribution",
            "assessment": "unverified",
            "statement": "Linked releases, prompts, configurations, or toolsets are candidate variables, not established causes.",
            "evidence": {
                "candidate_changes": [
                    {
                        key: link.get(key)
                        for key in (
                            "resource_type",
                            "resource_id",
                            "resource_version",
                        )
                    }
                    for link in links[:20]
                    if isinstance(link, dict)
                ]
            },
        }
    )


def _aggregate_recommendation_entry(
    recommendation: object,
) -> dict[str, Any] | None:
    """Wire entry for a recognised aggregate recommendation, else None."""
    if not isinstance(recommendation, dict):
        return None
    category = recommendation.get("category")
    if not isinstance(category, str):
        return None
    rationale = _AGGREGATE_RECOMMENDATION_RATIONALES.get(category)
    if rationale is None:
        return None
    return {
        "action": "evaluate_aggregate_recommendation",
        "target_id": recommendation.get("id"),
        "category": category,
        "priority": recommendation.get("priority"),
        "confidence": recommendation.get("confidence"),
        "subject": recommendation.get("subject"),
        "rationale": rationale,
        "evidence": recommendation.get("evidence"),
        "verification": recommendation.get("measurement"),
        "caveat": "Observed association only; validate with a bounded before/after cohort before accepting a change.",
    }


def _guidance_aggregate_insights(
    evidence: dict[str, Any],
    hypotheses: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
) -> None:
    aggregate_insights = evidence.get("analysis_insights")
    if not isinstance(aggregate_insights, dict):
        return
    conformance = aggregate_insights.get("conformance")
    if isinstance(conformance, dict) and _evidence_count(
        conformance.get("alternate_trace_count")
    ):
        hypotheses.append(
            {
                "category": "structural_conformance",
                "assessment": "descriptive_non_causal",
                "statement": "Alternate structures differ from the dominant observed variant; the baseline is descriptive, not an intended-workflow assertion.",
                "evidence": {
                    key: conformance.get(key)
                    for key in (
                        "baseline_type",
                        "baseline_variant_id",
                        "sampled_trace_count",
                        "conformance_rate",
                        "alternate_trace_count",
                        "alternate_rate",
                        "alternate_variant_count",
                        "sample_truncated",
                    )
                },
            }
        )
    aggregate_recommendations = aggregate_insights.get("recommendations")
    if not isinstance(aggregate_recommendations, list):
        return
    for recommendation in aggregate_recommendations[:20]:
        entry = _aggregate_recommendation_entry(recommendation)
        if entry is not None:
            recommendations.append(entry)


def _guidance_cohort_and_instrumentation(
    evidence: dict[str, Any], recommendations: list[dict[str, Any]]
) -> None:
    cohort = evidence.get("cohort_comparison")
    if isinstance(cohort, dict):
        recommendations.append(
            {
                "action": "review_measured_cohort_deltas",
                "rationale": "A bounded before/after comparison is included in this brief.",
                "verification": "Accept a change only when selected quality/reliability metrics improve without violating cost or latency constraints.",
            }
        )

    projection = evidence.get("trace_slice")
    projection_items = projection.get("items") if isinstance(projection, dict) else None
    if not projection_items:
        recommendations.append(
            {
                "action": "improve_trace_instrumentation",
                "rationale": "No content-free observation projection was available for this trace.",
                "verification": "Emit typed observations with terminal status and stable tool_name, then rebuild the brief.",
            }
        )


def _change_brief_guidance(
    evidence: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build bounded, deterministic guidance from already-projected facts."""
    hypotheses: list[dict[str, Any]] = []
    recommendations: list[dict[str, Any]] = []

    analysis = evidence.get("trace_analysis")
    if not isinstance(analysis, dict):
        analysis = {}

    _guidance_analysis_completeness(analysis, hypotheses, recommendations)
    _guidance_tool_reliability(analysis, hypotheses, recommendations)
    _guidance_loops_and_issues(analysis, hypotheses, recommendations)
    _guidance_change_attribution(evidence, hypotheses)
    _guidance_aggregate_insights(evidence, hypotheses, recommendations)
    _guidance_cohort_and_instrumentation(evidence, recommendations)

    if not hypotheses:
        hypotheses.append(
            {
                "category": "insufficient_evidence",
                "assessment": "unverified",
                "statement": "The available content-free evidence does not identify a concrete failure mechanism.",
                "evidence": {},
            }
        )
    return hypotheses[:25], recommendations[:25]


def _validate_change_brief_inputs(
    project_id: str,
    trace_id: str,
    start_time: str,
    end_time: str,
    reference: dict[str, object] | None,
    comparison: dict[str, object] | None,
    metrics: list[str] | None,
    trace_limit: int,
    tool_limit: int,
    insights_limit: int,
) -> tuple[Any, ...]:
    pid = _bounded_identifier(project_id, field="project_id")
    tid = _bounded_identifier(trace_id, field="trace_id")
    start, end = _bounded_time_window(start_time, end_time)
    trace_limit = _bounded_limit(trace_limit, maximum=500)
    tool_limit = _bounded_limit(tool_limit, maximum=100)
    insights_limit = _bounded_limit(insights_limit, maximum=100)
    if (reference is None) != (comparison is None):
        raise _ToolInputError(
            "reference and comparison must either both be provided or both be omitted."
        )
    clean_reference = (
        _bounded_cohort(reference, field="reference") if reference is not None else None
    )
    clean_comparison = (
        _bounded_cohort(comparison, field="comparison")
        if comparison is not None
        else None
    )
    clean_metrics = _bounded_identifier_list(metrics or [], field="metrics", maximum=8)
    if clean_reference is not None and not clean_metrics:
        clean_metrics = [
            "error_rate",
            "retry_rate",
            "fallback_rate",
            "latency_ms",
            "cost_usd",
        ]
    unsupported = sorted(set(clean_metrics).difference(_OBSERVABILITY_METRICS))
    if unsupported:
        raise _ToolInputError(
            "metrics contains unsupported value(s): " + ", ".join(unsupported)
        )
    if clean_reference is None and clean_metrics:
        raise _ToolInputError("metrics require both reference and comparison cohorts.")
    return (
        pid,
        tid,
        start,
        end,
        trace_limit,
        tool_limit,
        insights_limit,
        clean_reference,
        clean_comparison,
        clean_metrics,
    )


async def observability_build_change_brief_tool(
    project_id: str,
    trace_id: str,
    start_time: str,
    end_time: str,
    reference: dict[str, object] | None = None,
    comparison: dict[str, object] | None = None,
    metrics: list[str] | None = None,
    trace_limit: int = 200,
    tool_limit: int = 50,
    insights_limit: int = 20,
) -> dict[str, Any]:
    """Compose a privacy-bounded, explicitly non-causal change brief."""
    try:
        (
            pid,
            tid,
            start,
            end,
            trace_limit,
            tool_limit,
            insights_limit,
            clean_reference,
            clean_comparison,
            clean_metrics,
        ) = _validate_change_brief_inputs(
            project_id,
            trace_id,
            start_time,
            end_time,
            reference,
            comparison,
            metrics,
            trace_limit,
            tool_limit,
            insights_limit,
        )
    except _ToolInputError as exc:
        return _failure(str(exc))

    async def _read_evidence(reader: Any) -> dict[str, Any]:
        evidence = {
            "trace_analysis": _project_observability_trace_analysis(
                await reader.get_observability_trace_analysis(pid, tid)
            ),
            "trace_slice": _project_observability_trace_slice(
                await reader.get_observability_trace_slice(
                    pid, tid, cursor=None, limit=trace_limit
                )
            ),
            "related_changes": _project_observability_lineage(
                await reader.get_observability_related_changes(pid, tid)
            ),
            "tool_analysis": _project_observability_tool_analysis(
                await reader.get_observability_tool_analysis(
                    pid, start_time=start, end_time=end, limit=tool_limit
                )
            ),
            "analysis_insights": _project_observability_analysis_insights(
                await reader.get_observability_analysis_insights(
                    pid, start_time=start, end_time=end, limit=insights_limit
                ),
                for_mcp=True,
            ),
        }
        if clean_reference is not None and clean_comparison is not None:
            evidence["cohort_comparison"] = _project_observability_cohort_comparison(
                await reader.compare_observability_cohorts(
                    pid,
                    reference=clean_reference,
                    comparison=clean_comparison,
                    metrics=clean_metrics,
                )
            )
        return evidence

    result = await _call_backend(_read_evidence, what="observability change evidence")
    if result.get("ok") is not True:
        return result
    raw_evidence = result.get("observability_change_evidence")
    if not isinstance(raw_evidence, dict):
        return _failure(
            "The backend returned malformed observability change evidence.",
            code="malformed_response",
        )
    evidence: dict[str, Any] = {
        key: raw_evidence[key]
        for key in (
            "trace_analysis",
            "trace_slice",
            "related_changes",
            "tool_analysis",
            "cohort_comparison",
        )
        if key in raw_evidence
    }
    if "analysis_insights" in raw_evidence:
        evidence["analysis_insights"] = raw_evidence["analysis_insights"]
    hypotheses, recommendations = _change_brief_guidance(evidence)
    return {
        "ok": True,
        "observability_change_brief": {
            "project_id": pid,
            "trace_id": tid,
            "assessment": "evidence_only_non_causal",
            "evidence": evidence,
            "hypotheses": hypotheses,
            "recommendations": recommendations,
        },
    }


# === Director v0 (advisory-only) tools ===
#
# Thin pass-throughs to the three advisory Director endpoints
# (BackendAnalyticsClient.director_start / director_turn / director_state).
# Advisory only -- these tools never authorize spend, promotion, or change.
#
# No free-text parameter anywhere. director_turn accepts only session
# identity, the closed `intent` enum, and the typed `report` block.


async def director_start_tool(
    project_id: str,
    workflow_kind: str = "optimization_run_advisory",
    run_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Open an advisory Director session for a project (v0, advisory only)."""
    try:
        pid = _require_identifier(project_id, field="project_id")
        kind = _validate_workflow_kind(workflow_kind)
        cleaned_run_ids = _validate_director_run_ids(run_ids)
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.director_start(
            pid, workflow_kind=kind, run_ids=cleaned_run_ids
        ),
        what="director session",
    )


async def director_turn_tool(
    session_id: str,
    session_revision: int,
    intent: str = "ask_next_step",
    report: dict[str, Any] | None = None,
    client_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Advance an advisory Director session by one turn (v0, advisory only).

    A ``409 stale_revision`` (or other turn conflict) is returned as a
    structured ``ok=False`` result carrying the backend's error code -- and,
    for ``stale_revision``, the ``current_revision`` to re-read state with --
    rather than as a generic failure.

    ``client_report`` carries ``{validity_checks: [{check, status,
    confidence_label?}]}``, the outcome of local validity checks. Every
    element is validated against closed enums; there is no free-text field on
    this object.
    """
    try:
        sid = _bounded_identifier(session_id, field="session_id")
        clean_intent = _validate_director_intent(intent)
        clean_report = _validate_director_report(report)
        clean_client_report = _validate_director_client_report(client_report)
        if (
            not isinstance(session_revision, int)
            or isinstance(session_revision, bool)
            or session_revision < 1
        ):
            raise _ToolInputError("session_revision must be an integer of at least 1.")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.director_turn(
            sid,
            session_revision,
            intent=clean_intent,
            report=clean_report,
            client_report=clean_client_report,
        ),
        what="director turn",
    )


async def director_state_tool(session_id: str) -> dict[str, Any]:
    """Fetch the current state of an advisory Director session (read-only)."""
    try:
        sid = _bounded_identifier(session_id, field="session_id")
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _call_backend(
        lambda reader: reader.director_state(sid), what="director state"
    )


# === Agent decision (host-prompt) tools ===
#
# The backend issues a CLOSED question about an agent ("Prepare the baseline evaluation for
# this agent now?"); the customer's coding agent shows it to the human in the host's own
# question UI and posts back exactly the human's choice. Inputs are ids and closed enums only;
# results are the backend's closed fields unchanged. A YES means "prepare / preflight the
# baseline" -- it never authorises spend.

_AGENT_ID_MAX = 255
# Project ids are opaque server-issued references; the same safe-identifier style as the other
# tools' ids, and nothing that could break out of a header or a URL query.
_PROJECT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


def _validate_agent_id(value: str | None) -> str:
    # The agent id is the customer's own id (the backend accepts any 1-255 character value),
    # so it is not narrowed to a character class here; it is sent URL-encoded as a single
    # path segment and never echoed.
    if (
        not isinstance(value, str)
        or value != value.strip()
        or value in {".", ".."}
        or not value
        or len(value) > _AGENT_ID_MAX
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise _ToolInputError("agent_id is not a valid agent identifier.")
    return value


def _validate_optional_project_id(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or _PROJECT_ID_PATTERN.fullmatch(value) is None:
        raise _ToolInputError("project_id is not a valid project identifier.")
    return value


def _resolve_decision_project_id(value: str | None) -> str:
    """Project of a decision call: the argument or the project env var; required.

    The decision routes carry the project in the path, so a missing project fails closed
    here, before any request is made.
    """
    from traigent.config.project import read_optional_project_env

    pid = _validate_optional_project_id(value)
    if pid is None:
        pid = _validate_optional_project_id(read_optional_project_env())
    if pid is None:
        raise _ToolInputError(
            "project_id is required (argument or TRAIGENT_PROJECT_ID)."
        )
    return pid


def _agent_decision_error_mapper(exc: BaseException, backend_url: str | None) -> Any:
    """Map a backend error to a closed failure; never falls back to a message-echoing path.

    A body matching the contract's closed error shape surfaces its ``reason``. Anything else
    -- whatever the status -- becomes a fixed failure that carries no backend text.
    """
    response = getattr(exc, "response", None)
    raw_status = getattr(response, "status_code", None)
    status = raw_status if isinstance(raw_status, int) else None
    payload = _response_payload(response)
    error = payload.get("error") if isinstance(payload, dict) else None
    if (
        not isinstance(payload, dict)
        or set(payload) != {"error"}
        or not isinstance(error, dict)
        or error.get("reason") not in AGENT_DECISION_ERROR_REASONS
    ):
        if status in (401, 403):
            # Both outcomes carry fixed text only (no backend text on either path).
            return _http_status_failure(
                exc, what=_AGENT_DECISION, backend_url=backend_url
            )
        if status is None or status >= 500:
            return _failure(
                "Could not retrieve agent decision from the backend.",
                code="backend_unavailable",
                http_status=status,
                backend_url=backend_url,
            )
        return _failure(
            "The backend refused the agent decision request.",
            code="request_rejected",
            http_status=status,
            backend_url=backend_url,
        )
    reason = str(error["reason"])
    result = _failure(
        f"The backend refused the agent decision request ({reason}).",
        code=reason,
        http_status=status,
        backend_url=backend_url,
    )
    result["reason"] = reason
    retry_after = error.get("retry_after_seconds")
    if isinstance(retry_after, int) and not isinstance(retry_after, bool):
        result["retry_after_seconds"] = max(0, min(86400, retry_after))
    return result


def _agent_url(agent_id: str, project_id: str | None) -> str | None:
    if project_id is None:
        return None
    from traigent.cloud.sync_manager import build_agent_url
    from traigent.config.backend_config import BackendConfig

    try:
        url: str = build_agent_url(
            BackendConfig.get_cloud_web_url(), agent_id, project_id=project_id
        )
        return url
    except Exception as exc:  # noqa: BLE001 - a link is optional
        logger.debug("Agent portal link construction failed (%s)", type(exc).__name__)
        return None


async def _agent_decision_read(
    coro_factory: Any, *, agent_id: str, project_id: str | None
) -> dict[str, Any]:
    result = await _call_backend(
        coro_factory,
        what=_AGENT_DECISION,
        http_error_mapper=_agent_decision_error_mapper,
    )
    if result.get("ok") is True:
        url = _agent_url(agent_id, project_id)
        if url is not None:
            result["agent_url"] = url
    return result


async def agent_decision_ensure_tool(
    agent_id: str, project_id: str | None = None
) -> dict[str, Any]:
    """Ask whether Traigent has a question for the human about this agent.

    Returns ``{"decision": null}`` when none applies now, or the OPEN decision with its closed
    ``prompt`` (question and options). Show that question and exactly those options to the
    human, then post their choice with ``agent_decision_answer``.
    """
    try:
        aid = _validate_agent_id(agent_id)
        pid = _resolve_decision_project_id(project_id)
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _agent_decision_read(
        lambda reader: reader.agent_decision_ensure(aid, project_id=pid),
        agent_id=aid,
        project_id=pid,
    )


async def agent_decision_latest_tool(
    agent_id: str, project_id: str | None = None
) -> dict[str, Any]:
    """Read the latest decision for this agent in any status (read-only).

    After a YES, ``execution_ref`` and ``next_action`` say what to do next.
    """
    try:
        aid = _validate_agent_id(agent_id)
        pid = _resolve_decision_project_id(project_id)
    except _ToolInputError as exc:
        return _failure(str(exc))
    return await _agent_decision_read(
        lambda reader: reader.agent_decision_latest(aid, project_id=pid),
        agent_id=aid,
        project_id=pid,
    )


async def agent_decision_answer_tool(
    agent_id: str,
    decision_id: str,
    answer: str,
    options_version: str,
    policy_version: str,
    basis_digest: str,
    retry_nonce: str | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Post the human's closed answer to a decision.

    ``agent_id`` is the agent the decision belongs to (it is part of the route).
    ``answer`` must be exactly the option the human chose. ``options_version``,
    ``policy_version`` and ``basis_digest`` are echoed from the decision. ``retry_nonce`` is
    generated when omitted and returned, so a retry of the same attempt can reuse it.
    """
    nonce = retry_nonce
    try:
        aid = _validate_agent_id(agent_id)
        did = _require_identifier(decision_id, field="decision_id")
        if AGENT_DECISION_ID_RE.fullmatch(did) is None:
            raise _ToolInputError("decision_id is not a valid decision id.")
        if answer not in AGENT_DECISION_ANSWERS:
            raise _ToolInputError(
                f"answer must be one of: {', '.join(AGENT_DECISION_ANSWERS)}."
            )
        if options_version not in AGENT_DECISION_OPTIONS_VERSIONS:
            raise _ToolInputError("options_version is not a supported version.")
        if policy_version not in AGENT_DECISION_POLICY_VERSIONS:
            raise _ToolInputError("policy_version is not a supported version.")
        if (
            not isinstance(basis_digest, str)
            or AGENT_DECISION_DIGEST_RE.fullmatch(basis_digest) is None
        ):
            raise _ToolInputError("basis_digest is not a valid digest.")
        if nonce is None:
            nonce = f"rn_{uuid.uuid4().hex}"
        elif (
            not isinstance(nonce, str)
            or AGENT_DECISION_NONCE_RE.fullmatch(nonce) is None
        ):
            raise _ToolInputError("retry_nonce is not a valid retry nonce.")
        pid = _resolve_decision_project_id(project_id)
    except _ToolInputError as exc:
        return _failure(str(exc))
    final_nonce = nonce
    result = await _call_backend(
        lambda reader: reader.agent_decision_answer(
            aid,
            did,
            answer=answer,
            options_version=options_version,
            policy_version=policy_version,
            basis_digest=basis_digest,
            retry_nonce=final_nonce,
            project_id=pid,
        ),
        what=_AGENT_DECISION,
        http_error_mapper=_agent_decision_error_mapper,
    )
    result["retry_nonce"] = final_nonce
    return result
