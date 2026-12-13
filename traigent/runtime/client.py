"""Thin synchronous client for the production-requirement routes.

Auth is the SDK's usual ``X-API-Key``; redirects are refused (``requests``
would forward the key to the new host).  Every failure is mapped to a closed
code: response bodies are never included in a message.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote, urlparse

from traigent.cloud.url_security import is_plain_http_origin_parts
from traigent.config.backend_config import BackendConfig
from traigent.runtime.model import (
    E_BACKEND,  # no-echo-ok: closed code and fixed argument name
)
from traigent.runtime.model import (
    E_BAD_BODY,
    E_BAD_REFERENCE,
    E_EGRESS,
    E_INVALID,
    E_NO_CREDENTIALS,
    RuntimeRequirementError,
)
from traigent.utils import optimization_only_egress as oo_egress

API_PREFIX = "/api/v1beta/projects"
#: Project-level agent satellites (production breaches, next step) live on the stable mount.
AGENT_API_PREFIX = "/api/v1/projects"
_TIMEOUT = (5.0, 30.0)
_CODE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
# Shapes of the issued references on the specification routes. A value of any other
# shape is refused before a request is built, and the refusal names only the argument.
_AGENT_REF_RE = re.compile(r"agentref_[0-9a-f]{32}")
_CONFIGURATION_RUN_REF_RE = re.compile(
    r"(?:configuration_run_[0-9a-f]{32}|trial_[0-9a-f]{16})"
)
_REQUIREMENT_ID_RE = re.compile(r"req_[0-9a-f]{32}")
# An issued cursor is a url-safe base64 body (padding allowed), a dot and a lowercase hex
# signature; the server bounds the whole token at 4096 bytes.
_CURSOR_RE = re.compile(r"[A-Za-z0-9_=-]{1,3900}\.[0-9a-f]{32,128}")
_REQUIREMENT_STATUSES = frozenset({"confirmed", "retired"})
#: Codes the backend is known to emit on these routes; anything else is ``backend_error``.
KNOWN_CODES = frozenset(
    {
        "production_requirements_disabled",
        "production_requirements_unavailable_in_shared_tenant",
        "authentication_required",
        "authorization_denied",
        "not_found",
        "invalid_requirement",
        "agent_not_found",
        "requirement_exists",
        "requirement_retired",
        "requirement_not_found",
        "requirement_weaker_than_floor",
        "closure_unreachable",
        "evaluation_schedule_mismatch",
        "tenant_not_registered",
        "revision_conflict",
        "tvl_import_too_large",
        "tvl_contract_unsupported_version",
        "tvl_contract_invalid",
        "tvl_contract_inconsistent",
        "tvl_environment_binding_invalid",
        "runtime_unsupported_capability",
        "response_action_unsupported",
    }
)

#: Release-style refusals the specification routes also answer (400 and 500). 401 and 403
#: keep the shared ``authentication_required`` and ``authorization_denied`` mapping.
_SPECIFICATION_REFUSAL_CODES = frozenset({"invalid_request", "internal_error"})
E_PAYLOAD_TOO_LARGE = "payload_too_large"

#: Error codes of the specification routes, as the contract lists them. Only the
#: specification methods surface these; every other method keeps ``KNOWN_CODES``.
SPECIFICATION_ERROR_CODES = frozenset(
    {
        "content_missing",
        "dangling_local_ref",
        "document_digest_mismatch",
        "duplicate_local_ref",
        "rate_limited",
        "realization_binding_invalid",
        "realization_binding_missing",
        "specification_conflict",
        "specification_conflict_no_head",
        "specification_not_found",
        "specification_unavailable",
        "verdict_body_invalid",
        "verdict_duplicate_requirement",
        "verdict_evidence_form_mismatch",
        "verdict_monitors_incomplete",
        "verdict_without_binding",
        "verdicts_conflict",
    }
)


def _validated_origin(raw: str) -> str:
    """Return ``raw`` without a trailing slash, or raise a closed error.

    Structural check only (http(s), a host, no userinfo/params/query/fragment,
    no whitespace or control characters); the URL is never echoed.
    """
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise RuntimeRequirementError(E_INVALID, "backend_url")
    try:
        parsed = urlparse(raw)
        ok = is_plain_http_origin_parts(parsed) and bool(parsed.hostname)
    except ValueError:
        ok = False
    if not ok:
        raise RuntimeRequirementError(E_INVALID, "backend_url")
    return str(raw).rstrip("/")


def _closed_code(
    status: int, body: Any, extra_codes: frozenset[str] = frozenset()
) -> str:
    if isinstance(body, dict):
        code = body.get("error_code")
        if (
            isinstance(code, str)
            and _CODE_RE.fullmatch(code)
            and (code in KNOWN_CODES or code in extra_codes)
        ):
            return code
    if status == 401:
        return "authentication_required"
    if status == 403:
        return "authorization_denied"
    return E_BACKEND


def _rows_only(items: list[Any]) -> list[dict[str, Any]]:
    """Every item must be an object: one malformed item fails the whole response closed."""
    if not all(isinstance(i, dict) for i in items):
        raise RuntimeRequirementError(E_BACKEND, "response")
    return items


def _require_shape(value: Any, pattern: re.Pattern[str], name: str) -> str:
    """Return ``value`` when it is a string of the issued shape; else a closed error.

    The error carries the argument name only, never the value.
    """
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise RuntimeRequirementError(  # no-echo-ok: closed code and fixed argument name
            E_BAD_REFERENCE, name
        )
    return value


_BODY_VALIDATORS: dict[str, Any] = {}


def _require_closed_body(body: Any, kind: str) -> dict[str, Any]:
    """Return ``body`` when it fits the closed request shape of ``kind``; else a closed error.

    Runs before any transport and whatever the egress policy is. Only the verdict of the
    check is used; the error names the argument and never a key or a value.
    """
    from jsonschema import Draft7Validator

    from traigent.runtime import _specification_request_shapes as shapes

    validator = _BODY_VALIDATORS.get(kind)
    if validator is None:
        shape = (
            shapes.SYNC_REQUEST_SHAPE
            if kind == "sync"
            else shapes.VERDICTS_REQUEST_SHAPE
        )
        validator = _BODY_VALIDATORS[kind] = Draft7Validator(shape)
    if not isinstance(body, dict) or not validator.is_valid(body):
        raise RuntimeRequirementError(  # no-echo-ok: closed code and fixed argument name
            E_BAD_BODY, "body"
        )
    return body


def _page_params(
    limit: int | None, cursor: str | None, extra: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    params: dict[str, Any] = dict(extra or {})
    if limit is not None:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 100
        ):
            raise RuntimeRequirementError(  # no-echo-ok: closed code and fixed argument name
                E_BAD_REFERENCE, "limit"
            )
        params["limit"] = limit
    if cursor is not None:
        params["cursor"] = _require_shape(cursor, _CURSOR_RE, "cursor")
    return params or None


class RuntimeClient:
    """Project-scoped calls used by ``apply``, ``watch`` and ``respond``."""

    def __init__(
        self,
        project_id: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.project_id = project_id
        self._origin = _validated_origin(base_url or BackendConfig.get_backend_url())
        self._api_key = api_key or BackendConfig.get_api_key()

    def _url(self, suffix: str) -> str:
        return f"{self._origin}{API_PREFIX}/{quote(self.project_id, safe='')}{suffix}"

    def _agent_url(self, agent_ref: str, suffix: str) -> str:
        project = quote(self.project_id, safe="")
        agent = quote(agent_ref, safe="/")
        return f"{self._origin}{AGENT_API_PREFIX}/{project}/agents/{agent}{suffix}"

    def _specification_url(self, agent_ref: str, suffix: str = "") -> str:
        _require_shape(agent_ref, _AGENT_REF_RE, "agent_ref")
        return self._agent_url(agent_ref, f"/specification{suffix}")

    def request(
        self, method: str, suffix: str, body: dict[str, Any] | None = None
    ) -> tuple[int, Any]:
        """Return ``(status, parsed JSON or None)``; transport failures are closed errors."""
        status, parsed, _headers = self.send(method, self._url(suffix), body)
        return status, parsed

    def send(
        self,
        method: str,
        url: str,
        body: dict[str, Any] | None = None,
        *,
        params: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, Any, dict[str, str]]:
        """One request to an absolute ``url``: ``(status, parsed JSON or None, headers)``.

        Shared by the project-scoped routes above and the reactive routes
        (``traigent.runtime.hosted``), so egress, credentials and redirect refusal
        are decided in one place.
        """
        from traigent.cloud.client import cloud_backend_egress_disabled

        if cloud_backend_egress_disabled():
            raise RuntimeRequirementError(E_EGRESS)
        if not self._api_key:
            raise RuntimeRequirementError(E_NO_CREDENTIALS)
        try:
            oo_egress.assert_closed_body(
                body,
                "production_requirements_request",
                explicit=oo_egress.policy_from_headers(
                    self._origin, {"X-API-Key": self._api_key}
                ),
            )
        except oo_egress.OptimizationOnlyRefusal:
            raise RuntimeRequirementError(E_EGRESS) from None
        import requests

        from traigent.cloud.user_agent import get_sdk_user_agent
        from traigent.labels.transport_gate import (
            freeze_json_body,
            observe_requests_response,
            preflight_requests,
        )

        headers = {
            "X-API-Key": self._api_key,
            "Accept": "application/json",
            "User-Agent": get_sdk_user_agent(),
        }
        if extra_headers:
            headers.update(extra_headers)
        kwargs: dict[str, Any] = {}
        if body is not None:
            kwargs["json"] = freeze_json_body(body)
        if params:
            kwargs["params"] = params
        try:
            preflight_requests(method, url, **kwargs)
            response = requests.request(
                method,
                url,
                headers=headers,
                timeout=_TIMEOUT,
                allow_redirects=False,
                **kwargs,
            )
            observe_requests_response(response)
        except RuntimeRequirementError:
            raise
        except Exception:  # noqa: BLE001 - never surface transport text
            raise RuntimeRequirementError(E_BACKEND, "transport") from None
        try:
            parsed = response.json()
        except ValueError:
            parsed = None
        kept = {
            k.lower(): str(v)
            for k, v in response.headers.items()
            if k.lower() == "retry-after"
        }
        return response.status_code, parsed, kept

    @property
    def origin(self) -> str:
        """The backend origin (no path), for routes outside the project prefix."""
        return self._origin

    def _expect(
        self,
        status: int,
        body: Any,
        ok: tuple[int, ...],
        extra_codes: frozenset[str] = frozenset(),
    ) -> Any:
        if status in ok:
            if not isinstance(body, dict):
                raise RuntimeRequirementError(E_BACKEND, "response")
            return body
        raise RuntimeRequirementError(
            _closed_code(status, body, extra_codes)
        )  # no-echo-ok: closed code from a fixed set, never body text

    def _expect_specification(self, status: int, body: Any, ok: tuple[int, ...]) -> Any:
        if status == 413:
            raise RuntimeRequirementError(
                E_PAYLOAD_TOO_LARGE
            )  # no-echo-ok: closed code, never body text
        return self._expect(
            status, body, ok, SPECIFICATION_ERROR_CODES | _SPECIFICATION_REFUSAL_CODES
        )

    # -- routes -----------------------------------------------------------------
    def create_requirement(
        self, body: dict[str, Any]
    ) -> tuple[int, dict[str, Any] | None]:
        """``POST /production-requirements``; 409 is returned, not raised."""
        status, parsed = self.request("POST", "/production-requirements", body)
        if status == 409 and _closed_code(status, parsed) == "requirement_exists":
            return status, None
        return status, self._expect(status, parsed, (200, 201))

    def import_tvl(self, body: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        """``POST /production-requirements/tvl-import``: 201 created, 200 identical, 409."""
        status, parsed = self.request(
            "POST", "/production-requirements/tvl-import", body
        )
        if status == 409 and _closed_code(status, parsed) == "requirement_exists":
            return status, None
        return status, self._expect(status, parsed, (200, 201))

    def list_requirements(self) -> list[dict[str, Any]]:
        status, parsed = self.request("GET", "/production-requirements")
        items = self._expect(status, parsed, (200,)).get("items")
        if not isinstance(items, list):
            raise RuntimeRequirementError(E_BACKEND, "response")
        return _rows_only(items)

    def list_breaches(self, agent_id: str) -> tuple[list[dict[str, Any]], bool | None]:
        """Breach rows plus ``has_more`` (``None`` when the backend does not report it)."""
        status, parsed, _headers = self.send(
            "GET", self._agent_url(agent_id, "/production-breaches")
        )
        body = self._expect(status, parsed, (200,))
        items = body.get("items")
        if not isinstance(items, list):
            raise RuntimeRequirementError(E_BACKEND, "response")
        has_more = body.get("has_more")
        return _rows_only(items), (has_more if isinstance(has_more, bool) else None)

    def get_next_step(self, agent_id: str) -> dict[str, Any]:
        status, parsed, _headers = self.send(
            "GET", self._agent_url(agent_id, "/next-step")
        )
        step: dict[str, Any] = self._expect(status, parsed, (200,))
        return step

    # -- specification routes ---------------------------------------------------
    def specification_sync(
        self, agent_ref: str, body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        """``PUT .../specification``: 201 new revision stored, 200 identical to the head."""
        url = self._specification_url(agent_ref)
        status, parsed, _headers = self.send(
            "PUT", url, _require_closed_body(body, "sync")
        )
        return status, self._expect_specification(status, parsed, (200, 201))

    def specification_get(self, agent_ref: str) -> dict[str, Any]:
        """``GET .../specification``: the head revision."""
        status, parsed, _headers = self.send("GET", self._specification_url(agent_ref))
        body_out: dict[str, Any] = self._expect_specification(status, parsed, (200,))
        return body_out

    def specification_put_verdicts(
        self, agent_ref: str, configuration_run_ref: str, body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        """``PUT .../specification/runs/{configuration_run_ref}/verdicts``.

        201 first write of the run's verdict set, 200 exact replay (same ``set_digest``).
        """
        _require_shape(
            configuration_run_ref, _CONFIGURATION_RUN_REF_RE, "configuration_run_ref"
        )
        url = self._specification_url(
            agent_ref, f"/runs/{configuration_run_ref}/verdicts"
        )
        status, parsed, _headers = self.send(
            "PUT", url, _require_closed_body(body, "verdicts")
        )
        return status, self._expect_specification(status, parsed, (200, 201))

    def specification_get_verdicts(
        self,
        agent_ref: str,
        configuration_run_ref: str,
        *,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """``GET .../specification/runs/{configuration_run_ref}/verdicts``: one page."""
        _require_shape(
            configuration_run_ref, _CONFIGURATION_RUN_REF_RE, "configuration_run_ref"
        )
        url = self._specification_url(
            agent_ref, f"/runs/{configuration_run_ref}/verdicts"
        )
        params = _page_params(limit, cursor)
        status, parsed, _headers = self.send("GET", url, params=params)
        body_out: dict[str, Any] = self._expect_specification(status, parsed, (200,))
        return body_out

    def list_specification_requirements(
        self,
        agent_ref: str,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        status: str | None = None,
        blocks_promotion: bool | None = None,
    ) -> dict[str, Any]:
        """``GET .../specification/requirements``: one page, optionally filtered.

        ``status`` is ``"confirmed"`` or ``"retired"``.
        """
        extra: dict[str, Any] = {}
        if status is not None:
            if status not in _REQUIREMENT_STATUSES:
                raise RuntimeRequirementError(  # no-echo-ok: closed code and fixed argument name
                    E_BAD_REFERENCE, "status"
                )
            extra["status"] = status
        if blocks_promotion is not None:
            if not isinstance(blocks_promotion, bool):
                raise RuntimeRequirementError(  # no-echo-ok: closed code and fixed argument name
                    E_BAD_REFERENCE, "blocks_promotion"
                )
            extra["blocks_promotion"] = "true" if blocks_promotion else "false"
        url = self._specification_url(agent_ref, "/requirements")
        params = _page_params(limit, cursor, extra)
        code, parsed, _headers = self.send("GET", url, params=params)
        body_out: dict[str, Any] = self._expect_specification(code, parsed, (200,))
        return body_out

    def list_specification_realizations(
        self,
        agent_ref: str,
        *,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """``GET .../specification/realizations``: one page."""
        url = self._specification_url(agent_ref, "/realizations")
        params = _page_params(limit, cursor)
        status, parsed, _headers = self.send("GET", url, params=params)
        body_out: dict[str, Any] = self._expect_specification(status, parsed, (200,))
        return body_out

    def get_specification_requirement(
        self, agent_ref: str, requirement_id: str
    ) -> dict[str, Any]:
        """``GET .../specification/requirements/{requirement_id}``.

        ``requirement_id`` is the server-issued id from the sync response or the list,
        not the local ref.
        """
        _require_shape(requirement_id, _REQUIREMENT_ID_RE, "requirement_id")
        url = self._specification_url(agent_ref, f"/requirements/{requirement_id}")
        status, parsed, _headers = self.send("GET", url)
        body_out: dict[str, Any] = self._expect_specification(status, parsed, (200,))
        return body_out
