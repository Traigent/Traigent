"""The backend's project refusals keep their closed code; other text does not."""

from __future__ import annotations

import json

import pytest

from traigent.core.backend_session_manager import (
    _classify_session_creation_failure,
    _format_untracked_warning_block,
)
from traigent.core.best_config_runtime import best_config_access_denied
from traigent.core.session_types import (
    API_KEY_PROJECT_MISMATCH_MESSAGE,
    SessionCreationFailureDetail,
    SessionCreationFailureReason,
    SessionCreationResult,
    safe_http_error_summary,
)

SERVER_TEXT = "server text that must not be repeated"
CODES = [
    "api_key_project_mismatch",
    "project_forbidden",
    "project_access_denied",
    "project_not_found",
    "api_key_project_required",
]


def _body(code: str) -> str:
    return json.dumps({"error_code": code, "message": SERVER_TEXT})


@pytest.mark.parametrize("code", CODES)
def test_a_project_refusal_is_shown_with_its_code(code):
    assert safe_http_error_summary(403, _body(code.upper())) == f"HTTP 403 | {code}"


def test_any_other_text_stays_unknown():
    assert safe_http_error_summary(403, _body(SERVER_TEXT)) == "HTTP 403 | unknown"


def _warning(code: str) -> str:
    detail = SessionCreationFailureDetail.from_http_response(403, _body(code))
    reason = SessionCreationFailureReason.AUTH
    result = SessionCreationResult(
        session_id="local_1",
        backend_connected=False,
        failure_reason=reason,
        failure_response=detail,
    )
    classification = _classify_session_creation_failure(reason, detail)
    return _format_untracked_warning_block(result, classification, aborting=False)


def test_a_key_of_another_project_says_what_to_do():
    warning = _warning("api_key_project_mismatch")

    assert "Backend error_code: api_key_project_mismatch" in warning
    assert API_KEY_PROJECT_MISMATCH_MESSAGE in warning
    assert SERVER_TEXT not in warning


def test_another_project_refusal_keeps_the_general_remedy():
    warning = _warning("project_forbidden")

    assert "Backend error_code: project_forbidden" in warning
    assert API_KEY_PROJECT_MISMATCH_MESSAGE not in warning


def test_the_best_config_refusal_says_what_to_do_for_another_project():
    refused = best_config_access_denied("HTTP 403 | api_key_project_mismatch")

    assert API_KEY_PROJECT_MISMATCH_MESSAGE in str(refused)
