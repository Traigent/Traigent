"""Request-schema validation for the hybrid wrapper ``/execute`` and ``/evaluate``.

Enforces the structural rules of the Hybrid Mode request contract before a
request is dispatched to user handlers: ``request_id`` (required UUID),
``tunable_id`` (required string), ``config`` (object, at most 200 properties),
and example ids (looser than the contract pattern, see ``_is_valid_example_id``).

Every failure raises :class:`BadRequestError` with a FIXED message: client
supplied values, ids and keys are never echoed back (ids may be customer
content, and an echoed value could carry log or header injection).
"""

from __future__ import annotations

import re
from typing import Any

from traigent.wrapper.errors import BadRequestError

MAX_CONFIG_PROPERTIES = 200
MAX_TUNABLE_ID_LENGTH = 256
MAX_TIMEOUT_MS = 600000
MAX_SESSION_ID_LENGTH = 256

_UUID_RE = re.compile(
    r"\A[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\Z"
)
# Example ids: DELIBERATELY LOOSER than the contract pattern
# ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,255}$. In hybrid mode the ids come from the
# service's own dataset (discover_example_ids) and the SDK client sends them
# back, so a service whose ids contain a space or a colon would start rejecting
# its own client after an upgrade. We therefore reject only what is malformed or
# unsafe: non-strings, empty or > 256 chars, control characters (newline
# included), path separators (/ and \\) and a ".." segment.
MAX_EXAMPLE_ID_LENGTH = 256
_UNSAFE_ID_RE = re.compile(r"[\x00-\x1f\x7f-\x9f/\\]")


def _is_valid_example_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= MAX_EXAMPLE_ID_LENGTH
        and _UNSAFE_ID_RE.search(value) is None
        and value != ".."
    )


def is_valid_request_id(value: Any) -> bool:
    """True when ``value`` is a canonical hyphenated UUID string."""
    return isinstance(value, str) and _UUID_RE.match(value) is not None


def _fail(message: str) -> BadRequestError:
    return BadRequestError(message, error_code="INVALID_REQUEST")


def _check_common(request: dict[str, Any]) -> None:
    if "request_id" not in request:
        raise _fail("request_id is required")
    if not is_valid_request_id(request["request_id"]):
        raise _fail("request_id must be a UUID")

    tunable_id = request.get("tunable_id")
    if (
        not isinstance(tunable_id, str)
        or not tunable_id
        or len(tunable_id) > MAX_TUNABLE_ID_LENGTH
    ):
        raise _fail("tunable_id is required and must be a string of 1-256 characters")


def validate_session_id(value: Any) -> None:
    """Require a session id to be a string of 1-256 characters (fixed message)."""
    if not isinstance(value, str) or not 0 < len(value) <= MAX_SESSION_ID_LENGTH:
        raise _fail("session_id must be a string of 1-256 characters")


def _check_session_id(request: dict[str, Any]) -> None:
    if request.get("session_id") is not None:
        validate_session_id(request["session_id"])


def _check_config(config: Any) -> None:
    if not isinstance(config, dict):
        raise _fail("config must be an object")
    if len(config) > MAX_CONFIG_PROPERTIES:
        raise _fail("config must have at most 200 properties")


def _check_item_ids(items: Any, label: str) -> None:
    """Validate ``example_id`` of each object item; leave other shapes to the service."""
    if not isinstance(items, list):
        return
    for item in items:
        if label == "evaluations" and not isinstance(item, dict):
            raise _fail("evaluations items must be objects")
        if isinstance(item, dict) and "example_id" in item:
            value = item["example_id"]
            if not _is_valid_example_id(value):
                raise _fail(f"{label} example_id is not a valid id")


def validate_execute_request(request: dict[str, Any]) -> None:
    """Validate an ``/execute`` body; raises BadRequestError on any violation."""
    _check_common(request)
    _check_session_id(request)
    if "config" not in request:
        raise _fail("config is required")
    _check_config(request["config"])
    _check_item_ids(request.get("examples"), "examples")


def validate_evaluate_request(request: dict[str, Any]) -> None:
    """Validate an ``/evaluate`` body; raises BadRequestError on any violation.

    ``config`` is only the deprecated alias of ``kwargs`` here, so it stays
    optional; when present it must still be an object within the size cap.
    """
    _check_common(request)
    _check_session_id(request)
    if request.get("config") is not None:
        _check_config(request["config"])
    _check_item_ids(request.get("evaluations"), "evaluations")
