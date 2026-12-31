"""Which project an API key belongs to, asked once per process and credential."""

# Traceability: CONC-Layer-Core CONC-Quality-Security FUNC-SECURITY

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib import error, request

from traigent.utils.bounded_read import loads_json_depth_safe, read_response_bytes
from traigent.utils.exceptions import (
    AuthenticationError,
    ClientError,
    ProjectRequiredError,
    TraigentConnectionError,
)
from traigent.utils.url_segments import quote_path_segment

PROJECT_REQUIRED_MESSAGE = (
    "A project id is required: this credential is not tied to one project. "
    "Set TRAIGENT_PROJECT_ID or pass project_id= in the client configuration"
)
KEY_REFUSED_MESSAGE = "The backend refused this credential: check TRAIGENT_API_KEY"

# Headers that do not identify who is asking.
_NEUTRAL_HEADERS = frozenset({"content-type", "user-agent"})


@dataclass(frozen=True)
class KeyProject:
    """A definitive answer: a bound project, no bound project, or a refused key."""

    project_id: str | None = None
    refused: bool = False


#: Most credentials whose answer is remembered; the oldest is forgotten first.
_MAX_ANSWERS = 256


@dataclass
class _Asking:
    """The lock of a credential somebody is asking about, and how many are."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0


_answers: OrderedDict[tuple[str, str], KeyProject] = OrderedDict()
#: Only credentials being asked about right now; an entry leaves with its last user.
_locks: dict[tuple[str, str], _Asking] = {}
_registry_lock = threading.Lock()


def _after_fork_child() -> None:
    # A lock held at fork time stays locked in the child, where nothing will
    # release it: start with fresh locks, and ask again if not answered yet.
    global _registry_lock
    _registry_lock = threading.Lock()
    _locks.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def _cache_key(origin: str, headers: Mapping[str, str]) -> tuple[str, str]:
    """Origin plus a digest of the tenant and credential headers (never the key)."""
    identity = sorted(
        (name.lower(), str(value))
        for name, value in headers.items()
        if name.lower() not in _NEUTRAL_HEADERS
    )
    digest = hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()
    return origin, digest


def known_answer(origin: str, headers: Mapping[str, str]) -> KeyProject | None:
    """The remembered answer for this credential; never sends or waits."""
    return _answers.get(_cache_key(origin, headers))


def reset_answers() -> None:
    """Test hook: forget every answer."""
    with _registry_lock:
        _answers.clear()
        _locks.clear()


def ask_key_project(
    origin: str,
    headers: Mapping[str, str],
    open_request: Callable[[request.Request], Any],
) -> KeyProject:
    """Return the answer for this credential, asking the backend if there is none.

    Callers with the same credential share one request. A request that fails
    (network, server error, rate limit, unreadable reply) raises and is not
    remembered, so it can be asked again. 401 and 403 are remembered answers.
    """
    key = _cache_key(origin, headers)
    with _registry_lock:
        asking = _locks.setdefault(key, _Asking())
        asking.users += 1
    try:
        with asking.lock:
            answer = _answers.get(key)
            if answer is None:
                answer = _request_answer(origin, headers, open_request)
                with _registry_lock:
                    _answers[key] = answer
                    while len(_answers) > _MAX_ANSWERS:
                        _answers.popitem(last=False)
        return answer
    finally:
        with _registry_lock:
            asking.users -= 1
            if not asking.users and _locks.get(key) is asking:
                del _locks[key]


def require_key_project(
    origin: str,
    headers: Mapping[str, str],
    open_request: Callable[[request.Request], Any],
) -> str:
    """The project of this credential.

    The last step after the argument and the configuration. A refused key raises
    ``AuthenticationError``; a key tied to no project ``ProjectRequiredError``.
    """
    answer = ask_key_project(origin, headers, open_request)
    if answer.refused:
        raise AuthenticationError(KEY_REFUSED_MESSAGE)  # no-echo-ok: fixed constant
    if answer.project_id is None:
        raise ProjectRequiredError(  # no-echo-ok: fixed constant
            PROJECT_REQUIRED_MESSAGE
        )
    return answer.project_id


def _request_answer(
    origin: str,
    headers: Mapping[str, str],
    open_request: Callable[[request.Request], Any],
) -> KeyProject:
    http_request = request.Request(
        f"{origin}/api/v1/auth/context", headers=dict(headers), method="GET"
    )
    try:
        with open_request(http_request) as response:
            status = getattr(response, "status", 200)
            body = read_response_bytes(response)
    except error.HTTPError as exc:
        status, body = exc.code, b""
        exc.close()
    except OSError as exc:
        raise TraigentConnectionError(
            "Could not reach the backend to read the project of this credential"
        ) from exc
    if status in {401, 403}:
        return KeyProject(refused=True)
    if status != 200:
        raise ClientError(
            "Could not read the project of this credential", status_code=status
        )
    return _parse_answer(body)


def _parse_answer(body: bytes) -> KeyProject:
    unreadable = ClientError(
        "The backend did not say which project this credential belongs to"
    )
    try:
        credential = loads_json_depth_safe(body)["data"]["credential"]
        value = credential["bound_project_id"]
        if value is None:
            return KeyProject()
        if not isinstance(value, str):
            raise unreadable
        project_id = value.strip()
        quote_path_segment(project_id, field="project_id")
    except (ValueError, KeyError, TypeError) as exc:
        raise unreadable from exc
    return KeyProject(project_id=project_id)


__all__ = [
    "KEY_REFUSED_MESSAGE",
    "PROJECT_REQUIRED_MESSAGE",
    "KeyProject",
    "ask_key_project",
    "known_answer",
    "require_key_project",
    "reset_answers",
]
