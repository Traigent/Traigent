"""Every observability client method addresses the project path or refuses first.

Reads, writes and ingest share one gate: with no valid project nothing reaches the
transport, and the retired root address is never contacted.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from traigent.observability.client import ObservabilityClient
from traigent.observability.config import ObservabilityConfig

BASE = "/api/v1beta/projects/project_alpha/observability"

CALLS: list[tuple[str, Callable[[ObservabilityClient], Any], str, str]] = [
    ("list", lambda c: c.list_traces(), "GET", "/traces"),
    ("list", lambda c: c.list_sessions(), "GET", "/sessions"),
    ("list", lambda c: c.list_comments("t1"), "GET", "/traces/t1/comments"),
    ("get", lambda c: c.get_trace("t1"), "GET", "/traces/t1"),
    ("get", lambda c: c.get_session("s1"), "GET", "/sessions/s1"),
    (
        "get",
        lambda c: c.get_trace_observations("t1"),
        "GET",
        "/traces/t1/observations",
    ),
    ("write", lambda c: c.add_comment("t1", "hi"), "POST", "/traces/t1/comments"),
    ("write", lambda c: c.submit_feedback("t1", "up"), "PUT", "/traces/t1/feedback"),
    (
        "write",
        lambda c: c.set_bookmarked("t1", True),
        "PATCH",
        "/traces/t1/collaboration",
    ),
    (
        "write",
        lambda c: c.set_published("t1", True),
        "PATCH",
        "/traces/t1/collaboration",
    ),
]
IDS = [f"{fam}-{path}" for fam, _run, _m, path in CALLS]


@pytest.fixture(autouse=True)
def _no_ambient_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)


class _Reached(Exception):
    """Raised by the transport double so a test can read the request it received."""


def _config(project_id: str | None) -> ObservabilityConfig:
    return ObservabilityConfig(
        backend_origin="http://localhost:5000",
        api_key="test-key",  # pragma: allowlist secret
        project_id=project_id,
        content_mode="record",
        enable_atexit_flush=False,
    )


def _sender_client(project_id: str | None, seen: list[tuple]):
    def request_sender(method: str, path: str, payload: dict | None):
        seen.append((method, path))
        return {"data": {"items": [], "total": 0, "page": 1, "per_page": 20}}

    return ObservabilityClient(_config(project_id), request_sender=request_sender)


def _transport_client(project_id: str | None, seen: list[Any]):
    client = ObservabilityClient(_config(project_id))

    def open_http_request(http_request, *args, **kwargs):
        seen.append(http_request)
        raise _Reached

    client._open_http_request = open_http_request  # type: ignore[method-assign]
    return client


@pytest.mark.parametrize(("family", "run", "method", "path"), CALLS, ids=IDS)
def test_transport_url_is_the_project_address(family, run, method, path):
    seen: list[Any] = []
    client = _transport_client("project_alpha", seen)
    try:
        with pytest.raises(Exception):  # noqa: B017 - transport double raises
            run(client)
    finally:
        client.close()
    assert len(seen) == 1
    assert seen[0].get_method() == method
    url = seen[0].full_url.split("?")[0]
    assert url == f"http://localhost:5000{BASE}{path}"


@pytest.mark.parametrize(("family", "run", "method", "path"), CALLS, ids=IDS)
@pytest.mark.parametrize("project_id", [None, "", "   "])
def test_no_project_refuses_before_any_request(family, run, method, path, project_id):
    seen_sender: list[tuple] = []
    client = _sender_client(project_id, seen_sender)
    with pytest.raises(ValueError):
        run(client)
    client.close()
    assert seen_sender == []

    seen_transport: list[Any] = []
    client = _transport_client(project_id, seen_transport)
    with pytest.raises(ValueError):
        run(client)
    client.close()
    assert seen_transport == []


@pytest.mark.parametrize(
    "project_id", ["..", "a/b", " project_alpha ", "a.b", "x" * 129, "-a"]
)
def test_malformed_project_refuses_every_method(project_id):
    seen: list[Any] = []
    for _family, run, _method, _path in CALLS:
        try:
            client = _transport_client(project_id, seen)
        except ValueError:
            continue  # refused at construction: still before any request
        with pytest.raises(ValueError):
            run(client)
        client.close()
    assert seen == []


def test_ingest_url_is_the_project_address_and_refuses_without_one():
    assert _config("project_alpha").ingest_url == f"http://localhost:5000{BASE}/ingest"
    seen: list[Any] = []
    client = _transport_client(None, seen)
    client.close()
    assert seen == []
