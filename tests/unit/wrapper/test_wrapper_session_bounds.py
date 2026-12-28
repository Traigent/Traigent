"""Session ids are validated, the session table is a bounded LRU, and the
keep-alive echo of a rejected request_id is gated like execute/evaluate."""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from traigent.wrapper.server import KEEP_ALIVE_PATH, create_app
from traigent.wrapper.service import MAX_SESSIONS, TraigentService


async def _post(app: Any, path: str, payload: Any) -> tuple[int, dict, dict]:
    body = json.dumps(payload).encode()
    sent: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": path, "headers": []}
    await app(scope, receive, send)
    headers = {k.decode(): v.decode() for k, v in sent[0]["headers"]}
    return sent[0]["status"], json.loads(sent[1]["body"]), headers


@pytest.fixture
def service() -> TraigentService:
    svc = TraigentService(tunable_id="t", supports_keep_alive=True)

    @svc.execute
    def run(example_id, data, config):
        return {"output": "ok"}

    return svc


@pytest.fixture
def app(service: TraigentService) -> Any:
    return create_app(service)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad", [["a"], {"a": 1}, 7, True, "", "x" * 257], ids=lambda v: repr(v)[:12]
)
async def test_keep_alive_rejects_non_string_or_out_of_range_session_id(
    app: Any, service: TraigentService, bad: Any
) -> None:
    status, body, _ = await _post(app, KEEP_ALIVE_PATH, {"session_id": bad})
    assert status == 400
    assert body["error"]["code"] == "INVALID_REQUEST"
    assert len(service._sessions) == 0


@pytest.mark.asyncio
async def test_keep_alive_accepts_boundary_lengths(app: Any) -> None:
    for sid in ("a", "x" * 256):
        status, body, _ = await _post(app, KEEP_ALIVE_PATH, {"session_id": sid})
        assert status == 200
        assert body == {"status": "alive", "session_id": sid}


@pytest.mark.asyncio
async def test_keep_alive_still_auto_creates_arbitrary_string_ids(
    app: Any, service: TraigentService
) -> None:
    status, _, _ = await _post(app, KEEP_ALIVE_PATH, {"session_id": "any thing/goes"})
    assert status == 200
    assert "any thing/goes" in service._sessions


@pytest.mark.asyncio
async def test_unknown_session_404_does_not_echo_the_id() -> None:
    svc = TraigentService(tunable_id="t", supports_keep_alive=False)
    status, body, _ = await _post(
        create_app(svc), KEEP_ALIVE_PATH, {"session_id": "secret-marker-id"}
    )
    assert status == 404
    assert "secret-marker-id" not in json.dumps(body)


@pytest.mark.asyncio
async def test_execute_with_list_session_id_is_400_not_500(app: Any) -> None:
    status, body, _ = await _post(
        app,
        "/traigent/v1/execute",
        {
            "request_id": str(uuid.uuid4()),
            "tunable_id": "t",
            "config": {},
            "examples": [{"example_id": "e1", "input": {}}],
            "session_id": ["x"],
        },
    )
    assert status == 400
    assert "session_id" in body["error"]["message"]
    assert body["error"]["code"] == "INVALID_REQUEST"


def test_session_table_is_capped_and_evicts_oldest(
    service: TraigentService,
) -> None:
    assert MAX_SESSIONS == 10_000
    for i in range(MAX_SESSIONS + 1):
        service.handle_keep_alive(f"s{i}")
    assert len(service._sessions) == MAX_SESSIONS
    assert "s0" not in service._sessions
    assert f"s{MAX_SESSIONS}" in service._sessions


def test_touching_a_session_protects_it_from_eviction(
    service: TraigentService,
) -> None:
    for i in range(MAX_SESSIONS):
        service.handle_keep_alive(f"s{i}")
    service.handle_keep_alive("s0")  # now most recent
    service.handle_keep_alive("new")  # evicts s1, not s0
    assert "s0" in service._sessions
    assert "s1" not in service._sessions


def test_evicted_session_auto_creates_again(service: TraigentService) -> None:
    for i in range(MAX_SESSIONS + 1):
        service.handle_keep_alive(f"s{i}")
    assert "s0" not in service._sessions
    assert service.handle_keep_alive("s0") is True
    assert "s0" in service._sessions
    assert len(service._sessions) == MAX_SESSIONS


def test_create_session_also_respects_the_cap(service: TraigentService) -> None:
    for _ in range(MAX_SESSIONS + 5):
        service.create_session()
    assert len(service._sessions) == MAX_SESSIONS


@pytest.mark.asyncio
async def test_keep_alive_error_does_not_echo_invalid_request_id(
    app: Any,
) -> None:
    status, _, headers = await _post(
        app,
        KEEP_ALIVE_PATH,
        {"session_id": ["x"], "request_id": "evil\r\nX-Injected: 1"},
    )
    assert status == 400
    assert "x-traigent-request-id" not in headers
    assert "x-injected" not in headers


@pytest.mark.asyncio
async def test_keep_alive_error_echoes_valid_request_id(app: Any) -> None:
    rid = str(uuid.uuid4())
    status, _, headers = await _post(
        app, KEEP_ALIVE_PATH, {"session_id": ["x"], "request_id": rid}
    )
    assert status == 400
    assert headers.get("x-traigent-request-id") == rid
