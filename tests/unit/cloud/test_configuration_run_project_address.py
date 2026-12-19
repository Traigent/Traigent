"""Configuration-run writes go to the project address, one field set per request.

The retired root paths (``/configuration-runs/{id}/status|measures|summary-stats``) are
gone: every write is ``PATCH /api/v1/projects/{project_id}/configuration-runs/{id}`` and
the ``X-Project-Id`` header names the same project. With no project nothing is sent.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from traigent.cloud.api_operations import ApiOperations
from traigent.cloud.trial_operations import TrialOperations
from traigent.utils import optimization_only_egress as oo

API = "https://api.example.test/api/v1"
RUN_URL = f"{API}/projects/p1/configuration-runs/c1"


def _session() -> Mock:
    response = Mock()
    response.status = 200
    response.text = AsyncMock(return_value="")
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=response)
    ctx.__aexit__ = AsyncMock(return_value=False)
    session = AsyncMock()
    for verb in ("put", "post", "patch", "get", "delete"):
        setattr(session, verb, Mock(return_value=ctx))
    return session


def _client(
    project_id: str | None,
    headers: dict[str, str] | None = None,
    optimization_only: bool = False,
) -> Mock:
    client = Mock()
    client.optimization_only = optimization_only
    client.project_id = project_id
    client.backend_config = Mock()
    client.backend_config.api_base_url = API
    client.backend_config.backend_base_url = "https://api.example.test"
    client.auth_manager = AsyncMock()
    client.auth_manager.augment_headers = AsyncMock(return_value=dict(headers or {}))
    return client


async def _run(
    call: Any,
    *,
    project_id: str | None = "p1",
    headers: Any = None,
    optimization_only: bool = False,
):
    """Run ``call(api_ops, trial_ops)`` against a capturing session."""
    session = _session()
    client = _client(project_id, headers, optimization_only)
    session_cm = AsyncMock()
    session_cm.__aenter__ = AsyncMock(return_value=session)
    session_cm.__aexit__ = AsyncMock(return_value=False)
    api_ops = ApiOperations(client)
    trial_ops = TrialOperations(client)
    with (
        patch("traigent.cloud.api_operations.AIOHTTP_AVAILABLE", True),
        patch("traigent.cloud.api_operations.gate_session", return_value=session_cm),
        patch("traigent.cloud.api_operations.aiohttp"),
        patch("traigent.cloud.api_operations.is_backend_offline", return_value=False),
        patch("traigent.cloud.client.is_backend_offline", return_value=False),
        patch.object(ApiOperations, "_build_connector", return_value=None),
        patch("traigent.cloud.trial_operations.AIOHTTP_AVAILABLE", True),
        patch("traigent.cloud.trial_operations.is_backend_offline", return_value=False),
        patch("traigent.cloud.trial_operations.aiohttp"),
        patch.object(TrialOperations, "_trial_http_session", return_value=session_cm),
        patch.object(
            TrialOperations,
            "_weighted_scores_response_result",
            AsyncMock(return_value=True),
        ),
    ):
        try:
            outcome = await call(api_ops, trial_ops)
            error = None
        except ValueError as exc:
            outcome, error = None, exc
    return session, outcome, error


def _sent(session: Mock) -> list[tuple[str, str, dict[str, Any], dict[str, str]]]:
    out = []
    for verb in ("put", "post", "patch", "get", "delete"):
        for c in getattr(session, verb).call_args_list:
            out.append((verb, c.args[0], c.kwargs.get("json"), c.kwargs["headers"]))
    return out


_WRITES = [
    (
        "status",
        lambda a, t: a.update_config_run_status("c1", "completed"),
        {"status"},
    ),
    (
        "measures",
        lambda a, t: a.update_config_run_measures("c1", {"accuracy": 0.9}),
        {"measures"},
    ),
    (
        "summary_stats",
        lambda a, t: t.update_trial_weighted_scores("c1", 0.5, {}, {}),
        {"summary_stats"},
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "call", "fields"), _WRITES)
async def test_each_write_is_one_patch_to_the_project_address(
    name: str, call: Any, fields: set[str]
) -> None:
    session, outcome, error = await _run(call)
    assert error is None and outcome is True, name
    sent = _sent(session)
    assert len(sent) == 1
    verb, url, body, headers = sent[0]
    assert (verb, url) == ("patch", RUN_URL)
    assert set(body) == fields
    assert headers["X-Project-Id"] == "p1"


@pytest.mark.asyncio
async def test_failed_status_keeps_error_message_in_the_status_field_set() -> None:
    session, _, _ = await _run(
        lambda a, t: a.update_config_run_status("c1", "failed", "boom")
    )
    ((_, _, body, _),) = _sent(session)
    assert set(body) == {"status", "error_message"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "call", "fields"), _WRITES)
async def test_missing_project_sends_nothing(
    name: str, call: Any, fields: set[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    for blank in (None, "", "   "):
        session, outcome, _ = await _run(call, project_id=blank)
        assert _sent(session) == [], name
        assert outcome in (None, False)


@pytest.mark.asyncio
async def test_header_and_path_name_the_same_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The client's project wins over the environment one and over a header set earlier.
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from-env")
    session, _, _ = await _run(
        _WRITES[0][1], headers={"x-project-id": "someone-else", "X-API-Key": "k"}
    )
    ((_, url, _, headers),) = _sent(session)
    assert url == RUN_URL
    assert [v for n, v in headers.items() if n.lower() == "x-project-id"] == ["p1"]

    # With no client project, the environment project is used for both.
    session, _, _ = await _run(_WRITES[0][1], project_id=None)
    ((_, url, _, headers),) = _sent(session)
    assert url == f"{API}/projects/from-env/configuration-runs/c1"
    assert headers["X-Project-Id"] == "from-env"


@pytest.mark.asyncio
async def test_ids_stay_single_path_segments() -> None:
    session, _, error = await _run(
        lambda a, t: a.update_config_run_status("c1/../x", "completed"),
        project_id="p1/x",
    )
    ((_, url, _, _),) = _sent(session)
    assert url == f"{API}/projects/p1%2Fx/configuration-runs/c1%2F..%2Fx"


# ---------------------------------------------------------------- egress allow-list


@pytest.mark.parametrize(
    "body",
    [
        {"status": "COMPLETED"},
        {"status": "FAILED", "error_message": "trial_failed"},
    ],
)
def test_allow_list_permits_the_status_patch(body: dict[str, Any]) -> None:
    oo.enforce_outgoing("PATCH", RUN_URL, {}, json.dumps(body).encode(), explicit=True)


@pytest.mark.parametrize(
    "body",
    [
        {"measures": [{"accuracy": 0.5}]},
        {"summary_stats": {}},
        {"status": "COMPLETED", "measures": [{"accuracy": 0.5}]},
        {"error_message": "boom"},
    ],
)
def test_allow_list_refuses_fields_the_backend_gate_rejects(
    body: dict[str, Any],
) -> None:
    with pytest.raises(oo.OptimizationOnlyRefusal):
        oo.enforce_outgoing(
            "PATCH", RUN_URL, {}, json.dumps(body).encode(), explicit=True
        )


@pytest.mark.parametrize(
    ("method", "url"),
    [
        ("PUT", f"{API}/configuration-runs/c1/status"),
        ("PUT", f"{API}/configuration-runs/c1/measures"),
        ("PUT", f"{API}/configuration-runs/c1/summary-stats"),
        ("PATCH", f"{API}/configuration-runs/c1"),
        ("PUT", RUN_URL),
        ("PATCH", f"{RUN_URL}/status"),
    ],
)
def test_allow_list_refuses_the_old_root_path_and_other_verbs(
    method: str, url: str
) -> None:
    with pytest.raises(oo.OptimizationOnlyRefusal):
        oo.enforce_outgoing(
            method, url, {}, json.dumps({"status": "COMPLETED"}).encode(), explicit=True
        )


@pytest.mark.asyncio
async def test_missing_project_status_refusal_is_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    with caplog.at_level("WARNING", logger="traigent.cloud.api_operations"):
        session, outcome, _ = await _run(_WRITES[0][1], project_id=None)
    assert _sent(session) == []
    assert outcome is False
    assert any(
        r.levelname == "WARNING" and "project_id" in r.getMessage()
        for r in caplog.records
    )


# ------------------------------------------- optimization-only: no measures on the wire


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        lambda a, t: a.update_config_run_measures("c1", {"accuracy": 0.9}),
        lambda a, t: t.update_trial_weighted_scores("c1", 0.5, {}, {}),
    ],
)
async def test_optimization_only_sends_no_measures_or_summary_stats(call: Any) -> None:
    session, outcome, _ = await _run(call, optimization_only=True)
    assert _sent(session) == []
    assert outcome in (None, False)


@pytest.mark.asyncio
async def test_optimization_only_status_write_still_sends() -> None:
    session, outcome, _ = await _run(_WRITES[0][1], optimization_only=True)
    assert outcome is True
    ((_, url, body, _),) = _sent(session)
    assert url == RUN_URL and body == {"status": "COMPLETED"}


async def _backfill(optimization_only: bool):
    async def call(a: ApiOperations, t: TrialOperations) -> bool:
        response = Mock()
        response.json = AsyncMock(return_value={"continue_optimization": True})
        t.client._update_config_run_status = a.update_config_run_status
        t.client._update_config_run_measures = a.update_config_run_measures
        return await t._handle_trial_success_response(
            response, "s1", "c1", "COMPLETED", {}, {"accuracy": 0.9}
        )

    return await _run(call, optimization_only=optimization_only)


@pytest.mark.asyncio
async def test_backfill_sends_status_only_in_optimization_only_mode() -> None:
    session, outcome, _ = await _backfill(True)
    assert outcome is True
    bodies = [body for _, _, body, _ in _sent(session)]
    assert bodies == [{"status": "COMPLETED"}]


@pytest.mark.asyncio
async def test_backfill_still_sends_measures_in_full_mode() -> None:
    session, outcome, _ = await _backfill(False)
    assert outcome is True
    bodies = [body for _, _, body, _ in _sent(session)]
    assert [set(b) for b in bodies] == [{"status"}, {"measures"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "call", "fields"), _WRITES)
async def test_missing_project_builds_no_auth_headers(
    name: str, call: Any, fields: set[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    client_holder: list[Mock] = []
    real_client = _client

    def spy(*args: Any, **kwargs: Any) -> Mock:
        c = real_client(*args, **kwargs)
        client_holder.append(c)
        return c

    monkeypatch.setattr(f"{__name__}._client", spy)
    session, _, _ = await _run(call, project_id=None)
    assert _sent(session) == [], name
    client_holder[0].auth_manager.augment_headers.assert_not_called()
