"""Configuration-run writes go to the project address, one field set per request.

The retired root paths (``/configuration-runs/{id}/status|measures|summary-stats``) are
gone: every write is ``PATCH /api/v1/projects/{project_id}/configuration-runs/{id}`` and
the ``X-Project-Id`` header names the same project. With no project nothing is sent.
"""

from __future__ import annotations

import contextlib
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import aiohttp as real_aiohttp
import pytest

from traigent.cloud.api_operations import ApiOperations
from traigent.cloud.trial_operations import TrialOperations
from traigent.labels.transport_gate import gate_session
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
    optimization_only: bool | None = False,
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
        outcome = await call(api_ops, trial_ops)
        error = None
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
async def test_optimization_only_failed_status_sends_the_status_alone() -> None:
    """The backend admits exactly ``{"status": <enum>}`` in optimization-only mode, so a
    failure reason is dropped locally instead of the whole write being refused."""
    session, outcome, _ = await _run(
        lambda a, t: a.update_config_run_status("c1", "failed", "boom"),
        optimization_only=True,
    )
    assert outcome is True
    ((_, url, body, _),) = _sent(session)
    assert url == RUN_URL and body == {"status": "FAILED"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "call", "fields"), _WRITES)
@pytest.mark.parametrize("env", [None, "from-env"])
async def test_missing_project_sends_nothing(
    name: str,
    call: Any,
    fields: set[str],
    env: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A blank explicit id never falls back to the environment's project.
    blanks: tuple[str | None, ...] = ("", "   ", "\t")
    if env is None:
        monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
        blanks = (None, *blanks)
    else:
        monkeypatch.setenv("TRAIGENT_PROJECT_ID", env)
    clients: list[Mock] = []
    real_client = _client

    def capturing(*args: Any, **kwargs: Any) -> Mock:
        client = real_client(*args, **kwargs)
        clients.append(client)
        return client

    monkeypatch.setitem(globals(), "_client", capturing)
    for blank in blanks:
        clients.clear()
        session, outcome, error = await _run(call, project_id=blank)
        assert _sent(session) == [], name
        # Every write reports the refusal as False; none sends or authenticates.
        assert error is None and outcome is False, name
        (client,) = clients
        client.auth_manager.augment_headers.assert_not_called()


def _write_with_ref(name: str, ref: str) -> Any:
    """The same write as ``_WRITES[name]``, addressed by ``ref``."""
    if name == "status":
        return lambda a, t: a.update_config_run_status(ref, "completed")
    if name == "measures":
        return lambda a, t: a.update_config_run_measures(ref, {"accuracy": 0.9})
    return lambda a, t: t.update_trial_weighted_scores(ref, 0.5, {}, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [w[0] for w in _WRITES])
async def test_padded_run_reference_is_trimmed_in_path(name: str) -> None:
    session, outcome, error = await _run(_write_with_ref(name, " c1 "))
    assert error is None and outcome is True, name
    ((_, url, _, _),) = _sent(session)
    assert url.endswith("/configuration-runs/c1"), name
    assert "%20" not in url, name


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [w[0] for w in _WRITES])
async def test_blank_run_reference_is_refused(name: str) -> None:
    session, outcome, error = await _run(_write_with_ref(name, "   "))
    assert _sent(session) == [], name
    assert error is None and outcome is False, name


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "call", "fields"), _WRITES)
async def test_padded_project_is_trimmed_in_path_and_header(
    name: str, call: Any, fields: set[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from-env")
    session, outcome, error = await _run(call, project_id=" p1 ")
    assert error is None and outcome is True, name
    ((verb, url, _, headers),) = _sent(session)
    assert url == RUN_URL
    assert headers["X-Project-Id"] == "p1"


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


@pytest.mark.parametrize("status", ["COMPLETED", "FAILED", "RUNNING", "PRUNED"])
def test_allow_list_permits_the_status_only_patch(status: str) -> None:
    body = {"status": status}
    oo.enforce_outgoing("PATCH", RUN_URL, {}, json.dumps(body).encode(), explicit=True)


@pytest.mark.parametrize(
    "body",
    [
        {"measures": [{"accuracy": 0.5}]},
        {"summary_stats": {}},
        {"status": "COMPLETED", "measures": [{"accuracy": 0.5}]},
        {"error_message": "boom"},
        {"status": "FAILED", "error_message": "trial_failed"},
        {"status": "FAILED", "error": "boom"},
        {"status": "NOT_A_STATUS"},
        {"status": None},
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


# ----------------------- transport gate: the mode is UNKNOWN (bearer client, no setting)


@contextlib.asynccontextmanager
async def _real_gated(explicit: bool | None):
    session = gate_session(
        real_aiohttp.ClientSession(), origins=[API], optimization_only=explicit
    )
    try:
        yield session
    finally:
        await session.close()


async def _run_on_the_wire(
    call: Any, explicit: bool | None, headers: dict[str, str] | None = None
):
    """Run ``call(api_ops, trial_ops)`` over REAL gated aiohttp sessions whose base send
    records ``(method, url, json)`` instead of opening a socket."""
    wire: list[tuple[str, str, Any]] = []
    response = MagicMock()
    response.status = 200
    response.__aenter__ = AsyncMock(return_value=response)
    response.__aexit__ = AsyncMock(return_value=False)
    response.text = AsyncMock(return_value="")
    response.read = AsyncMock(return_value=b"")
    response.wait_for_close = AsyncMock()

    async def record(self: Any, method: Any, url: Any, **kwargs: Any) -> Mock:
        body = kwargs.get("json")
        if body is None and kwargs.get("data") is not None:
            # The gate re-encodes a restricted body as ``data=``; read the bytes it sends.
            body = json.loads(kwargs["data"]._value)
        wire.append((str(method), str(url), body))
        return response

    client = _client("p1", headers, explicit)
    client.auth_manager.configured_credential_headers = Mock(
        return_value=dict(headers or {})
    )
    api_ops = ApiOperations(client)
    trial_ops = TrialOperations(client)
    with (
        patch("traigent.cloud.api_operations.AIOHTTP_AVAILABLE", True),
        patch(
            "traigent.cloud.api_operations.gate_session",
            side_effect=lambda *a, **k: _real_gated(k.get("optimization_only")),
        ),
        patch("traigent.cloud.api_operations.aiohttp"),
        patch("traigent.cloud.api_operations.is_backend_offline", return_value=False),
        patch("traigent.cloud.client.is_backend_offline", return_value=False),
        patch.object(ApiOperations, "_build_connector", return_value=None),
        patch("traigent.cloud.trial_operations.AIOHTTP_AVAILABLE", True),
        patch("traigent.cloud.trial_operations.is_backend_offline", return_value=False),
        patch("traigent.cloud.trial_operations.aiohttp"),
        patch.object(
            TrialOperations,
            "_trial_http_session",
            side_effect=lambda *a: _real_gated(explicit),
        ),
        patch.object(
            TrialOperations,
            "_weighted_scores_response_result",
            AsyncMock(return_value=True),
        ),
        patch.object(real_aiohttp.ClientSession, "_request", record),
    ):
        outcome = await call(api_ops, trial_ops)
    return wire, outcome


async def _backfill_entry(a: ApiOperations, t: TrialOperations) -> Any:
    ok = Mock()
    ok.json = AsyncMock(return_value={"continue_optimization": True})
    t.client._update_config_run_status = a.update_config_run_status
    t.client._update_config_run_measures = a.update_config_run_measures
    return await t._handle_trial_success_response(
        ok, "s1", "c1", "COMPLETED", {}, {"accuracy": 0.9}
    )


async def _weighted_entry(a: ApiOperations, t: TrialOperations) -> Any:
    await a.update_config_run_status("c1", "completed")
    return await t.update_trial_weighted_scores("c1", 0.5, {}, {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry", "gated_field"),
    [(_backfill_entry, "measures"), (_weighted_entry, "summary_stats")],
)
@pytest.mark.parametrize("explicit", [None, False], ids=["unknown", "full"])
async def test_unknown_mode_sends_status_only_and_full_mode_sends_both(
    entry: Any,
    gated_field: str,
    explicit: bool | None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    with caplog.at_level("WARNING", logger=oo.__name__):
        wire, _ = await _run_on_the_wire(entry, explicit)
    assert {(m, u) for m, u, _ in wire} == {("PATCH", RUN_URL)}
    fields = [set(body) for _, _, body in wire]
    skipped = [
        r
        for r in caplog.records
        if r.levelname == "WARNING" and "mode is not known" in r.getMessage()
    ]
    if explicit is None:
        assert fields == [{"status"}]
        assert len(skipped) == 1
    else:
        assert fields == [{"status"}, {gated_field}]
        assert skipped == []


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [None, True], ids=["unknown", "on"])
async def test_transport_gate_refuses_a_gated_patch_body_before_send(
    explicit: bool | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    wire: list[Any] = []

    async def record(self: Any, method: Any, url: Any, **kwargs: Any) -> Mock:
        wire.append(kwargs.get("json"))
        return Mock(status=200)

    with patch.object(real_aiohttp.ClientSession, "_request", record):
        async with _real_gated(explicit) as session:
            with pytest.raises(oo.OptimizationOnlyRefusal):
                await session.patch(RUN_URL, json={"measures": {"accuracy": 0.9}})
            with pytest.raises(oo.OptimizationOnlyRefusal):
                await session.patch(
                    RUN_URL, json={"status": "COMPLETED", "summary_stats": {}}
                )
    assert wire == []


# ----------------------- key validation reporting optimization_only false = known full mode

_KEY_HEADERS = {"X-API-Key": "tk_validated_credential"}


def _validated(body: dict[str, Any] | None, *, latch_refusal: bool = False) -> None:
    """Record a ``/keys/validate`` answer for the test credential the way auth does."""
    scope = oo.credential_scope(API, _KEY_HEADERS)
    if body is not None:
        oo.note_key_validation(body, scope)
    if latch_refusal:
        oo.latch_on(scope)


def _skipped_warnings(caplog: pytest.LogCaptureFixture) -> list[Any]:
    return [
        r
        for r in caplog.records
        if r.levelname == "WARNING" and "mode is not known" in r.getMessage()
    ]


@pytest.mark.asyncio
async def test_validation_false_makes_the_credential_known_full_mode(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    _validated({"valid": True, "optimization_only": False})
    with caplog.at_level("WARNING", logger=oo.__name__):
        wire, _ = await _run_on_the_wire(_backfill_entry, None, _KEY_HEADERS)
    assert [set(body) for _, _, body in wire] == [{"status"}, {"measures"}]
    assert _skipped_warnings(caplog) == []


@pytest.mark.asyncio
async def test_validation_false_does_not_beat_a_latched_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    _validated({"valid": True, "optimization_only": False}, latch_refusal=True)
    wire, _ = await _run_on_the_wire(_backfill_entry, None, _KEY_HEADERS)
    assert [set(body) for _, _, body in wire] == [{"status"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "warnings"),
    [
        (None, 1),
        ({"valid": True}, 1),
        ({"valid": True, "optimization_only": "false"}, 1),
        ({"valid": False, "optimization_only": False}, 1),
        # a "true" answer latches the credential: status only, and no UNKNOWN warning
        ({"valid": True, "optimization_only": True}, 0),
    ],
    ids=["no-validation", "field-missing", "string-false", "invalid-key", "true"],
)
async def test_validation_not_false_stays_status_only_with_one_warning(
    body: dict[str, Any] | None,
    warnings: int,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    _validated(body)
    with caplog.at_level("WARNING", logger=oo.__name__):
        wire1, _ = await _run_on_the_wire(_backfill_entry, None, _KEY_HEADERS)
        wire2, _ = await _run_on_the_wire(_backfill_entry, None, _KEY_HEADERS)
    assert [set(b) for _, _, b in wire1 + wire2] == [{"status"}, {"status"}]
    assert len(_skipped_warnings(caplog)) == warnings


@pytest.mark.asyncio
async def test_refusal_latched_between_the_mode_checks_still_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusal latched after the first latch check but before the known-full lookup
    must beat the known-full result (the decision is taken under one lock)."""
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    _validated({"valid": True, "optimization_only": False})
    scope = oo.credential_scope(API, _KEY_HEADERS)
    real_is_active = oo.is_active

    def latch_after_first_check(*args: Any, **kwargs: Any) -> bool:
        result = real_is_active(*args, **kwargs)
        oo.latch_on(scope)
        return result

    monkeypatch.setattr(oo, "is_active", latch_after_first_check)
    policy = oo.Policy(None, scope)
    assert oo.full_mode_known(policy) is False
    assert (
        oo.suppress_configuration_run_write({"measures": {"a": 1}}, explicit=policy)
        is True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry", "gated_field"),
    [(_backfill_entry, "measures"), (_weighted_entry, "summary_stats")],
)
async def test_validation_false_for_one_key_does_not_make_another_key_full_mode(
    entry: Any,
    gated_field: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    _validated({"valid": True, "optimization_only": False})
    other = {"X-API-Key": "tk_other"}
    assert oo.credential_scope(API, other) != oo.credential_scope(API, _KEY_HEADERS)
    with caplog.at_level("WARNING", logger=oo.__name__):
        wire, _ = await _run_on_the_wire(entry, None, other)
    assert [set(body) for _, _, body in wire] == [{"status"}]
    assert len(_skipped_warnings(caplog)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry", "gated_field"),
    [(_backfill_entry, "measures"), (_weighted_entry, "summary_stats")],
)
async def test_validation_false_on_another_origin_leaves_the_key_unknown_here(
    entry: Any,
    gated_field: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    elsewhere = "https://elsewhere.example.test/api/v1"
    scope_elsewhere = oo.credential_scope(elsewhere, _KEY_HEADERS)
    assert scope_elsewhere != oo.credential_scope(API, _KEY_HEADERS)
    oo.note_key_validation({"valid": True, "optimization_only": False}, scope_elsewhere)
    with caplog.at_level("WARNING", logger=oo.__name__):
        wire, _ = await _run_on_the_wire(entry, None, _KEY_HEADERS)
    assert [set(body) for _, _, body in wire] == [{"status"}]
    assert len(_skipped_warnings(caplog)) == 1


# ----------------------- a known-full mark from key validation expires (fake clock, no sleeps)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _fake_clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(oo, "_now", clock)
    return clock


async def _only_write(field: str, headers: dict[str, str] | None):
    """Send just the ``field`` write (``status``, ``measures`` or ``summary_stats``)."""
    calls = {
        "status": lambda a, t: a.update_config_run_status("c1", "completed"),
        "measures": lambda a, t: a.update_config_run_measures("c1", {"accuracy": 0.9}),
        "summary_stats": lambda a, t: t.update_trial_weighted_scores("c1", 0.5, {}, {}),
    }
    wire, _ = await _run_on_the_wire(calls[field], None, headers)
    return [body for _, _, body in wire]


@pytest.mark.asyncio
async def test_known_full_is_trusted_inside_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    clock = _fake_clock(monkeypatch)
    _validated({"valid": True, "optimization_only": False})
    clock.now += 59
    assert [set(b) for b in await _only_write("measures", _KEY_HEADERS)] == [
        {"measures"}
    ]


@pytest.mark.asyncio
async def test_known_full_expires_to_unknown_and_sends_status_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    clock = _fake_clock(monkeypatch)
    _validated({"valid": True, "optimization_only": False})
    clock.now += 61
    assert await _only_write("measures", _KEY_HEADERS) == []
    assert await _only_write("summary_stats", _KEY_HEADERS) == []
    status = await _only_write("status", _KEY_HEADERS)
    assert status == [{"status": "COMPLETED"}]


@pytest.mark.asyncio
async def test_a_new_validation_after_expiry_restores_full_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    clock = _fake_clock(monkeypatch)
    _validated({"valid": True, "optimization_only": False})
    clock.now += 61
    assert await _only_write("measures", _KEY_HEADERS) == []
    _validated({"valid": True, "optimization_only": False})
    assert [set(b) for b in await _only_write("measures", _KEY_HEADERS)] == [
        {"measures"}
    ]


def test_explicit_full_setting_is_not_expired_by_the_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(oo.ENV_VAR, raising=False)
    oo.reset_latch()
    clock = _fake_clock(monkeypatch)
    scope = oo.credential_scope(API, _KEY_HEADERS)
    clock.now += 10_000
    assert oo.full_mode_known(oo.Policy(False, scope)) is True
    monkeypatch.setenv(oo.ENV_VAR, "off")
    assert oo.full_mode_known(oo.Policy(None, scope)) is True
