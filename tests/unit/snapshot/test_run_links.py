"""Run snapshot links: what a connected run sends, when, and that it never hurts.

The run is real (decorator, orchestrator, session manager, request method). Only
the session calls and ``requests.Session.post`` are fakes; no socket is opened.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import socket
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import requests

import traigent
from tests.unit.certification.fakes import FakeG1Backend
from traigent.api.functions import with_usage
from traigent.api.types import OptimizationStatus
from traigent.certification import snapshot_binding
from traigent.cloud import backend_client
from traigent.cloud.auth import AuthManager
from traigent.cloud.backend_client import BackendIntegratedClient
from traigent.cloud.session_types import SessionCreationResult
from traigent.config.types import TraigentConfig
from traigent.core import run_snapshot_links
from traigent.core.backend_session_manager import BackendSessionManager
from traigent.core.orchestrator import OptimizationOrchestrator
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.snapshot import load_snapshot, lookup_run, publish_snapshot
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.lineage import CHECKOUT_FILE, read_checkout_parent
from traigent.snapshot.run_capture import (
    REASON_CODES,
    RunInputs,
    with_start_gaps,
)
from traigent.utils import optimization_only_egress as oo
from traigent.utils.exceptions import SnapshotBindingError
from traigent.utils.optimization_result_persistence import RESULT_RESET

_KEY = "tg_" + "z" * 61  # pragma: allowlist secret
_RUN_REF = "experiment_run_" + "a1" * 16
_PARENT_REF = "experiment_run_" + "b2" * 16
#: A connected run's server ID, as the result and the link request carry it.
_RUN_UUID = "0f6c2f7e-1d2b-4c3a-9e8f-0123456789ab"
_DIGEST = "sha256:" + "c3" * 32
_PROJECT = "proj-1"
_DATASET_CANARY = "DATASETCANARY question text"
_ANSWER_CANARY = "ANSWERCANARY"
_CHECKOUT_CANARY = "CHECKOUTCANARY"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    monkeypatch.setenv("TRAIGENT_COST_APPROVED", "true")
    monkeypatch.setenv("TRAIGENT_RUN_COST_LIMIT", "100.0")
    for name in (
        "TRAIGENT_API_KEY",
        "TRAIGENT_PROJECT_ID",
        "TRAIGENT_REQUIRE_CLOUD",
        "TRAIGENT_REQUIRE_RUN_ID",
        "TRAIGENT_OFFLINE",
        "TRAIGENT_OFFLINE_MODE",
        "TRAIGENT_OPTIMIZATION_ONLY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)

    def _no_socket(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("real network access")

    monkeypatch.setattr(socket.socket, "connect", _no_socket)


class _Response:
    def __init__(self, status: int, body: Any = None) -> None:
        self.status_code = status
        self.headers: dict[str, str] = {}
        self.text = ""
        self._body = body

    def json(self) -> Any:
        if self._body is None:
            raise ValueError("no body")
        return self._body


_ECHO = object()


def _ok() -> _Response:
    """A 200 confirming whatever link was sent."""
    return _Response(200, _ECHO)


def _envelope(link: dict[str, Any]) -> dict[str, Any]:
    return {
        "success": True,
        "message": "Run snapshot links",
        "data": {link["phase"]: {"snapshot_id": link.get("snapshot_id")}},
    }


class _Backend:
    """Records, in one list, the session calls and every link request."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        respond: Any = _ok,
        run_ref: str | None = _RUN_REF,
        project_id: str | None = _PROJECT,
        finalizes: bool = True,
    ) -> None:
        self.events: list[str] = []
        self.requests: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

        async def _accept(_self: Any, _api_key: str) -> None:
            return None

        monkeypatch.setattr(AuthManager, "_validate_api_key_with_backend", _accept)
        real = BackendIntegratedClient(api_key=_KEY)
        client = Mock(spec=BackendIntegratedClient)
        client.project_id = None
        client.auth_manager = Mock(has_api_key=Mock(return_value=True))
        client.auth = None

        def _create(*_args: Any, **_kwargs: Any) -> SessionCreationResult:
            self.events.append("create")
            return SessionCreationResult.connected(
                session_id="session-1", project_id=project_id
            )

        def _finalize(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            self.events.append("finalize")
            if not finalizes:
                raise requests.ConnectionError("gone")
            return {"success": True}

        def _post(url: str, **kwargs: Any) -> _Response:
            self.events.append(f"link:{kwargs['json']['phase']}")
            self.requests.append((url, json.loads(json.dumps(kwargs["json"])), kwargs))
            response = respond()
            if response._body is _ECHO:
                return _Response(200, _envelope(kwargs["json"]))
            return response

        slots = itertools.count()
        client.request_trial_slot.side_effect = lambda _session: f"trial-{next(slots)}"
        client.register_trial_start.return_value = True
        client.submit_result.return_value = True
        client.create_session.side_effect = _create
        client.finalize_session_sync.side_effect = _finalize
        client.get_session_mapping.return_value = Mock(
            experiment_run_id=run_ref, experiment_id="experiment-1"
        )
        client.record_run_snapshot_link.side_effect = real.record_run_snapshot_link
        monkeypatch.setattr(
            BackendSessionManager,
            "create_backend_client",
            staticmethod(lambda _config: client),
        )
        monkeypatch.setattr(requests.Session, "post", staticmethod(_post))

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [body for _url, body, _kwargs in self.requests]


def _agent(
    store: Any, *, during: Any = None, mutate: bool = False, **execution: Any
) -> Any:
    calls: list[int] = []

    def _plain(text: str) -> Any:
        if during is not None:
            during()
        return with_usage(_ANSWER_CANARY, total_cost=0.0)

    def _mutating(text: str) -> Any:
        calls.append(1)  # the agent's bound state changes while it runs
        return with_usage(_ANSWER_CANARY, total_cost=0.0)

    decorate = traigent.optimize(
        eval_dataset=Dataset(
            [EvaluationExample({"text": _DATASET_CANARY}, _ANSWER_CANARY)],
            name="links",
        ),
        objectives=["accuracy"],
        configuration_space={"temperature": [0.1, 0.2]},
        scoring_function=lambda prediction, expected: (
            1.0 if prediction == expected else 0.0
        ),
        execution={"snapshot_store": store, **execution},
    )
    return decorate(_mutating if mutate else _plain)


def _run(agent: Any, **kwargs: Any) -> Any:
    return agent.optimize_sync(algorithm="grid", max_trials=2, **kwargs)


@pytest.fixture
def store(tmp_path: Path) -> LocalDirStore:
    return LocalDirStore(tmp_path / "store")


def _checkout(directory: Path, parent: Any = _PARENT_REF, **extra: Any) -> Path:
    path = directory / CHECKOUT_FILE
    path.write_text(
        json.dumps(
            {
                "format": "tco1",
                "snapshot_id": _DIGEST,
                "parent_run_ref": parent,
                **extra,
            }
        )
    )
    return path


# ---- order and bodies


def test_links_are_sent_after_registration_and_before_finalize(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    backend = _Backend(monkeypatch)
    during = lambda: backend.events.append("trial")  # noqa: E731
    result = _run(_agent(store, during=during))

    order = [event for event in backend.events if event != "trial"]
    assert order == ["create", "link:start", "link:end", "finalize"]
    assert backend.events.index("link:start") < backend.events.index("trial")
    assert backend.bodies == [
        {
            "phase": "start",
            "snapshot_id": result.snapshot_start_ref.manifest_digest,
            "status": result.snapshot_start_status,
            "reasons": list(result.snapshot_start_reasons),
        },
        {
            "phase": "end",
            "snapshot_id": result.snapshot_ref.manifest_digest,
            "status": result.snapshot_status,
            "reasons": list(result.snapshot_reasons),
        },
    ]
    assert all(url.startswith("https://") for url, _b, _k in backend.requests)
    assert backend.requests[0][0].endswith(
        f"/api/v1/projects/{_PROJECT}/experiment-runs/{_RUN_REF}/snapshot-links"
    )
    assert all(kw["timeout"] == 5.0 for _u, _b, kw in backend.requests)
    assert all(kw["allow_redirects"] is False for _u, _b, kw in backend.requests)
    assert result.snapshot_start_link_status == "recorded"
    assert result.snapshot_end_link_status == "recorded"


def test_no_content_path_locator_or_credential_is_sent(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore, tmp_path: Path
) -> None:
    backend = _Backend(monkeypatch)
    _checkout(tmp_path)
    result = _run(_agent(store))

    assert len(backend.requests) == 2
    sent = "".join(url + json.dumps(body) for url, body, _ in backend.requests)
    for canary in (
        _DATASET_CANARY,
        _ANSWER_CANARY,
        _KEY,
        str(tmp_path),
        "store",
        "test_run_links",
        "prediction",
        result.snapshot_ref.locator,
        _DIGEST,  # the checkout file's snapshot ID is not forwarded
    ):
        assert canary not in sent
    assert set(backend.bodies[0]) == {
        "phase",
        "snapshot_id",
        "status",
        "reasons",
        "parent_run_ref",
    }
    assert set(backend.bodies[1]) == {"phase", "snapshot_id", "status", "reasons"}


def test_an_unfaithful_value_reads_the_same_locally_in_the_link_and_in_the_index(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    backend = _Backend(monkeypatch)
    held = object()  # scorer state that cannot be stored faithfully

    def scorer(prediction: str, expected: str) -> float:
        return 1.0 if held and prediction == expected else 0.0

    def plain(text: str) -> Any:
        return with_usage(_ANSWER_CANARY, total_cost=0.0)

    agent = traigent.optimize(
        eval_dataset=Dataset(
            [EvaluationExample({"text": "q"}, _ANSWER_CANARY)], name="unfaithful"
        ),
        objectives=["accuracy"],
        configuration_space={"temperature": [0.1, 0.2]},
        scoring_function=scorer,
        execution={"snapshot_store": store},
    )(plain)
    result = _run(agent)

    start, end = backend.bodies
    local = [
        (result.snapshot_start_status, result.snapshot_start_reasons),
        (result.snapshot_status, result.snapshot_reasons),
    ]
    assert all("EVALUATOR_NOT_CAPTURED" in reasons for _status, reasons in local)
    assert [(b["status"], tuple(b["reasons"])) for b in (start, end)] == local
    for run_id in (result.optimization_id, result.experiment_run_id):
        found = lookup_run(store, run_id)
        assert found.start is not None and found.end is not None
        assert [(r.status, r.reasons) for r in (found.start, found.end)] == local


def test_end_snapshot_content_equals_a_capture_of_the_returned_result(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    built: list[RunInputs] = []
    original = RunInputs.build

    def _build(self: RunInputs, **kwargs: Any) -> Any:
        built.append(self)
        return original(self, **kwargs)

    monkeypatch.setattr(RunInputs, "build", _build)
    _Backend(monkeypatch)
    result = _run(_agent(store))

    assert len(built) == 2  # start, and one end capture only
    linked = load_snapshot(store, result.snapshot_ref.manifest_digest)
    after = original(built[-1], result=result)
    assert linked.manifest["parts"] == after.manifest["parts"]
    assert linked.manifest["fingerprints"] == after.manifest["fingerprints"]


# ---- the run index carries the server ID


def test_a_failed_start_still_links_and_indexes_the_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _FirstWriteFails(LocalDirStore):
        failed = False

        def create_if_absent(self, key: str, data: bytes, **kwargs: Any) -> Any:
            if not self.failed:
                self.failed = True
                raise OSError("unreachable")
            return super().create_if_absent(key, data, **kwargs)

    store = _FirstWriteFails(tmp_path / "store")
    backend = _Backend(monkeypatch)
    result = _run(_agent(store))
    assert [body["phase"] for body in backend.bodies] == ["end"]
    assert backend.bodies[0]["snapshot_id"] == result.snapshot_ref.manifest_digest
    assert result.snapshot_status == "partial"
    assert "START_NOT_CAPTURED" in result.snapshot_reasons
    own = [r for r in result.snapshot_reasons if r != "START_NOT_CAPTURED"]
    assert backend.bodies[0]["reasons"] == own
    assert backend.bodies[0]["status"] == ("partial" if own else "complete")
    assert "START_NOT_CAPTURED" not in json.dumps(backend.bodies)
    assert result.snapshot_start_link_status == "not_recorded"
    assert result.snapshot_end_link_status == "recorded"
    ids = (result.optimization_id, result.experiment_run_id)
    assert all(ids)
    for run_id in ids:
        found = lookup_run(store, run_id)
        assert found.start is None
        assert found.end is not None
        assert found.end.snapshot_id == result.snapshot_ref.manifest_digest
        assert list(found.end.reasons) == own


@pytest.mark.parametrize("certificate", [False, True])
def test_every_id_of_a_connected_run_finds_records_with_its_server_id(
    monkeypatch: pytest.MonkeyPatch,
    store: LocalDirStore,
    _ready: None,
    certificate: bool,
) -> None:
    _Backend(monkeypatch, run_ref=_RUN_UUID)

    result = _run(_agent(store, snapshot_certificate=certificate))

    for run_id in (result.optimization_id, _RUN_UUID):
        found = lookup_run(store, run_id)
        for phase, ref in (
            (found.start, result.snapshot_start_ref),
            (found.end, result.snapshot_ref),
        ):
            assert phase is not None
            assert phase.snapshot_id == ref.manifest_digest
            assert phase.server_run_id == _RUN_UUID
            assert phase.under_server_id is (run_id == _RUN_UUID)


def test_a_run_that_could_not_be_closed_is_still_indexed_under_its_server_id(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    def _gone() -> Any:
        raise requests.ConnectionError("gone")

    _Backend(monkeypatch, run_ref=_RUN_UUID, respond=_gone, finalizes=False)

    result = _run(_agent(store))

    assert result.experiment_run_id is None
    end = lookup_run(store, _RUN_UUID).end
    assert end is not None and end.snapshot_id == result.snapshot_ref.manifest_digest


def test_an_offline_run_records_no_server_id(store: LocalDirStore) -> None:
    result = _run(_agent(store, offline=True))

    end = lookup_run(store, result.optimization_id).end
    assert end is not None and end.server_run_id is None


# ---- the parent run reference


def test_checkout_file_of_the_working_directory_names_the_parent(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore, tmp_path: Path
) -> None:
    backend = _Backend(monkeypatch)
    _checkout(tmp_path)
    _run(_agent(store))
    assert backend.bodies[0]["parent_run_ref"] == _PARENT_REF
    assert "parent_run_ref" not in backend.bodies[1]


@pytest.mark.parametrize(
    "content",
    [
        "not json " + _CHECKOUT_CANARY,
        "[]",
        json.dumps({"format": "tco1", "parent_run_ref": _PARENT_REF}),
        json.dumps(
            {"format": "tco2", "snapshot_id": _DIGEST, "parent_run_ref": _PARENT_REF}
        ),
        json.dumps(
            {"format": "tco1", "snapshot_id": "x", "parent_run_ref": _PARENT_REF}
        ),
        json.dumps(
            {
                "format": "tco1",
                "snapshot_id": _DIGEST,
                "parent_run_ref": _CHECKOUT_CANARY,
            }
        ),
        json.dumps(
            {
                "format": "tco1",
                "snapshot_id": _DIGEST,
                "parent_run_ref": _PARENT_REF + "\n",
            }
        ),
        json.dumps(
            {
                "format": "tco1",
                "snapshot_id": _DIGEST,
                "parent_run_ref": _PARENT_REF,
                "extra": 1,
            }
        ),
        '{"format":"tco1","format":"tco1","snapshot_id":"'
        + _DIGEST
        + '","parent_run_ref":"'
        + _PARENT_REF
        + '"}',
        # well formed, but over the size limit
        json.dumps(
            {"format": "tco1", "snapshot_id": _DIGEST, "parent_run_ref": _PARENT_REF}
        )
        + " " * 2000,
        "[" * 1000,
    ],
)
def test_malformed_checkout_files_are_ignored_silently(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, content: str
) -> None:
    (tmp_path / CHECKOUT_FILE).write_text(content)
    with caplog.at_level(logging.DEBUG):
        assert read_checkout_parent() is None  # unusable: nothing is claimed
    assert _CHECKOUT_CANARY not in caplog.text


def test_checkout_file_must_be_a_regular_file_in_this_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "elsewhere"
    real.mkdir()
    target = _checkout(real)
    (tmp_path / CHECKOUT_FILE).symlink_to(target)
    assert read_checkout_parent() is None
    (tmp_path / CHECKOUT_FILE).unlink()
    (tmp_path / CHECKOUT_FILE).mkdir()
    assert read_checkout_parent() is None

    child = real / "child"  # no upward search
    child.mkdir()
    monkeypatch.chdir(child)
    assert read_checkout_parent() == {
        "parent_snapshot_id": None,
        "parent_run_ref": None,
    }
    monkeypatch.chdir(real)
    assert read_checkout_parent() == {
        "parent_snapshot_id": _DIGEST,
        "parent_run_ref": _PARENT_REF,
    }
    _checkout(real, parent=None)  # restored offline: only the snapshot is known
    assert read_checkout_parent() == {
        "parent_snapshot_id": _DIGEST,
        "parent_run_ref": None,
    }


# ---- nothing is sent


def test_offline_run_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    backend = _Backend(monkeypatch)
    result = _run(_agent(store, offline=True))
    assert backend.requests == []
    assert result.snapshot_ref is not None
    assert result.snapshot_start_link_status is None
    assert result.snapshot_end_link_status is None


def test_run_without_a_run_id_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    backend = _Backend(monkeypatch, run_ref=None)
    result = _run(_agent(store))
    assert backend.requests == []
    assert result.snapshot_end_link_status is None


def test_session_manager_sends_no_link_once_egress_is_forbidden() -> None:
    client = Mock()
    client.get_session_mapping.return_value = Mock(experiment_run_id=_RUN_REF)
    client.project_id = _PROJECT
    client.record_run_snapshot_link.return_value = "recorded"
    config = TraigentConfig()
    manager = BackendSessionManager(
        backend_client=client,
        traigent_config=config,
        objectives=["accuracy"],
        objective_schema=None,
        optimizer=Mock(),
        optimization_id="links",
        optimization_status=OptimizationStatus.RUNNING,
    )
    assert manager.send_snapshot_link("session-1", {}) == "recorded"
    client.record_run_snapshot_link.reset_mock()
    config.no_egress = True
    assert manager.send_snapshot_link("session-1", {}) is None
    client.record_run_snapshot_link.assert_not_called()


@pytest.mark.parametrize(
    "kwargs", [{"project_id": None}, {"run_ref": "not-a-run-reference"}]
)
def test_link_without_a_usable_address_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore, kwargs: dict[str, Any]
) -> None:
    backend = _Backend(monkeypatch, **kwargs)
    result = _run(_agent(store))
    assert backend.requests == []
    assert result.snapshot_start_link_status == "not_recorded"
    assert result.snapshot_end_link_status == "not_recorded"


_LINK = {
    "phase": "start",
    "snapshot_id": _DIGEST,
    "status": "partial",
    "reasons": ["NO_SEED"],
    "parent_run_ref": _PARENT_REF,
}
_LINK_URL = (
    f"https://api.example.test/api/v1/projects/{_PROJECT}"
    f"/experiment-runs/{_RUN_REF}/snapshot-links"
)


def test_optimization_only_allows_the_link_with_the_contract_fields_only(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore, tmp_path: Path
) -> None:
    backend = _Backend(monkeypatch)
    monkeypatch.setenv("TRAIGENT_OPTIMIZATION_ONLY", "true")
    _checkout(tmp_path)
    result = _run(_agent(store))
    assert [body["phase"] for body in backend.bodies] == ["start", "end"]
    assert backend.bodies[0]["parent_run_ref"] == _PARENT_REF
    assert result.snapshot_end_link_status == "recorded"

    extra = {**_LINK, "locator": "s3://bucket/x", "note": _CHECKOUT_CANARY}
    assert oo.project_for_send(oo.PHASE_RUN_SNAPSHOT_LINK, extra, explicit=True) == (
        _LINK
    )
    end = oo.project_for_send(
        oo.PHASE_RUN_SNAPSHOT_LINK, {**_LINK, "phase": "end"}, explicit=True
    )
    assert "parent_run_ref" not in end
    # The outgoing check admits exactly that body and nothing added to it.
    judge = {"headers": {}, "explicit": True}
    oo.enforce_outgoing("POST", _LINK_URL, body=json.dumps(_LINK), **judge)
    with pytest.raises(oo.OptimizationOnlyRefusal):
        oo.enforce_outgoing("POST", _LINK_URL, body=json.dumps(extra), **judge)


def test_the_client_projects_the_link_when_opted_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _accept(_self: Any, _api_key: str) -> None:
        return None

    sent: list[Any] = []

    def _post(_url: str, **kwargs: Any) -> _Response:
        sent.append(kwargs["json"])
        return _Response(200, _envelope(kwargs["json"]))

    monkeypatch.setattr(AuthManager, "_validate_api_key_with_backend", _accept)
    monkeypatch.setattr(requests.Session, "post", staticmethod(_post))
    client = BackendIntegratedClient(api_key=_KEY, optimization_only=True)
    extra = {**_LINK, "note": _CHECKOUT_CANARY}
    assert client.record_run_snapshot_link(_PROJECT, _RUN_REF, extra) == "recorded"
    assert sent == [_LINK]


@pytest.mark.parametrize(
    "change",
    [
        {"phase": "middle"},
        {"snapshot_id": "sha256:short"},
        {"status": "complete"},
        {"reasons": []},
        {"reasons": ["free text"]},
        {"reasons": ["NO_SEED", "NO_SEED"]},
        {"parent_run_ref": "some text"},
    ],
)
def test_optimization_only_refuses_a_link_outside_the_contract(
    change: dict[str, Any],
) -> None:
    with pytest.raises(oo.MetadataContractViolation):
        oo.project_for_send(
            oo.PHASE_RUN_SNAPSHOT_LINK, {**_LINK, **change}, explicit=True
        )


def test_egress_reason_codes_match_the_capture_codes() -> None:
    assert oo.SNAPSHOT_LINK_REASONS == REASON_CODES


# ---- a gap at the start stays a gap


def test_end_status_keeps_what_the_start_lacked(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    def _status(snapshot: Any) -> Any:
        # As if a lockfile and a seed appeared during the run.
        start = "trials/trials.jsonl" not in snapshot.parts
        return ("partial", ("NO_LOCKFILE",)) if start else ("complete", ())

    monkeypatch.setattr("traigent.snapshot.run_capture.snapshot_status", _status)
    backend = _Backend(monkeypatch)
    result = _run(_agent(store))
    assert (result.snapshot_status, result.snapshot_reasons) == (
        "partial",
        ("NO_LOCKFILE",),
    )
    assert backend.bodies[1]["status"] == "partial"
    assert backend.bodies[1]["reasons"] == ["NO_LOCKFILE"]


def test_certificate_mode_end_status_keeps_what_the_start_lacked(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore, _ready: None
) -> None:
    def _status(snapshot: Any) -> Any:
        start = "trials/trials.jsonl" not in snapshot.parts
        return ("partial", ("NO_LOCKFILE",)) if start else ("complete", ())

    monkeypatch.setattr(snapshot_binding, "snapshot_status", _status)
    _Backend(monkeypatch)
    result = _run(_agent(store, snapshot_certificate=True))
    assert result.snapshot_reasons == ("NO_LOCKFILE",)


def test_trials_not_captured_is_not_carried_from_the_start() -> None:
    assert with_start_gaps(("TRIALS_NOT_CAPTURED",), ("complete", ())) == (
        "complete",
        (),
    )
    assert with_start_gaps((), ("partial", ("TRIALS_NOT_CAPTURED",))) == (
        "partial",
        ("TRIALS_NOT_CAPTURED",),
    )


def test_a_failed_start_capture_never_ends_complete(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    calls: list[int] = []

    def _fail_first(target: Any, snapshot: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("no space")
        return publish_snapshot(target, snapshot, **kwargs)

    monkeypatch.setattr("traigent.snapshot.run_capture.publish_snapshot", _fail_first)
    backend = _Backend(monkeypatch)
    result = _run(_agent(store))
    assert result.snapshot_status == "partial"
    assert "START_NOT_CAPTURED" in result.snapshot_reasons
    assert [body["phase"] for body in backend.bodies] == ["end"]


def test_failed_capture_sends_no_link(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    backend = _Backend(monkeypatch)
    monkeypatch.setattr(
        "traigent.snapshot.run_capture.publish_snapshot",
        Mock(side_effect=OSError("no space")),
    )
    result = _run(_agent(store))
    assert backend.requests == []
    assert result.snapshot_status == "unavailable"
    assert result.snapshot_start_link_status == "not_recorded"
    assert result.snapshot_end_link_status == "not_recorded"


def test_failed_run_sends_only_the_start_link(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    backend = _Backend(monkeypatch)

    async def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(OptimizationOrchestrator, "_run_optimization_loop", _boom)
    with pytest.raises(Exception, match="boom"):
        _run(_agent(store))
    assert backend.events == ["create", "link:start", "finalize"]


# ---- a link never hurts the run


def _raise(error: BaseException) -> Any:
    def _respond() -> _Response:
        raise error

    return _respond


_WARNING = {
    "conflict": (
        "Snapshot link conflict: a different link is already recorded or the "
        "run is closed; the run continues."
    ),
    "unknown": "Snapshot link outcome unknown; the run continues.",
    "not_recorded": "Snapshot link not recorded; the run continues.",
}


def _link_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    messages = [record.getMessage() for record in caplog.records]
    return [message for message in messages if "Snapshot link" in message]


def _then(*answers: Any) -> Any:
    """Each link gets the same answers, in order, attempt by attempt."""
    queue: list[Any] = []

    def _respond() -> _Response:
        if not queue:
            queue.extend(answers)
        answer = queue.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    return _respond


_TIMEOUT = requests.exceptions.Timeout()
_DROPPED = requests.exceptions.ConnectionError()


@pytest.mark.parametrize(
    "respond, attempts, outcome",
    [
        (_raise(_TIMEOUT), 2, "unknown"),
        (_raise(_DROPPED), 2, "unknown"),
        (_raise(requests.exceptions.ChunkedEncodingError()), 2, "unknown"),
        (_then(_TIMEOUT, _Response(500)), 2, "unknown"),
        (_then(_DROPPED, _Response(401)), 2, "unknown"),
        (lambda: _Response(502), 2, "unknown"),
        (lambda: _Response(504), 2, "unknown"),
        (_raise(ValueError(_CHECKOUT_CANARY)), 1, "unknown"),
        (lambda: _Response(400), 1, "not_recorded"),
        (lambda: _Response(401), 1, "not_recorded"),
        (lambda: _Response(403), 1, "not_recorded"),
        (lambda: _Response(404), 1, "not_recorded"),
        (lambda: _Response(429), 2, "not_recorded"),
        (lambda: _Response(500), 2, "not_recorded"),
        (lambda: _Response(503), 2, "not_recorded"),
        (lambda: _Response(302), 1, "not_recorded"),
        (lambda: _Response(200), 2, "unknown"),
        (lambda: _Response(200, {"success": False}), 2, "unknown"),
        (lambda: _Response(200, _envelope({"phase": "other"})), 2, "unknown"),
        (lambda: _Response(200, {"success": True, "data": []}), 2, "unknown"),
    ],
    ids=[
        "timeout",
        "dropped",
        "cut-answer",
        "timeout-then-500",
        "dropped-then-401",
        "502",
        "504",
        "exception",
        "400",
        "401",
        "403",
        "404",
        "429",
        "500",
        "503",
        "redirect",
        "empty-200",
        "refusing-200",
        "other-link-200",
        "no-message-200",
    ],
)
def test_a_link_that_fails_changes_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
    store: LocalDirStore,
    caplog: pytest.LogCaptureFixture,
    respond: Any,
    attempts: int,
    outcome: str,
) -> None:
    backend = _Backend(monkeypatch, respond=respond)
    with caplog.at_level(logging.WARNING):
        result = _run(_agent(store))

    assert [body["phase"] for body in backend.bodies] == ["start"] * attempts + [
        "end"
    ] * attempts
    assert backend.bodies[0] == backend.bodies[attempts - 1]  # same body again
    assert backend.bodies[attempts] == backend.bodies[-1]
    assert len(result.trials) == 2 and result.best_config is not None
    assert result.status == "completed"
    assert result.snapshot_status in {"complete", "partial"}
    assert result.snapshot_start_link_status == outcome
    assert result.snapshot_end_link_status == outcome
    assert backend.events[-1] == "finalize"
    # Both links failed the same way: said once for the run.
    assert _link_warnings(caplog) == [_WARNING[outcome]]
    assert _CHECKOUT_CANARY not in caplog.text


_NO_ADDRESS = _Response(404)


@pytest.mark.parametrize(
    "end, outcome",
    [
        (_Response(403), "not_recorded"),  # another refusal with the same text
        (_Response(409), "conflict"),
        (_Response(502), "unknown"),
        (_TIMEOUT, "unknown"),
    ],
    ids=["403", "409", "502", "timeout"],
)
def test_another_failure_at_the_end_of_the_run_is_still_said(
    monkeypatch: pytest.MonkeyPatch,
    store: LocalDirStore,
    caplog: pytest.LogCaptureFixture,
    end: Any,
    outcome: str,
) -> None:
    backend = _Backend(monkeypatch, respond=_then(_NO_ADDRESS, end, end))
    with caplog.at_level(logging.WARNING):
        result = _run(_agent(store))
    assert {body["phase"] for body in backend.bodies} == {"start", "end"}
    assert result.snapshot_start_link_status == "not_recorded"
    assert result.snapshot_end_link_status == outcome
    assert _link_warnings(caplog) == [_WARNING["not_recorded"], _WARNING[outcome]]


def test_a_failure_only_at_the_end_is_said(
    monkeypatch: pytest.MonkeyPatch,
    store: LocalDirStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _Backend(monkeypatch, respond=_then(_ok(), _NO_ADDRESS))
    with caplog.at_level(logging.WARNING):
        _run(_agent(store))
    assert _link_warnings(caplog) == [_WARNING["not_recorded"]]


@pytest.mark.parametrize("same_agent", [True, False])
def test_the_next_run_says_it_again(
    monkeypatch: pytest.MonkeyPatch,
    store: LocalDirStore,
    caplog: pytest.LogCaptureFixture,
    same_agent: bool,
) -> None:
    backend = _Backend(monkeypatch, respond=lambda: _NO_ADDRESS)
    agent = _agent(store)
    with caplog.at_level(logging.WARNING):
        _run(agent)
        _run(agent if same_agent else _agent(store))
    assert [body["phase"] for body in backend.bodies] == ["start", "end"] * 2
    assert _link_warnings(caplog) == [_WARNING["not_recorded"]] * 2


@pytest.mark.parametrize(
    "second, outcome", [(_ok(), "recorded"), (_Response(409), "conflict")]
)
def test_a_retry_after_a_lost_answer_settles_the_outcome(
    monkeypatch: pytest.MonkeyPatch,
    store: LocalDirStore,
    second: _Response,
    outcome: str,
) -> None:
    backend = _Backend(monkeypatch, respond=_then(_TIMEOUT, second))
    result = _run(_agent(store))
    assert len(backend.bodies) == 4
    assert result.snapshot_start_link_status == outcome
    assert result.snapshot_end_link_status == outcome


def test_conflict_is_reported_and_not_retried(
    monkeypatch: pytest.MonkeyPatch,
    store: LocalDirStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend = _Backend(monkeypatch, respond=lambda: _Response(409))
    with caplog.at_level(logging.WARNING):
        result = _run(_agent(store))
    assert [body["phase"] for body in backend.bodies] == ["start", "end"]
    assert result.snapshot_start_link_status == "conflict"
    assert result.snapshot_end_link_status == "conflict"
    assert _link_warnings(caplog) == [_WARNING["conflict"]]


def test_a_slow_start_link_does_not_use_up_the_run_timeout(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    def _slow() -> _Response:
        time.sleep(1.5)
        return _ok()

    _Backend(monkeypatch, respond=_slow)
    result = _run(_agent(store), timeout=1.0)
    assert len(result.trials) == 2


def test_input_change_during_the_run_is_in_the_end_link(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    backend = _Backend(monkeypatch)
    result = _run(_agent(store, mutate=True))
    assert "INPUT_CHANGED_DURING_RUN" not in backend.bodies[0]["reasons"]
    assert backend.bodies[1]["status"] == "partial"
    assert "INPUT_CHANGED_DURING_RUN" in backend.bodies[1]["reasons"]
    assert "INPUT_CHANGED_DURING_RUN" in result.snapshot_reasons


# ---- certificate mode


@pytest.fixture
def _ready(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeG1Backend()
    monkeypatch.setattr(snapshot_binding, "default_transport", lambda: fake)


@pytest.mark.parametrize("respond", [_ok, lambda: _Response(500)])
def test_certificate_mode_links_the_start_and_gains_no_refusal(
    monkeypatch: pytest.MonkeyPatch,
    store: LocalDirStore,
    _ready: None,
    respond: Any,
) -> None:
    backend = _Backend(monkeypatch, respond=respond)
    result = _run(_agent(store, snapshot_certificate=True))
    assert {body["phase"] for body in backend.bodies} == {"start"}
    assert backend.bodies[0]["snapshot_id"] == (
        result.snapshot_start_ref.manifest_digest
    )
    assert result.client_evidence_path is not None
    assert result.snapshot_start_link_status in {"recorded", "not_recorded"}
    assert result.snapshot_end_link_status is None


def test_certificate_mode_still_refuses_drift_after_the_run(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore, _ready: None
) -> None:
    backend = _Backend(monkeypatch)
    agent = _agent(store, snapshot_certificate=True, mutate=True)
    with pytest.raises(SnapshotBindingError) as caught:
        _run(agent)
    assert caught.value.code == "SNAPSHOT_INPUT_DRIFT"
    assert [body["phase"] for body in backend.bodies] == ["start"]


# ---- closed fields in every mode, the limit, cancellation


def _client(
    monkeypatch: pytest.MonkeyPatch, respond: Any, **options: Any
) -> tuple[BackendIntegratedClient, list[tuple[Any, dict[str, Any]]]]:
    async def _accept(_self: Any, _api_key: str) -> None:
        return None

    sent: list[tuple[Any, dict[str, Any]]] = []

    def _post(_url: str, **kwargs: Any) -> Any:
        sent.append((kwargs["json"], kwargs))
        response = respond()
        if response._body is _ECHO:
            return _Response(200, _envelope(kwargs["json"]))
        return response

    monkeypatch.setattr(AuthManager, "_validate_api_key_with_backend", _accept)
    monkeypatch.setattr(requests.Session, "post", staticmethod(_post))
    return BackendIntegratedClient(api_key=_KEY, **options), sent


def test_only_the_contract_fields_are_sent_in_the_ordinary_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, sent = _client(monkeypatch, _ok)
    extra = {**_LINK, "customer_name": _CHECKOUT_CANARY}
    assert client.record_run_snapshot_link(_PROJECT, _RUN_REF, extra) == "recorded"
    assert [body for body, _ in sent] == [_LINK]


@pytest.mark.parametrize(
    "change", [{"reasons": [_CHECKOUT_CANARY]}, {"parent_run_ref": "Alice"}]
)
def test_an_invalid_value_refuses_the_send_in_the_ordinary_mode(
    monkeypatch: pytest.MonkeyPatch, change: dict[str, Any]
) -> None:
    client, sent = _client(monkeypatch, _ok)
    with pytest.raises(oo.MetadataContractViolation):
        client.record_run_snapshot_link(_PROJECT, _RUN_REF, {**_LINK, **change})
    assert sent == []


def test_the_one_retry_does_not_depend_on_the_client_retry_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, sent = _client(monkeypatch, _raise(_TIMEOUT))
    client.max_retries = 0
    assert client.record_run_snapshot_link(_PROJECT, _RUN_REF, _LINK) == "unknown"
    assert [body for body, _ in sent] == [_LINK, _LINK]


def test_no_attempt_starts_after_the_total_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend_client, "SNAPSHOT_LINK_TOTAL_SECONDS", 0.2)

    def _slow_drop() -> Any:
        time.sleep(0.3)
        raise _DROPPED

    client, sent = _client(monkeypatch, _slow_drop)
    assert client.record_run_snapshot_link(_PROJECT, _RUN_REF, _LINK) == "unknown"
    assert len(sent) == 1
    assert 0 < sent[0][1]["timeout"] <= 0.2


class _Stall:
    """A server that does not answer one request until released.

    It holds far longer than any bound asserted below, so a wait on it is seen
    even on a loaded machine.
    """

    def __init__(self, *stalled: int) -> None:
        self.release = threading.Event()
        self.entered = threading.Event()
        self.calls = 0
        self.stalled = stalled

    def __call__(self) -> _Response:
        self.calls += 1
        if self.calls in self.stalled:
            self.entered.set()
            self.release.wait(90)
        return _ok()


def test_a_stalled_link_is_unknown_at_the_limit_and_the_loop_stays_free(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    monkeypatch.setattr(run_snapshot_links, "SNAPSHOT_LINK_TOTAL_SECONDS", 1.0)
    stall = _Stall(1, 2)
    backend = _Backend(monkeypatch, respond=stall)
    ticks: list[float] = []
    agent = _agent(store)

    async def _main() -> Any:
        async def _tick() -> None:
            while True:
                if stall.entered.is_set():
                    ticks.append(time.monotonic())
                await asyncio.sleep(0.05)

        ticker = asyncio.create_task(_tick())
        try:
            return await agent.optimize(algorithm="grid", max_trials=2)
        finally:
            ticker.cancel()

    began = time.monotonic()
    try:
        result = asyncio.run(_main())
        elapsed = time.monotonic() - began
    finally:
        stall.release.set()
    assert elapsed < 60  # two 1 s limits, not two 90 s stalls
    assert len(ticks) > 10  # the loop ran while the request was stalled
    assert result.snapshot_start_link_status == "unknown"
    assert result.snapshot_end_link_status == "unknown"
    assert backend.events.index("link:end") < backend.events.index("finalize")


@pytest.mark.parametrize("stalled_call", [1, 2], ids=["start", "end"])
def test_cancelling_during_a_stalled_link_cancels_promptly(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore, stalled_call: int
) -> None:
    # A cancelled start link is abandoned at once, whatever its limit. A cancelled
    # end link is still waited for, within its limit, before finalize.
    limit = 90.0 if stalled_call == 1 else 2.0
    monkeypatch.setattr(run_snapshot_links, "SNAPSHOT_LINK_TOTAL_SECONDS", limit)
    stall = _Stall(stalled_call)
    backend = _Backend(monkeypatch, respond=stall)
    agent = _agent(store)
    cancelled_at: list[float] = []

    async def _main() -> Any:
        task = asyncio.create_task(agent.optimize(algorithm="grid", max_trials=2))
        while not stall.entered.is_set():
            await asyncio.sleep(0.02)
        cancelled_at.append(time.monotonic())
        task.cancel()
        return await task

    try:
        result = asyncio.run(_main())
        waited = time.monotonic() - cancelled_at[0]
    finally:
        stall.release.set()
    # Not swallowed: the run ends as cancelled.
    assert result.status == "cancelled"
    assert result.stop_reason == "user_cancelled"
    assert waited < 60
    if stalled_call == 1:  # abandoned while on its way
        assert result.snapshot_start_link_status == "unknown"
    # The end link is sent once and settles before finalize.
    assert backend.events.count("link:end") == 1
    assert backend.events.index("link:end") < backend.events.index("finalize")
    assert result.snapshot_end_link_status in {"recorded", "unknown"}


def test_a_second_cancel_during_the_end_link_propagates(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    monkeypatch.setattr(run_snapshot_links, "SNAPSHOT_LINK_TOTAL_SECONDS", 90.0)
    stall = _Stall(2)
    _Backend(monkeypatch, respond=stall)
    agent = _agent(store)
    cancelled_at: list[float] = []

    async def _main() -> None:
        task = asyncio.create_task(agent.optimize(algorithm="grid", max_trials=2))
        while not stall.entered.is_set():
            await asyncio.sleep(0.02)
        task.cancel()
        await asyncio.sleep(0.3)
        cancelled_at.append(time.monotonic())
        task.cancel()
        await task

    try:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(_main())
        assert time.monotonic() - cancelled_at[0] < 60
    finally:
        stall.release.set()


# ---- what the result says when preparing or sending raises


@pytest.mark.parametrize(
    "target, start, end",
    [
        ("body", "not_recorded", "not_recorded"),
        ("send", "unknown", "unknown"),
    ],
)
def test_a_raise_while_linking_is_reported_on_the_result(
    monkeypatch: pytest.MonkeyPatch,
    store: LocalDirStore,
    target: str,
    start: str,
    end: str,
) -> None:
    _Backend(monkeypatch)
    failing = Mock(side_effect=RuntimeError(_CHECKOUT_CANARY))
    if target == "body":
        monkeypatch.setattr(run_snapshot_links, "_body", failing)
    else:
        monkeypatch.setattr(BackendSessionManager, "send_snapshot_link", failing)
    result = _run(_agent(store))
    assert result.status == "completed"
    assert result.snapshot_start_link_status == start
    assert result.snapshot_end_link_status == end


def test_a_parent_from_the_checkout_file_is_logged(
    monkeypatch: pytest.MonkeyPatch,
    store: LocalDirStore,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _Backend(monkeypatch)
    _checkout(tmp_path)
    with caplog.at_level(logging.INFO, logger=run_snapshot_links.__name__):
        _run(_agent(store))
    lines = [r for r in caplog.records if CHECKOUT_FILE in r.getMessage()]
    assert [r.levelno for r in lines] == [logging.INFO]
    assert _PARENT_REF not in lines[0].getMessage()


def test_link_outcomes_are_not_persisted() -> None:
    assert {"snapshot_start_link_status", "snapshot_end_link_status"} <= RESULT_RESET
