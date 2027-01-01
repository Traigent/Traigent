"""report_decision: one closed record per published version, against a fake server."""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from referencing import Registry, Resource

import traigent
from traigent.cloud import backend_client
from traigent.cloud.auth import AuthenticationError
from traigent.cloud.client import CloudEgressBlockedError, CloudServiceError
from traigent.core import holdout as holdout_module
from traigent.runtime.promotion_evidence import candidate_fingerprint
from traigent.tvl.models import PromotionPolicy
from traigent.utils.exceptions import (
    ReleaseCandidateConflictError,
    ReleaseCandidateError,
)
from traigent.utils.optimization_only_egress import OptimizationOnlyRefusal

pytest.importorskip("tvl")

SCHEMAS = Path(__file__).resolve().parents[2] / "fixtures/contracts/schema_40d4a861"
AGENT_REF = "agentref_" + "a" * 32
API_KEY = "tg_" + "0" * 61  # pragma: allowlist secret
SERVER_TEXT = "server free text that must not surface"
FIELDS = {
    "environment",
    "best_config_id",
    "best_config_version",
    "candidate_fingerprint",
    "gate_result_digest",
    "configuration_space_digest",
    "agent_code_version",
    "gate_verdict",
}


def _validator(definition: str) -> jsonschema.Draft7Validator:
    resources = [
        (schema["$id"], Resource.from_contents(schema))
        for schema in (json.loads(p.read_text()) for p in SCHEMAS.glob("*.json"))
    ]
    base = "https://schemas.traigent.ai/optimization/release_candidate_schema.json"
    return jsonschema.Draft7Validator(
        {"$ref": f"{base}#/definitions/{definition}"},
        registry=Registry().with_resources(resources),
    )


class _Portal:
    """The candidate route: validates with the contract, keeps one body per version."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, str], Any]] = []
        self.stored: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.answer: tuple[int, Any] | None = None

    def handle(self, path: str, body: Any) -> tuple[int, Any]:
        if self.answer is not None:
            return self.answer
        _validator("ReleaseCandidateRequest").validate(body)
        key = (
            path,
            body["environment"],
            body["best_config_id"],
            body["best_config_version"],
        )
        record = self.stored.get(key)
        if record is None:
            record = self.stored[key] = {
                "candidate_ref": f"release_candidate_{len(self.stored):032x}",
                **body,
                "recorded_at": "2026-01-02T03:04:05+00:00",
                "recorded_by_kind": "api_key",
                "state": "open",
            }
        elif any(record[name] != value for name, value in body.items()):
            return 409, {
                "success": False,
                "error": "release_precondition_refused",
                "error_code": "candidate_conflict",
                "message": SERVER_TEXT,
            }
        _validator("ReleaseCandidate").validate(record)
        return 201, {"success": True, "data": record}


@pytest.fixture
def portal() -> Iterator[tuple[_Portal, str]]:
    state = _Portal()

    class Handler(BaseHTTPRequestHandler):
        def _serve(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.loads(raw) if raw else None
            headers = {name.lower(): value for name, value in self.headers.items()}
            state.requests.append((self.command, self.path, headers, body))
            if self.path.endswith("/release-candidates"):
                status, payload = state.handle(self.path, body)
            else:
                status, payload = 200, {"success": True, "valid": True, "data": {}}
            encoded = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        do_GET = do_POST = _serve

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for name, value in {
        "HOME": str(tmp_path),
        "TRAIGENT_RESULTS_FOLDER": str(tmp_path / "results"),
        "TRAIGENT_OFFLINE_MODE": "true",
        "TRAIGENT_COST_APPROVED": "true",
    }.items():
        monkeypatch.setenv(name, value)
    for name in (
        "TRAIGENT_API_KEY",
        "TRAIGENT_AGENT_REF",
        "TRAIGENT_AGENT_CODE_VERSION",
        "TRAIGENT_OPTIMIZATION_ONLY",
        "TRAIGENT_PROJECT_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(holdout_module, "_reserved_inputs", set())
    monkeypatch.setattr(backend_client, "_backend_client", None)


def _connect(monkeypatch, url: str, *, key: str | None = API_KEY) -> None:
    """Leave the offline run behind and point the SDK at the fake portal."""
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.setenv("TRAIGENT_OFFLINE", "false")
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", url)
    monkeypatch.setenv("TRAIGENT_API_URL", f"{url}/api/v1")
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj_demo")
    if key:
        monkeypatch.setenv("TRAIGENT_API_KEY", key)


def _scored(**score_options: Any) -> tuple[Any, Any, dict[str, Any], Any]:
    """An optimized agent, its result, the publish answer and the holdout score."""
    rows = [
        {"input": {"q": f"item {i}"}, "expected_output": f"ITEM {i}"} for i in range(40)
    ]
    split = traigent.reserve_holdout(rows, count=10, seed=3)

    @traigent.optimize(
        eval_dataset=split.search,
        objectives=["accuracy"],
        configuration_space={"style": ["plain", "upper"]},
        injection_mode="parameter",
    )
    def agent(q: str, config: Any = None) -> str:
        lucky = int(q.split()[1]) % 5 == 0
        return q.upper() if config["style"] == "upper" or lucky else "no idea"

    result = agent.optimize_sync(algorithm="grid", max_trials=2)
    score = traigent.score_holdout(agent, result, split.holdout, **score_options)
    # Decorated and searched offline by this test; the report is a connected call.
    agent.offline = False
    published = {
        "best_config_id": "bc_demo",
        "version": 2,
        "environment": "production",
        "spec": {
            "config": dict(result.best_config),
            "provenance": {"optimization_id": result.optimization_id},
        },
    }
    return agent, result, published, score


GATED = {
    "baseline": {"style": "plain"},
    "gate_policy": PromotionPolicy(min_effect={"accuracy": 0.05}),
}


def _report(agent: Any, published: Any, score: Any, **options: Any) -> Any:
    options.setdefault("agent_ref", AGENT_REF)
    return traigent.report_decision(agent, published, score, **options)


def _posts(state: _Portal) -> list[Any]:
    return [r for r in state.requests if r[1].endswith("/release-candidates")]


def test_the_body_is_exactly_the_eight_closed_fields(portal, monkeypatch, caplog):
    state, url = portal
    agent, result, published, score = _scored(**GATED)
    _connect(monkeypatch, url)
    with caplog.at_level(logging.DEBUG):
        record = _report(agent, published, score)

    ((method, path, headers, body),) = _posts(state)
    assert method == "POST"
    assert path == f"/api/v1/projects/proj_demo/agents/{AGENT_REF}/release-candidates"
    assert headers["x-api-key"] == API_KEY
    assert set(body) == FIELDS
    assert body["gate_verdict"] == score.gate.decision == "promote"
    assert body["candidate_fingerprint"] == candidate_fingerprint(result.best_config)
    assert body["agent_code_version"].startswith("src:")
    # No row text, configuration value or score leaves the machine.
    sent = json.dumps(body).lower()
    for text in ("item ", "upper", "plain", "accuracy", "0.", "1.0"):
        assert text not in sent
    assert not any(isinstance(value, float) for value in body.values())
    assert record.state == "open"
    assert record.candidate_ref.startswith("release_candidate_")
    assert {name: getattr(record, name) for name in FIELDS} == body
    assert API_KEY not in caplog.text


@pytest.mark.parametrize("decision", ["reject", "no_decision"])
def test_the_verdict_is_the_gates_and_not_the_scores(portal, monkeypatch, decision):
    state, url = portal
    agent, _, published, score = _scored(**GATED)
    # The winner still scores higher than the baseline; only the gate says otherwise.
    assert score.winner.metrics["accuracy"] > score.baseline.metrics["accuracy"]
    gate = dataclasses.replace(score.gate, decision=decision)
    _connect(monkeypatch, url)

    record = _report(agent, published, dataclasses.replace(score, gate=gate))

    assert record.gate_verdict == decision
    assert len(record.gate_result_digest) == 64


def test_without_a_gate_run_it_says_so(portal, monkeypatch):
    state, url = portal
    agent, _, published, score = _scored()
    assert score.winner.metrics["accuracy"] == 1.0
    _connect(monkeypatch, url)

    record = _report(agent, published, score)

    assert (record.gate_verdict, record.gate_result_digest) == (
        "no_decision",
        "no_gate_run",
    )


def test_a_replay_returns_the_record_and_a_change_conflicts(portal, monkeypatch):
    state, url = portal
    agent, _, published, score = _scored(**GATED)
    _connect(monkeypatch, url)
    first = _report(agent, published, score)

    assert _report(agent, published, score) == first

    changed = dataclasses.replace(
        score, gate=dataclasses.replace(score.gate, decision="reject")
    )
    with pytest.raises(ReleaseCandidateConflictError) as refused:
        _report(agent, published, changed)
    assert refused.value.code == "candidate_conflict"
    assert SERVER_TEXT not in str(refused.value)


@pytest.mark.parametrize(
    "status, payload, code",
    [
        (404, {"error_code": "reference_not_found", "message": SERVER_TEXT}, None),
        (400, {"error_code": SERVER_TEXT, "message": SERVER_TEXT}, ""),
        (500, {"message": SERVER_TEXT}, ""),
        (409, {"error_code": [SERVER_TEXT]}, ""),
    ],
)
def test_a_refusal_keeps_only_the_closed_code(
    portal, monkeypatch, status, payload, code
):
    state, url = portal
    agent, _, published, score = _scored()
    state.answer = status, payload
    _connect(monkeypatch, url)

    with pytest.raises(ReleaseCandidateError) as refused:
        _report(agent, published, score)

    assert refused.value.code == (payload["error_code"] if code is None else None)
    assert f"HTTP {status}" in str(refused.value)
    assert SERVER_TEXT not in str(refused.value)


def test_an_answer_for_another_body_is_not_returned(portal, monkeypatch):
    state, url = portal
    agent, _, published, score = _scored()
    state.answer = 201, {"success": True, "data": {"state": SERVER_TEXT}}
    _connect(monkeypatch, url)

    with pytest.raises(ReleaseCandidateError, match="not the record") as refused:
        _report(agent, published, score)
    assert SERVER_TEXT not in str(refused.value)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"best_config_id": None}, "best_config_id"),
        ({"version": None}, "version"),
        ({"environment": "qa"}, "environment"),
        ({"spec": None}, "spec.config"),
        ({"spec": {"config": {"style": "plain"}}}, "not the one"),
    ],
)
def test_an_incomplete_publish_answer_sends_nothing(
    portal, monkeypatch, change, message
):
    state, url = portal
    agent, _, published, score = _scored()
    _connect(monkeypatch, url)

    with pytest.raises(ReleaseCandidateError, match=message):
        _report(agent, {**published, **change}, score)
    assert state.requests == []


def test_each_unknown_field_is_named_and_nothing_is_sent(portal, monkeypatch):
    state, url = portal
    agent, _, published, score = _scored()
    _connect(monkeypatch, url)

    with pytest.raises(ReleaseCandidateError, match="agent_ref="):
        _report(agent, published, score, agent_ref=None)
    with pytest.raises(ReleaseCandidateError, match="not a valid agent reference"):
        _report(agent, published, score, agent_ref="my agent")
    with pytest.raises(ReleaseCandidateError, match="differs"):
        _report(agent, published, score, configuration_space={"style": ["upper"]})
    recorded = dict(agent._searched_space_digests)
    agent._searched_space_digests.clear()
    with pytest.raises(ReleaseCandidateError, match="configuration_space="):
        _report(agent, published, score)
    agent._searched_space_digests.update(recorded)
    monkeypatch.setattr(
        "traigent.tuning.code_version.source_digest", lambda source: None
    )
    with pytest.raises(ReleaseCandidateError, match="TRAIGENT_AGENT_CODE_VERSION"):
        _report(agent, published, score)
    assert state.requests == []


def test_a_given_space_and_declared_ref_stand_in_for_an_unknown_run(
    portal, monkeypatch
):
    state, url = portal
    agent, _, published, score = _scored()
    _connect(monkeypatch, url)
    known = _report(agent, published, score)
    monkeypatch.setenv("TRAIGENT_AGENT_REF", AGENT_REF)
    agent._searched_space_digests.clear()

    again = traigent.report_decision(
        agent, published, score, configuration_space={"style": ["plain", "upper"]}
    )

    assert again == known


def test_the_publishing_runs_ref_is_used_only_for_its_own_version(portal, monkeypatch):
    state, url = portal
    agent, _, published, score = _scored()
    agent._csm._best_config_precondition = {
        "protected": True,
        "session_id": "sess_1",
        "agent_ref": AGENT_REF,
    }
    _connect(monkeypatch, url)

    with pytest.raises(ReleaseCandidateError, match="agent_ref="):
        _report(agent, published, score, agent_ref=None)
    published["spec"]["provenance"]["source_session_id"] = "sess_1"
    _report(agent, published, score, agent_ref=None)

    assert f"/agents/{AGENT_REF}/" in _posts(state)[0][1]


@pytest.mark.parametrize("switch", ["TRAIGENT_OFFLINE_MODE", "TRAIGENT_OFFLINE"])
def test_offline_makes_no_request(portal, monkeypatch, switch):
    state, url = portal
    agent, _, published, score = _scored()
    _connect(monkeypatch, url)
    monkeypatch.setenv(switch, "true")

    with pytest.raises(CloudEgressBlockedError):
        _report(agent, published, score)
    assert state.requests == []


def test_disabled_egress_makes_no_request(portal, monkeypatch):
    state, url = portal
    agent, _, published, score = _scored()
    _connect(monkeypatch, url)

    monkeypatch.setattr(agent, "offline", True)
    with pytest.raises(CloudEgressBlockedError):
        _report(agent, published, score)
    monkeypatch.setattr(agent, "offline", False)
    backend_client.get_backend_client(enable_fallback=False).no_egress = True
    with pytest.raises(CloudEgressBlockedError):
        _report(agent, published, score)
    assert state.requests == []


def test_an_optimization_only_workspace_makes_no_request(portal, monkeypatch):
    state, url = portal
    agent, _, published, score = _scored()
    _connect(monkeypatch, url)
    monkeypatch.setenv("TRAIGENT_OPTIMIZATION_ONLY", "true")

    with pytest.raises(OptimizationOnlyRefusal):
        _report(agent, published, score)
    assert _posts(state) == []


def test_no_key_makes_no_request(portal, monkeypatch):
    state, url = portal
    agent, _, published, score = _scored()
    _connect(monkeypatch, url, key=None)

    with pytest.raises(AuthenticationError):
        _report(agent, published, score)
    assert state.requests == []


def test_a_score_of_another_run_with_the_same_winner_is_refused(portal, monkeypatch):
    state, url = portal
    agent, first, published, score = _scored()
    second = agent.optimize_sync(algorithm="grid", max_trials=2)
    assert second.best_config == first.best_config
    assert score.optimization_id == first.optimization_id != second.optimization_id
    assert "optimization_id" not in score.to_dict()
    # A publish now would name the latest run.
    assert agent._csm._optimization_results.optimization_id == second.optimization_id
    published["spec"]["provenance"]["optimization_id"] = second.optimization_id
    _connect(monkeypatch, url)

    with pytest.raises(ReleaseCandidateError, match="another optimization run"):
        _report(agent, published, score)
    assert state.requests == []


@pytest.mark.parametrize("side", ["published", "score"])
def test_an_unknown_run_on_either_side_is_refused(portal, monkeypatch, side):
    state, url = portal
    agent, _, published, score = _scored()
    if side == "published":
        del published["spec"]["provenance"]["optimization_id"]
    else:
        score = dataclasses.replace(score, optimization_id=None)
    _connect(monkeypatch, url)

    with pytest.raises(ReleaseCandidateError, match="cannot be matched"):
        _report(agent, published, score)
    assert state.requests == []


@pytest.mark.parametrize("options", [{}, GATED], ids=["no_gate", "gated"])
def test_a_reopened_holdout_is_not_reported(portal, monkeypatch, options):
    state, url = portal
    agent, _, published, score = _scored(**options)
    _connect(monkeypatch, url)

    with pytest.raises(ReleaseCandidateError, match="reserve new holdout rows") as no:
        _report(agent, published, dataclasses.replace(score, opening_number=2))

    assert no.value.code == "holdout_reopened"
    assert state.requests == []


def _sends_to(monkeypatch, base_url: str) -> tuple[Exception, list[str]]:
    """What a send to ``base_url`` raises, and whether credentials were read."""
    _connect(monkeypatch, "http://127.0.0.1:9")
    client = backend_client.get_backend_client(enable_fallback=False)
    client.api_base_url = base_url
    read: list[str] = []

    def headers(target: str = "backend") -> dict[str, str]:
        read.append(target)
        raise LookupError("credentials read")

    monkeypatch.setattr(client, "_get_sync_auth_headers", headers)
    try:
        client.report_release_candidate_sync(AGENT_REF, {})
    except (CloudServiceError, LookupError) as exc:
        return exc, read
    raise AssertionError("nothing was raised")


@pytest.mark.parametrize(
    "host",
    [
        "portal.example.com",
        "localhost.example.com",
        "127.0.0.1.example.com",
        "app.localhost",
        "10.0.0.5",
        "[::ffff:127.0.0.1]",
    ],
)
def test_plain_http_off_the_loopback_reads_no_credential(monkeypatch, host):
    error, read = _sends_to(monkeypatch, f"http://{host}/api/v1")

    assert isinstance(error, CloudServiceError)
    assert "only over https" in str(error)
    assert "example" not in str(error) and host not in str(error)
    assert read == []


@pytest.mark.parametrize(
    "base_url",
    [
        "https://portal.example.com/api/v1",
        "http://localhost:5000/api/v1",
        "http://127.3.2.1/api/v1",
        "http://[::1]:5000/api/v1",
    ],
)
def test_https_and_loopback_go_on_to_the_credential(monkeypatch, base_url):
    error, read = _sends_to(monkeypatch, base_url)

    assert isinstance(error, LookupError) and read == ["backend"]


@pytest.mark.parametrize("variable", ["HTTP_PROXY", "ALL_PROXY"])
def test_the_loopback_post_skips_environment_proxies(portal, monkeypatch, variable):
    state, url = portal
    agent, _, published, score = _scored()
    _connect(monkeypatch, url)
    client = backend_client.get_backend_client(enable_fallback=False)
    # Only the report's own POST is under test.
    monkeypatch.setattr(
        client,
        "_get_sync_auth_headers",
        lambda target="backend": {"X-API-Key": API_KEY},
    )
    proxied: list[str] = []

    class Proxy(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            proxied.append(self.path)
            self.send_response(502)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in ("NO_PROXY", "HTTP_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setenv(variable, f"http://127.0.0.1:{server.server_address[1]}")
    try:
        record = _report(agent, published, score)
    finally:
        server.shutdown()
        server.server_close()

    assert proxied == []
    assert len(_posts(state)) == 1 and record.state == "open"
