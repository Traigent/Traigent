"""Held-out test data: a trial reports only its status, configuration and aggregate metrics."""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

import traigent
from traigent import observability
from traigent.api.parameter_ranges import TextDocument
from traigent.api.types import OptimizationStatus, TrialResult, TrialStatus
from traigent.cloud.sync_manager import SyncManager
from traigent.config.types import TraigentConfig
from traigent.core import holdout as holdout_module
from traigent.core.backend_session_manager import BackendSessionManager
from traigent.core.orchestrator import OptimizationOrchestrator
from traigent.core.trial_lifecycle import TrialLifecycle
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.generation.skill_train.splits import split_dataset
from traigent.identity import run as identity_run
from traigent.observability import add_agent_span
from traigent.utils.example_manifest import held_out_wire_copy
from traigent.utils.exceptions import RateLimitError
from traigent.utils.function_identity import resolve_function_descriptor

otel = pytest.importorskip("traigent.observability.otel")

pytestmark = pytest.mark.backend_online

_PER_EXAMPLE_KEYS = ("measures", "example_manifest", "example_results")
_API_KEY = "sk_" + "a" * 43  # pragma: allowlist secret (fake test key)


class _Backend(BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:
        pass

    def _reply(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(length)
        if self.headers.get("content-encoding") == "gzip":
            raw = gzip.decompress(raw)
        try:
            body = json.loads(raw or b"null")
        except ValueError:
            body = None
        log = self.server.log  # type: ignore[attr-defined]
        log.append((self.path.split("?")[0], body))
        self.server.wire.append(  # type: ignore[attr-defined]
            (self.command, self.path, raw.decode("latin-1"), body)
        )
        # Trace export needs an explicit "not an optimization-only workspace".
        allowed = {"valid": True, "optimization_only": False}
        status, reply = 200, {**allowed, "data": allowed, "id": "x"}
        if self.path.endswith("/sessions"):
            status, reply = (
                201,
                {
                    "session_id": f"s{len(log)}",
                    "status": "created",
                    "metadata": {"experiment_id": "e", "experiment_run_id": "r"},
                },
            )
        elif self.path.endswith("/next-trial"):
            reply = {
                "suggestion": {
                    "trial_id": f"cr{len(log)}",
                    "session_id": self.path.split("/")[-2],
                    "trial_number": 1,
                    "config": {},
                    "dataset_subset": {
                        "indices": [],
                        "selection_strategy": "full_dataset",
                    },
                    "exploration_type": "exploration",
                },
                "should_continue": True,
            }
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_PUT = do_PATCH = _reply


@pytest.fixture
def backend(tmp_path, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Backend)
    server.log = []  # type: ignore[attr-defined]
    server.wire = []  # type: ignore[attr-defined]
    _Backend.current = server
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    for name, value in {
        "ENVIRONMENT": "development",
        "HOME": str(tmp_path),
        "TRAIGENT_RESULTS_FOLDER": str(tmp_path / "results"),
        "TRAIGENT_BACKEND_URL": url,
        "TRAIGENT_API_URL": f"{url}/api/v1",
        "TRAIGENT_MOCK_LLM": "true",
        "TRAIGENT_COST_APPROVED": "true",
    }.items():
        monkeypatch.setenv(name, value)
    yield server.log  # type: ignore[attr-defined]
    server.shutdown()


def _set_offline(monkeypatch, offline: bool) -> None:
    value = "true" if offline else "false"
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", value)
    monkeypatch.setenv("TRAIGENT_OFFLINE", value)
    if offline:
        monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
    else:
        monkeypatch.setenv("TRAIGENT_API_KEY", _API_KEY)


def _train_skill():
    rows = [{"input": {"text": f"row {i}"}, "expected_output": "a"} for i in range(40)]

    def agent(text: str) -> str:
        return "a"

    optimized = traigent.optimize(
        eval_dataset=rows,
        objectives=["accuracy"],
        configuration_space={"system_prompt": TextDocument("x")},
        max_trials=1,
        algorithm="grid",
    )(agent)
    return optimized.train_skill(
        document="x",
        optimizer_llm=lambda prompt: json.dumps({"edits": []}),
        doc_param="system_prompt",
        skill_train={"selection_split": 0.25, "test_split": 0.25},
    )


def _results(log) -> list[dict[str, Any]]:
    return [body for path, body in log if path.endswith("/results")]


def _assert_only_the_last_is_bare(bodies: list[dict[str, Any]]) -> None:
    """The held-out split is evaluated last."""
    assert len(bodies) > 1
    *others, held_out = bodies
    assert all(body.get("measures") for body in others)
    for key in _PER_EXAMPLE_KEYS:
        assert key not in held_out
        assert key not in (held_out.get("metadata") or {})
    assert "content_identity" not in (held_out.get("metadata") or {})
    assert held_out["metrics"]["accuracy"] == 1.0


def test_live_skill_test_evaluation_sends_aggregates_only(backend, monkeypatch):
    _set_offline(monkeypatch, False)
    result = _train_skill()
    assert result.evaluation_basis == "held_out_test"
    assert result.test_score == 1.0
    _assert_only_the_last_is_bare(_results(backend))


def test_synced_skill_test_evaluation_sends_aggregates_only(backend, monkeypatch):
    _set_offline(monkeypatch, True)
    assert _train_skill().evaluation_basis == "held_out_test"
    assert backend == []

    _set_offline(monkeypatch, False)
    manager = SyncManager(TraigentConfig(), api_key=_API_KEY)
    sessions = sorted(
        manager.storage.list_sessions(), key=lambda session: session.created_at
    )
    for session in sessions:
        outcome = manager.sync_session_to_cloud(session.session_id)
        assert outcome["status"] != "failed", outcome.get("errors")
    _assert_only_the_last_is_bare(_results(backend))


def _held_out_part() -> Dataset:
    parent = Dataset(
        examples=[
            EvaluationExample(input_data={"text": f"row {i}"}, expected_output="a")
            for i in range(20)
        ]
    )
    part = split_dataset(parent, 0.25, 0.25, seed=1)[2]
    assert part is not None
    return part


def test_held_out_trial_sends_no_running_scores():
    manager = SimpleNamespace(should_report_intermediate_progress=lambda s: True)
    lifecycle = TrialLifecycle.__new__(TrialLifecycle)
    lifecycle._orchestrator = SimpleNamespace(backend_session_manager=manager)
    assert lifecycle._create_progress_tracking(None, _held_out_part(), "t", "s") == (
        None,
        None,
    )


def test_held_out_dataset_takes_no_content_identity(monkeypatch):
    prepare = Mock()
    monkeypatch.setattr(identity_run, "prepare_content_identity_run", prepare)
    orchestrator = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
    orchestrator._agent_key = None
    orchestrator.evaluator = None
    orchestrator.evaluator_definition_id = None
    assert orchestrator._prepare_content_identity(print, _held_out_part()) is None
    prepare.assert_not_called()


def test_held_out_dataset_features_are_not_uploaded():
    manager = BackendSessionManager.__new__(BackendSessionManager)
    manager._traigent_config = {"enable_dataset_feature_upload": True}
    manager._egress_disabled = lambda: False
    manager._backend_client = Mock()
    manager._upload_dataset_features(
        session_id="s", dataset=_held_out_part(), experiment_run_id="r"
    )
    manager._backend_client.upload_example_features.assert_not_called()


# Every kind of per-example data carries a marker; scores are unique per row.
_MARKS = ("IN", "EXP", "OUT", "ERR", "ID", "SPAN", "KEY", "OBS", "OTEL")


def _score(row: int) -> float:
    return 0.1 + row * 0.0173 + row * row * 0.00019


def _marked_part(position: int) -> Dataset:
    parent = Dataset(
        examples=[
            EvaluationExample(
                input_data={"text": f"MARKIN{i}x"},
                expected_output=f"MARKEXP{i}x",
                metadata={"example_id": f"MARKID{i}x"},
            )
            for i in range(40)
        ],
        name="marked_data",
    )
    part = split_dataset(parent, 0.25, 0.25, seed=1)[position]
    assert part is not None
    return part


def _marked_run(position: int, fail_all: bool, vendor: bool = False) -> None:
    observability.set_default_observability_client(observability.ObservabilityClient())

    @observability.observe(name="inner")
    def inner(text: str) -> str:
        return text.replace("IN", "OBS")

    def agent(text: str, config: Any = None) -> str:
        row = int(re.search(r"\d+", text).group())
        add_agent_span(f"MARKSPAN{row}x", metadata={f"MARKKEY{row}x": _score(row)})
        inner(text)
        with otel.observe(f"MARKOTEL{row}x"):
            pass
        if vendor:
            raise RateLimitError(f"MARKERR{row}x while reading {text}")
        if fail_all or row % 3 == 0:
            raise RuntimeError(f"MARKERR{row}x while reading {text}")
        return f"MARKOUT{row}x"

    def accuracy(output: Any, expected: Any) -> float:
        return _score(int(re.search(r"\d+", expected).group()))

    dataset = _marked_part(position)
    optimized = traigent.optimize(
        eval_dataset=dataset,
        objectives=["accuracy"],
        metric_functions={"accuracy": accuracy},
        configuration_space={"x": ["a", "b"] if vendor else ["a"]},
        injection_mode="parameter",
        max_trials=2 if vendor else 1,
        algorithm="grid",
    )(agent)
    # What the skill trainer does to score its own test split: optimize() itself
    # refuses held-out rows.
    optimized._skill_rollout_dataset = dataset
    if vendor:
        result = optimized.optimize_sync(
            max_trials=2, parallel_config={"trial_concurrency": 2}
        )
    else:
        result = optimized.optimize_sync(max_trials=1)
    if fail_all or vendor:
        # The caller keeps the message in full.
        assert "MARKERR" in result.trials[0].error_message
    observability.get_default_observability_client().flush(timeout=5)
    otel.flush(timeout=5)


def _seen(wire) -> set[str]:
    """Kinds of per-example data found in any request."""
    text = "".join(path + body for _, path, body, _ in wire)
    found = {mark for mark in _MARKS if re.search(f"MARK{mark}\\d+x", text)}
    scores = [_score(row) for row in range(40)]

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, float) and any(abs(value - s) < 1e-9 for s in scores):
            found.add("score")

    for *_, body in wire:
        walk(body)
    return found


def _kinds(wire) -> list[str]:
    return sorted(
        {
            f"{m} {re.sub(r'/(s|cr)[0-9]+', '/{id}', p.split('?')[0])}"
            for m, p, *_ in wire
        }
    )


@pytest.fixture
def otel_export(backend, monkeypatch):
    _set_offline(monkeypatch, False)
    monkeypatch.setenv("TRAIGENT_TRACE_ENABLED", "true")
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "project_1")
    # The most talkative setting a user can pick.
    monkeypatch.setenv("TRAIGENT_OBSERVABILITY_CONTENT", "record")
    otel.shutdown()
    otel.init(
        api_key=_API_KEY,
        project="project_1",
        endpoint=os.environ["TRAIGENT_BACKEND_URL"],
    )
    yield
    otel.shutdown()


@pytest.mark.parametrize("fail_all", [False, True], ids=["partial", "all_fail"])
@pytest.mark.parametrize("mode", ["live", "sync"])
@pytest.mark.parametrize("position", [0, 2], ids=["train", "held_out"])
def test_no_request_of_a_held_out_run_carries_example_data(
    backend, otel_export, monkeypatch, position, mode, fail_all
):
    _set_offline(monkeypatch, mode == "sync")
    _marked_run(position, fail_all)
    if mode == "sync":
        _set_offline(monkeypatch, False)
        manager = SyncManager(TraigentConfig(), api_key=_API_KEY)
        for session in manager.storage.list_sessions():
            manager.sync_session_to_cloud(session.session_id)
    wire = _Backend.current.wire
    print("KINDS", position, mode, fail_all, _kinds(wire), "SEEN", sorted(_seen(wire)))
    assert any(path.endswith("/results") for _, path, *_ in wire)
    if position == 0:
        # The sync path never carries the agent's spans; the live one does.
        expected = {"score"}
        if mode == "live":
            expected |= {"IN", "SPAN", "KEY", "OBS", "OTEL"}
            # A partly failed trial sends no error text at all.
            expected |= {"ERR"} if fail_all else set()
        assert expected <= _seen(wire), _seen(wire)
    else:
        assert _seen(wire) == set()


@pytest.mark.parametrize("position", [0, 2], ids=["train", "held_out"])
def test_vendor_error_in_a_parallel_batch(backend, otel_export, monkeypatch, position):
    _set_offline(monkeypatch, False)
    _marked_run(position, fail_all=False, vendor=True)
    wire = _Backend.current.wire
    print("KINDS", position, "vendor", _kinds(wire), "SEEN", sorted(_seen(wire)))
    assert any(path.endswith("/results") for _, path, *_ in wire)
    if position == 0:
        # Error text travels as a closed code only; the traces are unchanged.
        assert {"IN", "SPAN", "KEY", "OBS", "OTEL"} <= _seen(wire), _seen(wire)
    else:
        assert _seen(wire) == set()


async def test_every_result_of_a_held_out_run_is_reduced(tmp_path, monkeypatch):
    """A failed result built away from the trial itself is reduced too."""
    monkeypatch.setenv("HOME", str(tmp_path))
    manager = BackendSessionManager(
        backend_client=None,
        traigent_config=TraigentConfig(),
        objectives=["accuracy"],
        objective_schema=None,
        optimizer=Mock(config_space={"x": ["a"]}),
        optimization_id="o",
        optimization_status=OptimizationStatus.RUNNING,
    )
    manager.create_session(
        func=print,
        dataset=_held_out_part(),
        function_descriptor=resolve_function_descriptor(print),
        max_trials=1,
        start_time=0.0,
    )
    sent: list[TrialResult] = []

    async def capture(trial_result, session_id, dataset_name):
        sent.append(trial_result)
        return True

    manager._submit_wire_trial = capture
    synthesized = TrialResult(
        trial_id="t",
        config={},
        metrics={},
        status=TrialStatus.FAILED,
        duration=0.0,
        timestamp=datetime.now(UTC),
        metadata={"note": "MARK"},
        error_message="MARKERR",
    )
    await manager.submit_trial(synthesized, "s", dataset_name="d")
    assert sent[0].metadata == {}
    assert "MARK" not in sent[0].error_message
    assert synthesized.error_message == "MARKERR"


def test_scoring_a_holdout_sends_and_logs_nothing_of_it(
    backend, otel_export, monkeypatch, caplog
):
    """Canary: no row text, user-given id or reason text in any request or log."""
    monkeypatch.setattr(holdout_module, "_reserved_inputs", set())
    rows = [
        {
            "input": {"text": f"MARKIN{i}x"},
            "expected_output": f"MARKEXP{i}x",
            "metadata": {"example_id": f"MARKID{i}x"},
        }
        for i in range(20)
    ]
    split = traigent.reserve_holdout(rows, holdout_rows=range(10, 20))

    @observability.observe(name="inner")
    def inner(text: str) -> str:
        return text.replace("IN", "OBS")

    def agent(text: str) -> str:
        add_agent_span(f"MARKSPAN{text[6:]}")
        inner(text)
        if text == "MARKIN11x":
            raise RuntimeError(f"MARKERR11x while reading {text}")
        return text.replace("IN", "OUT")

    observability.set_default_observability_client(observability.ObservabilityClient())
    optimized = traigent.optimize(
        eval_dataset=split.search,
        objectives=["accuracy"],
        configuration_space={"x": ["a"]},
        max_trials=1,
        algorithm="grid",
    )(agent)
    result = optimized.optimize_sync()
    observability.get_default_observability_client().flush(timeout=5)
    otel.flush(timeout=5)
    wire = _Backend.current.wire
    wire.clear()
    caplog.clear()
    caplog.set_level(logging.DEBUG)

    traigent.score_holdout(optimized, result, split.holdout, baseline={"x": "a"})
    traigent.score_holdout(
        optimized, result, split.holdout, reopen_reason="MARKREASON1x"
    )

    observability.get_default_observability_client().flush(timeout=5)
    otel.flush(timeout=5)
    sent = "".join(path + body for _, path, body, _ in wire)
    assert not re.findall(r"MARK[A-Z]+\d+x", sent)
    assert not re.findall(r"MARK[A-Z]+\d+x", caplog.text)


def test_held_out_wire_copy_keeps_the_trial_cost_totals():
    costs = {
        "cost": 0.5,
        "total_cost": 0.5,
        "input_cost": 0.2,
        "output_cost": 0.3,
        "total_example_cost": 0.5,
        "cost_lower_bound": 0.1,
        "cost_unmeasured": True,
    }
    trial = TrialResult(
        trial_id="t",
        config={},
        metrics={},
        status=TrialStatus.COMPLETED,
        duration=0.0,
        timestamp=datetime.now(UTC),
        metadata={**costs, "note": "MARK", "output_cost_text": "MARK"},
    )
    assert held_out_wire_copy(trial).metadata == costs
    trial.metadata = {"cost": "MARK"}
    assert held_out_wire_copy(trial).metadata == {}


def test_held_out_wire_copy_keeps_text_costs_and_the_unmeasured_flag():
    trial = SimpleNamespace(
        metrics={"cost": 0.5, "cost_unmeasured": True, "passed": True},
        metadata={"cost": "1.25", "total_cost": "MARK"},
        error=None,
        error_message=None,
    )

    wire = held_out_wire_copy(trial)

    assert wire.metrics == {"cost": 0.5, "cost_unmeasured": True}
    assert wire.metadata == {"cost": 1.25}
