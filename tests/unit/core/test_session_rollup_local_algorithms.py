"""The finalize rollup follows backend tracking, not the search algorithm.

A connected run with ``algorithm="grid"`` or ``"random"`` resolves to the local
execution mode while the backend still tracks its trials, so its finalize has to
carry ``session_aggregation``, selection receipt included. An offline or
untracked run sends nothing.
"""

from __future__ import annotations

import socket
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import traigent
from traigent.api.decorators import EvaluationOptions
from traigent.api.types import OptimizationStatus
from traigent.cloud.session_operations import (
    SessionCreationFailureReason,
    SessionCreationResult,
)
from traigent.config.types import TraigentConfig
from traigent.core.backend_session_manager import BackendSessionManager

_ALGORITHMS = ["grid", "random"]


class _TrackingClient:
    """A connected backend tracking session that records what it was sent."""

    def __init__(self, session: SessionCreationResult) -> None:
        self.no_egress = False
        self.cloud_egress_intent = False
        self.enable_fallback = False
        self.local_storage = None
        self.auth = self.auth_manager = SimpleNamespace(has_api_key=lambda: True)
        self.create_session = Mock(return_value=session)
        self.get_session_mapping = Mock(
            return_value=SimpleNamespace(experiment_id="e", experiment_run_id="r")
        )
        self.request_trial_slot = Mock(side_effect=["slot-1", "slot-2"])
        self._submit_trial_result_via_session = Mock(return_value=True)
        self.submit_result = Mock()
        self.finalize_session_sync = Mock(return_value={"status": "completed"})


@pytest.fixture
def network(monkeypatch, tmp_path):
    """Isolate the environment and record (and refuse) every connection."""
    attempts: list[object] = []

    def refuse(_self, address):
        attempts.append(address)
        raise OSError("network disabled in this test")

    def refuse_lookup(host, *args, **kwargs):
        attempts.append(host)
        raise OSError("network disabled in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse_lookup)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    monkeypatch.setenv("TRAIGENT_COST_APPROVED", "true")
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("TRAIGENT_OFFLINE", raising=False)
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)
    monkeypatch.setenv("TRAIGENT_API_KEY", "tg-fake-key")
    return attempts


def _optimize(algorithm: str, **options):
    """Run with the algorithm named on the decorator, which is what makes the
    run's execution mode local."""

    @traigent.optimize(
        algorithm=algorithm,
        agent_name="rollup_agent",
        objectives=["accuracy"],
        configuration_space={"m": ["right", "wrong"]},
        evaluation=EvaluationOptions(
            eval_dataset=[{"input": {"q": str(i)}, "output": "a"} for i in range(4)],
            dataset_id="rollup-rows",
        ),
        injection_mode="parameter",
        **options,
    )
    def agent(q: str, config) -> str:
        return "a" if config["m"] == "right" else "b"

    return agent.optimize_sync(max_trials=2)


def _tracked(algorithm: str, session: SessionCreationResult, **options):
    client = _TrackingClient(session)
    with patch.object(
        BackendSessionManager, "create_backend_client", staticmethod(lambda _c: client)
    ):
        result = _optimize(algorithm, **options)
    return client, result


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_connected_local_algorithm_sends_rollup_with_selection(network, algorithm):
    client, result = _tracked(algorithm, SessionCreationResult.connected("s-1"))

    assert len(result.trials) == 2
    client.finalize_session_sync.assert_called_once()
    rollup = client.finalize_session_sync.call_args.kwargs["session_aggregation"]
    assert rollup["selection"]["margin"]["verdict"]
    assert rollup["trials_completed"] == 2
    assert rollup["success_rate"] == 1.0
    assert rollup["best_weighted_config"] in (None, {"m": "right"})


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_privacy_still_withholds_the_winning_config(network, algorithm):
    client, _ = _tracked(
        algorithm, SessionCreationResult.connected("s-1"), privacy_enabled=True
    )

    rollup = client.finalize_session_sync.call_args.kwargs["session_aggregation"]
    assert rollup["selection"]["margin"]["verdict"]
    assert rollup["best_weighted_config"] is None


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("how", ["offline_option", "TRAIGENT_OFFLINE"])
def test_offline_run_sends_nothing(network, monkeypatch, algorithm, how):
    options = {}
    if how == "offline_option":
        options["offline"] = True
    else:
        monkeypatch.setenv("TRAIGENT_OFFLINE", "1")

    client, result = _tracked(
        algorithm, SessionCreationResult.connected("s-1"), **options
    )

    assert len(result.trials) == 2
    assert client.create_session.call_count == 0
    assert client._submit_trial_result_via_session.call_count == 0
    assert client.finalize_session_sync.call_count == 0
    assert network == []


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_run_without_key_makes_no_network_call(network, monkeypatch, algorithm):
    monkeypatch.delenv("TRAIGENT_API_KEY")

    result = _optimize(algorithm)

    assert len(result.trials) == 2
    assert network == []


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_untracked_run_sends_no_finalize(network, algorithm):
    refused = SessionCreationResult(
        session_id="local-1",
        backend_connected=False,
        failure_reason=SessionCreationFailureReason.SESSION_FAILED,
    )

    client, result = _tracked(algorithm, refused)

    assert len(result.trials) == 2
    assert client._submit_trial_result_via_session.call_count == 0
    assert client.finalize_session_sync.call_count == 0
    assert network == []


@pytest.mark.parametrize("gate", ["no_egress", "no_client", "tracking_disabled"])
def test_local_mode_rollup_is_still_gated(monkeypatch, gate):
    monkeypatch.delenv("TRAIGENT_OFFLINE", raising=False)
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)
    config = TraigentConfig(execution_mode="local")
    config.no_egress = gate == "no_egress"
    manager = BackendSessionManager(
        backend_client=None if gate == "no_client" else Mock(),
        traigent_config=config,
        objectives=["accuracy"],
        objective_schema=None,
        optimizer=Mock(),
        optimization_id="o",
        optimization_status=OptimizationStatus.COMPLETED,
    )
    if gate == "tracking_disabled":
        manager.disable_backend_tracking(SessionCreationFailureReason.NO_API_KEY)
    result = Mock(metadata={"session_summary": {"metrics": {"accuracy": 1.0}}})

    assert manager.build_session_aggregation_payload(result, "s-1") is None


def _replicated_run(algorithm: str, *, on_call: bool = False, **options):
    """Six random trials that revisit two agent settings.

    ``m="a"`` answers everything on its first trial and one row in four
    afterwards; ``m="b"`` always answers three. So ``a`` has the best single
    trial and ``b`` the best mean. ``t`` has two adjacent floats, which makes
    random search repeat a configuration.
    """
    seen: list[tuple[str, str]] = []
    named = {} if on_call else {"algorithm": algorithm}

    @traigent.optimize(
        **named,
        agent_name="rollup_agent",
        objectives=["accuracy"],
        configuration_space={"m": ["a", "b"], "t": (0.5, 0.5000000000000001)},
        evaluation=EvaluationOptions(
            eval_dataset=[{"input": {"q": str(i)}, "output": "a"} for i in range(4)],
            dataset_id="rollup-rows",
        ),
        injection_mode="parameter",
        **options,
    )
    def agent(q: str, config) -> str:
        first = (config["m"], q) not in seen
        seen.append((config["m"], q))
        correct = 3 if config["m"] == "b" else (4 if first else 1)
        return "a" if int(q) < correct else "b"

    call = {"algorithm": algorithm} if on_call else {}
    return agent.optimize_sync(max_trials=6, random_seed=1, **call)


def _tracked_replicated(**kwargs):
    client = _TrackingClient(SessionCreationResult.connected("s-1"))
    client.request_trial_slot = Mock(side_effect=[f"slot-{i}" for i in range(6)])
    with patch.object(
        BackendSessionManager, "create_backend_client", staticmethod(lambda _c: client)
    ):
        result = _replicated_run("random", **kwargs)
    return result, client.finalize_session_sync.call_args


@pytest.mark.parametrize("on_call", [False, True])
def test_connected_repeats_are_selected_by_mean_however_named(network, on_call):
    result, finalize = _tracked_replicated(on_call=on_call)

    assert result.best_config["m"] == "b"
    assert result.best_score == pytest.approx(0.75)
    rollup = finalize.kwargs["session_aggregation"]
    assert rollup["selection_mode"] == "aggregated_mean"
    assert rollup["primary_objective"] == "accuracy"
    assert rollup["total_examples"] == 6
    assert sum(rollup["samples_per_config"].values()) == 6


@pytest.mark.parametrize("how", ["offline", "no_key"])
def test_untracked_repeats_keep_single_trial_selection(network, monkeypatch, how):
    if how == "no_key":
        monkeypatch.delenv("TRAIGENT_API_KEY")

    result = _replicated_run(
        "random", **({"offline": True} if how == "offline" else {})
    )

    assert result.best_config["m"] == "a"
    assert result.best_score == 1.0
    assert "selection_mode" not in (result.metadata.get("session_summary") or {})


def test_connected_grid_of_eight_close_versions_is_a_statistical_tie(network):
    client = _TrackingClient(SessionCreationResult.connected("s-1"))
    client.request_trial_slot = Mock(side_effect=[f"slot-{i}" for i in range(8)])

    @traigent.optimize(
        algorithm="grid",
        agent_name="rollup_agent",
        objectives=["accuracy"],
        configuration_space={"m": [f"v{i}" for i in range(8)]},
        evaluation=EvaluationOptions(
            eval_dataset=[{"input": {"q": str(i)}, "output": "a"} for i in range(8)],
            dataset_id="rollup-rows",
        ),
        injection_mode="parameter",
    )
    def agent(q: str, config) -> str:
        return "a" if config["m"] == "v3" or int(q) < 7 else "b"

    with patch.object(
        BackendSessionManager, "create_backend_client", staticmethod(lambda _c: client)
    ):
        result = agent.optimize_sync(max_trials=8)

    assert result.best_config == {"m": "v3"}
    rollup = client.finalize_session_sync.call_args.kwargs["session_aggregation"]
    assert rollup["selection"]["margin"]["verdict"] == "statistical_tie"
    assert rollup["total_examples"] == 8
    assert len(rollup["samples_per_config"]) == 8
