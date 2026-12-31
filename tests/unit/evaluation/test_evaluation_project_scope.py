"""Evaluator and score requests are project-scoped; a missing project sends nothing."""

from __future__ import annotations

import pytest

from traigent.evaluation import EvaluationClient, EvaluationConfig
from traigent.utils.exceptions import ProjectRequiredError


@pytest.fixture(autouse=True)
def _online(jwt_development_mode, monkeypatch):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)


def _recording_client(config):
    sent: list[tuple[str, str]] = []

    def sender(method, path, payload=None):
        sent.append((method, path))
        raise RuntimeError("stop after capture")

    return EvaluationClient(config=config, request_sender=sender), sent


def _calls(client):
    return [
        client.list_evaluators,
        lambda: client.get_evaluator("e1"),
        lambda: client.create_evaluator(
            name="n",
            measure_id="m",
            target_type="observability_trace",
            judge_config={"instructions": "i"},
        ),
        lambda: client.update_evaluator("e1", name="n"),
        lambda: client.backfill_evaluator("e1"),
        lambda: client.get_evaluator_run("r1"),
        lambda: client.retry_evaluator_run("r1"),
        client.list_evaluator_runs,
        lambda: client.execute_evaluator(
            "e1", target={"target_type": "observability_trace", "target_id": "t1"}
        ),
        lambda: client.create_score(
            measure_id="m",
            target={"target_type": "observability_trace", "target_id": "t1"},
            numeric_value=1.0,
        ),
        lambda: client.preview_evaluation_dataset_example_from_trace(
            "t1", evaluation_dataset_id="d1"
        ),
        lambda: client.list_scores(
            target={"target_type": "observability_trace", "target_id": "t1"}
        ),
    ]


def test_configured_project_addresses_every_call(monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "project_a")
    client, sent = _recording_client(EvaluationConfig())
    for call in _calls(client):
        with pytest.raises(RuntimeError):
            call()
    assert len(sent) == len(_calls(client))
    assert all(
        p.startswith(("/api/v1/projects/project_a/", "/api/v1beta/projects/project_a/"))
        for _, p in sent
    )


def test_explicit_project_beats_the_configured_one(monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "project_a")
    client, sent = _recording_client(EvaluationConfig(project_id="project_b"))
    for call in _calls(client):
        with pytest.raises(RuntimeError):
            call()
    assert sent and all(
        p.startswith(("/api/v1/projects/project_b/", "/api/v1beta/projects/project_b/"))
        for _, p in sent
    )


def test_no_project_sends_nothing(monkeypatch):
    client, sent = _recording_client(EvaluationConfig(project_id=None))
    for call in _calls(client):
        with pytest.raises(ProjectRequiredError):
            call()
    assert sent == []


def test_no_project_opens_no_connection_on_the_real_transport(monkeypatch):
    opened: list[object] = []
    monkeypatch.setattr(
        "traigent.evaluation.client.open_no_redirect",
        lambda *a, **k: opened.append(a),
    )
    client = EvaluationClient(config=EvaluationConfig(project_id=None))
    for call in _calls(client):
        with pytest.raises(ProjectRequiredError):
            call()
    assert opened == []
