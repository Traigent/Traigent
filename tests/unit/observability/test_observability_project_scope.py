"""Observability requests are project-scoped; a missing project sends nothing."""

from __future__ import annotations

import pytest

from traigent.observability import ObservabilityClient, ObservabilityConfig


@pytest.fixture(autouse=True)
def _no_env_project(monkeypatch):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)


def test_configured_project_addresses_ingest(monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "project_a")
    cfg = ObservabilityConfig(backend_origin="https://backend.example")
    assert cfg.ingest_url == (
        "https://backend.example/api/v1beta/projects/project_a/observability/ingest"
    )


def test_explicit_project_beats_the_configured_one(monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "project_a")
    cfg = ObservabilityConfig(
        backend_origin="https://backend.example", project_id="project_b"
    )
    assert "/projects/project_b/" in cfg.ingest_url
    assert "project_a" not in cfg.ingest_url


def test_no_project_refuses_ingest_url_and_reads_without_sending():
    cfg = ObservabilityConfig(backend_origin="https://backend.example")
    with pytest.raises(ValueError, match="project id"):
        cfg.ingest_url  # noqa: B018
    sent: list[tuple] = []
    client = ObservabilityClient(
        cfg, request_sender=lambda m, p, b=None: sent.append((m, p))
    )
    for call in (
        lambda: client.get_trace("t1"),
        lambda: client.get_session("s1"),
        lambda: client.get_trace_observations("t1"),
        lambda: client.list_comments("t1"),
    ):
        with pytest.raises(ValueError, match="project id"):
            call()
    assert sent == []
