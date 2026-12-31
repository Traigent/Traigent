"""Observability requests are project-scoped; a missing project sends nothing."""

from __future__ import annotations

import pytest

from traigent.observability import ObservabilityClient, ObservabilityConfig
from traigent.utils.exceptions import ProjectRequiredError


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
    with pytest.raises(ProjectRequiredError):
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
        with pytest.raises(ProjectRequiredError):
            call()
    assert sent == []


BOUND = "https://backend.example/api/v1beta/projects/project_a/observability"


def _buffered_client(monkeypatch):
    """A client holding one real buffered trace captured under project A."""
    from traigent.observability import client as client_mod

    monkeypatch.setattr(client_mod, "may_send_telemetry", lambda: True)
    # Without a credential the client sends nothing at all, so the check under test is never reached.
    monkeypatch.setenv("TRAIGENT_API_KEY", "test-key")
    opened: list[str] = []

    def fake_open(self, http_request, **kwargs):
        opened.append(http_request.full_url)
        raise RuntimeError("stop after capture")

    monkeypatch.setattr(ObservabilityClient, "_open_http_request", fake_open)
    cfg = ObservabilityConfig(
        backend_origin="https://backend.example",
        project_id="project_a",
        batch_size=100,
        max_buffer_age=60.0,
    )
    client = ObservabilityClient(cfg)
    trace_id = client.start_trace("t", trace_id="trace_a1")
    client.end_trace(trace_id)
    return client, cfg, opened


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("project_id", "project_b"),
        ("api_path", "/api/v1beta/projects/project_b/observability"),
        ("backend_origin", "https://other.example"),
    ],
)
def test_conflicting_destination_sends_nothing_and_fails_the_batch(
    monkeypatch, field, value
):
    client, cfg, opened = _buffered_client(monkeypatch)
    setattr(cfg, field, value)
    result = client.flush()
    assert opened == []
    assert result.failed_batches >= 1
    assert result.items_sent == 0
    with pytest.raises(ValueError, match="destination changed|names a project"):
        client._request_json("GET", "/traces/t1")
    assert opened == []


def test_unscoped_root_resolving_to_the_same_project_sends_to_the_bound_url(
    monkeypatch,
):
    client, cfg, opened = _buffered_client(monkeypatch)
    cfg.api_path = "/api/v1beta/observability"
    client.flush()
    assert opened and all(u == f"{BOUND}/ingest" for u in opened)


def test_config_changed_after_the_check_still_sends_to_the_bound_url(monkeypatch):
    client, cfg, opened = _buffered_client(monkeypatch)
    original = client._current_destination

    def check_then_mutate():
        result = original()
        cfg.project_id = "project_b"
        cfg.api_path = "/api/v1beta/projects/project_b/observability"
        cfg.backend_origin = "https://other.example"
        return result

    monkeypatch.setattr(client, "_current_destination", check_then_mutate)
    client.flush()
    assert opened and all(u == f"{BOUND}/ingest" for u in opened)


def test_pre_scoped_path_conflicting_with_project_is_rejected_at_construction():
    cfg = ObservabilityConfig(
        backend_origin="https://backend.example",
        project_id="project_a",
        api_path="/api/v1beta/projects/project_b/observability",
    )
    with pytest.raises(ValueError, match="names a project"):
        ObservabilityClient(cfg)
