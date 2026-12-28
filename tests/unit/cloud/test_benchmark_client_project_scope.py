"""BenchmarkClient generation is attributed to the configured project (Traigent/Traigent#1066).

The project travels in the ``X-Project-Id`` header of POST /api/v1/datasets/generate.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

import traigent.cloud.benchmark_client as bc_module
from traigent.cloud.benchmark_client import BenchmarkClient, BenchmarkClientConfig
from traigent.utils.error_handler import OfflineModeError

# SDK #2033: opt into the connected/backend code paths (see pyproject markers).
pytestmark = pytest.mark.backend_online

ORIGIN = "https://api.example.test"


def _config(project_id):
    return BenchmarkClientConfig(
        backend_origin=ORIGIN, api_key="k", tenant_id=None, project_id=project_id
    )


# --- address and project header --------------------------------------------


@pytest.mark.parametrize("project_id", ["proj-123", None])
def test_generate_path_is_the_same_with_and_without_a_project(project_id):
    assert _config(project_id).generate_path() == "/api/v1/datasets/generate"


def test_project_travels_in_the_header_unchanged():
    assert _config(" a/b c ").build_headers()["X-Project-Id"] == "a/b c"


@pytest.mark.parametrize("project_id", [None, "", "  "])
def test_no_project_sends_no_project_header(project_id):
    assert "X-Project-Id" not in _config(project_id).build_headers()


# --- end-to-end URL (capture the outbound Request) -------------------------


def _capture_urlopen(monkeypatch):
    """Patch urlopen to return a minimal benchmark response and capture the Request."""
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    captured = {}
    body = json.dumps(
        {
            "data": {
                "examples": [],
                "benchmark": {"id": "b1", "name": "n"},
                "status": "ok",
            }
        }
    ).encode()

    def fake_urlopen(http_req, timeout=None):
        captured["url"] = http_req.full_url
        captured["method"] = http_req.get_method()
        captured["project"] = http_req.get_header("X-project-id")
        cm = MagicMock()
        cm.__enter__.return_value = MagicMock(read=lambda amount=-1: body)
        cm.__exit__.return_value = False
        return cm

    patcher = patch.object(bc_module, "open_no_redirect", side_effect=fake_urlopen)
    return captured, patcher


@pytest.mark.parametrize("project_id", ["proj-123", None])
def test_generate_sync_sends_one_request_that_names_the_project(
    monkeypatch, project_id
):
    captured, patcher = _capture_urlopen(monkeypatch)
    client = BenchmarkClient(_config(project_id))
    with patcher as urlopen:
        client.generate_sync(description="qa", count=5, use_case="question-answering")
    assert urlopen.call_count == 1
    assert captured["method"] == "POST"
    assert captured["url"] == f"{ORIGIN}/api/v1/datasets/generate"
    assert captured["project"] == project_id


def test_no_egress_blocks_benchmark_generation(monkeypatch):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    client = BenchmarkClient(_config(None), no_egress=True)

    with patch.object(bc_module, "open_no_redirect") as urlopen:
        with pytest.raises(OfflineModeError):
            client.generate_sync(
                description="qa", count=5, use_case="question-answering"
            )

    urlopen.assert_not_called()
