"""BenchmarkClient generation is project-scoped (Traigent/Traigent#1066).

The backend's generate routes are not project-scoped; this client posts to
POST /api/v1/datasets/generate. A configured project is
therefore sent as the X-Project-Id header. With no project, no header is sent.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

import traigent.cloud.benchmark_client as bc_module
from traigent.cloud.benchmark_client import BenchmarkClient, BenchmarkClientConfig
from traigent.utils.error_handler import OfflineModeError
from traigent.utils.exceptions import ClientError

# SDK #2033: opt into the connected/backend code paths (see pyproject markers).
pytestmark = pytest.mark.backend_online

ORIGIN = "https://api.example.test"


def _config(project_id):
    return BenchmarkClientConfig(
        backend_origin=ORIGIN, api_key="k", tenant_id=None, project_id=project_id
    )


# --- generate_path ---------------------------------------------------------

# The only generate route the backend serves for this client.
SERVED_PATH = "/api/v1/datasets/generate"


@pytest.mark.parametrize("project_id", ["proj-123", "a/b c", None])
def test_generate_path_is_the_served_route(project_id):
    assert _config(project_id).generate_path() == SERVED_PATH


@pytest.mark.parametrize(
    "project_id, expected", [("proj-123", "proj-123"), ("  p1 ", "p1"), (None, None)]
)
def test_configured_project_is_sent_as_header(monkeypatch, project_id, expected):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from-env-must-not-win")
    assert _config(project_id).build_headers().get("X-Project-Id") == expected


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
        captured["project"] = http_req.get_header("X-project-id")
        cm = MagicMock()
        cm.__enter__.return_value = MagicMock(read=lambda: body)
        cm.__exit__.return_value = False
        return cm

    patcher = patch.object(bc_module, "open_no_redirect", side_effect=fake_urlopen)
    return captured, patcher


@pytest.mark.parametrize("project_id", ["proj-123", None])
def test_generate_sync_targets_served_route(monkeypatch, project_id):
    captured, patcher = _capture_urlopen(monkeypatch)
    client = BenchmarkClient(_config(project_id))
    with patcher:
        client.generate_sync(description="qa", count=5, use_case="question-answering")
    assert captured == {"url": f"{ORIGIN}{SERVED_PATH}", "project": project_id}


def test_no_egress_blocks_benchmark_generation(monkeypatch):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    client = BenchmarkClient(_config(None), no_egress=True)

    with patch.object(bc_module, "open_no_redirect") as urlopen:
        with pytest.raises(OfflineModeError):
            client.generate_sync(
                description="qa", count=5, use_case="question-answering"
            )

    urlopen.assert_not_called()


@pytest.mark.parametrize(
    "project_id",
    [
        "SECRET\nX-Evil: 1",
        "SECRET\u2192",
        # http.client lets these through: folded CR/LF, NUL, DEL.
        "SECRET\n\tX-Evil: 1",
        "SECRET\r\n X-Evil: 1",
        "SECRET\x00x",
        "SECRET\x7fx",
        # A trailing control character is refused, not trimmed and sent.
        "SECRET\n",
        "SECRET\r",
        "SECRET\t",
        "\n",
    ],
)
def test_project_id_unfit_for_a_header_is_not_echoed(monkeypatch, project_id):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    client = BenchmarkClient(_config(project_id))
    with pytest.raises(ClientError) as caught:
        client.generate_sync(description="qa", count=5, use_case="question-answering")
    assert "X-Project-Id" in str(caught.value)
    assert "SECRET" not in str(caught.value)
