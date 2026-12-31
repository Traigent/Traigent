"""Tests covering ownership enforcement behaviour for hardened endpoints."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from traigent.cloud.trial_operations import TrialOperations

# SDK #2033: opt into the connected/backend code paths (see pyproject markers).
pytestmark = pytest.mark.backend_online


@pytest.fixture(autouse=True)
def _mock_public_cloud_dns(monkeypatch):
    """Keep URL validation deterministic for ownership tests."""
    monkeypatch.setenv("ENVIRONMENT", "production")

    def _resolve_public_backend(_host, _port, *_args, **_kwargs):
        return [(0, 0, 0, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(
        "traigent.cloud.url_security.socket.getaddrinfo",
        _resolve_public_backend,
    )


@pytest.mark.asyncio
async def test_trial_operations_register_forbidden_logs(caplog, monkeypatch):
    """403 responses should emit remediation guidance and return False."""
    # Disable offline mode so backend calls are actually made
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")

    backend_config = SimpleNamespace(
        backend_base_url="http://localhost:5000",
        api_base_url="http://localhost:5000/v1",
    )
    auth_core = SimpleNamespace(
        get_headers=AsyncMock(return_value={"Authorization": "Bearer tok"}),
        get_owner_fingerprint=lambda: {
            "owner_user_id": "owner-1",
            "owner_api_key_preview": "tg_preview",
            "credential_source": "unit-test",
        },
    )
    auth_manager = SimpleNamespace(
        augment_headers=AsyncMock(return_value={"Authorization": "Bearer tok"}),
        auth=auth_core,
    )
    client = SimpleNamespace(
        backend_config=backend_config,
        auth_manager=auth_manager,
        _map_to_backend_status=Mock(return_value="ACTIVE"),
    )

    trial_ops = TrialOperations(client)

    mock_response = Mock(status=403)
    mock_response.text = AsyncMock(return_value="Forbidden: session owner mismatch")

    response_cm = AsyncMock()
    response_cm.__aenter__.return_value = mock_response

    session = AsyncMock()
    session.post = Mock(return_value=response_cm)

    with patch.object(
        client, "_ensure_session", AsyncMock(return_value=session), create=True
    ):
        with caplog.at_level(logging.ERROR):
            success = await trial_ops.register_trial_start(
                "session-1", "trial-99", {"temperature": 0.5}
            )

    assert success is False
    auth_manager.augment_headers.assert_awaited_once()
    assert any("Re-authenticate" in message for message in caplog.messages)
