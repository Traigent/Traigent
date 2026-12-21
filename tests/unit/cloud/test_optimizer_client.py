import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from traigent.cloud.optimizer_client import OptimizerDirectClient

# SDK #2033: opt into the connected/backend code paths (see pyproject markers).
pytestmark = pytest.mark.backend_online


@pytest.fixture(autouse=True)
def _mock_public_optimizer_dns(monkeypatch):
    """Keep optimizer endpoint validation deterministic for mocked tests."""
    monkeypatch.setenv("ENVIRONMENT", "production")

    def _resolve_public_backend(_host, _port, *_args, **_kwargs):
        return [(0, 0, 0, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(
        "traigent.cloud.url_security.socket.getaddrinfo",
        _resolve_public_backend,
    )


@pytest.mark.asyncio
async def test_submit_metrics_flushes_with_lock(monkeypatch):
    client = OptimizerDirectClient("https://api.example.com", "secret-token")
    client._batch_size = 1  # flush immediately so every submission is a batch of 1
    flushed_batches: list[list[tuple[str, dict]]] = []

    async def fake_flush_buffer():
        assert client._buffer_lock.locked()
        flushed_batches.append(list(client._metric_buffer))
        client._metric_buffer.clear()
        return {"status": "flushed", "count": len(flushed_batches[-1])}

    monkeypatch.setattr(client, "_flush_buffer", fake_flush_buffer)

    result = await client.submit_metrics("session-1", "trial-1", {"score": 0.5}, 1.2)
    assert result["status"] == "flushed"
    assert flushed_batches and len(flushed_batches[0]) == 1

    flushed_batches.clear()

    async def submit(metric_value: float):
        return await client.submit_metrics(
            "session-2",
            f"trial-{metric_value}",
            {"score": metric_value},
            0.5,
        )

    await asyncio.gather(*(submit(v) for v in (0.1, 0.2, 0.3)))
    assert len(flushed_batches) == 3
    assert sum(len(batch) for batch in flushed_batches) == 3


def test_optimizer_client_requires_endpoint_and_token():
    with pytest.raises(ValueError):
        OptimizerDirectClient("", "token")
    with pytest.raises(ValueError):
        OptimizerDirectClient("https://api.example.com", " ")


def test_optimizer_client_rejects_dns_private_endpoint(monkeypatch):
    """Bearer token sessions must not be created for DNS-rebound endpoints."""

    def _resolve_to_private(host, _port, *_args, **_kwargs):
        assert host == "optimizer-rebind.example.test"
        return [(0, 0, 0, "", ("10.0.0.9", 0))]

    monkeypatch.setattr(
        "traigent.cloud.url_security.socket.getaddrinfo",
        _resolve_to_private,
    )

    with pytest.raises(ValueError, match="must not resolve to private"):
        OptimizerDirectClient(
            "https://optimizer-rebind.example.test",
            "secret-token",
        )


@pytest.mark.asyncio
async def test_submit_metrics_validates_identifiers(monkeypatch):
    client = OptimizerDirectClient("https://api.example.com", "secret-token")

    with pytest.raises(ValueError):
        await client.submit_metrics(
            " ",
            "trial-1",
            {"score": 0.9},
            0.4,
        )

    with pytest.raises(ValueError):
        await client.submit_metrics(
            "session-1",
            "",
            {"score": 0.9},
            0.4,
        )


@pytest.mark.asyncio
async def test_context_exit_suppresses_cancelled_flush_task() -> None:
    client = OptimizerDirectClient("https://api.example.com", "secret-token")
    client.flush = AsyncMock()
    client.session = MagicMock()
    client.session.close = AsyncMock()

    async def wait_forever() -> None:
        await asyncio.sleep(3600)

    client._flush_task = asyncio.create_task(wait_forever())

    await client.__aexit__(None, None, None)

    assert client._flush_task.cancelled()
    client.flush.assert_awaited_once()
    client.session.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_periodic_flush_reraises_cancelled_error(monkeypatch) -> None:
    client = OptimizerDirectClient("https://api.example.com", "secret-token")

    async def raise_cancelled(*_args, **_kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, "sleep", raise_cancelled)

    with pytest.raises(asyncio.CancelledError):
        await client._periodic_flush()


@pytest.mark.asyncio
async def test_get_next_configuration_fails_closed_and_sends_nothing() -> None:
    """The backend serves no next-configuration read, so nothing is requested."""
    from traigent.utils.exceptions import PlatformCapabilityError

    client = OptimizerDirectClient("https://optimizer.example.com", "token")
    client.session = MagicMock()
    with pytest.raises(PlatformCapabilityError, match="next hybrid optimizer"):
        await client.get_next_configuration("session-1")
    client.session.get.assert_not_called()
    client.session.post.assert_not_called()
