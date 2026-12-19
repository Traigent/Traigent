"""Without a project, configuration-run writes send nothing at all.

Uses the real client and the real auth path (no mocked auth manager). The spy
records any aiohttp session or request and any call into the auth header
preparation (which can validate the key over the network); none may happen.
"""

from __future__ import annotations

from typing import Any

import pytest

from traigent.cloud._aiohttp_compat import aiohttp
from traigent.cloud.backend_client import BackendClientConfig, BackendIntegratedClient
from traigent.cloud.backend_components import BackendAuthManager

pytestmark = pytest.mark.backend_online

_KEY = "uk_" + ("b" * 43)  # pragma: allowlist secret


@pytest.fixture
def transport_spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setenv("TRAIGENT_API_KEY", _KEY)
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", "https://backend.example.test")
    for name in ("TRAIGENT_PROJECT_ID", "TRAIGENT_OFFLINE", "TRAIGENT_OFFLINE_MODE"):
        monkeypatch.delenv(name, raising=False)
    seen: list[str] = []
    real_init = aiohttp.ClientSession.__init__

    def spy_init(self: Any, *args: Any, **kwargs: Any) -> None:
        seen.append("ClientSession()")
        real_init(self, *args, **kwargs)

    async def spy_request(self: Any, method: str, url: Any, **kwargs: Any) -> Any:
        seen.append(f"{method} {url}")
        raise AssertionError(f"unexpected request: {method} {url}")

    real_augment = BackendAuthManager.augment_headers

    async def spy_augment(self: Any, *args: Any, **kwargs: Any) -> Any:
        # Real auth path, only recorded: it may validate the key over the network.
        seen.append("augment_headers()")
        return await real_augment(self, *args, **kwargs)

    monkeypatch.setattr(BackendAuthManager, "augment_headers", spy_augment)
    monkeypatch.setattr(aiohttp.ClientSession, "__init__", spy_init)
    monkeypatch.setattr(aiohttp.ClientSession, "_request", spy_request)
    return seen


def _client() -> BackendIntegratedClient:
    return BackendIntegratedClient(
        api_key=_KEY,
        backend_config=BackendClientConfig(
            backend_base_url="https://backend.example.test"
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("write", ["status", "measures", "weighted_score"])
async def test_missing_project_sends_no_request(
    transport_spy: list[str], write: str
) -> None:
    client = _client()
    if write == "status":
        result = await client._update_config_run_status("run_1", "completed")
    elif write == "measures":
        result = await client._update_config_run_measures("run_1", {"accuracy": 0.9})
    else:
        result = await client.update_trial_weighted_scores("run_1", 0.5)
    assert result is False
    assert transport_spy == []
