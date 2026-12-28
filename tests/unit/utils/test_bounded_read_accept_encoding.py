"""Every httpx client that installs the response cap pins Accept-Encoding centrally."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

import traigent
from traigent.utils.bounded_read import ACCEPT_ENCODING

PKG = Path(traigent.__file__).resolve().parent
BOUNDED = PKG / "utils" / "bounded_read.py"


def _py_sources() -> list[Path]:
    return [p for p in PKG.rglob("*.py") if p != BOUNDED]


def test_accept_encoding_is_gzip_deflate() -> None:
    assert ACCEPT_ENCODING == "gzip, deflate"


def test_hook_users_use_the_bundled_pin() -> None:
    """A client that installs ``event_hooks`` must take them from the shared
    factory, never the bare response hook (which has no Accept-Encoding pin)."""
    offenders = []
    for path in _py_sources():
        text = path.read_text(encoding="utf-8")
        if re.search(r"capped_httpx_response_hook", text):
            offenders.append(f"{path.relative_to(PKG)}: bare response hook")
        for match in re.finditer(r"event_hooks\s*=\s*([^\n]*)", text):
            if "capped_httpx_event_hooks" not in match.group(1):
                offenders.append(
                    f"{path.relative_to(PKG)}: event_hooks without the shared factory"
                )
    assert not offenders, offenders


def _clients() -> list[tuple[str, Any]]:
    from traigent.analytics.example_insights import ExampleInsightsClient
    from traigent.analytics.optimization_plan import OptimizationPlanClient
    from traigent.cloud.analytics_client import BackendAnalyticsClient
    from traigent.economics.client import EconomicsTelemetryClient
    from traigent.hybrid.http_transport import HTTPTransport

    url = "https://backend.example.test"
    return [
        ("analytics", BackendAnalyticsClient(backend_url=url, api_key="k" * 40)),
        ("economics", EconomicsTelemetryClient(backend_url=url, api_key="k" * 40)),
        ("plan", OptimizationPlanClient(backend_url=url, api_key="k" * 40)),
        ("insights", ExampleInsightsClient(backend_url=url, api_key="k" * 40)),
        ("hybrid", HTTPTransport(base_url=url)),
    ]


@pytest.mark.parametrize(
    "name", ["analytics", "economics", "plan", "insights", "hybrid"]
)
def test_every_hooked_client_sends_exactly_gzip_deflate(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("zstandard")  # httpx would otherwise advertise zstd
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    sent: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers.get("accept-encoding"))
        return httpx.Response(200, json={})

    real = httpx.AsyncClient

    class Recording(real):  # type: ignore[valid-type, misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", Recording)
    client = dict(_clients())[name]

    async def go() -> None:
        http = client._get_client()
        if asyncio.iscoroutine(http):
            http = await http
        # a caller-supplied header must not win either
        await http.get("/x")
        await http.get("/y", headers={"Accept-Encoding": "zstd, br"})
        await http.aclose()

    asyncio.run(go())
    assert sent == [ACCEPT_ENCODING, ACCEPT_ENCODING]


def test_factory_returns_request_and_response_hooks() -> None:
    from traigent.utils.bounded_read import capped_httpx_event_hooks

    hooks = capped_httpx_event_hooks()
    assert set(hooks) == {"request", "response"}
    assert all(callable(h) for v in hooks.values() for h in v)
