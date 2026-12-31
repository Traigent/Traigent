"""Remote response reads are size-capped and JSON parsing is depth-safe."""

from __future__ import annotations

import asyncio
import gzip
import io
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from traigent.admin.client import EnterpriseAdminClient
from traigent.cloud.benchmark_client import BenchmarkClient
from traigent.core_metrics.client import CoreMetricsClient
from traigent.evaluation.client import EvaluationClient
from traigent.hybrid.http_transport import HTTPTransport
from traigent.hybrid.mcp_transport import MCPTransport
from traigent.hybrid.transport import TransportError
from traigent.observability.client import ObservabilityClient
from traigent.observability.config import ObservabilityConfig
from traigent.projects.client import ProjectManagementClient
from traigent.prompts.client import PromptManagementClient
from traigent.prompts.config import PromptManagementConfig
from traigent.utils.bounded_read import (
    DEFAULT_MAX_RESPONSE_BYTES,
    MAX_RESPONSE_BYTES_ENV,
    ResponseDepthError,
    ResponseTooLargeError,
    check_text_size,
    loads_json_depth_safe,
    max_response_bytes,
    read_aiohttp_json,
    read_httpx_body_capped,
    read_httpx_body_capped_sync,
    read_requests_bytes,
    read_requests_json,
    read_response_bytes,
)
from traigent.utils.exceptions import ConfigurationError

_REAL_ASYNC_CLIENT = httpx.AsyncClient
DEEP_JSON = "[" * 200_000 + "]" * 200_000


class _EndlessBody:
    """A response that never stops sending; an unbounded read() would hang/OOM."""

    status = 200

    def __init__(self) -> None:
        self.requested: list[int] = []

    def read(self, amount: int = -1) -> bytes:
        if amount is None or amount < 0:
            raise AssertionError("unbounded response.read()")
        self.requested.append(amount)
        return b"x" * amount

    def __enter__(self) -> _EndlessBody:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def __bool__(self) -> bool:
        return True


class _Body(_EndlessBody):
    def __init__(self, data: bytes) -> None:
        super().__init__()
        self._io = io.BytesIO(data)

    def read(self, amount: int = -1) -> bytes:
        if amount is None or amount < 0:
            raise AssertionError("unbounded response.read()")
        return self._io.read(amount)


@pytest.fixture(autouse=True)
def _online(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)


@pytest.fixture
def small_cap(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, "1024")
    return 1024


def test_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MAX_RESPONSE_BYTES_ENV, raising=False)
    assert max_response_bytes() == DEFAULT_MAX_RESPONSE_BYTES
    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, "2048")
    assert max_response_bytes() == 2048
    for bad in ("0", "-1", "abc"):
        monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, bad)
        with pytest.raises(ConfigurationError):
            max_response_bytes()


def test_read_response_bytes_is_bounded() -> None:
    body = _EndlessBody()
    with pytest.raises(ResponseTooLargeError):
        read_response_bytes(body, 100)
    assert body.requested == [101]
    assert read_response_bytes(_Body(b"abc"), 3) == b"abc"


def test_deep_json_is_typed_error() -> None:
    with pytest.raises(ResponseDepthError):
        loads_json_depth_safe(DEEP_JSON)


def _patch_opener(
    monkeypatch: pytest.MonkeyPatch, client_cls: type, body: object
) -> None:
    # Patch through the client's own function globals, not a dotted module path:
    # other tests pop/restore ``sys.modules`` and a dotted lookup can then resolve
    # to a different module object than the one the imported class runs in.
    globs = client_cls.__init__.__globals__
    assert "open_no_redirect" in globs
    monkeypatch.setitem(globs, "open_no_redirect", lambda *a, **k: body)


@pytest.mark.parametrize(
    "call",
    [
        lambda: EvaluationClient().get_evaluator("e"),
        lambda: PromptManagementClient(
            PromptManagementConfig(project_id="proj")
        ).get_prompt("p"),
        lambda: BenchmarkClient()._post("/x", {}),
    ],
    ids=["evaluation", "prompts", "benchmark"],
)
def test_urllib_clients_cap_and_depth(
    monkeypatch: pytest.MonkeyPatch, small_cap: int, call
) -> None:
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj")
    modules = [EvaluationClient, PromptManagementClient, BenchmarkClient]
    for module in modules:
        _patch_opener(monkeypatch, module, _EndlessBody())
    with pytest.raises(ResponseTooLargeError):
        call()
    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(len(DEEP_JSON) + 10))
    for module in modules:
        _patch_opener(monkeypatch, module, _Body(DEEP_JSON.encode()))
    with pytest.raises(ResponseDepthError):
        call()


def _http_transport(monkeypatch: pytest.MonkeyPatch, handler) -> HTTPTransport:
    # A subclass, not a function: the egress gate inspects the client's class.
    class _Client(_REAL_ASYNC_CLIENT):
        def __init__(self, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            kwargs.pop("http2", None)
            super().__init__(**kwargs)

    monkeypatch.setattr("traigent.hybrid.http_transport.httpx.AsyncClient", _Client)
    return HTTPTransport(base_url="http://localhost:8080")


@pytest.mark.asyncio
async def test_http_transport_caps_streamed_body(
    monkeypatch: pytest.MonkeyPatch, small_cap: int
) -> None:
    async def chunks():
        for _ in range(100):
            yield b"y" * 100

    class _Stream(httpx.AsyncByteStream):
        def __aiter__(self):
            return chunks()

    transport = _http_transport(
        monkeypatch, lambda req: httpx.Response(200, stream=_Stream())
    )
    with pytest.raises(TransportError, match="size limit"):
        await transport._request("GET", "/x")
    await transport.close()


@pytest.mark.asyncio
async def test_http_transport_rejects_declared_oversize_and_deep_json(
    monkeypatch: pytest.MonkeyPatch, small_cap: int
) -> None:
    transport = _http_transport(
        monkeypatch,
        lambda req: httpx.Response(200, content=b"z" * 2000),
    )
    with pytest.raises(TransportError, match="size limit"):
        await transport._request("GET", "/x")
    await transport.close()

    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(len(DEEP_JSON) + 10))
    transport = _http_transport(
        monkeypatch, lambda req: httpx.Response(200, content=DEEP_JSON.encode())
    )
    with pytest.raises(TransportError, match="nested too deeply"):
        await transport._request("GET", "/x")
    await transport.close()


@pytest.mark.asyncio
async def test_http_transport_normal_response_unaffected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _http_transport(
        monkeypatch, lambda req: httpx.Response(200, json={"ok": True})
    )
    assert await transport._request("GET", "/x") == {"ok": True}
    await transport.close()


class _Resp:
    success = True

    def __init__(self, content: str) -> None:
        self.data = {"content": content}


@pytest.mark.asyncio
async def test_mcp_resource_cap_and_depth(
    monkeypatch: pytest.MonkeyPatch, small_cap: int
) -> None:
    transport = MCPTransport(mcp_client=AsyncMock())
    transport._client.read_resource = AsyncMock(return_value=_Resp("1" * 5000))
    with pytest.raises(TransportError, match="size limit"):
        await transport._read_resource("traigent://x")

    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(len(DEEP_JSON) + 10))
    transport._client.read_resource = AsyncMock(return_value=_Resp(DEEP_JSON))
    with pytest.raises(TransportError, match="nested too deeply"):
        await transport._read_resource("traigent://x")


@pytest.mark.asyncio
async def test_http_transport_caps_decoded_gzip_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A small encoded body that inflates past the cap is refused."""
    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, "10000")
    payload = gzip.compress(b'["' + b"a" * 2_000_000 + b'"]')
    assert len(payload) < 10_000

    class _Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield payload

    transport = _http_transport(
        monkeypatch,
        lambda req: httpx.Response(
            200, stream=_Stream(), headers={"Content-Encoding": "gzip"}
        ),
    )
    with pytest.raises(TransportError, match="size limit"):
        await transport._request("GET", "/x")
    await transport.close()


def test_mcp_cap_counts_utf8_bytes(small_cap: int) -> None:
    check_text_size("a" * 1024)
    with pytest.raises(ResponseTooLargeError):
        check_text_size("\u00e9" * 600)  # 600 chars, 1200 bytes


class _FakeRequestsResponse:
    def __init__(self, data: bytes, headers: dict | None = None) -> None:
        self._data = data
        self.headers = headers or {}
        self.closed = False

    def iter_content(self, size: int):
        for i in range(0, len(self._data), size):
            yield self._data[i : i + size]

    def close(self) -> None:
        self.closed = True


def test_read_requests_json_cap_and_depth(small_cap: int) -> None:
    ok = _FakeRequestsResponse(b'{"a": 1}')
    assert read_requests_json(ok) == {"a": 1}
    big = _FakeRequestsResponse(b"1" * 5000)
    with pytest.raises(ResponseTooLargeError):
        read_requests_json(big)
    assert big.closed
    declared = _FakeRequestsResponse(b"1", {"Content-Length": "999999"})
    with pytest.raises(ResponseTooLargeError):
        read_requests_json(declared)
    with pytest.raises(ResponseDepthError):
        read_requests_json(_FakeRequestsResponse(b"[" * 200_000), max_bytes=10**9)


@pytest.mark.asyncio
async def test_read_aiohttp_json_cap_and_depth(small_cap: int) -> None:
    class _Content:
        def __init__(self, data: bytes) -> None:
            self._data = data

        async def iter_chunked(self, size: int):
            for i in range(0, len(self._data), size):
                yield self._data[i : i + size]

    class _Resp:
        def __init__(self, data: bytes, headers: dict | None = None) -> None:
            self.content = _Content(data)
            self.headers = headers or {"Content-Type": "application/json"}

    assert await read_aiohttp_json(_Resp(b"[1]")) == [1]
    with pytest.raises(ResponseTooLargeError):
        await read_aiohttp_json(_Resp(b"1" * 5000))
    with pytest.raises(ResponseDepthError):
        await read_aiohttp_json(_Resp(b"[" * 100_000), max_bytes=10**9)


@pytest.mark.parametrize(
    "call",
    [
        lambda: ProjectManagementClient().get_project("p"),
        lambda: EnterpriseAdminClient().get_tenant("t"),
        lambda: CoreMetricsClient()._request_json_sync("GET", "/x"),
        lambda: CoreMetricsClient()._request_text_sync("GET", "/x"),
    ],
    ids=["projects", "admin", "core_metrics_json", "core_metrics_text"],
)
def test_more_urllib_clients_cap(
    monkeypatch: pytest.MonkeyPatch, small_cap: int, call
) -> None:
    for module in (EnterpriseAdminClient, CoreMetricsClient):
        _patch_opener(monkeypatch, module, _EndlessBody())

    class _Opener:
        def open(self, *a, **k):
            return _EndlessBody()

    monkeypatch.setitem(
        ProjectManagementClient.__init__.__globals__,
        "_build_opener",
        lambda *a: _Opener(),
    )
    with pytest.raises(ResponseTooLargeError):
        call()


def _obs_client(monkeypatch: pytest.MonkeyPatch, body: object) -> ObservabilityClient:
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj")
    client = ObservabilityClient(
        ObservabilityConfig(
            backend_origin="http://localhost:5000",
            api_key="test-key",  # pragma: allowlist secret
            batch_size=10,
            max_buffer_age=0.1,
            max_queue_size=10,
        ),
        sender=lambda traces: None,
    )
    monkeypatch.setattr(client, "_open_http_request", lambda req, **_: body)
    return client


def test_observability_ingest_and_request_paths_capped(
    monkeypatch: pytest.MonkeyPatch, small_cap: int
) -> None:
    client = _obs_client(monkeypatch, _EndlessBody())
    with pytest.raises(ResponseTooLargeError):
        client._post_batch_sync([{"id": "t", "name": "n", "observations": []}])
    with pytest.raises(ResponseTooLargeError):
        client._request_json_sync("GET", "/x")
    client.close()


def test_observability_request_depth_guarded(
    monkeypatch: pytest.MonkeyPatch, small_cap: int
) -> None:
    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(len(DEEP_JSON) + 10))
    client = _obs_client(monkeypatch, _Body(DEEP_JSON.encode()))
    with pytest.raises(ResponseDepthError):
        client._request_json_sync("GET", "/x")
    client.close()


def _stream_client(body_chunks, headers=None, produced=None):
    """An httpx client whose response is a real (unread) stream."""

    class _Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for chunk in body_chunks:
                if produced is not None:
                    produced.append(1)
                yield chunk

    return httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, stream=_Stream(), headers=headers)
        )
    )


@pytest.mark.asyncio
async def test_connector_fetch_once_caps_streamed_body(small_cap: int) -> None:
    from traigent.connectors.http import HttpKernel

    produced: list[int] = []

    def endless():
        for _ in range(10_000):
            yield b"x" * 100

    client = _stream_client(endless(), produced=produced)
    with pytest.raises(ResponseTooLargeError):
        await HttpKernel._fetch_once(client, "GET", "http://x/", {}, 5)
    assert len(produced) < 20  # stopped at the cap, did not drain the stream
    await client.aclose()


ZSTD_BOMB_LEN = 64 * 1024 * 1024


def _zstd_bomb() -> bytes:
    zstandard = pytest.importorskip("zstandard")
    frame = zstandard.ZstdCompressor(level=19).compress(b"\0" * ZSTD_BOMB_LEN)
    assert len(frame) < 100_000
    return frame


@pytest.fixture
def no_httpx_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if httpx's own (unbounded) content decoders are invoked."""
    from httpx import _decoders

    def _boom(self, data):
        raise AssertionError("httpx decoder invoked on an unvetted body")

    for name in ("ZStandardDecoder", "BrotliDecoder", "GZipDecoder", "DeflateDecoder"):
        cls = getattr(_decoders, name, None)
        if cls is not None:
            monkeypatch.setattr(cls, "decode", _boom)


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["zstd", "br", "unknown", "gzip, zstd"])
async def test_unsupported_content_encoding_refused_before_decoding(
    monkeypatch: pytest.MonkeyPatch, no_httpx_decoding: None, encoding: str
) -> None:
    from traigent.connectors.http import HttpKernel
    from traigent.utils.bounded_read import ResponseEncodingError

    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(1024 * 1024))
    frame = _zstd_bomb() if encoding == "zstd" else b"\x00" * 64
    client = _stream_client([frame], {"Content-Encoding": encoding})
    with pytest.raises(ResponseEncodingError):
        await HttpKernel._fetch_once(client, "GET", "http://x/", {}, 5)
    await client.aclose()

    transport = _http_transport(
        monkeypatch,
        lambda req: httpx.Response(
            200,
            stream=_OneChunk(frame),
            headers={"Content-Encoding": encoding},
        ),
    )
    with pytest.raises(TransportError, match="content encoding"):
        await transport._request("GET", "/x")
    await transport.close()


class _OneChunk(httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def __aiter__(self):
        yield self._data


@pytest.mark.asyncio
async def test_gzip_single_chunk_expansion_is_bounded_in_memory(
    monkeypatch: pytest.MonkeyPatch, no_httpx_decoding: None
) -> None:
    import tracemalloc

    from traigent.connectors.http import HttpKernel

    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(1024 * 1024))
    bomb = gzip.compress(b"\0" * (200 * 1024 * 1024), compresslevel=9)
    assert len(bomb) < 1024 * 1024
    client = _stream_client([bomb], {"Content-Encoding": "gzip"})
    tracemalloc.start()
    try:
        with pytest.raises(ResponseTooLargeError):
            await HttpKernel._fetch_once(client, "GET", "http://x/", {}, 5)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 16 * 1024 * 1024
    await client.aclose()


@pytest.mark.asyncio
async def test_gzip_and_deflate_bodies_still_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import zlib

    from traigent.connectors.http import HttpKernel

    payload = b'{"ok": true}' * 100
    raw_deflate = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    cases = {
        "gzip": gzip.compress(payload),
        "deflate": zlib.compress(payload),
        "identity": payload,
    }
    for encoding, body in cases.items():
        client = _stream_client([body[:7], body[7:]], {"Content-Encoding": encoding})
        response = await HttpKernel._fetch_once(client, "GET", "http://x/", {}, 5)
        assert response.content == payload, encoding
        await client.aclose()
    body = raw_deflate.compress(payload) + raw_deflate.flush()
    client = _stream_client([body], {"Content-Encoding": "deflate"})
    assert (
        await HttpKernel._fetch_once(client, "GET", "http://x/", {}, 5)
    ).content == payload
    await client.aclose()


def _langfuse_client(monkeypatch: pytest.MonkeyPatch):
    from traigent.integrations.langfuse.client import LangfuseClient

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    client = LangfuseClient(host="https://cloud.langfuse.com")
    client._sdk_client = None
    return client


def test_langfuse_requests_call_site_is_capped(
    monkeypatch: pytest.MonkeyPatch, small_cap: int, caplog: pytest.LogCaptureFixture
) -> None:
    sent: list[int] = []

    class _Resp:
        status_code = 200
        headers: dict = {}

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, size: int):
            for _ in range(10_000):
                sent.append(size)
                yield b"x" * size

        def close(self) -> None:
            return None

    monkeypatch.setattr("requests.get", lambda *a, **k: _Resp())
    client = _langfuse_client(monkeypatch)
    with caplog.at_level("WARNING"):
        assert client._get_trace_http_legacy("trace-1") is None
    assert "response cap hit" in caplog.text
    assert "TRAIGENT_MAX_RESPONSE_BYTES" in caplog.text
    assert len(sent) < 100


@pytest.mark.asyncio
async def test_langfuse_aiohttp_call_site_is_capped(
    monkeypatch: pytest.MonkeyPatch, small_cap: int
) -> None:
    sent: list[int] = []

    class _Content:
        async def iter_chunked(self, size: int):
            for _ in range(10_000):
                sent.append(size)
                yield b"x" * size

    class _Resp:
        status = 200
        headers = {"Content-Type": "application/json"}
        content = _Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def raise_for_status(self) -> None:
            return None

    class _Session:
        def __init__(self, **_k) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def get(self, *a, **k):
            return _Resp()

    monkeypatch.setattr(
        "traigent.integrations.langfuse.client.aiohttp.ClientSession", _Session
    )
    client = _langfuse_client(monkeypatch)
    assert await client._get_trace_async_legacy("trace-1") is None
    assert len(sent) < 100


def _fake_requests_response(body: bytes, status: int = 200):
    class _Resp:
        status_code = status
        headers: dict = {}

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, size: int):
            yield body

        def close(self) -> None:
            return None

    return _Resp()


@pytest.mark.parametrize("body", [b"<html>not json</html>", b'{"a": '])
def test_langfuse_requests_non_json_200_returns_none(
    monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    monkeypatch.setattr("requests.get", lambda *a, **k: _fake_requests_response(body))
    client = _langfuse_client(monkeypatch)
    assert client._get_trace_http_legacy("trace-1") is None


def _request_info():
    import aiohttp
    from multidict import CIMultiDict, CIMultiDictProxy
    from yarl import URL

    url = URL("http://x/")
    return aiohttp.RequestInfo(url, "GET", CIMultiDictProxy(CIMultiDict()), url)


def _fake_aiohttp_session(body: bytes, content_type: str):
    class _Content:
        async def iter_chunked(self, size: int):
            yield body

    class _Resp:
        status = 200
        headers = {"Content-Type": content_type}
        content = _Content()
        request_info = _request_info()
        history = ()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def raise_for_status(self) -> None:
            return None

    class _Session:
        def __init__(self, **_k) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def get(self, *a, **k):
            return _Resp()

    return _Session


@pytest.mark.asyncio
async def test_langfuse_aiohttp_wrong_content_type_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "traigent.integrations.langfuse.client.aiohttp.ClientSession",
        _fake_aiohttp_session(b"<html>nope</html>", "text/html"),
    )
    client = _langfuse_client(monkeypatch)
    assert await client._get_trace_async_legacy("trace-1") is None


@pytest.mark.asyncio
async def test_langfuse_aiohttp_bad_json_keeps_native_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json as _json

    monkeypatch.setattr(
        "traigent.integrations.langfuse.client.aiohttp.ClientSession",
        _fake_aiohttp_session(b'{"a": ', "application/json"),
    )
    client = _langfuse_client(monkeypatch)
    with pytest.raises(_json.JSONDecodeError):
        await client._get_trace_async_legacy("trace-1")


def test_nous_token_refresh_response_is_capped(
    monkeypatch: pytest.MonkeyPatch, small_cap: int
) -> None:
    from traigent.integrations.llms import nous_auth

    class _Resp:
        status_code = 200
        headers: dict = {}

        def iter_content(self, size: int):
            for _ in range(10_000):
                yield b"x" * size

        def close(self) -> None:
            return None

    monkeypatch.setattr("requests.post", lambda *a, **k: _Resp())
    monkeypatch.setattr(nous_auth, "preflight_requests", lambda *a, **k: None)
    with pytest.raises(ResponseTooLargeError):
        nous_auth._request_new_token("rt", token_url="https://token.example/refresh")


# --- error-body parse sites, Langfuse partial pages, sibling readers --------------


def test_session_error_summary_survives_deeply_nested_body() -> None:
    from traigent.core.session_types import (
        SessionCreationFailureDetail,
        safe_http_error_summary,
    )

    assert safe_http_error_summary(500, DEEP_JSON) == "HTTP 500 | unknown"
    detail = SessionCreationFailureDetail.from_http_response(500, DEEP_JSON)
    assert detail.status_code == 500 and detail.error_code is None


def test_prompts_problem_json_deep_body_maps_by_status() -> None:
    import email.message
    from urllib import error as urlerror

    from traigent.utils.exceptions import AuthenticationError

    headers = email.message.Message()
    headers["Content-Type"] = "application/problem+json"
    exc = urlerror.HTTPError("http://x/", 401, "no", headers, None)
    client = PromptManagementClient(PromptManagementConfig(project_id="proj"))
    with pytest.raises(AuthenticationError):
        client._raise_for_response(exc, DEEP_JSON)


def test_langfuse_decode_io_keeps_raw_string_on_deep_payload() -> None:
    from traigent.integrations.langfuse.client import LangfuseClient

    assert LangfuseClient._decode_io(DEEP_JSON) == DEEP_JSON
    assert LangfuseClient._decode_io('{"a": 1}') == {"a": 1}


def test_nous_jwt_payload_deep_nesting_is_unparsed() -> None:
    import base64

    from traigent.integrations.llms import nous_auth

    payload = base64.urlsafe_b64encode(DEEP_JSON.encode()).decode().rstrip("=")
    token = f"aaa.{payload}.ccc"
    assert nous_auth._decode_jwt_exp(token) is None


class _Page:
    """A fake ``requests`` response carrying one JSON page or an oversize body."""

    status_code = 200
    headers: dict = {}

    def __init__(self, body: bytes) -> None:
        self._body = body

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, size: int):
        yield self._body

    def close(self) -> None:
        return None


def _v2_row(i: int) -> dict:
    return {"id": f"obs-{i}", "isRootObservation": i == 0, "parentObservationId": None}


def _v2_page_body(i: int, cursor: str | None) -> bytes:
    import json as _json

    return _json.dumps({"data": [_v2_row(i)], "meta": {"cursor": cursor}}).encode()


def test_langfuse_v2_first_page_over_cap_fails_loud(
    monkeypatch: pytest.MonkeyPatch, small_cap: int
) -> None:
    monkeypatch.setattr("requests.get", lambda *a, **k: _Page(b"x" * (small_cap + 1)))
    client = _langfuse_client(monkeypatch)
    with pytest.raises(ResponseTooLargeError):
        client._fetch_observations_v2("trace-1")


@pytest.mark.parametrize("bad", ["big", "deep"])
def test_langfuse_v2_later_page_cap_keeps_partial_rows(
    monkeypatch: pytest.MonkeyPatch,
    small_cap: int,
    caplog: pytest.LogCaptureFixture,
    bad: str,
) -> None:
    pages = iter(
        [
            _Page(_v2_page_body(0, "c1")),
            _Page(b"x" * (small_cap + 1) if bad == "big" else DEEP_JSON.encode()),
        ]
    )
    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(len(DEEP_JSON) + 10))
    if bad == "big":
        monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, "1024")
    monkeypatch.setattr("requests.get", lambda *a, **k: next(pages))
    client = _langfuse_client(monkeypatch)
    with caplog.at_level("WARNING"):
        rows, partial = client._fetch_observations_v2("trace-1")
    assert [r["id"] for r in rows] == ["obs-0"]
    assert partial is True
    assert "Response cap hit" in caplog.text


@pytest.mark.asyncio
async def test_langfuse_v2_async_later_page_cap_keeps_partial_rows(
    monkeypatch: pytest.MonkeyPatch, small_cap: int
) -> None:
    bodies = iter([_v2_page_body(0, "c1"), b"x" * (small_cap + 1)])

    class _Content:
        def __init__(self, body: bytes) -> None:
            self._body = body

        async def iter_chunked(self, size: int):
            yield self._body

    class _Resp:
        status = 200
        headers = {"Content-Type": "application/json"}

        def __init__(self, body: bytes) -> None:
            self.content = _Content(body)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def raise_for_status(self) -> None:
            return None

    class _Session:
        def __init__(self, **_k) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def get(self, *a, **k):
            return _Resp(next(bodies))

    monkeypatch.setattr(
        "traigent.integrations.langfuse.client.aiohttp.ClientSession", _Session
    )
    client = _langfuse_client(monkeypatch)
    rows, partial = await client._fetch_observations_v2_async("trace-1")
    assert [r["id"] for r in rows] == ["obs-0"] and partial is True


def test_langfuse_v2_get_trace_over_cap_returns_none(
    monkeypatch: pytest.MonkeyPatch, small_cap: int
) -> None:
    monkeypatch.setattr("requests.get", lambda *a, **k: _Page(b"x" * (small_cap + 1)))
    client = _langfuse_client(monkeypatch)
    assert client._get_trace_http("trace-1") is None


class _Loopback:
    """A loopback HTTP server answering every GET/POST with a fixed body."""

    def __init__(
        self, body: bytes, headers: dict[str, str] | None = None, status: int = 200
    ) -> None:
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        outer = self
        self.hits = 0
        extra = headers or {}

        class _H(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                outer.hits += 1
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                for k, v in extra.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except ConnectionError:  # the client stopped reading at the cap
                    return

            do_GET = do_POST = _serve  # noqa: N815

            def log_message(self, *a: object) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _azure_discover(monkeypatch: pytest.MonkeyPatch, loop: _Loopback) -> list[str]:
    from traigent.integrations.model_discovery import azure_discovery

    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", loop.url)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k")
    monkeypatch.setattr(azure_discovery, "preflight_requests", lambda *a, **k: None)
    return azure_discovery.AzureOpenAIDiscovery()._fetch_models_from_sdk()


def test_azure_discovery_reads_bounded_body(monkeypatch: pytest.MonkeyPatch) -> None:
    import json as _json

    loop = _Loopback(_json.dumps({"data": [{"id": "dep-b"}, {"id": "dep-a"}]}).encode())
    try:
        assert _azure_discover(monkeypatch, loop) == ["dep-a", "dep-b"]
    finally:
        loop.close()


@pytest.mark.parametrize("kind", ["oversize", "gzip_bomb", "deep"])
def test_azure_discovery_refuses_hostile_body(
    monkeypatch: pytest.MonkeyPatch, small_cap: int, kind: str
) -> None:
    from traigent.integrations.model_discovery import azure_discovery

    seen: list[BaseException] = []
    real = azure_discovery.read_httpx_body_capped_sync

    def spy(response, *a, **k):
        try:
            return real(response, *a, **k)
        except BaseException as exc:
            seen.append(exc)
            raise

    monkeypatch.setattr(azure_discovery, "read_httpx_body_capped_sync", spy)
    headers = None
    if kind == "oversize":
        body = b"x" * (small_cap * 8)
    elif kind == "gzip_bomb":
        body = gzip.compress(b"\0" * (small_cap * 100))
        headers = {"Content-Encoding": "gzip"}
        assert len(body) < small_cap
    else:
        monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(len(DEEP_JSON) + 10))
        body = DEEP_JSON.encode()
    loop = _Loopback(body, headers)
    try:
        assert _azure_discover(monkeypatch, loop) == []  # discovery never raises
    finally:
        loop.close()
    if kind == "deep":
        assert not seen  # read fine; the depth guard turned it into an empty result
    else:
        assert len(seen) == 1 and isinstance(seen[0], ResponseTooLargeError)


def _runtime_send(monkeypatch: pytest.MonkeyPatch, loop: _Loopback):
    from traigent.runtime.client import RuntimeClient

    client = RuntimeClient("p1", base_url=loop.url, api_key="k")
    return client.send("GET", f"{loop.url}/x", None)


def test_runtime_client_reads_bounded_json(monkeypatch: pytest.MonkeyPatch) -> None:
    loop = _Loopback(b'{"ok": true}')
    try:
        status, parsed, _ = _runtime_send(monkeypatch, loop)
    finally:
        loop.close()
    assert status == 200 and parsed == {"ok": True}


@pytest.mark.parametrize("kind", ["oversize", "gzip_bomb"])
def test_runtime_client_refuses_oversize_body(
    monkeypatch: pytest.MonkeyPatch, small_cap: int, kind: str
) -> None:
    from traigent.runtime.model import RuntimeRequirementError

    headers = None
    if kind == "oversize":
        body = b"x" * (small_cap * 8)
    else:
        body = gzip.compress(b"\0" * (small_cap * 100))
        headers = {"Content-Encoding": "gzip"}
    loop = _Loopback(body, headers)
    try:
        with pytest.raises(RuntimeRequirementError) as exc:
            _runtime_send(monkeypatch, loop)
    finally:
        loop.close()
    assert exc.value.code == "backend_error" and exc.value.path == "transport"


def test_runtime_client_deep_body_is_unparsed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(len(DEEP_JSON) + 10))
    loop = _Loopback(DEEP_JSON.encode())
    try:
        status, parsed, _ = _runtime_send(monkeypatch, loop)
    finally:
        loop.close()
    assert status == 200 and parsed is None


def test_provider_validation_openrouter_body_is_capped(
    monkeypatch: pytest.MonkeyPatch, small_cap: int
) -> None:
    from traigent.providers import validation

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")  # pragma: allowlist secret
    loop = _Loopback(b"x" * (small_cap * 8))
    monkeypatch.setattr(validation, "_OPENROUTER_KEY_URL", loop.url)
    monkeypatch.setattr(validation, "_OPENROUTER_CREDITS_URL", loop.url)
    monkeypatch.setattr(
        validation, "preflight_requests", lambda *a, **k: None, raising=False
    )
    monkeypatch.setattr(
        "traigent.labels.transport_gate.preflight_requests", lambda *a, **k: None
    )
    try:
        status = validation.ProviderValidator()._check_openrouter()
    finally:
        loop.close()
    # An unreadable (oversize) body is an unverified pass, never a parsed result.
    assert status.funds != "available"
    assert "unverified" in status.message.lower() or status.error_type


# --- SDK-owned backend clients: one loopback oversize + deep body per library ---

_PLAN_KW: dict[str, Any] = {
    "task_description": "t",
    "dataset_size": 1,
    "dataset_has_holdout": True,
    "objectives": ["accuracy"],
    "max_trials": 1,
    "cost_limit_usd": 1.0,
}


@pytest.mark.parametrize("kind", ["oversize", "deep"])
def test_requests_backend_client_grant_fetch_is_capped(
    monkeypatch: pytest.MonkeyPatch, small_cap: int, kind: str
) -> None:
    """requests family: the purpose-key grant read refuses hostile bodies.

    The site's contract is preserved: any unreadable 200 body is the typed
    ``PurposeKeyGrantFetchError(200, "non_json_body")``.
    """
    from traigent.cloud import backend_client as bc

    if kind == "oversize":
        # Valid JSON, so only the size cap (not the parser) can refuse it.
        body = b'{"k": "' + b"x" * (small_cap * 8) + b'"}'
    else:
        monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(len(DEEP_JSON) + 10))
        body = DEEP_JSON.encode()
    loop = _Loopback(body)
    client = object.__new__(bc.BackendIntegratedClient)
    client.timeout = 5.0
    monkeypatch.setattr(client, "_raise_if_backend_egress_disabled", lambda *a: None)
    monkeypatch.setattr(client, "_build_purpose_keys_url", lambda: loop.url)
    monkeypatch.setattr(client, "_get_sync_auth_headers", lambda **k: {})
    monkeypatch.setattr(bc, "preflight_requests", lambda *a, **k: None)
    try:
        with pytest.raises(bc.PurposeKeyGrantFetchError) as exc:
            client.fetch_content_identity_grant_sync()
    finally:
        loop.close()
    assert exc.value.error_code == "non_json_body"
    assert loop.hits == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["oversize", "deep"])
async def test_httpx_backend_client_plan_read_is_capped(
    monkeypatch: pytest.MonkeyPatch, small_cap: int, kind: str
) -> None:
    """httpx family: OptimizationPlanClient refuses hostile bodies, typed."""
    from traigent.analytics import optimization_plan as op

    if kind == "oversize":
        body, expected = b"x" * (small_cap * 8), ResponseTooLargeError
    else:
        monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(len(DEEP_JSON) + 10))
        body, expected = DEEP_JSON.encode(), ResponseDepthError
    loop = _Loopback(body)
    monkeypatch.setattr(op, "validate_cloud_base_url", lambda url, **k: url)
    client = op.OptimizationPlanClient(backend_url=loop.url, api_key="k")
    try:
        with pytest.raises(expected):
            await client.get_optimization_plan(**_PLAN_KW)
    finally:
        await client.close()
        loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["oversize", "deep"])
async def test_aiohttp_backend_client_example_set_read_is_capped(
    monkeypatch: pytest.MonkeyPatch, small_cap: int, kind: str
) -> None:
    """aiohttp family: the dataset converter's backend read refuses hostile bodies."""
    import aiohttp

    from traigent.cloud.dataset_converter import DatasetConverter

    if kind == "oversize":
        body, expected = b"x" * (small_cap * 8), ResponseTooLargeError
    else:
        monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(len(DEEP_JSON) + 10))
        body, expected = DEEP_JSON.encode(), ResponseDepthError
    loop = _Loopback(body)
    converter = DatasetConverter(backend_base_url=loop.url)

    async def _base() -> str:
        return loop.url

    monkeypatch.setattr(converter, "_egress_backend_base_url", _base)
    monkeypatch.setattr(
        converter, "_raise_if_backend_egress_disabled", lambda *a, **k: None
    )
    async with aiohttp.ClientSession() as session:
        converter._session = session
        try:
            with pytest.raises(expected):
                await converter._fetch_backend_example_set("abcd1234")
        finally:
            loop.close()


def test_preloaded_requests_response_is_size_checked_and_depth_safe(
    small_cap: int,
) -> None:
    """A response whose body is already loaded (adapters, fakes) needs no stream."""
    import requests

    from traigent.utils.bounded_read import (
        buffer_requests_response,
        json_from_response,
        text_from_response,
    )

    def make(body: bytes, *, consumed: bool) -> requests.Response:
        resp = requests.Response()
        resp.status_code = 200
        resp._content = body
        resp._content_consumed = consumed
        return resp

    for consumed in (True, False):
        assert json_from_response(make(b'{"a": 1}', consumed=consumed)) == {"a": 1}
        assert text_from_response(make(b"hi", consumed=consumed)) == "hi"
        with pytest.raises(ResponseTooLargeError):
            json_from_response(make(b"1" * (small_cap * 8), consumed=consumed))
    assert buffer_requests_response(make(b"{}", consumed=True)) == b"{}"
    with pytest.raises(ResponseTooLargeError):
        buffer_requests_response(make(b"1" * (small_cap * 8), consumed=True))
    with pytest.raises(ResponseDepthError):
        json_from_response(make(DEEP_JSON.encode(), consumed=True), max_bytes=10**9)


# --- Error/diagnostic bodies on streamed responses are read through the cap ---

_BIG_ERROR_BODY = b"E" * (6 * 1024 * 1024)


@pytest.fixture
def small_diagnostic(monkeypatch: pytest.MonkeyPatch) -> int:
    from traigent.utils import bounded_read

    monkeypatch.setattr(bounded_read, "_DIAGNOSTIC_TEXT_BYTES", 4096)
    return 4096


def _forbid_requests_text(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    def _boom(self: Any) -> str:
        raise AssertionError("unbounded requests Response.text")

    monkeypatch.setattr(requests.Response, "text", property(_boom))


def test_backend_transient_status_body_is_read_capped(
    monkeypatch: pytest.MonkeyPatch, small_diagnostic: int
) -> None:
    import requests

    from traigent.cloud import backend_client as bc

    _forbid_requests_text(monkeypatch)
    loop = _Loopback(_BIG_ERROR_BODY, status=503)
    try:
        response = requests.get(loop.url, stream=True, timeout=5)
        with pytest.raises(Exception) as exc:
            bc._raise_for_transient_backend_response(response, "Op")
    finally:
        loop.close()
    assert "transient" in str(exc.value)
    assert getattr(exc.value, "status_code", None) == 503


def test_sync_key_validation_non_200_body_is_read_capped(
    monkeypatch: pytest.MonkeyPatch, small_diagnostic: int
) -> None:
    import importlib

    from traigent.cloud import auth

    # Import the module explicitly: attribute access on the package depends on
    # whether another test already imported ``traigent.cloud.client``.
    cloud_client = importlib.import_module("traigent.cloud.client")

    _forbid_requests_text(monkeypatch)
    loop = _Loopback(_BIG_ERROR_BODY, status=500)
    seen: dict[str, Any] = {}

    def _capture(status: int, data: Any, **kw: Any) -> str:
        seen.update(kw, status=status)
        return "captured"

    monkeypatch.setattr(auth, "preflight_requests", lambda *a, **k: None)
    monkeypatch.setattr(cloud_client, "cloud_backend_egress_disabled", lambda *a: False)
    handler = object.__new__(auth.AuthManager)
    handler.no_egress = False
    monkeypatch.setattr(
        auth.AuthManager,
        "_interpret_backend_key_validation_response",
        staticmethod(_capture),
    )
    try:
        result = handler._validate_api_key_with_backend_sync(loop.url, {}, {"k": "v"})
    finally:
        loop.close()
    assert result == "captured"
    assert seen["status"] == 500
    assert len(seen["raw_body"]) <= small_diagnostic


@pytest.mark.asyncio
async def test_cloud_client_helpers_read_aiohttp_bodies_capped(
    monkeypatch: pytest.MonkeyPatch, small_cap: int, small_diagnostic: int
) -> None:
    import aiohttp

    from traigent.cloud import client as cc

    async def _boom(self: Any, *a: Any, **k: Any) -> str:
        raise AssertionError("unbounded aiohttp text()")

    monkeypatch.setattr(aiohttp.ClientResponse, "text", _boom)
    loop = _Loopback(_BIG_ERROR_BODY, status=500)
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(loop.url) as response:
                text = await cc._get_error_text(response)
            async with session.get(loop.url) as response:
                with pytest.raises(ResponseTooLargeError):
                    await cc._get_json_response(response)
    finally:
        loop.close()
    assert len(text) <= small_diagnostic


# --- JSON-parse sites on already-read text/bodies survive pathological nesting ---


def test_response_depth_error_is_a_value_error() -> None:
    assert issubclass(ResponseDepthError, ValueError)
    assert not issubclass(ResponseTooLargeError, ValueError)


def test_text_json_sites_treat_deep_nesting_as_not_json() -> None:
    from traigent.cli import auth_commands as ac
    from traigent.cloud import auth as cloud_auth
    from traigent.cloud.trial_operations import TrialOperations

    assert cloud_auth._parse_validation_payload(None, DEEP_JSON) == {}
    assert ac._body_says_key_invalid(DEEP_JSON) is False
    assert ac._is_traigent_error_body(DEEP_JSON) is False
    assert ac._key_check_from_ok_body(DEEP_JSON).reason == "unreadable reply"
    assert TrialOperations._is_session_not_found_400(400, DEEP_JSON) is False
    with pytest.raises(ValueError):
        TrialOperations._parse_backend_error_reason(
            object.__new__(TrialOperations), DEEP_JSON
        )
    key, expires = ac._interpret_api_key_response(201, DEEP_JSON)
    assert key is None and expires is None


@pytest.mark.asyncio
async def test_cli_read_json_body_deep_is_authentication_error() -> None:
    from traigent.cli import auth_commands as ac
    from traigent.utils.exceptions import AuthenticationError

    class _Resp:
        async def text(self) -> str:
            return DEEP_JSON

    with pytest.raises(AuthenticationError, match="Invalid JSON"):
        await ac._read_json_body(_Resp())


@pytest.mark.parametrize("kind", ["oversize", "deep"])
def test_error_envelope_and_sync_manager_tolerate_unreadable_bodies(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    import requests

    from traigent.cloud import backend_client as bc
    from traigent.cloud.sync_manager import SyncManager

    if kind == "oversize":
        monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, "1024")
        body = b'{"k": "' + b"x" * 8192 + b'"}'
    else:
        monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, str(len(DEEP_JSON) + 10))
        body = DEEP_JSON.encode()
    loop = _Loopback(body, status=500)
    try:
        r1 = requests.get(loop.url, stream=True, timeout=5)
        assert bc._envelope_error_code(r1) is None
        r2 = requests.get(loop.url, stream=True, timeout=5)
        assert SyncManager._response_json(r2) is None
    finally:
        loop.close()


# --- Parity with the libraries' own response.json() / Content-Length handling ---


def _Loopback_ct(body: bytes, content_type: str) -> Any:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    class _S:
        url = f"http://127.0.0.1:{server.server_address[1]}"

        @staticmethod
        def close() -> None:
            server.shutdown()
            server.server_close()

    return _S


def _outcome(call: Any) -> Any:
    try:
        return ("ok", call())
    except Exception as exc:  # noqa: BLE001 - comparing against the library's own
        return ("err", type(exc).__mro__[0].__name__)


@pytest.mark.parametrize(
    "body",
    [b'{"a": "\xff"}', b"\xff\xfe", b'{"a": 1}', b"not json", "é".encode()],
)
def test_read_requests_json_matches_native_json_semantics(body: bytes) -> None:
    import requests

    srv = _Loopback_ct(body, "application/json")
    try:
        native = _outcome(lambda: requests.get(srv.url, timeout=5).json())
        capped = _outcome(
            lambda: read_requests_json(requests.get(srv.url, stream=True, timeout=5))
        )
    finally:
        srv.close()
    assert capped == native


def test_read_requests_json_invalid_utf8_raises_requests_json_error() -> None:
    import requests

    srv = _Loopback_ct(b"\xff\xfe{", "application/json")
    try:
        with pytest.raises(requests.exceptions.JSONDecodeError):
            read_requests_json(requests.get(srv.url, stream=True, timeout=5))
    finally:
        srv.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "ctype"),
    [
        ('{"a": "é"}'.encode("latin-1"), "application/json; charset=latin-1"),
        ('{"a": "é"}'.encode(), "application/json"),
        (b'{"a": 1}', "application/json-seq"),
        (b'{"a": 1}', "application/vnd.x+json; charset=utf-8"),
        (b'{"a": 1}', "Application/JSON"),
        (b'{"a": 1}', "text/plain"),
        (b'{"a": 1}', "application/jsonx"),
    ],
)
async def test_read_aiohttp_json_matches_native_json_semantics(
    body: bytes, ctype: str
) -> None:
    import aiohttp

    srv = _Loopback_ct(body, ctype)

    async def _go(use_capped: bool) -> Any:
        async with aiohttp.ClientSession() as session:
            async with session.get(srv.url) as response:
                try:
                    if use_capped:
                        return ("ok", await read_aiohttp_json(response))
                    return ("ok", await response.json())
                except Exception as exc:  # noqa: BLE001
                    return ("err", type(exc).__name__)

    try:
        native = await _go(False)
        capped = await _go(True)
    finally:
        srv.close()
    assert capped == native


def test_non_ascii_digit_content_length_is_not_a_crash() -> None:
    """``'²'.isdigit()`` is True but ``int('²')`` raises; the header must be ignored."""
    import httpx

    class _Resp:
        headers = {"Content-Length": "²"}

        def __init__(self) -> None:
            self.closed = False

        def iter_content(self, n: int) -> Any:
            yield b"ok"

        def close(self) -> None:
            self.closed = True

    assert read_requests_bytes(_Resp()) == b"ok"

    def _httpx() -> Any:
        return httpx.Response(
            200,
            headers=[(b"content-length", "²".encode())],
            stream=httpx.ByteStream(b"ok"),
        )

    assert read_httpx_body_capped_sync(_httpx()) == b"ok"
    assert asyncio.run(read_httpx_body_capped(_httpx())) == b"ok"


# --- Streamed responses are released on every exit path ---


def _keepalive_server(body: bytes) -> tuple[str, set[int], Any]:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    ports: set[int] = set()

    class _H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _serve(self) -> None:
            ports.add(self.client_address[1])
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _serve  # noqa: N815

        def log_message(self, *a: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}", ports, server


def test_closing_response_releases_connection_for_reuse() -> None:
    """Control: an unread streamed 2xx pins its connection (6 requests, 6
    connections); the same flow under ``closing_response`` reuses one."""
    import requests

    from traigent.utils.bounded_read import closing_response

    url, ports, server = _keepalive_server(b"x" * 4096)
    try:
        with requests.Session() as session:
            for _ in range(6):
                response = session.get(url, stream=True, timeout=5)
                assert response.status_code == 200  # decided without reading
            assert len(ports) == 6
        ports.clear()
        with requests.Session() as session:
            for _ in range(6):
                with closing_response(session.get(url, stream=True, timeout=5)) as r:
                    assert r.status_code == 200
        assert len(ports) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_sync_finalize_success_reuses_one_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The finalize 2xx branch reads the typed reply and frees the connection."""
    import json

    import requests

    from tests.unit.cloud.test_sync_manager import typed_finalize_reply
    from traigent.cloud import sync_manager as sm

    url, ports, server = _keepalive_server(
        json.dumps(typed_finalize_reply("s1")).encode() + b" " * 4096
    )
    manager = object.__new__(sm.SyncManager)
    manager.base_url = url
    manager._request_timeout = 5
    manager._session = requests.Session()
    manager.api_key = "test-key"  # pragma: allowlist secret
    manager.no_egress = False
    monkeypatch.setattr(manager, "_raise_if_backend_egress_disabled", lambda *a: None)
    monkeypatch.setattr(manager, "_optimization_only_policy", lambda *a, **k: None)
    monkeypatch.setattr(sm.oo_egress, "project_for_send", lambda _p, body, **k: body)
    try:
        for _ in range(6):
            result = manager._sync_finalize_session("s1", None)
            assert result == {"success": True, "classification": "completed"}
    finally:
        manager._session.close()
        server.shutdown()
        server.server_close()
    assert len(ports) == 1
