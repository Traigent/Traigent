"""Read-cap limits: JSON nesting depth, strict UTF-8 mapping, redirect refusal
on the Nous token POST, bounded transport error bodies and Azure range reads."""

from __future__ import annotations

import copy
import io
import pickle
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from traigent.hybrid.transport import MAX_ERROR_BODY_CHARS, TransportError
from traigent.integrations.llms import nous_auth
from traigent.snapshot.backends.azure_blob import AzureBlobStore
from traigent.utils import bounded_read as br

# --------------------------------------------------------------------- depth


def _nested(levels: int) -> str:
    return "[" * levels + "]" * levels


def test_depth_100_parses_and_deep_copies() -> None:
    value = br.loads_json_depth_safe(_nested(100))
    assert copy.deepcopy(value) == value
    assert br.loads_json_depth_safe(_nested(100).encode()) == value


def test_depth_101_raises_response_depth_error() -> None:
    with pytest.raises(br.ResponseDepthError):
        br.loads_json_depth_safe(_nested(101))


def test_depth_counts_objects_and_mixed_containers() -> None:
    ok = '{"a":' * 50 + "[" * 50 + "1" + "]" * 50 + "}" * 50
    assert br.loads_json_depth_safe(ok) is not None
    bad = '{"a":' * 51 + "[" * 50 + "1" + "]" * 50 + "}" * 51
    with pytest.raises(br.ResponseDepthError):
        br.loads_json_depth_safe(bad)


def test_deep_value_in_a_late_sibling_is_still_found() -> None:
    text = "[1,2,3," + _nested(101) + "]"
    with pytest.raises(br.ResponseDepthError):
        br.loads_json_depth_safe(text)


def test_scalar_and_flat_documents_are_unaffected() -> None:
    assert br.loads_json_depth_safe("1") == 1
    assert br.loads_json_depth_safe('{"a": [1, {"b": 2}]}') == {"a": [1, {"b": 2}]}


def test_recursion_error_still_maps_to_depth_error() -> None:
    with pytest.raises(br.ResponseDepthError):
        br.loads_json_depth_safe(_nested(50_000))


# ------------------------------------------------------------- strict decode


class _Raw:
    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)


def test_strict_invalid_utf8_maps_to_response_encoding_error() -> None:
    with pytest.raises(br.ResponseEncodingError) as info:
        br.read_response_text(_Raw(b"\x1f\x8b\x08secret-bytes"))
    assert "secret-bytes" not in str(info.value)
    assert not isinstance(info.value, UnicodeDecodeError)


def test_replace_mode_still_tolerates_invalid_utf8() -> None:
    assert "�" in br.read_response_text(_Raw(b"ok\xff"), errors="replace")


def test_valid_utf8_is_unchanged() -> None:
    assert br.read_response_text(_Raw("héllo".encode())) == "héllo"


# --------------------------------------------------------- Nous no-redirect


class _Recorder(BaseHTTPRequestHandler):
    hits: list[tuple[str, bytes]] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        type(self).hits.append((self.path, body))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"access_token": "x"}')

    def log_message(self, *args: Any) -> None:
        pass


def _serve(handler: type[BaseHTTPRequestHandler]) -> HTTPServer:
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_nous_refresh_post_never_follows_a_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Landing(_Recorder):
        hits: list[tuple[str, bytes]] = []

    landing = _serve(_Landing)

    class _Redirect(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            self.send_response(307)
            self.send_header(
                "Location", f"http://127.0.0.1:{landing.server_port}/landed"
            )
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            pass

    redirect = _serve(_Redirect)
    monkeypatch.setattr(nous_auth, "preflight_requests", lambda *a, **k: None)
    try:
        with pytest.raises(nous_auth.NousAuthError, match="HTTP 307"):
            nous_auth._request_new_token(
                "REFRESH-SECRET-123",
                token_url=f"http://127.0.0.1:{redirect.server_port}/token",
                timeout=5,
            )
    finally:
        redirect.shutdown()
        landing.shutdown()
    assert _Landing.hits == []


# ------------------------------------------------------ transport error body


def test_transport_error_truncates_the_response_body() -> None:
    body = "x" * (5 * 1024 * 1024)
    err = TransportError("boom", status_code=500, response_body=body)
    assert len(err.response_body) == MAX_ERROR_BODY_CHARS == 64 * 1024
    assert len(pickle.loads(pickle.dumps(err)).response_body) == MAX_ERROR_BODY_CHARS


def test_transport_error_keeps_small_and_missing_bodies() -> None:
    assert TransportError("b", response_body="abc").response_body == "abc"
    assert TransportError("b").response_body is None
    exactly = "y" * MAX_ERROR_BODY_CHARS
    assert TransportError("b", response_body=exactly).response_body == exactly


def test_subclass_bodies_are_truncated_too() -> None:
    from traigent.hybrid.transport import TransportAuthError, TransportRateLimitError

    big = "z" * 200_000
    assert len(TransportAuthError("a", response_body=big).response_body) == 64 * 1024
    err = TransportRateLimitError("r", retry_after=1.0, response_body=big)
    assert len(err.response_body) == 64 * 1024


# -------------------------------------------------------------- Azure ranged


class _Downloader:
    size = 3

    def chunks(self) -> Any:
        yield b"abc"


class _KwargContainer:
    url = "https://acct.blob.core.windows.net/cont"
    container_name = "cont"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def download_blob(self, name: str, **kwargs: Any) -> _Downloader:
        self.calls.append(kwargs)
        return _Downloader()


def test_azure_read_asks_for_the_stored_bytes_not_a_decompressed_stream() -> None:
    container = _KwargContainer()
    assert (
        AzureBlobStore(container, "p").read(
            "blobs/x", max_bytes=3, deadline=float("inf")
        )
        == b"abc"
    )
    assert container.calls[0]["decompress"] is False
    assert container.calls[0]["offset"] == 0
