"""A request ends at its deadline, whatever a server does with the answer.

Real sockets on 127.0.0.1; no other address is contacted.
"""

from __future__ import annotations

import contextlib
import datetime
import ipaddress
import json
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import requests

from traigent.cloud import backend_client
from traigent.cloud.auth import AuthManager
from traigent.cloud.backend_client import BackendIntegratedClient
from traigent.utils.bounded_read import (
    MAX_RESPONSE_BYTES_ENV,
    prebuffer_requests_response,
)
from traigent.utils.deadline_session import deadline_session

pytestmark = pytest.mark.backend_online

_KEY = "tg_" + "z" * 61  # pragma: allowlist secret
_DEADLINE = 0.6
#: Far above the deadline, far below how long the server would go on.
_SOON = 5.0
_HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
_BODY = b'{"record_state": "complete"}'


class _Server:
    """Answers every request with ``answer(send, stop)``."""

    def __init__(
        self,
        answer: Callable[[Callable[[bytes], None], threading.Event], None],
        tls: ssl.SSLContext | None = None,
    ) -> None:
        self.stop = threading.Event()
        self._answer = answer
        self._tls = tls
        self._listener = socket.create_server(("127.0.0.1", 0))
        self._listener.settimeout(0.05)
        scheme = "https" if tls else "http"
        self.url = f"{scheme}://127.0.0.1:{self._listener.getsockname()[1]}"
        self._thread = threading.Thread(target=self._serve, name="test-server")
        self._thread.start()

    def _serve(self) -> None:
        while not self.stop.is_set():
            try:
                connection, _ = self._listener.accept()
            except TimeoutError:
                continue
            with contextlib.suppress(OSError):  # the client hung up
                connection.settimeout(_SOON * 2)
                if self._tls:
                    connection = self._tls.wrap_socket(connection, server_side=True)
                with connection:
                    connection.recv(65536)
                    self._answer(connection.sendall, self.stop)

    def close(self) -> None:
        self.stop.set()
        self._thread.join(timeout=30)
        self._listener.close()


def _drip(send: Callable[[bytes], None], stop: threading.Event, data: bytes) -> None:
    """One byte at a time, each well within a per-read timeout; 20 seconds."""
    for index in range(200):
        if stop.wait(0.1):
            return
        send(data[index : index + 1] or b" ")


def _slow_headers(send: Any, stop: threading.Event) -> None:
    send(b"HTTP/1.1 200 OK\r\n")
    _drip(send, stop, b"X-Slow: " + b"a" * 200)


def _dripping_body(send: Any, stop: threading.Event) -> None:
    send(_HEAD + b"Content-Length: 200\r\n\r\n")
    _drip(send, stop, _BODY)


def _dripping_unsized_body(send: Any, stop: threading.Event) -> None:
    """A complete answer, then spaces, with the end marked only by closing."""
    send(_HEAD + b"Connection: close\r\n\r\n" + _BODY)
    _drip(send, stop, b" ")


def _stalled_chunk(send: Any, stop: threading.Event) -> None:
    send(_HEAD + b'Transfer-Encoding: chunked\r\n\r\n40\r\n{"record_')
    stop.wait(20)


def _normal(send: Any, stop: threading.Event) -> None:
    send(
        _HEAD + b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(_BODY) + _BODY
    )


def _oversized(send: Any, stop: threading.Event) -> None:
    send(_HEAD + b"Connection: close\r\n\r\n" + b"a" * 100_000)


_SLOW = [_slow_headers, _dripping_body, _dripping_unsized_body, _stalled_chunk]


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _accept(_self: Any, _api_key: str) -> None:
        return None

    monkeypatch.setattr(AuthManager, "_validate_api_key_with_backend", _accept)
    for name in (
        "TRAIGENT_PROJECT_ID",
        "TRAIGENT_OFFLINE",
        "TRAIGENT_OFFLINE_MODE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")


@pytest.fixture
def serve() -> Iterator[Callable[..., _Server]]:
    servers: list[_Server] = []

    def _serve(answer: Any, tls: ssl.SSLContext | None = None) -> _Server:
        servers.append(_Server(answer, tls))
        return servers[-1]

    yield _serve
    for server in servers:
        server.close()


def _client(url: str) -> BackendIntegratedClient:
    client = BackendIntegratedClient(api_key=_KEY)
    client.api_base_url = f"{url}/api/v1"
    return client


def _timed(call: Callable[[], Any]) -> tuple[Any, float]:
    """``call`` on a thread of its own, which has to end."""
    result: list[Any] = []
    started = time.monotonic()
    worker = threading.Thread(target=lambda: result.append(call()), daemon=True)
    worker.start()
    worker.join(timeout=_SOON)
    elapsed = time.monotonic() - started
    assert not worker.is_alive(), "the request outlived its deadline"
    assert not [t for t in threading.enumerate() if isinstance(t, threading.Timer)]
    return result[0], elapsed


@pytest.mark.parametrize("answer", _SLOW)
def test_the_completion_request_ends_at_its_deadline(
    serve: Callable[..., _Server], answer: Any
) -> None:
    client = _client(serve(answer).url)

    outcome, elapsed = _timed(
        lambda: client.request_identity_completion("s-1", _DEADLINE)
    )

    assert outcome == (True, None, None)
    assert _DEADLINE * 0.9 <= elapsed < _SOON


def test_an_answer_in_time_is_read(serve: Callable[..., _Server]) -> None:
    client = _client(serve(_normal).url)
    outcome, _ = _timed(lambda: client.request_identity_completion("s-1", _SOON))
    assert outcome == (True, 200, "complete")


def test_an_oversized_answer_is_still_refused(
    serve: Callable[..., _Server], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, "1024")
    client = _client(serve(_oversized).url)
    outcome, _ = _timed(lambda: client.request_identity_completion("s-1", _SOON))
    assert outcome == (True, 0, None)


@pytest.mark.parametrize("answer", _SLOW)
def test_a_snapshot_link_request_ends_at_its_deadline(
    serve: Callable[..., _Server], monkeypatch: pytest.MonkeyPatch, answer: Any
) -> None:
    monkeypatch.setattr(backend_client, "_SNAPSHOT_LINK_TIMEOUT_SECONDS", _DEADLINE)
    client = _client(serve(answer).url)
    body = {
        "phase": "start",
        "snapshot_id": "sha256:" + "a" * 64,
        "status": "complete",
        "reasons": [],
    }

    outcome, elapsed = _timed(
        lambda: client.record_run_snapshot_link(
            "proj-1", "experiment_run_" + "a1" * 16, body
        )
    )

    assert outcome == "unknown"
    assert elapsed < _SOON


@pytest.mark.parametrize("answer", [_slow_headers, _dripping_body])
def test_the_purpose_key_request_ends_at_its_deadline(
    serve: Callable[..., _Server], answer: Any
) -> None:
    client = _client(serve(answer).url)
    client.timeout = _DEADLINE / 2

    def _fetch() -> type[BaseException] | None:
        try:
            client.fetch_content_identity_grant_sync()
        except requests.exceptions.Timeout as exc:
            return type(exc)
        return None

    failed, elapsed = _timed(_fetch)

    assert failed is requests.exceptions.ReadTimeout
    assert elapsed < _SOON


def _send(url: str, **kwargs: Any) -> str:
    try:
        with deadline_session(time.monotonic() + _DEADLINE) as session:
            response = session.post(url, timeout=_SOON, stream=True, **kwargs)
            prebuffer_requests_response(response)
    except requests.exceptions.ReadTimeout:
        return "timed out"
    return response.text


def test_a_proxy_that_drips_is_cut_off(serve: Callable[..., _Server]) -> None:
    proxy = serve(_dripping_body)
    outcome, _ = _timed(
        lambda: _send("http://backend.invalid/x", proxies={"http": proxy.url})
    )
    assert outcome == "timed out"


def _certificate(folder: Path) -> tuple[ssl.SSLContext, str]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    public = folder / "certificate.pem"
    public.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    private = folder / "key.pem"
    private.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(public, private)
    return context, str(public)


@pytest.mark.parametrize("answer", [_slow_headers, _dripping_body, _normal])
def test_a_tls_connection_is_cut_off_too(
    serve: Callable[..., _Server], tmp_path: Path, answer: Any
) -> None:
    context, certificate = _certificate(tmp_path)
    url = serve(answer, context).url

    outcome, _ = _timed(lambda: _send(url, verify=certificate))

    if answer is _normal:
        assert json.loads(outcome) == {"record_state": "complete"}
    else:
        assert outcome == "timed out"
