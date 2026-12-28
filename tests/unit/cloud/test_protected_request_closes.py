"""The protected request releases its streamed response and session on every path."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests
from urllib3.exceptions import ProtocolError

from traigent.cloud import backend_client
from traigent.cloud.client import CloudServiceError


class _Raw:
    def __init__(self, chunks: list[bytes], error: Exception | None = None) -> None:
        self.chunks, self.error = chunks, error
        self.closed = self.released = False

    def stream(self, *_args: object, **_kwargs: object):
        yield from self.chunks
        if self.error is not None:
            raise self.error

    def close(self) -> None:
        self.closed = True

    def release_conn(self) -> None:
        self.released = True


@pytest.mark.parametrize(
    ("status", "headers", "raw", "refused"),
    [
        (200, {}, _Raw([b"ok"]), False),
        (200, {"Content-Length": "999"}, _Raw([b"x"]), True),
        (200, {}, _Raw([b"x" * 40, b"x" * 40]), True),
        (500, {}, _Raw([b"x" * 100_000]), False),
        (200, {}, _Raw([b"x"], ProtocolError("cut")), True),
    ],
    ids=["ok", "declared-oversize", "streamed-oversize", "error-body", "cut-off"],
)
def test_response_and_session_are_closed(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    headers: dict[str, str],
    raw: _Raw,
    refused: bool,
) -> None:
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)
    monkeypatch.delenv("TRAIGENT_OFFLINE", raising=False)
    monkeypatch.setenv("TRAIGENT_MAX_RESPONSE_BYTES", "64")
    response = requests.Response()
    response.status_code, response.raw = status, raw
    response.headers.update(headers)
    session = Mock()
    session.request.return_value = response
    monkeypatch.setattr(backend_client, "gate_session", lambda *a, **k: session)
    client = backend_client.BackendIntegratedClient.__new__(
        backend_client.BackendIntegratedClient
    )
    client.no_egress, client.timeout = False, 10

    def send():
        return client._protected_request("GET", "https://8.8.8.8", operation="read")

    if refused:
        with pytest.raises(CloudServiceError):
            send()
    else:
        send()

    # A body read to its end returns the connection; one cut short is closed too.
    assert raw.released
    assert raw.closed or not refused
    session.close.assert_called_once_with()
