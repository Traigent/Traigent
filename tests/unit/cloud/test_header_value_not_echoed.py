"""A header value (API key, project id) never reaches an error message or a log line.

``http.client`` and ``requests`` quote an offending header value in their errors; the
SDK must surface a fixed message that names only the header.
"""

from __future__ import annotations

import logging
from unittest.mock import patch

import pytest
import requests

import traigent.cloud.benchmark_client as bc_module
from traigent.cloud.auth import AuthManager
from traigent.cloud.benchmark_client import BenchmarkClient, BenchmarkClientConfig
from traigent.utils.exceptions import ClientError

pytestmark = pytest.mark.backend_online

SECRET = "sk-LEAKCANARY"  # pragma: allowlist secret
BAD_KEY = SECRET + "\nX-Injected: 1"


def _client(api_key: str, tenant_id: str | None = None) -> BenchmarkClient:
    return BenchmarkClient(
        BenchmarkClientConfig(
            backend_origin="http://127.0.0.1:1",
            api_key=api_key,
            tenant_id=tenant_id,
            project_id=None,
        )
    )


def _generate(client: BenchmarkClient) -> None:
    client.generate_sync(description="qa", count=1, use_case="question-answering")


def test_benchmark_invalid_api_key_header_is_not_echoed_real_http_client(monkeypatch):
    """The real ``http.client`` validation runs before any connection is attempted."""
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    with pytest.raises(ClientError) as info:
        _generate(_client(BAD_KEY))

    msg = str(info.value)
    assert "X-API-Key" in msg
    found = SECRET in msg or "X-Injected" in msg
    assert not found, "secret value present in error text"
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__ is True


def test_benchmark_invalid_tenant_header_is_not_echoed(monkeypatch):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    with pytest.raises(ClientError) as info:
        _generate(_client("k", tenant_id="tenant-LEAKCANARY\nX: 1"))

    found = "LEAKCANARY" in str(info.value)
    assert not found, "secret value present in error text"


def test_benchmark_non_latin1_header_is_not_echoed(monkeypatch):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    with pytest.raises(ClientError) as info:
        _generate(_client(SECRET + "☃"))

    found = SECRET in str(info.value)
    assert not found, "secret value present in error text"


def test_benchmark_value_error_text_is_replaced_at_the_boundary(monkeypatch):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    err = ValueError(f"Invalid header value {BAD_KEY.encode()!r}")
    with (
        patch.object(bc_module, "open_no_redirect", side_effect=err),
        pytest.raises(ClientError) as info,
    ):
        _generate(_client(BAD_KEY))

    found = SECRET in str(info.value)
    assert not found, "secret value present in error text"


def test_benchmark_malformed_json_response_is_not_swallowed(monkeypatch):
    """The boundary catch must not turn a bad response body into a header error."""
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")

    class _Resp:
        def read(self):
            return b"{not json"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    with (
        patch.object(bc_module, "open_no_redirect", return_value=_Resp()),
        pytest.raises(ValueError) as info,
    ):
        _generate(_client("k"))

    assert not isinstance(info.value, ClientError)


def test_requests_fallback_validation_log_does_not_echo_the_key(caplog):
    manager = AuthManager()
    manager.config.backend_base_url = "https://backend.example.test"
    api_key = "tg_" + SECRET  # pragma: allowlist secret
    err = requests.exceptions.InvalidHeader(
        f"Invalid return character or leading space in header: X-API-Key={api_key!r}"
    )

    with (
        patch("requests.post", side_effect=err),
        caplog.at_level(logging.DEBUG, logger="traigent.cloud.auth"),
    ):
        reason = manager._validate_api_key_with_backend_sync(
            "https://backend.example.test/api/v1/keys/validate",
            {"X-API-Key": api_key},
            {"api_key": api_key},
        )

    assert reason == "transport error: InvalidHeader"
    text = "\n".join(
        record.getMessage() + repr(getattr(record, "error", ""))
        for record in caplog.records
    )
    found = SECRET in text
    assert not found, "secret value present in log text"
