"""One shared traversal decoder guards every cloud URL and path validator."""

from __future__ import annotations

from urllib.parse import quote

import pytest

from traigent.cloud import url_security
from traigent.cloud.backend_client import _validate_backend_api_path
from traigent.cloud.dataset_converter import DatasetConverter
from traigent.cloud.url_security import (
    path_has_traversal,
    validate_always_blocked_cloud_url,
    validate_cloud_base_url,
)
from traigent.config.backend_config import BackendConfig

CANARY = "canary-zq81x"


def _deep_encoded(depth: int) -> str:
    value = "%2e%2e"
    for _ in range(depth):
        value = value.replace("%", "%25")
    return value


TRAVERSAL = [
    "/a/../b",
    "/..",
    "/a/%2e%2e/b",
    "/a/%2E%2e/b",
    "/a/%252e%252e/b",
    f"/a/{_deep_encoded(3)}/b",
    "/a/..%2fb",
    "/a/..%5cb",
    "/a/..\\b",
    "/a/ .. /b",
    "/a/\t..\t/b",
    f"/a/{_deep_encoded(12)}/b",  # does not converge within the bound
]
SAFE = ["", "/", "/api/v1", "/a/./b", "/a/b.c", "/a/..b", "/a/b../c", "/a/%2e/b"]


@pytest.mark.parametrize("path", TRAVERSAL)
def test_path_has_traversal_rejects(path):
    assert path_has_traversal(path) is True


@pytest.mark.parametrize("path", SAFE)
def test_path_has_traversal_accepts(path):
    assert path_has_traversal(path) is False


def _cloud_url(url):
    validate_cloud_base_url(url)


def _always_blocked_dev_http(url):
    validate_always_blocked_cloud_url(url, resolve=False)


def _backend_api_path(url):
    _validate_backend_api_path(url.split("127.0.0.1", 1)[1] or None)


def _dataset_converter(url):
    DatasetConverter._validate_backend_base_url(url)


@pytest.fixture
def dev_env(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("TRAIGENT_ALLOW_PRIVATE_BACKEND", raising=False)


VALIDATORS = [
    ("cloud_url_http_dev", _cloud_url, "http://127.0.0.1"),
    ("cloud_url_https", _cloud_url, "https://example.com"),
    ("always_blocked_http_dev", _always_blocked_dev_http, "http://127.0.0.1"),
    ("always_blocked_https", _always_blocked_dev_http, "https://127.0.0.1"),
    ("backend_api_path", _backend_api_path, "http://127.0.0.1"),
    ("dataset_converter_http_dev", _dataset_converter, "http://127.0.0.1"),
    ("dataset_converter_https", _dataset_converter, "https://127.0.0.1"),
]


@pytest.mark.parametrize(("name", "validate", "origin"), VALIDATORS)
@pytest.mark.parametrize("path", TRAVERSAL)
def test_every_validator_rejects_traversal(dev_env, name, validate, origin, path):
    with pytest.raises(ValueError):
        validate(f"{origin}{path}")


@pytest.mark.parametrize(("name", "validate", "origin"), VALIDATORS)
@pytest.mark.parametrize("path", ["/api/v1", "/a/./b"])
def test_every_validator_accepts_safe_paths(dev_env, name, validate, origin, path):
    if name.startswith("cloud_url_https"):
        pytest.skip("public https host needs DNS")
    validate(f"{origin}{path}")


def test_always_blocked_relay_branch_rejects_traversal(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr(url_security, "_egress_relay_decision", lambda _c: True)
    with pytest.raises(ValueError):
        validate_always_blocked_cloud_url(
            "http://127.0.0.1:9/a/%2e%2e/b", resolve=False
        )
    validate_always_blocked_cloud_url("http://127.0.0.1:9/a/b", resolve=False)


def test_traversal_decoder_is_the_only_one():
    """No validator keeps a private copy of the decode loop."""
    import inspect

    from traigent.cloud import backend_client, dataset_converter

    for module in (backend_client, dataset_converter):
        assert "unquote(" not in inspect.getsource(module)


# --- error text canaries: nothing supplied by the caller is echoed back -------------

PARSER_RAISING = [
    f"http://{CANARY}:{CANARY}/x",  # non-numeric port
    f"http://[{CANARY}/x",  # unterminated IPv6 authority
    f"http://[{CANARY}]/x",  # invalid IPv6 literal
]
ENTRY_POINTS = [
    ("cloud_url", _cloud_url),
    ("always_blocked", _always_blocked_dev_http),
    ("dataset_converter", _dataset_converter),
    ("backend_config", lambda url: BackendConfig._extract_origin_and_path(url)),
]


@pytest.mark.parametrize(("name", "call"), ENTRY_POINTS)
@pytest.mark.parametrize("url", PARSER_RAISING)
def test_parser_failures_have_fixed_text(dev_env, name, call, url):
    if name == "backend_config" and "[" not in url:
        pytest.skip("origin extraction never reads the port")
    try:
        call(url)
    except ValueError as exc:
        found = CANARY in str(exc)
        assert not found
        assert exc.__cause__ is None and exc.__suppress_context__
    else:
        pytest.fail(f"{name} accepted a parser-raising URL")


@pytest.mark.parametrize(
    "url",
    [
        f"http://127.0.0.1/{CANARY}/../x",
        f"{CANARY}://127.0.0.1/x",
        f"http://127.0.0.1/{quote(CANARY)}/ .. /x",
        f"ftp://{CANARY}/x",
    ],
)
@pytest.mark.parametrize(("name", "call"), ENTRY_POINTS[:3])
def test_validation_errors_never_echo_the_url(dev_env, name, call, url):
    try:
        call(url)
    except ValueError as exc:
        found = CANARY in str(exc)
        assert not found
    else:
        pytest.fail("expected rejection")


@pytest.mark.parametrize("path", [f"/{CANARY}/../x", f"/{CANARY}/%2e%2e/x"])
def test_api_path_error_never_echoes_the_path(path):
    with pytest.raises(ValueError) as err:
        _validate_backend_api_path(path)
    found = CANARY in str(err.value)
    assert not found


@pytest.mark.parametrize("path", [p for p in TRAVERSAL if "\t" not in p])
def test_dataset_converter_own_check_uses_shared_decoder(dev_env, path):
    with pytest.raises(ValueError, match="cannot contain path traversal segments"):
        DatasetConverter._validate_backend_base_url(f"http://127.0.0.1{path}")
