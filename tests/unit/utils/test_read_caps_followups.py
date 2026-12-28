"""Follow-up read-cap coverage: JWKS, snapshot backends, bedrock, streamed-body
retries, truncating error reads, trace ingestion refusals and helper parity."""

from __future__ import annotations

import asyncio
import io
import json
import socket
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError

import pytest
import requests
import urllib3

from traigent.utils import bounded_read as br

# Several tests drive the connected client paths (see the ``backend_online`` marker).
pytestmark = pytest.mark.backend_online

CAP = 1024
BIG = b"x" * (CAP * 8)
DEEP = b"[" * 200_000 + b"]" * 200_000


@pytest.fixture(autouse=True)
def _small_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(br.MAX_RESPONSE_BYTES_ENV, str(CAP))


class _Raw:
    """urllib3-like raw stream for a ``requests.Response``."""

    def __init__(self, chunks: list[bytes], fail: Exception | None = None) -> None:
        self._chunks = chunks
        self._fail = fail
        self.closed = False

    def stream(self, amt: int = 1, decode_content: bool = True) -> Any:
        yield from self._chunks
        if self._fail is not None:
            raise self._fail

    def close(self) -> None:
        self.closed = True

    def release_conn(self) -> None:
        self.closed = True


def _streamed(
    status: int,
    chunks: list[bytes],
    *,
    fail: Exception | None = None,
) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.headers["Content-Type"] = "application/json"
    response.raw = _Raw(chunks, fail)
    response.url = "https://api.test/x"
    return response


def _timeout() -> Exception:
    return urllib3.exceptions.ReadTimeoutError(
        None,
        "https://api.test",
        "read timed out",  # type: ignore[arg-type]
    )


# ------------------------------------------------------------------ L1: JWKS


class _FakeOpener:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.read_sizes: list[int] = []

    def add_handler(self, _handler: Any) -> None:
        return None

    @contextmanager
    def open(self, _request: Any, timeout: float = 0) -> Any:
        outer = self

        class _Resp(io.BytesIO):
            def read(self, size: int | None = -1) -> bytes:
                outer.read_sizes.append(-1 if size is None else size)
                return super().read(size)

        yield _Resp(self.body)


def _fetch(body: bytes) -> tuple[Any, _FakeOpener]:
    from traigent.security import jwks_client

    opener = _FakeOpener(body)
    client = jwks_client.CappedPyJWKClient("https://issuer.test/jwks.json")
    with patch.object(jwks_client, "build_no_redirect_opener", return_value=opener):
        return client.fetch_data(), opener


def test_jwks_fetch_returns_a_valid_key_set() -> None:
    body = json.dumps({"keys": [{"kty": "oct", "kid": "k", "k": "AAAA"}]}).encode()
    data, opener = _fetch(body)
    assert data["keys"][0]["kid"] == "k"
    assert opener.read_sizes == [CAP + 1]  # read through the cap, never read()


def test_jwks_oversize_body_is_refused() -> None:
    from jwt.exceptions import PyJWKClientError

    with pytest.raises(PyJWKClientError):
        _fetch(b'{"keys": "' + BIG + b'"}')


def test_jwks_deeply_nested_body_is_refused_not_recursion_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jwt.exceptions import PyJWKClientError

    monkeypatch.setenv(br.MAX_RESPONSE_BYTES_ENV, str(len(DEEP) + 1))
    with pytest.raises(PyJWKClientError):
        _fetch(DEEP)


def test_jwks_validators_use_the_capped_client() -> None:
    from traigent.security import jwt_validator
    from traigent.security.auth import oidc
    from traigent.security.jwks_client import CappedPyJWKClient

    assert jwt_validator.PyJWKClient is CappedPyJWKClient
    assert oidc.PyJWKClient is CappedPyJWKClient


@pytest.fixture
def _tls_jwks_server(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Loopback HTTPS JWKS server with a self-signed cert; yields (base_url, cert)."""
    import http.server
    import shutil
    import ssl
    import subprocess
    import threading

    if shutil.which("openssl") is None:
        pytest.fail("openssl is required to build the loopback test certificate")
    key, crt = str(tmp_path / "k.pem"), str(tmp_path / "c.pem")
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", key, "-out", crt, "-days", "1", "-subj", "/CN=localhost",
            "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )  # fmt: skip
    hits: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            hits.append(self.path)
            if self.path.startswith("/redir"):
                self.send_response(302)
                self.send_header("Location", "/jwks")
                self.end_headers()
                return
            body = json.dumps({"keys": []}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            return None

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(crt, key)
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"https://127.0.0.1:{server.server_address[1]}", crt, hits
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_jwks_https_honours_the_callers_ssl_context(_tls_jwks_server: Any) -> None:
    import ssl

    from jwt.exceptions import PyJWKClientConnectionError

    from traigent.security.jwks_client import CappedPyJWKClient

    base, crt, hits = _tls_jwks_server
    trusting = ssl.create_default_context(cafile=crt)
    client = CappedPyJWKClient(
        f"{base}/jwks", ssl_context=trusting, cache_jwk_set=False
    )
    assert client.fetch_data() == {"keys": []}  # the caller's context was used
    with pytest.raises(PyJWKClientConnectionError):  # default trust still verifies
        CappedPyJWKClient(f"{base}/jwks", cache_jwk_set=False).fetch_data()
    with pytest.raises(PyJWKClientConnectionError) as redirected:
        CappedPyJWKClient(
            f"{base}/redir", ssl_context=trusting, cache_jwk_set=False
        ).fetch_data()
    assert "302" in str(redirected.value)
    assert hits == ["/jwks", "/redir"]  # the redirect target was never requested


def test_no_redirect_opener_extra_handler_replaces_the_default_and_stays_gated() -> (
    None
):
    import ssl
    import urllib.request

    from traigent.cloud.url_security import (
        _RefuseRedirectHandler,
        build_no_redirect_opener,
    )
    from traigent.labels.transport_gate import GatedOpenerDirector

    ctx = ssl.create_default_context()
    opener = build_no_redirect_opener(urllib.request.HTTPSHandler(context=ctx))
    https = [h for h in opener.handlers if isinstance(h, urllib.request.HTTPSHandler)]
    assert len(https) == 1 and https[0]._context is ctx
    assert isinstance(opener, GatedOpenerDirector)
    assert any(isinstance(h, _RefuseRedirectHandler) for h in opener.handlers)
    plain = build_no_redirect_opener()
    assert isinstance(plain, GatedOpenerDirector)


# ------------------------------------------------- L1: snapshot / bedrock


class _S3Client:
    def __init__(self, body: bytes, *, declared: int | None = None) -> None:
        self.meta = SimpleNamespace(endpoint_url="https://s3.us-east-1.amazonaws.com")
        self.body = body
        self.declared = declared
        self.sizes: list[int | None] = []

    def get_object(self, **_kw: Any) -> dict[str, Any]:
        outer = self

        class _Body(io.BytesIO):
            def read(self, size: int | None = -1) -> bytes:
                outer.sizes.append(size)
                return super().read(size)

        out: dict[str, Any] = {"Body": _Body(self.body)}
        if self.declared is not None:
            out["ContentLength"] = self.declared
        return out


def test_s3_read_is_capped() -> None:
    from traigent.snapshot import SnapshotErrorCode, SnapshotStoreError
    from traigent.snapshot.backends.s3 import S3Store

    ok = S3Store("my-bucket", client=_S3Client(b"fine"))
    assert ok.read("blobs/a") == b"fine"
    big = _S3Client(BIG)
    with pytest.raises(SnapshotStoreError) as caught:
        S3Store("my-bucket", client=big).read("blobs/a", max_bytes=CAP)
    assert caught.value.code is SnapshotErrorCode.TOO_LARGE
    assert big.sizes == [CAP + 1]  # one bounded read, never an unbounded one
    with pytest.raises(SnapshotStoreError) as declared:
        S3Store("my-bucket", client=_S3Client(b"x", declared=10**12)).read(
            "blobs/a", max_bytes=CAP
        )
    assert declared.value.code is SnapshotErrorCode.TOO_LARGE


class _GcsBlob:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.kwargs: dict[str, Any] = {}

    def download_as_bytes(self, **kwargs: Any) -> bytes:
        self.kwargs = kwargs
        end = kwargs.get("end")
        return self.data if end is None else self.data[: end + 1]


class _GcsClient:
    def __init__(self, data: bytes) -> None:
        self._connection = SimpleNamespace(
            API_BASE_URL="https://storage.googleapis.com"
        )
        self.blob_obj = _GcsBlob(data)

    def bucket(self, _name: str) -> Any:
        return SimpleNamespace(blob=lambda _n: self.blob_obj)


def test_gcs_read_is_a_ranged_capped_read() -> None:
    from traigent.snapshot import SnapshotErrorCode, SnapshotStoreError
    from traigent.snapshot.backends.gcs import GCSStore

    assert GCSStore("my-bucket", client=_GcsClient(b"fine")).read("blobs/a") == b"fine"
    client = _GcsClient(BIG)
    with pytest.raises(SnapshotStoreError) as caught:
        GCSStore("my-bucket", client=client).read("blobs/a", max_bytes=CAP)
    assert caught.value.code is SnapshotErrorCode.TOO_LARGE
    assert client.blob_obj.kwargs["start"] == 0
    assert client.blob_obj.kwargs["end"] == CAP  # at most CAP + 1 bytes requested


class _AzureDownloader:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self.size = len(data)

    def readall(self) -> bytes:
        return self._data


class _AzureContainer:
    url = "https://acct.blob.core.windows.net/cont"
    container_name = "cont"

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.kwargs: dict[str, Any] = {}

    def download_blob(self, _name: str, **kwargs: Any) -> _AzureDownloader:
        self.kwargs = kwargs
        length = kwargs.get("length")
        data = self.data if length is None else self.data[:length]
        return _AzureDownloader(data)


def test_azure_read_is_a_ranged_capped_read() -> None:
    from traigent.snapshot import SnapshotErrorCode, SnapshotStoreError
    from traigent.snapshot.backends.azure_blob import AzureBlobStore

    assert AzureBlobStore(_AzureContainer(b"fine")).read("blobs/a") == b"fine"
    container = _AzureContainer(BIG)
    with pytest.raises(SnapshotStoreError) as caught:
        AzureBlobStore(container).read("blobs/a", max_bytes=CAP)
    assert caught.value.code is SnapshotErrorCode.TOO_LARGE
    assert container.kwargs["offset"] == 0
    assert container.kwargs["length"] == CAP + 1


def test_azure_read_of_an_empty_blob_416_is_empty_bytes() -> None:
    from traigent.snapshot import SnapshotErrorCode, SnapshotStoreError
    from traigent.snapshot.backends.azure_blob import AzureBlobStore

    class _RangeError(Exception):
        def __init__(self, status_code: int) -> None:
            super().__init__("range")
            self.status_code = status_code

    class _EmptyBlob(_AzureContainer):
        def __init__(self, status: int) -> None:
            super().__init__(b"")
            self.status = status

        def download_blob(self, _name: str, **kwargs: Any) -> Any:
            raise _RangeError(self.status)

    assert AzureBlobStore(_EmptyBlob(416)).read("blobs/a") == b""
    with pytest.raises(SnapshotStoreError) as caught:
        AzureBlobStore(_EmptyBlob(500)).read("blobs/a")
    assert caught.value.code is SnapshotErrorCode.BACKEND_UNAVAILABLE


def test_gcs_ranged_read_is_over_stored_bytes_not_transcoded_bytes() -> None:
    import gzip
    import zlib

    from traigent.snapshot import SnapshotErrorCode, SnapshotStoreError
    from traigent.snapshot.backends.gcs import GCSStore

    stored = gzip.compress(b"\0" * (CAP * 64))  # small stored, huge once decoded
    assert len(stored) <= CAP

    class _TranscodingBlob:
        def __init__(self) -> None:
            self.kwargs: dict[str, Any] = {}

        def download_as_bytes(self, **kwargs: Any) -> bytes:
            self.kwargs = kwargs
            chunk = stored[kwargs["start"] : kwargs["end"] + 1]
            if kwargs.get("raw_download"):
                return chunk
            return zlib.decompress(chunk, 16 + zlib.MAX_WBITS)  # gzip-decoded

    client = _GcsClient(b"")
    client.blob_obj = _TranscodingBlob()  # type: ignore[assignment]
    assert GCSStore("my-bucket", client=client).read("blobs/a") == stored
    assert client.blob_obj.kwargs["raw_download"] is True

    client.blob_obj = _GcsBlob(BIG)
    with pytest.raises(SnapshotStoreError) as caught:
        GCSStore("my-bucket", client=client).read("blobs/a", max_bytes=CAP)
    assert caught.value.code is SnapshotErrorCode.TOO_LARGE


# ------------------------- store-policy read caps (not the generic response cap)

_TWO_MIB = b"p" * (2 * 1024 * 1024)


class _StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(str(status_code))
        self.status_code = status_code


class _MemS3:
    meta = SimpleNamespace(endpoint_url="https://s3.eu-west-1.amazonaws.com")

    def __init__(self) -> None:
        self.objs: dict[str, bytes] = {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **_kw: Any) -> None:
        if Key in self.objs:
            err = Exception("exists")
            err.response = {"Error": {"Code": "PreconditionFailed"}}  # type: ignore[attr-defined]
            raise err
        self.objs[Key] = bytes(Body)

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        data = self.objs[Key]
        return {"Body": io.BytesIO(data), "ContentLength": len(data)}


class _MemGcsBlob:
    def __init__(self, objs: dict[str, bytes], name: str) -> None:
        self.objs, self.name = objs, name

    def upload_from_string(self, data: bytes, **_kw: Any) -> None:
        if self.name in self.objs:
            err = _StatusError(412)
            err.code = 412  # type: ignore[attr-defined]  # google.api_core style
            raise err
        self.objs[self.name] = bytes(data)

    def download_as_bytes(self, *, start: int, end: int, **_kw: Any) -> bytes:
        return self.objs[self.name][start : end + 1]


class _MemGcs:
    def __init__(self) -> None:
        self.objs: dict[str, bytes] = {}
        self._connection = SimpleNamespace(
            API_BASE_URL="https://storage.googleapis.com"
        )

    def bucket(self, _name: str) -> Any:
        return SimpleNamespace(blob=lambda name: _MemGcsBlob(self.objs, name))


class _MemAzure:
    url = "https://acct.blob.core.windows.net/cont"
    container_name = "cont"

    def __init__(self) -> None:
        self.objs: dict[str, bytes] = {}

    def upload_blob(self, name: str, data: bytes, **_kw: Any) -> None:
        if name in self.objs:
            raise _StatusError(409)
        self.objs[name] = bytes(data)

    def download_blob(self, name: str, *, offset: int, length: int, **_kw: Any) -> Any:
        chunk = self.objs[name][offset : offset + length]
        return SimpleNamespace(size=len(chunk), readall=lambda: chunk)


def _mem_stores() -> list[Any]:
    from traigent.snapshot.backends.azure_blob import AzureBlobStore
    from traigent.snapshot.backends.gcs import GCSStore
    from traigent.snapshot.backends.s3 import S3Store

    return [
        S3Store("my-bucket", client=_MemS3()),
        GCSStore("my-bucket", client=_MemGcs()),
        AzureBlobStore(_MemAzure()),
    ]


@pytest.mark.parametrize("index", [0, 1, 2], ids=["s3", "gcs", "azure"])
def test_snapshot_part_larger_than_the_response_cap_round_trips(
    index: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A part the store accepted on write stays readable and re-storable even when
    the generic response cap (lowered to 1 KiB here) is smaller than the part."""
    from traigent.snapshot import CreateResult, SnapshotErrorCode, SnapshotStoreError

    store = _mem_stores()[index]
    assert store.create_if_absent("blobs/abc", _TWO_MIB) is CreateResult.CREATED
    assert store.read("blobs/abc", max_bytes=len(_TWO_MIB)) == _TWO_MIB
    assert store.read("blobs/abc") == _TWO_MIB  # store ceiling, not the 1 KiB cap
    assert (
        store.create_if_absent("blobs/abc", _TWO_MIB) is CreateResult.EXISTED_IDENTICAL
    )
    with pytest.raises(SnapshotStoreError) as caught:  # larger than declared
        store.read("blobs/abc", max_bytes=len(_TWO_MIB) - 1)
    assert caught.value.code is SnapshotErrorCode.TOO_LARGE
    with pytest.raises(SnapshotStoreError) as conflict:
        store.create_if_absent("blobs/abc", _TWO_MIB[:-1])
    assert conflict.value.code is SnapshotErrorCode.CONFLICT


def test_snapshot_reads_pass_the_declared_size_and_a_fixed_manifest_cap() -> None:
    from traigent.snapshot import store as snap

    calls: list[tuple[str, int | None]] = []

    class _Spy:
        def read(self, key: str, *, max_bytes: int | None = None) -> bytes | None:
            calls.append((key, max_bytes))
            return None

    class _Legacy:
        def read(self, key: str) -> bytes | None:
            calls.append((key, -1))
            return None

    snap.read_capped(_Spy(), "blobs/x", 123)
    snap.read_capped(_Legacy(), "blobs/y", 123)
    assert calls == [("blobs/x", 123), ("blobs/y", -1)]
    digest = "sha256:" + "a" * 64
    calls.clear()
    snap._read_manifest(_Spy(), digest)  # type: ignore[arg-type]
    assert calls[0][1] == snap.MAX_MANIFEST_READ_BYTES


# --------------------- declared-size reads: oversized stored part, budgets, legacy


def _sample_snapshot() -> Any:
    from tests.unit.snapshot import helpers
    from traigent.snapshot import EvaluatorInputs, build_execution_snapshot

    return build_execution_snapshot(
        dataset=[{"input": {"q": "a"}, "expected": "b"}],
        config={"temperature": 0.2},
        config_space={"model": ["x", "y"]},
        evaluator=EvaluatorInputs(metric_functions={"a": helpers.metric_a}),
    )


def _objects(store: Any) -> dict[str, bytes]:
    for holder in ("_client", "_container"):
        objs = getattr(getattr(store, holder, None), "objs", None)
        if objs is not None:
            return objs  # type: ignore[no-any-return]
    return store._bucket.blob("x").objs  # type: ignore[no-any-return]


@pytest.mark.parametrize("index", [0, 1, 2], ids=["s3", "gcs", "azure"])
def test_stored_part_longer_than_declared_is_part_corrupt(index: int) -> None:
    """A tampered-larger blob is corrupt (as on LocalDirStore/GitHubStore), the
    other parts are still checked, and load names the part."""
    from traigent.snapshot import (
        SnapshotErrorCode,
        SnapshotStoreError,
        load_snapshot,
        publish_snapshot,
    )
    from traigent.snapshot import store as snap
    from traigent.snapshot import verify_snapshot
    from traigent.snapshot.manifest import parse_manifest

    snapshot = _sample_snapshot()
    store = _mem_stores()[index]
    ref = publish_snapshot(store, snapshot)
    parts = parse_manifest(snapshot.manifest_bytes)["parts"]
    big, other = "config/config.json", "dataset/examples.jsonl"
    assert big in parts and other in parts
    objs = _objects(store)
    objs[store._full(snap.blob_key(parts[big]["sha256"]))] = b"x" * (
        parts[big]["size"] + 64
    )
    objs[store._full(snap.blob_key(parts[other]["sha256"]))] = (
        b"y" * parts[other]["size"]
    )

    result = verify_snapshot(store, ref.manifest_digest)
    assert result.integrity == "part_corrupt"
    assert (big, "part_corrupt") in result.problems
    assert (other, "part_corrupt") in result.problems  # checking continued
    with pytest.raises(SnapshotStoreError) as caught:
        load_snapshot(store, ref.manifest_digest)
    assert caught.value.code is SnapshotErrorCode.CORRUPT
    assert caught.value.part == big


def test_verify_and_load_pass_each_parts_declared_size() -> None:
    from traigent.snapshot import (
        CreateResult,
        load_snapshot,
        publish_snapshot,
    )
    from traigent.snapshot import store as snap
    from traigent.snapshot import verify_snapshot
    from traigent.snapshot.manifest import parse_manifest

    snapshot = _sample_snapshot()
    parts = parse_manifest(snapshot.manifest_bytes)["parts"]
    expected = {
        snap.blob_key(e["sha256"]): e["size"]
        for e in parts.values()
        if e.get("status") != "unavailable"
    }
    objs: dict[str, bytes] = {}
    calls: list[tuple[str, int | None]] = []

    class _Spy:
        max_object_bytes = None

        def create_if_absent(self, key: str, data: bytes) -> CreateResult:
            objs[key] = data
            return CreateResult.CREATED

        def read(self, key: str, *, max_bytes: int | None = None) -> bytes | None:
            calls.append((key, max_bytes))
            return objs.get(key)

        def locator(self) -> str:
            return "spy://x"

    store = _Spy()
    ref = publish_snapshot(store, snapshot)  # type: ignore[arg-type]
    calls.clear()
    assert verify_snapshot(store, ref.manifest_digest).ok  # type: ignore[arg-type]
    load_snapshot(store, ref.manifest_digest)  # type: ignore[arg-type]
    blob_calls = [c for c in calls if c[0] in expected]
    # ``load`` reads every part; ``verify`` reads each distinct content once. How
    # many parts share content depends on the modules loaded when capturing.
    stored = [e for e in parts.values() if e.get("status") != "unavailable"]
    assert set(blob_calls) == set(expected.items())
    assert len(blob_calls) == len(stored) + len(expected)
    assert all(size == expected[key] for key, size in blob_calls)
    assert [c[1] for c in calls if c[0] not in expected] == [
        snap.MAX_MANIFEST_READ_BYTES
    ] * 2


@pytest.mark.parametrize("index", [0, 1, 2], ids=["s3", "gcs", "azure"])
def test_create_if_absent_reads_back_at_the_size_being_stored(index: int) -> None:
    store = _mem_stores()[index]
    store.create_if_absent("blobs/a", b"abc")
    seen: list[int | None] = []
    real = store.read

    def spy(key: str, *, max_bytes: int | None = None) -> bytes | None:
        seen.append(max_bytes)
        return real(key, max_bytes=max_bytes)

    store.read = spy  # type: ignore[method-assign]
    store.create_if_absent("blobs/a", b"abc")
    assert seen == [3]


@pytest.mark.parametrize("name", ["gcs", "azure"])
def test_gcs_and_azure_refuse_a_part_their_read_ceiling_could_not_return(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traigent.snapshot import (
        SnapshotErrorCode,
        SnapshotStoreError,
        publish_snapshot,
    )
    from traigent.snapshot import store as snap
    from traigent.snapshot.backends import azure_blob, gcs

    snapshot = _sample_snapshot()
    assert gcs.GCSStore.max_object_bytes == snap.MAX_STORE_READ_BYTES
    assert azure_blob.AzureBlobStore.max_object_bytes == snap.MAX_STORE_READ_BYTES
    monkeypatch.setattr(gcs.GCSStore, "max_object_bytes", 8)
    monkeypatch.setattr(azure_blob.AzureBlobStore, "max_object_bytes", 8)
    store = _mem_stores()[1 if name == "gcs" else 2]
    with pytest.raises(SnapshotStoreError) as caught:
        publish_snapshot(store, snapshot)
    assert caught.value.code is SnapshotErrorCode.TOO_LARGE
    assert _objects(store) == {}  # refused before anything was written


def test_publish_refuses_a_manifest_longer_than_the_read_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from traigent.snapshot import (
        SnapshotErrorCode,
        SnapshotStoreError,
        publish_snapshot,
    )
    from traigent.snapshot import store as snap

    snapshot = _sample_snapshot()
    monkeypatch.setattr(
        snap, "MAX_MANIFEST_READ_BYTES", len(snapshot.manifest_bytes) - 1
    )
    store = _mem_stores()[0]
    with pytest.raises(SnapshotStoreError) as caught:
        publish_snapshot(store, snapshot)
    assert caught.value.code is SnapshotErrorCode.TOO_LARGE
    assert caught.value.part == "manifest"
    assert _objects(store) == {}


def test_total_declared_size_budget_is_checked_before_any_blob_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from traigent.snapshot import (
        SnapshotErrorCode,
        SnapshotStoreError,
        load_snapshot,
        publish_snapshot,
    )
    from traigent.snapshot import store as snap

    snapshot = _sample_snapshot()
    store = _mem_stores()[0]
    ref = publish_snapshot(store, snapshot)
    total = sum(e["size"] for _, e in snapshot.present_parts())
    reads: list[str] = []
    real = store.read

    def spy(key: str, *, max_bytes: int | None = None) -> bytes | None:
        reads.append(key)
        return real(key, max_bytes=max_bytes)

    store.read = spy  # type: ignore[method-assign]
    monkeypatch.setattr(snap, "MAX_SNAPSHOT_TOTAL_BYTES", total - 1)
    with pytest.raises(SnapshotStoreError) as caught:
        load_snapshot(store, ref.manifest_digest)
    assert caught.value.code is SnapshotErrorCode.TOO_LARGE
    assert reads == [snap.manifest_key(ref.manifest_digest)]  # no blob was read
    reads.clear()
    with pytest.raises(SnapshotStoreError) as verified:
        snap.verify_snapshot(store, ref.manifest_digest)
    assert verified.value.code is SnapshotErrorCode.TOO_LARGE
    assert verified.value.part == "manifest"
    assert reads == [snap.manifest_key(ref.manifest_digest)]  # verify: no blob read
    refused_store = _mem_stores()[0]
    with pytest.raises(SnapshotStoreError) as published:
        publish_snapshot(refused_store, snapshot)
    assert published.value.code is SnapshotErrorCode.TOO_LARGE
    assert _objects(refused_store) == {}  # refused before anything was written
    monkeypatch.setattr(snap, "MAX_SNAPSHOT_TOTAL_BYTES", total)
    assert (
        load_snapshot(store, ref.manifest_digest).manifest_digest == ref.manifest_digest
    )


def _forged_store(entries: dict[str, dict[str, Any]]) -> tuple[Any, str, list[str]]:
    """A dict-backed store holding a manifest with the given parts; returns
    (store, manifest_digest, blob_reads)."""
    import json

    from traigent.snapshot import CreateResult
    from traigent.snapshot import store as snap
    from traigent.snapshot.manifest import digest_of

    manifest = json.dumps(
        {
            "schema_version": 1,
            "parts": entries,
            "snapshot_coverage": {"agent_gaps": []},
        },
        sort_keys=True,
    ).encode()
    digest = digest_of(manifest)
    objs: dict[str, bytes] = {snap.manifest_key(digest): manifest}
    reads: list[str] = []

    class _Store:
        max_object_bytes = None

        def create_if_absent(self, key: str, data: bytes) -> CreateResult:
            objs[key] = data
            return CreateResult.CREATED

        def read(self, key: str, *, max_bytes: int | None = None) -> bytes | None:
            if key.startswith("blobs/"):
                reads.append(key)
            return objs.get(key)

        def locator(self) -> str:
            return "forged://x"

    return _Store(), digest, reads


def test_verify_reads_each_distinct_sha_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from traigent.snapshot import store as snap
    from traigent.snapshot import verify_snapshot
    from traigent.snapshot.manifest import digest_of

    monkeypatch.setattr(
        snap, "parse_manifest", lambda data: __import__("json").loads(data)
    )
    good = b"hello"
    sha = digest_of(good)
    entries = {
        f"p/{i:04d}": {"sha256": sha, "size": len(good), "status": "present"}
        for i in range(2000)
    }
    store, digest, reads = _forged_store(entries)
    store.create_if_absent(snap.blob_key(sha), good)
    assert verify_snapshot(store, digest).ok
    assert len(reads) == 1
    # a corrupt shared blob is reported for every path sharing it
    store.create_if_absent(snap.blob_key(sha), b"HELLO")
    reads.clear()
    result = verify_snapshot(store, digest)
    assert len(reads) == 1
    assert result.integrity == "part_corrupt"
    assert sorted(p for p, _ in result.problems) == sorted(entries)


def test_verify_refuses_an_over_budget_snapshot_before_reading_any_blob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from traigent.snapshot import SnapshotErrorCode, SnapshotStoreError
    from traigent.snapshot import store as snap
    from traigent.snapshot import verify_snapshot

    monkeypatch.setattr(
        snap, "parse_manifest", lambda data: __import__("json").loads(data)
    )
    four_gib = 4 * 1024**3
    entries = {
        f"p/{i}": {
            "sha256": "sha256:" + str(i) * 64,
            "size": four_gib,
            "status": "present",
        }
        for i in range(3)
    }
    store, digest, reads = _forged_store(entries)
    with pytest.raises(SnapshotStoreError) as caught:
        verify_snapshot(store, digest)
    assert caught.value.code is SnapshotErrorCode.TOO_LARGE
    assert caught.value.part == "manifest"
    assert reads == []


def test_read_capped_falls_back_when_max_bytes_is_not_a_keyword() -> None:
    import functools

    from traigent.snapshot import store as snap

    calls: list[Any] = []

    class _PositionalOnly:
        def read(self, key: str, max_bytes: int | None = None, /) -> bytes | None:
            calls.append(("pos", max_bytes))
            return None

    class _VarKw:
        def read(self, key: str, **kw: Any) -> bytes | None:
            calls.append(("kw", sorted(kw)))
            return None

    class _Wrapped:
        @functools.wraps(lambda self, key, *, max_bytes=None: None)
        def read(self, key: str) -> bytes | None:
            calls.append(("wrapped", None))
            return None

    for store in (_PositionalOnly(), _VarKw(), _Wrapped()):
        assert snap.read_capped(store, "k", 5) is None  # type: ignore[arg-type]
    assert calls == [("pos", None), ("kw", []), ("wrapped", None)]


def test_decorated_and_proxied_legacy_reads_are_called_as_read_key() -> None:
    """A legacy ``read(key)`` behind a ``(*a, **k)`` decorator or a
    kwargs-forwarding proxy must not be handed ``max_bytes``."""
    import functools

    from traigent.snapshot import load_snapshot, publish_snapshot, verify_snapshot

    def retrying(fn: Any) -> Any:
        @functools.wraps(fn)
        def inner(*args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

        return inner

    class _Decorated:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.max_object_bytes = None

        @retrying
        def read(self, key: str) -> bytes | None:
            return self._inner.read(key)

        def create_if_absent(self, key: str, data: bytes) -> Any:
            return self._inner.create_if_absent(key, data)

        def locator(self) -> str:
            return "x://y"

    class _Proxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.max_object_bytes = None

        def read(self, *a: Any, **k: Any) -> bytes | None:
            return self._inner.read(*a, **k)

        def create_if_absent(self, key: str, data: bytes) -> Any:
            return self._inner.create_if_absent(key, data)

        def locator(self) -> str:
            return "x://y"

    class _Legacy:
        def __init__(self) -> None:
            self.objs: dict[str, bytes] = {}
            self.max_object_bytes = None

        def read(self, key: str) -> bytes | None:
            return self.objs.get(key)

        def create_if_absent(self, key: str, data: bytes) -> Any:
            from traigent.snapshot import CreateResult

            self.objs.setdefault(key, data)
            return CreateResult.CREATED

        def locator(self) -> str:
            return "x://y"

    snapshot = _sample_snapshot()
    for wrap in (_Decorated, _Proxy):
        legacy = _Legacy()
        store = wrap(legacy)
        ref = publish_snapshot(store, snapshot)
        assert verify_snapshot(store, ref.manifest_digest).ok
        assert load_snapshot(store, ref.manifest_digest).manifest_digest == (
            ref.manifest_digest
        )


def test_verify_reads_twice_for_one_sha_at_two_declared_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from traigent.snapshot import store as snap
    from traigent.snapshot import verify_snapshot
    from traigent.snapshot.manifest import digest_of

    monkeypatch.setattr(
        snap, "parse_manifest", lambda data: __import__("json").loads(data)
    )
    good = b"hello"
    sha = digest_of(good)
    entries = {
        "p/right": {"sha256": sha, "size": len(good), "status": "present"},
        "p/wrong": {"sha256": sha, "size": len(good) + 3, "status": "present"},
    }
    store, digest, reads = _forged_store(entries)
    store.create_if_absent(snap.blob_key(sha), good)
    result = verify_snapshot(store, digest)
    assert len(reads) == 2
    assert result.integrity == "part_corrupt"
    assert result.problems == (("p/wrong", "part_corrupt"),)


def test_pyjwt_private_members_used_by_the_capped_client_exist() -> None:
    """``CappedPyJWKClient`` overrides ``fetch_data`` and relies on these PyJWT
    internals; a rename must fail the suite, not a runtime fetch."""
    import inspect

    from jwt import PyJWKClient

    from traigent.security.jwks_client import CappedPyJWKClient

    assert callable(getattr(PyJWKClient, "_as_jwk_set_payload", None))
    source = inspect.getsource(PyJWKClient)
    assert "_last_successful_fetch" in source
    client = CappedPyJWKClient("https://issuer.test/jwks.json")
    for attr in ("uri", "headers", "timeout", "ssl_context", "jwk_set_cache"):
        assert hasattr(client, attr), attr
    assert hasattr(client, "_last_successful_fetch")


def test_github_info_json_nesting_is_a_backend_error_not_recursion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from traigent.snapshot import SnapshotErrorCode, SnapshotStoreError
    from traigent.snapshot.backends.github import GitHubStore

    monkeypatch.setenv(br.MAX_RESPONSE_BYTES_ENV, str(len(DEEP) + 1))
    store = object.__new__(GitHubStore)
    store._ready = False
    store._repo = "o/r"
    store._branch = "main"
    store._allow_public = True
    with (
        patch.object(GitHubStore, "_request", return_value=(200, DEEP)),
        pytest.raises(SnapshotStoreError) as caught,
    ):
        store._ensure_ready(MagicMock())
    assert caught.value.code is SnapshotErrorCode.BACKEND_UNAVAILABLE


def test_bedrock_streaming_body_is_read_through_the_cap() -> None:
    from traigent.integrations import bedrock_client
    from traigent.utils.bounded_read import ResponseTooLargeError

    sizes: list[int | None] = []

    class _Body(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            sizes.append(size)
            return super().read(size)

    assert bedrock_client._load_body(_Body(b'{"a": 1}')) == {"a": 1}
    with pytest.raises(ResponseTooLargeError):
        bedrock_client._load_body(_Body(BIG))
    assert sizes == [CAP + 1, CAP + 1]

    body = _ShortReadAsyncBody(BIG)
    with pytest.raises(ResponseTooLargeError):
        asyncio.run(bedrock_client._read_async_capped(body))
    # stopped as soon as the running total passed the cap, not at EOF
    assert body.calls == CAP // body.per_call + 1


class _ShortReadAsyncBody:
    """aiohttp-like body: each ``read(n)`` returns at most ``per_call`` bytes."""

    def __init__(self, data: bytes, per_call: int = 256) -> None:
        self.data = data
        self.pos = 0
        self.per_call = per_call
        self.calls = 0

    async def read(self, size: int | None = None) -> bytes:
        self.calls += 1
        step = self.per_call if size is None else min(size, self.per_call)
        chunk = self.data[self.pos : self.pos + step]
        self.pos += len(chunk)
        return chunk


def test_bedrock_async_short_reads_are_fully_read_and_parsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from traigent.integrations import bedrock_client

    monkeypatch.setenv(br.MAX_RESPONSE_BYTES_ENV, str(10 * 1024 * 1024))
    payload = {"content": [{"type": "text", "text": "z" * (300 * 1024)}]}
    raw = json.dumps(payload).encode()
    assert len(raw) > 300 * 1024
    body = _ShortReadAsyncBody(raw, per_call=16 * 1024)
    data = asyncio.run(bedrock_client._read_async_capped(body))
    assert data == raw
    assert bedrock_client.loads_json_depth_safe(data) == payload
    assert body.calls > 2  # needed several short reads, never one big read


def test_bedrock_sync_body_is_closed_on_every_exit() -> None:
    from traigent.integrations import bedrock_client
    from traigent.utils.bounded_read import ResponseTooLargeError

    class _Body:
        # not an IOBase: its finalizer would call close() and mask a missing close
        closed_by_client = False

        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self, size: int | None = None) -> bytes:
            return self._data if size is None else self._data[:size]

        def close(self) -> None:
            type(self).closed_by_client = True

    for data, raises in ((b'{"a": 1}', False), (BIG, True)):
        _Body.closed_by_client = False
        if raises:
            with pytest.raises(ResponseTooLargeError):
                bedrock_client._load_body(_Body(data))
        else:
            assert bedrock_client._load_body(_Body(data)) == {"a": 1}
        assert _Body.closed_by_client is True


# ------------------------------------------- L2: streamed body inside retry

_PUBLIC_ADDRINFO = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
_AGENT_REF = "agentref_" + "ab" * 16


def _head_body(generation: int) -> bytes:
    return json.dumps(
        {
            "agent_id": _AGENT_REF,
            "environment": "staging",
            "generation": generation,
        }
    ).encode()


def _wire(responses: list[requests.Response]) -> Any:
    sent: list[Any] = []

    def adapter_send(_adapter: Any, request: Any, **_kw: Any) -> Any:
        sent.append(request)
        response = responses.pop(0)
        response.request = request
        return response

    return sent, patch.object(requests.adapters.HTTPAdapter, "send", adapter_send)


def test_backend_streamed_by_ref_head_body_timeout_is_not_retried() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [
            _streamed(200, [b'{"agent_id": '], fail=_timeout()),
            _streamed(200, [_head_body(7)]),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 2
        with pytest.raises(CloudServiceError, match="Agent-head fetch failed"):
            client.fetch_agent_head_generation_by_ref_sync(
                _AGENT_REF, environment="staging"
            )
    # develop: the strict session read the body inside the call, so a mid-body
    # timeout was a fixed-text failure of that call, never a retried transient
    assert len(sent) == 1


def test_backend_streamed_by_id_head_body_timeout_is_retried() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client

    sent, wire = _wire(
        [
            _streamed(200, [b'{"generation": '], fail=_timeout()),
            _streamed(200, [json.dumps({"generation": 5}).encode()]),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 2
        generation = client.fetch_agent_head_generation_sync(
            "agent-1", environment="staging"
        )
    assert generation == 5
    assert len(sent) == 2  # the mid-body timeout was a retried transient error


def test_backend_streamed_head_bad_content_encoding_is_not_retried() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [
            _streamed(
                200,
                [b"\x1f\x8b garbage"],
                fail=urllib3.exceptions.DecodeError("bad gzip"),
            ),
            _streamed(200, [_head_body(7)]),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        with pytest.raises(CloudServiceError, match="Agent-head fetch failed"):
            client.fetch_agent_head_generation_by_ref_sync(
                _AGENT_REF, environment="staging"
            )
    assert len(sent) == 1  # a malformed encoding is deterministic: no retry


def _sync_manager() -> Any:
    from traigent.cloud.sync_manager import SyncManager

    with patch("traigent.cloud.sync_manager.LocalStorageManager"):
        config = MagicMock()
        config.get_local_storage_path.return_value = "/nonexistent"
        config.custom_params = {}
        manager = SyncManager(
            config=config,
            api_key="tg_" + "a" * 61,  # pragma: allowlist secret
        )
    manager._session = MagicMock(spec=requests.Session)
    return manager


def test_sync_next_trial_mid_body_timeout_is_a_failed_result() -> None:
    manager = _sync_manager()
    manager._session.post.return_value = _streamed(
        200, [b'{"suggestion": '], fail=_timeout()
    )
    result = manager._sync_next_trial("sess-1")
    assert result["success"] is False


def test_sync_results_mid_body_timeout_is_recorded_as_an_error() -> None:
    manager = _sync_manager()
    manager._session.post.return_value = _streamed(200, [b'{"id": '], fail=_timeout())
    manager._sync_next_trial = lambda sid: {"success": True, "trial_id": "t1"}  # type: ignore[method-assign]
    run = {
        "experiment_parameters": {"a": 1},
        "measures": {"accuracy": 1.0},
        "status": "COMPLETED",
    }
    result = manager._sync_session_results("sess-1", [run])
    manager._session.post.assert_called_once()  # the result POST was attempted
    assert result["success"] is False
    assert result["synced"] == 0


# ------------------------------------------------ L3: truncating error read


def test_read_response_text_truncates_instead_of_raising() -> None:
    body = b"y" * (CAP * 4)
    assert len(br.read_response_text(io.BytesIO(body), truncate=True)) == CAP
    with pytest.raises(br.ResponseTooLargeError):
        br.read_response_text(io.BytesIO(body))
    assert len(br.read_response_bytes(io.BytesIO(body), truncate=True)) == CAP
    # a cut inside a multi-byte character must not break diagnostics
    text = br.read_response_text(
        io.BytesIO("é".encode() * CAP), truncate=True, errors="replace"
    )
    assert isinstance(text, str)


def test_oversize_401_body_still_maps_to_authentication_error() -> None:
    import traigent.cloud.benchmark_client as bc
    from traigent.utils.exceptions import AuthenticationError

    config = bc.BenchmarkClientConfig(
        backend_origin="https://api.example.test",
        api_key="k",  # pragma: allowlist secret
        tenant_id=None,
        project_id=None,
    )
    error = HTTPError(
        "https://api.example.test/x",
        401,
        "Unauthorized",
        {},  # type: ignore[arg-type]
        io.BytesIO(BIG),
    )
    with (
        patch.object(bc, "open_no_redirect", side_effect=error),
        patch.dict("os.environ", {"TRAIGENT_OFFLINE_MODE": "false"}),
        pytest.raises(AuthenticationError),
    ):
        bc.BenchmarkClient(config).generate_sync(
            description="qa", count=5, use_case="question-answering"
        )


@pytest.mark.asyncio
async def test_finalize_422_diagnostic_text_is_truncated_not_refused() -> None:
    from tests.unit.cloud.test_project_header import SID, _fake_http, _make_client
    from traigent.cloud import session_operations
    from traigent.cloud.client import CloudServiceError

    client = _make_client()
    session = _fake_http(422, "{}")
    seen: list[dict[str, Any]] = []

    async def spy(response: Any, *args: Any, **kwargs: Any) -> str:
        seen.append(kwargs)
        return '{"error_code": "PROJECT_CONTEXT_REQUIRED"}'

    with (
        patch("aiohttp.ClientSession", return_value=session),
        patch.object(session_operations, "async_text_from_response", spy),
        pytest.raises(CloudServiceError),
    ):
        await client._session_ops._finalize_session_via_api(SID, None)
    assert seen
    assert all(call.get("truncate") is True for call in seen)


# ------------------------------------------------- L4: by-ref transient branch


def test_by_ref_head_transient_status_releases_the_connection() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client

    first = _streamed(503, [b"busy"])
    _, wire = _wire([first, _streamed(200, [_head_body(3)])])
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 2
        generation = client.fetch_agent_head_generation_by_ref_sync(
            _AGENT_REF, environment="staging"
        )
    assert generation == 3
    assert first.raw.closed is True


# ------------------------------------------------------ L5: trace ingestion


@pytest.mark.parametrize("body", ["oversize", "deep"])
def test_trace_ingestion_refused_response_is_a_failed_result(
    body: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traigent.integrations.observability import workflow_traces as wt
    from traigent.utils import optimization_only_egress as oo

    payload = BIG
    if body == "deep":
        payload = DEEP
        monkeypatch.setenv(br.MAX_RESPONSE_BYTES_ENV, str(len(DEEP) + 1))
    with patch("socket.getaddrinfo", return_value=_PUBLIC_ADDRINFO):
        client = wt.WorkflowTracesClient(
            "https://api.test",
            auth_token="tok",  # pragma: allowlist secret
        )
    response = _streamed(200, [payload])
    with (
        patch.object(oo, "ensure_trace_egress_allowed", return_value=True),
        patch("traigent.utils.env_config.is_backend_offline", return_value=False),
        patch.object(wt.requests, "post", return_value=response),
        patch.object(wt, "preflight_requests"),
    ):
        result = client.ingest_traces(
            graph=wt.WorkflowGraphPayload(experiment_id="e", nodes=[], edges=[])
        )
    assert result.success is False


# ----------------------------------------------------------- L6: helper parity


def test_text_from_response_second_read_returns_the_same_text() -> None:
    response = _streamed(200, [b'{"a": ', b"1}"])
    first = br.text_from_response(response)
    assert first == '{"a": 1}'
    assert br.text_from_response(response) == first
    assert response.text == first


def test_truncated_text_read_does_not_cache_a_partial_body() -> None:
    response = _streamed(500, [BIG])
    assert len(br.text_from_response(response, truncate=True)) == CAP
    assert not br._requests_loaded(response)


def test_json_from_response_httpx_keeps_the_original_decode_error_type() -> None:
    import httpx

    response = httpx.Response(200, stream=httpx.ByteStream(b"{not json"))
    with pytest.raises(json.JSONDecodeError):
        br.json_from_response(response)


def test_read_aiohttp_json_content_type_error_carries_the_status() -> None:
    import aiohttp

    class _Content:
        async def iter_chunked(self, _n: int) -> Any:
            yield b"<html>"

    response = SimpleNamespace(
        status=401,
        headers={"Content-Type": "text/html"},
        content=_Content(),
        request_info=Mock(),
        history=(),
    )
    with pytest.raises(aiohttp.ContentTypeError) as caught:
        asyncio.run(br.read_aiohttp_json(response))
    assert caught.value.status == 401


# ------------------------------------- streamed body reads stay inside guarded calls


def test_sync_next_trial_503_mid_body_timeout_is_a_failed_result() -> None:
    manager = _sync_manager()
    manager._session.post.return_value = _streamed(
        503, [b'{"error": '], fail=_timeout()
    )
    result = manager._sync_next_trial("sess-1")
    assert result["success"] is False


def test_sync_results_503_mid_body_timeout_is_recorded_and_the_loop_continues() -> None:
    manager = _sync_manager()
    manager._session.post.side_effect = [
        _streamed(503, [b'{"error": '], fail=_timeout()),
        _streamed(503, [b'{"error": "busy"}']),
    ]
    manager._sync_next_trial = lambda sid: {"success": True, "trial_id": "t1"}  # type: ignore[method-assign]
    runs = [
        {
            "experiment_parameters": {"a": i},
            "measures": {"accuracy": 1.0},
            "status": "COMPLETED",
        }
        for i in range(2)
    ]
    result = manager._sync_session_results("sess-1", runs)
    assert manager._session.post.call_count == 2  # one bad trial did not abort
    assert result["success"] is False
    assert len(result["errors"]) == 2


def test_backend_streamed_best_config_fetch_body_timeout_is_retried() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client

    sent, wire = _wire(
        [
            _streamed(200, [b'{"data": '], fail=_timeout()),
            _streamed(200, [b'{"data": {}}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        try:
            client.fetch_best_config_sync("answerer", environment="staging")
        except Exception:  # identity verification of the empty answer is not under test
            pass
    assert len(sent) == 2  # the mid-body timeout was a retried transient error


def test_backend_streamed_best_config_publish_body_timeout_is_retried() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client

    sent, wire = _wire(
        [
            _streamed(200, [b'{"data": '], fail=_timeout()),
            _streamed(200, [b'{"data": {}}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        try:
            client.publish_best_config_sync(
                {"function_ref": "f"}, environment="staging"
            )
        except Exception:  # identity verification of the empty answer is not under test
            pass
    assert len(sent) == 2


def test_api_key_validation_non_200_mid_body_timeout_is_a_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    from traigent.cloud import auth

    cloud_client = importlib.import_module("traigent.cloud.client")
    monkeypatch.setattr(auth, "preflight_requests", lambda *a, **k: None)
    monkeypatch.setattr(cloud_client, "cloud_backend_egress_disabled", lambda *a: False)
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: _streamed(503, [b'{"error": '], fail=_timeout()),
    )
    handler = object.__new__(auth.AuthManager)
    handler.no_egress = False
    result = handler._validate_api_key_with_backend_sync("https://api.test/k", {}, {})
    assert result is not None and result.startswith("transport error")


# ------------------------------------- preloaded bodies get the depth guard too


def _nested(depth: int) -> bytes:
    return b"[" * depth + b"]" * depth


def _loaded_requests_response(body: bytes) -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "application/json"
    response._content = body
    response._content_consumed = True
    return response


def test_preloaded_requests_json_depth_limit() -> None:
    assert br.json_from_response(_loaded_requests_response(_nested(100))) is not None
    with pytest.raises(br.ResponseDepthError):
        br.json_from_response(_loaded_requests_response(_nested(101)))


def test_preloaded_httpx_json_depth_limit() -> None:
    import httpx

    ok = httpx.Response(200, content=_nested(100))
    assert br.json_from_response(ok) is not None
    with pytest.raises(br.ResponseDepthError):
        br.json_from_response(httpx.Response(200, content=_nested(101)))


@pytest.mark.asyncio
async def test_preloaded_aiohttp_json_depth_limit() -> None:
    class _Resp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        async def json(self, content_type: Any = None) -> Any:
            return json.loads(self._body)

    resp = _Resp(_nested(101))
    with patch.object(br, "_is_library_response", return_value=True):
        assert await br.async_json_from_response(_Resp(_nested(100))) is not None
        with pytest.raises(br.ResponseDepthError):
            await br.async_json_from_response(resp)


# --------------- error bodies read outside the guarded call keep develop's semantics


def _chunked() -> Exception:
    return urllib3.exceptions.ProtocolError("connection reset mid-body")


@pytest.mark.parametrize("fail", [_timeout(), _chunked()])
def test_read_error_text_safely_maps_a_mid_body_failure_to_empty_text(
    fail: Exception,
) -> None:
    response = _streamed(500, [b'{"error": '], fail=fail)
    assert br.read_error_text_safely(response) == ""


def test_read_error_text_safely_returns_truncated_text() -> None:
    response = _streamed(500, [b"boom"])
    assert br.read_error_text_safely(response) == "boom"


def test_backend_503_mid_body_is_retried_like_a_non_streamed_503() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client

    sent, wire = _wire(
        [
            _streamed(503, [b'{"error": '], fail=_timeout()),
            _streamed(503, [b'{"error": "bad"}']),
            _streamed(200, [b'{"data": {}}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        try:
            client.fetch_best_config_sync("answerer", environment="staging")
        except Exception:  # identity verification of the empty answer is not under test
            pass
    assert len(sent) == 3  # develop: the 503 body failure is a transient, retried one


def test_backend_400_mid_body_is_retried_then_rejected_with_the_status() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [
            _streamed(400, [b'{"error": '], fail=_timeout()),
            _streamed(400, [b'{"error": "bad"}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        with pytest.raises(CloudServiceError, match="rejected: HTTP 400"):
            client.fetch_best_config_sync("answerer", environment="staging")
    assert len(sent) == 2  # develop: one retry of the failed body, then the 400


def test_backend_400_mid_body_timeout_then_200_is_retried_to_success() -> None:
    # Pins the _buffer_streamed_body docstring: a timeout while a 4xx body streams
    # is retried (only a chunked-framing break on it is not).
    from tests.unit.cloud.test_content_less_head_protection import _client

    sent, wire = _wire(
        [
            _streamed(400, [b'{"error": '], fail=_timeout()),
            _streamed(200, [b'{"data": {}}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        result = client.fetch_best_config_sync("answerer", environment="staging")
    assert result == {}  # the retried 200 answer is read and returned
    assert len(sent) == 2  # the 400 body timeout was retried; the 200 was then read


def test_backend_400_after_retries_exhausted_still_reports_the_status() -> None:
    """The unguarded error read never raises a transport error (helper contract)."""
    from tests.unit.cloud.test_content_less_head_protection import _client
    from traigent.cloud.backend_client import BackendIntegratedClient
    from traigent.cloud.client import CloudServiceError

    response = _streamed(400, [b'{"error": '], fail=_timeout())
    client = _client()
    with (
        patch.object(
            BackendIntegratedClient, "_get_sync_auth_headers", return_value={}
        ),
        patch(
            "traigent.cloud.backend_client._run_sync_backend_request_with_retry",
            return_value=response,
        ),
    ):
        with pytest.raises(CloudServiceError, match="rejected: HTTP 400"):
            client.fetch_best_config_sync("answerer", environment="staging")


def test_backend_by_ref_head_400_mid_body_is_retried() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [
            _streamed(400, [b'{"error": '], fail=_timeout()),
            _streamed(400, [b'{"error": "bad"}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        with pytest.raises(CloudServiceError, match="rejected: HTTP 400"):
            client.fetch_agent_head_generation_sync("agent-1", environment="staging")
    assert len(sent) == 2


def test_backend_head_by_ref_400_mid_body_is_a_fixed_text_failure() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [
            _streamed(400, [b'{"error": '], fail=_timeout()),
            _streamed(400, [b'{"error": "bad"}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        with pytest.raises(CloudServiceError, match="Agent-head fetch failed"):
            client.fetch_agent_head_generation_by_ref_sync(
                _AGENT_REF, environment="staging"
            )
    assert len(sent) == 1  # develop: read inside the strict session, not retried


def test_backend_publish_400_mid_body_is_retried_then_rejected() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [
            _streamed(400, [b'{"error": '], fail=_timeout()),
            _streamed(400, [b'{"error": "bad"}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        with pytest.raises(CloudServiceError, match="rejected: HTTP 400"):
            client.publish_best_config_sync(
                {"function_ref": "f"}, environment="staging"
            )
    assert len(sent) == 2


def test_backend_publish_409_mid_body_is_retried_before_the_stale_head_parse() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client
    from traigent.core.best_config_runtime import CloudBestConfigStaleHeadError

    stale = json.dumps(
        {
            "code": "STALE_HEAD_GENERATION",
            "current_generation": 4,
            "expected_generation": 3,
        }
    ).encode()
    sent, wire = _wire(
        [
            _streamed(409, [b'{"code": '], fail=_timeout()),
            _streamed(409, [stale]),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        with pytest.raises(CloudBestConfigStaleHeadError):
            client.publish_best_config_sync(
                {"function_ref": "f"},
                environment="staging",
                agent_id="agent-1",
                expected_head_generation=3,
            )
    assert len(sent) == 2


def test_backend_publish_2xx_body_reset_is_not_resent() -> None:
    """A POST whose 2xx body breaks with a chunked-encoding error is not re-sent
    (develop never retried it; a replay could apply the publish twice). A read
    timeout is still retried, as on develop (see the ``..._timeout_is_retried``
    test above); a GET fetch may retry either."""
    from tests.unit.cloud.test_content_less_head_protection import _client
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [
            _streamed(200, [b'{"data": '], fail=_chunked()),
            _streamed(200, [b'{"data": {}}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        with pytest.raises(CloudServiceError, match="ChunkedEncodingError"):
            client.publish_best_config_sync(
                {"function_ref": "f"}, environment="staging"
            )
    assert len(sent) == 1


def test_backend_fetch_2xx_body_reset_may_be_retried() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client

    sent, wire = _wire(
        [
            _streamed(200, [b'{"data": '], fail=_chunked()),
            _streamed(200, [b'{"data": {}}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        try:
            client.fetch_best_config_sync("answerer", environment="staging")
        except Exception:  # identity verification of the empty answer is not under test
            pass
    assert len(sent) == 2


def _post_example_chunk(responses: list[requests.Response]) -> tuple[Any, Any]:
    from tests.unit.cloud.test_content_less_head_protection import _client

    sent, wire = _wire(responses)
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _client()
        client.max_retries = 3
        accepted = client._post_example_feature_chunk(
            requests,
            "run-1",
            "text",
            [{"example_id": "e1"}],
            "https://api.test/api/v1/runs/run-1/features",
            {"Authorization": "Bearer t"},
        )
    return sent, accepted


def test_example_upload_400_mid_body_is_retried_then_rejected() -> None:
    sent, accepted = _post_example_chunk(
        [
            _streamed(400, [b'{"error": '], fail=_timeout()),
            _streamed(400, [b'{"error": "bad"}']),
        ]
    )
    assert accepted is False
    assert len(sent) == 2


def test_example_upload_2xx_response_is_closed() -> None:
    from tests.unit.cloud.test_content_less_head_protection import _client

    closed: list[bool] = []
    fake = SimpleNamespace(
        status_code=200,
        headers={},
        close=lambda: closed.append(True),
    )
    fake_requests = SimpleNamespace(
        post=lambda *a, **k: fake, exceptions=requests.exceptions
    )
    client = _client()
    with patch("traigent.cloud.backend_client.observe_requests_response"):
        accepted = client._post_example_feature_chunk(
            fake_requests,
            "run-1",
            "text",
            [{"example_id": "e1"}],
            "https://api.test/api/v1/runs/run-1/features",
            {"Authorization": "Bearer t"},
        )
    assert accepted is True
    assert closed  # the connection is released, not left to the garbage collector


def test_api_key_validation_200_mid_body_timeout_is_a_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    from traigent.cloud import auth

    cloud_client = importlib.import_module("traigent.cloud.client")
    monkeypatch.setattr(auth, "preflight_requests", lambda *a, **k: None)
    monkeypatch.setattr(cloud_client, "cloud_backend_egress_disabled", lambda *a: False)
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: _streamed(200, [b'{"valid": '], fail=_timeout()),
    )
    handler = object.__new__(auth.AuthManager)
    handler.no_egress = False
    result = handler._validate_api_key_with_backend_sync("https://api.test/k", {}, {})
    assert result is not None and not result.startswith("backend returned non-JSON")


def _hybrid_request(body: bytes) -> Any:
    import httpx

    from traigent.hybrid.http_transport import HTTPTransport

    async def run() -> Any:
        transport = HTTPTransport("http://svc.test")
        transport._client = httpx.AsyncClient(
            base_url="http://svc.test",
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    content=body,
                    headers={"content-type": "application/json"},
                )
            ),
            event_hooks=br.capped_httpx_event_hooks(),
        )
        try:
            return await transport._request("GET", "/traigent/v1/health")
        finally:
            await transport._client.aclose()

    return asyncio.run(run())


def test_hybrid_transport_json_depth_limit() -> None:
    from traigent.hybrid.transport import TransportError

    assert _hybrid_request(_nested(100)) is not None
    with pytest.raises(TransportError, match="nested too deeply"):
        _hybrid_request(_nested(101))


# ----------------------------- stream=True bodies are read at the seam, in the guard


class _CountingRaw(_Raw):
    """A raw stream that records how many chunks the client pulled."""

    def __init__(self, chunks: list[bytes], fail: Exception | None = None) -> None:
        super().__init__(chunks, fail)
        self.pulled = 0

    def stream(self, amt: int = 1, decode_content: bool = True) -> Any:
        for chunk in self._chunks:
            self.pulled += 1
            yield chunk
        if self._fail is not None:
            raise self._fail


def _protected_client() -> Any:
    from tests.unit.cloud.test_content_less_head_protection import _client

    return _client()


def _publish_protected(client: Any) -> Any:
    return client._publish_best_config_protected_sync(
        {"function_ref": "f"},
        environment="staging",
        if_match=None,
        agent_ref="agentref_" + "ab" * 16,
        expected_head_generation=1,
    )


@pytest.mark.parametrize("status", [200, 409])
@pytest.mark.parametrize(
    "fail", [_timeout, lambda: urllib3.exceptions.ProtocolError("r")]
)
def test_protected_publish_mid_body_failure_is_fixed_text_transport_failure(
    status: int, fail: Any
) -> None:
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire([_streamed(status, [b'{"data": '], fail=fail())])
    with wire, patch("socket.getaddrinfo", return_value=_PUBLIC_ADDRINFO):
        client = _protected_client()
        with pytest.raises(CloudServiceError) as raised:
            _publish_protected(client)
    assert str(raised.value) == "Best-config publish transport failed"
    assert raised.value.__cause__ is None
    # Detached: no cause and no context, so the transport exception text (URL,
    # headers) cannot be reached through the chain.
    assert raised.value.__context__ is None
    assert raised.value.__suppress_context__ is True
    assert len(sent) == 1  # never re-sent


def test_protected_publish_clean_answers_still_parse() -> None:
    sent, wire = _wire([_streamed(200, [b'{"data": {"generation": 3}}'])])
    with wire, patch("socket.getaddrinfo", return_value=_PUBLIC_ADDRINFO):
        out = _publish_protected(_protected_client())
    assert out == {"generation": 3}
    assert len(sent) == 1


def test_token_refs_mid_body_failure_is_fixed_text_transport_failure() -> None:
    from traigent.cloud.client import CloudServiceError

    body = {
        "schema_version": 1,
        "agent_ref": _AGENT_REF,
        "operation_key": "0" * 32,
        "items": [{"kind": "knob"}],
    }
    sent, wire = _wire([_streamed(200, [b'{"refs": '], fail=_timeout())])
    with wire, patch("socket.getaddrinfo", return_value=_PUBLIC_ADDRINFO):
        client = _protected_client()
        with pytest.raises(CloudServiceError) as raised:
            client.issue_token_refs_with_retry_after_sync(body)
    assert "Token-refs issuance transport failed" in str(raised.value)
    assert "timed out" not in str(raised.value)
    assert raised.value.__cause__ is None
    assert len(sent) == 1


def test_protected_publish_oversize_200_is_a_fixed_text_failure() -> None:
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire([_streamed(200, [BIG])])
    with wire, patch("socket.getaddrinfo", return_value=_PUBLIC_ADDRINFO):
        with pytest.raises(CloudServiceError) as raised:
            _publish_protected(_protected_client())
    assert str(raised.value) == "Best-config publish failed (ResponseTooLargeError)"
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    assert len(sent) == 1


def test_token_refs_oversize_200_is_a_fixed_text_failure() -> None:
    from traigent.cloud.client import CloudServiceError

    body = {
        "schema_version": 1,
        "agent_ref": _AGENT_REF,
        "operation_key": "0" * 32,
        "items": [{"kind": "knob"}],
    }
    sent, wire = _wire([_streamed(200, [BIG])])
    with wire, patch("socket.getaddrinfo", return_value=_PUBLIC_ADDRINFO):
        with pytest.raises(CloudServiceError) as raised:
            _protected_client().issue_token_refs_with_retry_after_sync(body)
    assert str(raised.value) == "Token-refs issuance failed (ResponseTooLargeError)"
    assert raised.value.__cause__ is None
    assert len(sent) == 1


def test_by_ref_head_oversize_200_is_a_fixed_text_failure_not_retried() -> None:
    # The fixed-text error of _protected_request is re-wrapped by the retry helper
    # for this GET, so the operation text is the by-ref head's own, as it is for
    # every by-ref transport failure.
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire([_streamed(200, [BIG]), _streamed(200, [_head_body(7)])])
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _protected_client()
        client.max_retries = 2
        with pytest.raises(CloudServiceError) as raised:
            client.fetch_agent_head_generation_by_ref_sync(
                _AGENT_REF, environment="staging"
            )
    assert str(raised.value) == "Agent-head fetch failed (CloudServiceError)"
    assert raised.value.__cause__ is None
    assert len(sent) == 1


def test_protected_publish_oversize_409_stays_a_closed_refusal() -> None:
    # An oversize ERROR body is kept truncated, never refused as too large: the
    # status decides, so the answer is the closed (unrecognized) refusal.
    from traigent.core.best_config_runtime import CloudBestConfigHeadRefusedError

    sent, wire = _wire([_streamed(409, [BIG])])
    with wire, patch("socket.getaddrinfo", return_value=_PUBLIC_ADDRINFO):
        with pytest.raises(CloudBestConfigHeadRefusedError):
            _publish_protected(_protected_client())
    assert len(sent) == 1


def test_by_ref_head_mid_body_failure_is_a_fixed_text_failure_not_retried() -> None:
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [
            _streamed(200, [b'{"agent_id": '], fail=_timeout()),
            _streamed(200, [_head_body(7)]),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _protected_client()
        client.max_retries = 2
        with pytest.raises(
            CloudServiceError, match="Agent-head fetch failed"
        ) as raised:
            client.fetch_agent_head_generation_by_ref_sync(
                _AGENT_REF, environment="staging"
            )
    assert raised.value.__cause__ is None
    assert len(sent) == 1  # develop: the strict-session read failed inside the call


def test_purpose_key_grant_body_is_read_in_the_call() -> None:
    from traigent.cloud.backend_client import PurposeKeyGrantFetchError

    sent, wire = _wire([_streamed(200, [b'{"keys": '], fail=_timeout())])
    with wire, patch("socket.getaddrinfo", return_value=_PUBLIC_ADDRINFO):
        with pytest.raises(requests.exceptions.ConnectionError):
            _protected_client().fetch_content_identity_grant_sync()
    assert len(sent) == 1
    sent, wire = _wire([_streamed(403, [b'{"error_code": "forbidden"}'])])
    with wire, patch("socket.getaddrinfo", return_value=_PUBLIC_ADDRINFO):
        with pytest.raises(PurposeKeyGrantFetchError) as refused:
            _protected_client().fetch_content_identity_grant_sync()
    assert refused.value.status_code == 403


@pytest.mark.parametrize("status", [503, 500])
def test_publish_5xx_chunked_body_is_sent_once(status: int) -> None:
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [
            _streamed(status, [b'{"error": '], fail=_chunked()),
            _streamed(200, [b'{"data": {}}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _protected_client()
        client.max_retries = 3
        with pytest.raises(CloudServiceError, match="ChunkedEncodingError"):
            client.publish_best_config_sync(
                {"function_ref": "f"}, environment="staging"
            )
    assert len(sent) == 1  # develop: a POST whose body reset was never replayed


def test_example_upload_5xx_chunked_body_is_sent_once() -> None:
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [_streamed(503, [b'{"e": '], fail=_chunked()), _streamed(200, [b"{}"])]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _protected_client()
        client.max_retries = 3
        with pytest.raises(CloudServiceError, match="ChunkedEncodingError"):
            client._post_example_feature_chunk(
                requests,
                "run-1",
                "text",
                [{"example_id": "e1"}],
                "https://api.test/api/v1/runs/run-1/features",
                {"Authorization": "Bearer t"},
            )
    assert len(sent) == 1


def test_example_upload_2xx_body_reset_is_not_resent() -> None:
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [_streamed(200, [b'{"ok": '], fail=_chunked()), _streamed(200, [b"{}"])]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _protected_client()
        client.max_retries = 3
        with pytest.raises(CloudServiceError, match="ChunkedEncodingError"):
            client._post_example_feature_chunk(
                requests,
                "run-1",
                "text",
                [{"example_id": "e1"}],
                "https://api.test/api/v1/runs/run-1/features",
                {"Authorization": "Bearer t"},
            )
    assert len(sent) == 1


@pytest.mark.parametrize("call", ["fetch", "head"])
def test_get_4xx_chunked_body_is_not_retried(call: str) -> None:
    from traigent.cloud.client import CloudServiceError

    sent, wire = _wire(
        [
            _streamed(400, [b'{"error": '], fail=_chunked()),
            _streamed(400, [b'{"error": "bad"}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _protected_client()
        client.max_retries = 3
        with pytest.raises(CloudServiceError):
            if call == "fetch":
                client.fetch_best_config_sync("answerer", environment="staging")
            else:
                client.fetch_agent_head_generation_sync(
                    "agent-1", environment="staging"
                )
    assert len(sent) == 1  # develop: a reset error body was never retried


@pytest.mark.parametrize("call", ["fetch", "head"])
def test_get_503_chunked_body_is_retried(call: str) -> None:
    # Documented, intentional: a transient status on an idempotent GET is retried
    # even when its body resets (unlike a non-transient 4xx, which is not).
    sent, wire = _wire(
        [
            _streamed(503, [b'{"error": '], fail=_chunked()),
            _streamed(200, [b'{"data": {}}']),
        ]
    )
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _protected_client()
        client.max_retries = 3
        try:
            if call == "fetch":
                client.fetch_best_config_sync("answerer", environment="staging")
            else:
                client.fetch_agent_head_generation_sync(
                    "agent-1", environment="staging"
                )
        except Exception:  # identity verification of the empty answer is not under test
            pass
    assert len(sent) == 2


def test_oversize_4xx_body_is_a_status_error_with_a_bounded_read() -> None:
    from traigent.cloud.client import CloudServiceError

    raw = _CountingRaw([b"x" * CAP] * 64)
    response = _streamed(400, [])
    response.raw = raw
    sent, wire = _wire([response])
    with wire, patch("traigent.utils.retry.time.sleep"):
        client = _protected_client()
        client.max_retries = 3
        with pytest.raises(CloudServiceError, match="rejected: HTTP 400"):
            client.fetch_best_config_sync("answerer", environment="staging")
    assert len(sent) == 1
    assert raw.pulled <= 2  # stopped at the diagnostic limit, not the whole body
    assert len(response.content) == CAP  # kept, cut exactly at the limit


def test_buffer_streamed_body_keeps_an_oversize_error_body_truncated() -> None:
    from traigent.cloud.backend_client import _buffer_streamed_body

    error = _streamed(500, [b"y" * CAP] * 8)
    _buffer_streamed_body(error, "op")  # no ResponseTooLargeError for an error body
    assert error.content == b"y" * CAP
    ok = _streamed(200, [b"y" * CAP] * 8)
    with pytest.raises(br.ResponseTooLargeError):
        _buffer_streamed_body(ok, "op")
