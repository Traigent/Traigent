"""Bounded reads and depth-safe JSON parsing for responses from remote endpoints.

A configured endpoint (evaluation backend, hybrid evaluator service, MCP server)
controls how many bytes it sends and how deeply it nests JSON. These helpers cap
both so a hostile or broken endpoint cannot exhaust client memory or crash the
parser with an unbounded allocation or ``RecursionError``.

The cap defaults to 64 MiB and can be changed with ``TRAIGENT_MAX_RESPONSE_BYTES``.
An invalid override raises ``ConfigurationError`` instead of silently disabling it.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import os
import re
import zlib
from collections.abc import Iterator
from typing import Any

from traigent.utils.exceptions import ClientError, ConfigurationError

__all__ = [
    "DEFAULT_MAX_RESPONSE_BYTES",
    "FileTooLargeError",
    "ReadBudget",
    "MAX_RESPONSE_BYTES_ENV",
    "ACCEPT_ENCODING",
    "ResponseDepthError",
    "ResponseEncodingError",
    "ResponseTooLargeError",
    "capped_httpx_event_hooks",
    "closing_response",
    "capped_httpx_response_hook",
    "check_text_size",
    "loads_json_depth_safe",
    "loads_stored_json",
    "max_response_bytes",
    "read_aiohttp_bytes",
    "read_aiohttp_json",
    "read_httpx_body_capped",
    "read_httpx_body_capped_sync",
    "async_json_from_response",
    "async_text_from_response",
    "text_from_response",
    "buffer_requests_response",
    "prebuffer_requests_response",
    "json_from_response",
    "read_error_text_safely",
    "read_requests_bytes",
    "read_requests_json",
    "read_response_bytes",
    "read_response_text",
]

DEFAULT_MAX_RESPONSE_BYTES = 64 * 1024 * 1024
MAX_RESPONSE_BYTES_ENV = "TRAIGENT_MAX_RESPONSE_BYTES"

# The only encodings the bounded httpx reader decodes. Anything else (zstd, br,
# unknown or stacked encodings) is refused before the body is read, because those
# decoders have no output bound.
ACCEPT_ENCODING = "gzip, deflate"
_SUPPORTED_ENCODINGS = frozenset({"", "identity", "gzip", "x-gzip", "deflate"})


class ResponseTooLargeError(ClientError):
    """A remote response exceeded the configured size cap."""


class ResponseEncodingError(ClientError):
    """A remote response used a content encoding the client will not decode."""


class ResponseDepthError(ClientError, ValueError):
    """A remote JSON response nested too deeply to parse.

    Also a ``ValueError`` so the many ``except ValueError`` handlers that treat an
    unparseable body as "not JSON" (the same class ``json.JSONDecodeError``
    belongs to) keep working. The size error is deliberately *not* a
    ``ValueError``: an oversize body is a policy refusal, not a parse failure,
    and sites that tolerate it must say so.
    """


# Same pattern and ``match`` semantics as aiohttp's own JSON content-type check
# (applied to the whole lower-cased header, parameters included).
_JSON_MIMETYPE = re.compile(r"^application/(?:[\w.+-]+?\+)?json")


def _declared_length(value: Any) -> int | None:
    """A ``Content-Length`` as an int, or None when it is not plain ASCII digits.

    ``str.isdigit`` is true for characters such as superscript two that ``int``
    rejects, so a hostile header must not reach ``int`` on that test alone.
    """
    text = str(value).strip() if value is not None else ""
    if text.isascii() and text.isdigit():
        return int(text)
    return None


def _over_declared(response: Any, header: str, limit: int) -> bool:
    declared = _declared_length(response.headers.get(header))
    return declared is not None and declared > limit


def max_response_bytes() -> int:
    """Return the active response-size cap in bytes."""
    raw = os.environ.get(MAX_RESPONSE_BYTES_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_MAX_RESPONSE_BYTES
    try:
        value = int(raw.strip())
    except ValueError:
        value = 0
    if value <= 0:
        raise ConfigurationError(  # no-echo-ok: own env var name only
            f"{MAX_RESPONSE_BYTES_ENV} must be a positive integer number of bytes"
        )
    return value


def _too_large(limit: int) -> ResponseTooLargeError:
    return ResponseTooLargeError(
        f"Remote response exceeded the {limit}-byte limit "
        f"(set {MAX_RESPONSE_BYTES_ENV} to change it)",
        details={"max_bytes": limit},
    )


class FileTooLargeError(OSError):
    """A local file, or all files together, held more than may be read.

    An ``OSError``, so a caller treats it as it treats an unreadable file.
    """


class ReadBudget:
    """How many bytes may be read: from one file, and from all files together."""

    def __init__(self, per_file: int, total: int) -> None:
        self.per_file = per_file
        self.left = total

    def chunks(self, stream: Any, size: int = 0) -> Iterator[bytes]:
        """Yield ``stream`` in pieces; raise rather than pass either limit.

        ``size``, when known, refuses a large file before any of it is read.
        Never ends early: a caller that gets to the end has the whole stream.
        """
        if size > min(self.per_file, self.left):
            raise FileTooLargeError("file is larger than may be read")
        read = 0
        while chunk := stream.read(65536):
            read += len(chunk)
            self.left -= len(chunk)
            if read > self.per_file or self.left < 0:
                raise FileTooLargeError("file is larger than may be read")
            yield chunk


def read_response_bytes(
    response: Any, max_bytes: int | None = None, *, truncate: bool = False
) -> bytes:
    """Read a file-like (urllib) response, refusing more than ``max_bytes``.

    ``truncate=True`` is for error/diagnostic bodies read inside an ``except
    HTTPError`` handler: an oversize body is cut at the diagnostic limit instead
    of raising, so the HTTP status (e.g. a 401) still maps to its own error.
    """
    limit = _text_limit(max_bytes, truncate)
    data = response.read(limit + 1)
    if len(data) > limit:
        if truncate:
            return bytes(data[:limit])
        raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    return bytes(data)


def read_response_text(
    response: Any,
    max_bytes: int | None = None,
    *,
    errors: str = "strict",
    truncate: bool = False,
) -> str:
    """Bounded read of a urllib response, decoded as UTF-8 (see ``truncate`` above).

    With ``errors="strict"`` a body that is not valid UTF-8 raises
    ``ResponseEncodingError`` (no body bytes in the message), not a bare
    ``UnicodeDecodeError`` carrying the undecodable bytes.
    """
    data = read_response_bytes(response, max_bytes, truncate=truncate)
    try:
        return data.decode("utf-8", errors)
    except UnicodeDecodeError:
        raise ResponseEncodingError("Remote response body is not valid UTF-8") from None


def check_text_size(text: str | bytes, max_bytes: int | None = None) -> None:
    """Refuse an already-materialised text payload larger than the cap.

    Character count is a lower bound on UTF-8 bytes, so a payload is refused only
    when it is certainly over the cap.
    """
    limit = max_response_bytes() if max_bytes is None else max_bytes
    if len(text) > limit:
        raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    if isinstance(text, str) and len(text) * 4 > limit:
        # May still be over once encoded; count the real UTF-8 size.
        if len(text.encode("utf-8", "surrogatepass")) > limit:
            raise _too_large(limit)  # no-echo-ok: byte limit and env var name only


#: Deepest container nesting a remote JSON response may have (the top-level
#: container is level 1). Real API payloads are a handful of levels deep; the
#: bound keeps ``copy.deepcopy``, ``repr`` and DTO ``from_dict`` recursion safe.
MAX_JSON_DEPTH = 100


def _check_json_depth(value: Any) -> None:
    """Iteratively refuse a parsed value nested deeper than ``MAX_JSON_DEPTH``."""
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            children: Any = node.values()
        elif isinstance(node, list):
            children = node
        else:
            continue
        if depth > MAX_JSON_DEPTH:
            raise ResponseDepthError(
                "Remote JSON response is nested too deeply to parse"
            )
        stack.extend((child, depth + 1) for child in children)


def loads_json_depth_safe(text: str | bytes, **hooks: Any) -> Any:
    """``json.loads`` that reports pathological nesting as ``ResponseDepthError``.

    Nesting beyond ``MAX_JSON_DEPTH`` levels is refused even when ``json`` can
    parse it, so the parsed value is safe to ``deepcopy``, ``repr`` or hand to a
    recursive ``from_dict``.
    """
    try:
        value = json.loads(text, **hooks)
    except RecursionError:
        raise ResponseDepthError(
            "Remote JSON response is nested too deeply to parse"
        ) from None
    _check_json_depth(value)
    return value


def loads_stored_json(text: str | bytes) -> Any:
    """``json.loads`` for data this SDK stored: no depth limit of its own.

    What the parser cannot nest is a ``ValueError``, never a ``RecursionError``.
    """
    try:
        return json.loads(text)
    except RecursionError:
        raise ValueError("stored JSON is nested too deeply to parse") from None


def read_requests_bytes(response: Any, max_bytes: int | None = None) -> bytes:
    """Bounded read of the body of a ``requests`` response sent with ``stream=True``.

    ``requests`` decodes content-encoding while iterating, so the cap applies to
    decoded bytes. The response is closed.
    """
    limit = max_response_bytes() if max_bytes is None else max_bytes
    if _over_declared(response, "Content-Length", limit):
        response.close()
        raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    data = bytearray()
    try:
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data) > limit:
                raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    finally:
        response.close()
    return bytes(data)


def buffer_requests_response(response: Any, max_bytes: int | None = None) -> bytes:
    """Bounded read that leaves a ``requests`` response usable (``.content``/``.json()``).

    For callers that hand the response to code that reads it more than once.
    """
    if _requests_loaded(response) and isinstance(
        getattr(response, "_content", None), (bytes, bytearray)
    ):
        # Already preloaded (non-streaming adapters, fakes): bound what is held.
        limit = max_response_bytes() if max_bytes is None else max_bytes
        if len(response._content) > limit:
            response.close()
            raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
        return bytes(response._content)
    data = read_requests_bytes(response, max_bytes)
    response._content = data
    response._content_consumed = True
    return data


def prebuffer_requests_response(
    response: Any, max_bytes: int | None = None, *, truncate: bool = False
) -> None:
    """Read an unread streamed ``requests`` response through the cap, in place.

    For call sites that must see a mid-body timeout or truncation *inside* their
    own guarded or retried call, rather than on a later ``.json()``/``.text``
    read. A no-op for anything that is not a real, still-unread
    ``requests.Response`` (a loaded response, an adapter, a test double), whose
    later reads are already bounded by the other helpers.

    ``truncate=True`` is for error bodies: an oversize body is cut at the
    diagnostic limit and kept (so later reads see the same bytes) instead of
    raising ``ResponseTooLargeError``.
    """
    if _is_library_response(response, "requests", "Response") and not (
        _requests_loaded(response)
    ):
        if not truncate:
            buffer_requests_response(response, max_bytes)
            return
        limit = _text_limit(max_bytes, True)
        data = bytearray()
        try:
            for chunk in response.iter_content(65536):
                data.extend(chunk)
                if len(data) > limit:
                    del data[limit:]
                    break
        finally:
            response.close()
        response._content = bytes(data)
        response._content_consumed = True


def read_error_text_safely(response: Any, max_bytes: int | None = None) -> str:
    """Truncated diagnostic text of a streamed error body; never a transport error.

    The one place an error body is read *outside* the guarded, retried call (the
    status was already decided there). A body that fails mid-stream (reset,
    timeout, truncated chunking) yields ``""`` so the caller still reports the
    HTTP status, as it did when the library read the body inside the request.
    """
    import requests

    try:
        return text_from_response(response, max_bytes, truncate=True, default="")
    except (
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        requests.exceptions.ChunkedEncodingError,
        ConnectionError,
        TimeoutError,
    ):
        return ""


def read_requests_json(response: Any, max_bytes: int | None = None) -> Any:
    """Bounded, depth-safe ``response.json()`` for a ``requests`` response.

    The request must have been sent with ``stream=True`` so the body has not been
    read yet. A real ``requests.Response`` is buffered through the cap and parsed
    by its own ``.json()``, so charset detection and the exception types
    (``requests.exceptions.JSONDecodeError`` for malformed or non-UTF-8 bodies,
    which ``RequestException`` handlers already catch) are the library's.
    """
    import requests

    limit = max_response_bytes() if max_bytes is None else max_bytes
    if _is_library_response(response, "requests", "Response"):
        buffer_requests_response(response, limit)
        return _preloaded_json(response, limit)
    data = read_requests_bytes(response, limit)  # adapters / test doubles
    try:
        return loads_json_depth_safe(data)
    except json.JSONDecodeError as exc:
        raise requests.exceptions.JSONDecodeError(
            exc.msg, exc.doc, exc.pos
        ) from exc  # no-echo-ok: fixed JSON parser phrase, no body text
    except UnicodeDecodeError as exc:
        raise requests.exceptions.JSONDecodeError(
            "Response body is not valid UTF-8", "", 0
        ) from exc


def _cache_aiohttp_body(response: Any, data: bytearray) -> None:
    """Keep the bounded body on the response, as ``read()`` does, so a later
    ``text()``/``read()`` (e.g. after a content-type mismatch) still works."""
    try:
        response._body = bytes(data)
    except (
        AttributeError
    ):  # silent-ok: a response type that forbids it keeps the body consumed
        return


async def read_aiohttp_bytes(response: Any, max_bytes: int | None = None) -> bytes:
    """Bounded ``await response.read()`` for an aiohttp response (body stays cached)."""
    if getattr(response, "_body", None) is not None:
        limit = max_response_bytes() if max_bytes is None else max_bytes
        if len(response._body) > limit:
            raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
        return bytes(response._body)
    limit = max_response_bytes() if max_bytes is None else max_bytes
    data = bytearray()
    async for chunk in response.content.iter_chunked(65536):
        data.extend(chunk)
        if len(data) > limit:
            raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    _cache_aiohttp_body(response, data)
    return bytes(data)


async def read_aiohttp_json(
    response: Any, max_bytes: int | None = None, *, content_type: str | None = "json"
) -> Any:
    """Bounded, depth-safe ``await response.json()`` for an aiohttp response."""
    limit = max_response_bytes() if max_bytes is None else max_bytes
    if _over_declared(response, "Content-Length", limit):
        raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    data = bytearray()
    async for chunk in response.content.iter_chunked(65536):
        data.extend(chunk)
        if len(data) > limit:
            raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    _cache_aiohttp_body(response, data)
    # ``response.json()`` refuses a non-JSON Content-Type (``ContentTypeError``, an
    # aiohttp ``ClientError``) and maps an empty body to None; keep both.
    mimetype = str(response.headers.get("Content-Type", "")).lower()
    if content_type is not None and not _JSON_MIMETYPE.match(mimetype):
        import aiohttp

        raise aiohttp.ContentTypeError(  # no-echo-ok: fixed text; aiohttp itself adds the request URL
            response.request_info,
            response.history,
            status=response.status,
            message="Attempt to decode JSON with unexpected mimetype",
            headers=response.headers,
        )
    stripped = bytes(data).strip()
    if not stripped:
        return None
    # Decode with the response charset (UTF-8 for JSON), as ``response.json()`` does.
    try:
        encoding = response.get_encoding()
    except (AttributeError, RuntimeError, LookupError):
        encoding = "utf-8"
    return loads_json_depth_safe(stripped.decode(encoding))


def _encoding_error() -> ResponseEncodingError:
    return ResponseEncodingError(
        "Remote response used an unsupported Content-Encoding; "
        "only gzip and deflate are decoded",
    )


def _content_encoding(response: Any) -> str:
    raw = str(response.headers.get("content-encoding", "")).strip().lower()
    if "," in raw or raw not in _SUPPORTED_ENCODINGS:
        raise _encoding_error()
    return raw


class _BoundedDecoder:
    """Incremental gzip/deflate decoder whose output never passes ``limit`` bytes.

    gzip/deflate are decoded with a per-call output bound
    (``zlib.decompressobj.decompress(max_length)``) so a small compressed body
    cannot expand past the cap, even within one chunk. httpx's own decoders
    (including zstd and brotli) are never invoked.
    """

    def __init__(self, encoding: str, limit: int) -> None:
        self._encoding = encoding
        self._limit = limit
        self._raw_total = 0
        self._out_total = 0
        self._first = True
        self._decoder: Any = None
        if encoding in {"gzip", "x-gzip"}:
            self._decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif encoding == "deflate":
            self._decoder = zlib.decompressobj(zlib.MAX_WBITS)

    def feed(self, chunk: bytes) -> list[bytes]:
        self._raw_total += len(chunk)
        if self._raw_total > self._limit:
            raise _too_large(
                self._limit
            )  # no-echo-ok: byte limit and env var name only
        if self._decoder is None:
            return [chunk]
        outputs: list[bytes] = []
        pending = chunk
        while pending:
            try:
                out = self._decoder.decompress(
                    pending, self._limit - self._out_total + 1
                )
            except zlib.error as exc:
                if self._encoding == "deflate" and self._first:
                    # Some servers send raw deflate without the zlib header.
                    self._decoder = zlib.decompressobj(-zlib.MAX_WBITS)
                    self._first = False
                    continue
                raise ResponseEncodingError(
                    "Remote response body could not be decoded"
                ) from exc
            self._first = False
            self._out_total += len(out)
            if self._out_total > self._limit:
                raise _too_large(
                    self._limit
                )  # no-echo-ok: byte limit and env var name only
            if out:
                outputs.append(out)
            pending = self._decoder.unconsumed_tail
            if not out:
                break
        return outputs


def _already_read(response: Any, limit: int) -> bytes | None:
    import httpx

    try:
        content = response.content  # already read (e.g. in-memory transports)
    except httpx.ResponseNotRead:
        return None
    if len(content) > limit:
        raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    return bytes(content)


async def _decoded_chunks(response: Any, limit: int) -> Any:
    """Yield decoded body chunks of an unread httpx response, never past ``limit``.

    The encoding is checked before any byte is read.
    """
    encoding = _content_encoding(response)
    content = _already_read(response, limit)
    if content is not None:
        yield content
        return
    decoder = _BoundedDecoder(encoding, limit)
    async for chunk in response.aiter_raw():
        for out in decoder.feed(chunk):
            yield out


def read_httpx_body_capped_sync(response: Any, max_bytes: int | None = None) -> bytes:
    """Bounded read of an unread synchronous httpx response (``httpx.stream``)."""
    limit = max_response_bytes() if max_bytes is None else max_bytes
    if _over_declared(response, "content-length", limit):
        raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    encoding = _content_encoding(response)
    content = _already_read(response, limit)
    if content is not None:
        return content
    decoder = _BoundedDecoder(encoding, limit)
    parts: list[bytes] = []
    for chunk in response.iter_raw():
        parts.extend(decoder.feed(chunk))
    return b"".join(parts)


async def read_httpx_body_capped(response: Any, max_bytes: int | None = None) -> bytes:
    """Read an unread httpx response body, bounded on the wire and after decoding."""
    limit = max_response_bytes() if max_bytes is None else max_bytes
    if _over_declared(response, "content-length", limit):
        raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    return b"".join([c async for c in _decoded_chunks(response, limit)])


def capped_httpx_response_hook(max_bytes: int | None = None) -> Any:
    """httpx ``response`` event hook enforcing the cap on the body.

    Runs before the body is read. A declared ``Content-Length`` over the cap is
    refused at once, and unsupported Content-Encodings (zstd, br, stacked) are
    refused before reading. ``aiter_bytes`` is replaced with a bounded gzip/deflate
    decoder, so ``aread()``/``json()``/``text`` all go through the cap and httpx's
    unbounded decoders never run.
    """
    import httpx

    async def _hook(response: httpx.Response) -> None:
        limit = max_response_bytes() if max_bytes is None else max_bytes
        if _over_declared(response, "content-length", limit):
            await response.aclose()
            raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
        try:
            _content_encoding(response)
        except ResponseEncodingError:
            await response.aclose()
            raise

        # Tripwire: test_http_transport_caps_decoded_gzip_body fails if httpx stops
        # routing aread() through aiter_bytes(), which this override depends on.
        async def _bounded(chunk_size: int | None = None) -> Any:
            async for chunk in _decoded_chunks(response, limit):
                yield chunk

        response.aiter_bytes = _bounded

    return _hook


def capped_httpx_event_hooks(max_bytes: int | None = None) -> dict[str, list[Any]]:
    """``event_hooks`` for an ``httpx.AsyncClient`` that reads remote bodies.

    Bundles the response cap with a request hook that pins ``Accept-Encoding`` to
    gzip/deflate on every request, including ones that set the header themselves,
    so a client cannot forget the pin and let a server answer with an encoding the
    bounded decoder refuses (or, with ``zstandard`` installed, one httpx would
    advertise by default). Every client that installs the response cap must use
    this instead of ``capped_httpx_response_hook`` alone.
    """

    async def _pin_accept_encoding(request: Any) -> None:
        request.headers["Accept-Encoding"] = ACCEPT_ENCODING

    return {
        "request": [_pin_accept_encoding],
        "response": [capped_httpx_response_hook(max_bytes)],
    }


#: How much of an unread, already-decided response body is drained so its
#: connection can be reused; a larger remainder is dropped with the connection.
_DRAIN_BYTES = 64 * 1024


@contextlib.contextmanager
def closing_response(response: Any) -> Iterator[Any]:
    """Release a streamed response on every exit path (``with closing_response(r):``).

    A ``requests`` response sent with ``stream=True`` holds its connection until its
    body is read or it is closed, and a body that is closed unread discards the
    connection. A branch that decides on the status alone (a 2xx finalize, a 404,
    ``raise_for_status``) therefore drains at most ``_DRAIN_BYTES`` of the body
    (decoded, so a compressed body cannot expand past it) and closes the response;
    anything larger is dropped with its connection. Objects that are not
    ``requests`` responses (test doubles) only get ``close()``.
    """
    try:
        yield response
    finally:
        try:
            if _is_library_response(
                response, "requests", "Response"
            ) and not _requests_loaded(response):
                drained = 0
                for chunk in response.iter_content(8192):
                    drained += len(chunk)
                    if drained > _DRAIN_BYTES:
                        break
        except Exception:  # noqa: BLE001 - silent-ok: draining is best effort; close below
            pass
        close = getattr(response, "close", None)
        if callable(close):
            close()


def _is_library_response(response: Any, module: str, name: str) -> bool:
    """``isinstance(response, <module>.<name>)``, False when the library is absent
    or replaced by a test double that does not define the class."""
    try:
        cls = getattr(importlib.import_module(module), name, None)
    except ImportError:
        return False
    return isinstance(cls, type) and isinstance(response, cls)


def _requests_loaded(response: Any) -> bool:
    """True when a ``requests`` response already holds its body (``stream=False``
    requests, adapters and test doubles that set ``_content``)."""
    return bool(getattr(response, "_content_consumed", False)) or (
        getattr(response, "_content", False) is not False
    )


def _preloaded_json(response: Any, limit: int) -> Any:
    """``response.json()`` for a body the HTTP library already holds in memory.

    The bytes are already allocated (the library read them before we could cap
    the read), so only the parse is protected: oversize is refused before
    parsing and pathological nesting becomes ``ResponseDepthError``.
    """
    content = getattr(response, "content", None)
    if isinstance(content, (bytes, bytearray)) and len(content) > limit:
        raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    try:
        value = response.json()
    except RecursionError:
        raise ResponseDepthError(
            "Remote JSON response is nested too deeply to parse"
        ) from None
    # The library parser has no depth cap below the recursion limit: enforce ours.
    _check_json_depth(value)
    return value


def json_from_response(response: Any, max_bytes: int | None = None) -> Any:
    """Bounded, depth-safe ``response.json()`` for a synchronous HTTP response.

    Dispatches on the client library:

    * ``requests``: an unread (``stream=True``) body is read through the cap;
      one that is already loaded is size-checked and parsed depth-safely.
    * ``httpx``: an unread body is read through the bounded decoder; a loaded
      one is size-checked and parsed depth-safely.
    * anything else (test doubles, adapters) keeps its own ``.json()``.

    A body that ``requests`` or ``httpx`` loaded before this call was already
    allocated by the library; only streamed requests are capped on the wire.
    """
    limit = max_response_bytes() if max_bytes is None else max_bytes
    if _is_library_response(response, "requests", "Response"):
        if _requests_loaded(response):
            return _preloaded_json(response, limit)
        return read_requests_json(response, limit)
    if _is_library_response(response, "httpx", "Response"):
        if response.is_stream_consumed or response.is_closed:
            return _preloaded_json(response, limit)
        # A malformed body raises the original ``json.JSONDecodeError`` (a
        # ``ValueError``), as ``response.json()`` would.
        return loads_json_depth_safe(read_httpx_body_capped_sync(response, limit))
    return response.json()


async def _maybe_await(value: Any) -> Any:
    """Await ``value`` when it is awaitable (test doubles may return plain values)."""
    if inspect.isawaitable(value):
        return await value
    return value


def _aiohttp_ct(content_type: str | None) -> Any:
    # aiohttp's own default is the string "application/json"; None disables the check.
    return None if content_type is None else "application/json"


async def async_json_from_response(
    response: Any, max_bytes: int | None = None, *, content_type: str | None = "json"
) -> Any:
    """Bounded, depth-safe ``await response.json()`` for an aiohttp response.

    Non-aiohttp objects (test doubles) keep their own ``.json()``.
    """
    if _is_library_response(response, "aiohttp", "ClientResponse"):
        if getattr(response, "_body", None) is not None:
            # Body already read (e.g. ``await response.text()``): size-check, then
            # parse depth-safely.
            limit = max_response_bytes() if max_bytes is None else max_bytes
            if len(response._body) > limit:
                raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
            try:
                value = await response.json(content_type=_aiohttp_ct(content_type))
            except RecursionError:
                raise ResponseDepthError(
                    "Remote JSON response is nested too deeply to parse"
                ) from None
            _check_json_depth(value)
            return value
        return await read_aiohttp_json(response, max_bytes, content_type=content_type)
    if content_type is None:
        return await _maybe_await(response.json(content_type=None))
    return await _maybe_await(response.json())


#: Largest error/diagnostic body kept when a caller asks for ``truncate=True``.
_DIAGNOSTIC_TEXT_BYTES = 1024 * 1024


def _decode(data: bytes, encoding: str | None) -> str:
    try:
        return data.decode(encoding or "utf-8", "replace")
    except LookupError:
        return data.decode("utf-8", "replace")


def _text_limit(max_bytes: int | None, truncate: bool) -> int:
    limit = max_response_bytes() if max_bytes is None else max_bytes
    return min(limit, _DIAGNOSTIC_TEXT_BYTES) if truncate else limit


def text_from_response(
    response: Any,
    max_bytes: int | None = None,
    *,
    truncate: bool = False,
    default: str | None = None,
) -> str:
    """Bounded ``response.text`` for a synchronous ``requests`` response.

    ``truncate=True`` is for error/diagnostic bodies: an oversize body is cut at
    the diagnostic limit instead of raising (the HTTP status still reports the
    failure). Without it an oversize body raises ``ResponseTooLargeError``.
    Preloaded bodies and non-``requests`` objects fall back to ``.text``
    (``default`` is returned for an object that has none).
    """
    if not _is_library_response(response, "requests", "Response") or _requests_loaded(
        response
    ):
        if default is not None and not hasattr(response, "text"):
            return default
        return str(response.text)
    limit = _text_limit(max_bytes, truncate)
    data = bytearray()
    try:
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data) > limit:
                if truncate:
                    del data[limit:]
                    break
                raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    finally:
        response.close()
    body = bytes(data)
    if not truncate:
        # Cache like ``Response.text`` / ``.content`` so a second read of the same
        # response returns the same text instead of an empty, consumed stream.
        response._content = body
        response._content_consumed = True
    return _decode(body, response.encoding)


async def async_text_from_response(
    response: Any, max_bytes: int | None = None, *, truncate: bool = False
) -> str:
    """Bounded ``await response.text()`` for an aiohttp response (see above)."""
    if not _is_library_response(response, "aiohttp", "ClientResponse") or (
        getattr(response, "_body", None) is not None
    ):
        return str(await _maybe_await(response.text()))
    limit = _text_limit(max_bytes, truncate)
    data = bytearray()
    async for chunk in response.content.iter_chunked(65536):
        data.extend(chunk)
        if len(data) > limit:
            if truncate:
                del data[limit:]
                response.close()
                break
            raise _too_large(limit)  # no-echo-ok: byte limit and env var name only
    _cache_aiohttp_body(response, data)
    return _decode(bytes(data), response.charset)
