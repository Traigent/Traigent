"""HTTP server for TraigentService.

Provides an ASGI application that exposes Traigent hybrid API endpoints.
Can run with uvicorn or hypercorn.
"""

# Traceability: HYBRID-MODE-OPTIMIZATION CLIENT-WRAPPER-SDK

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import accumulate
from operator import sub
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qs

from traigent.utils.logging import get_logger
from traigent.wrapper.errors import (
    BadRequestError,
    HybridAPIError,
    RequestTimeoutError,
    ServiceUnavailableError,
)
from traigent.wrapper.request_validation import (
    MAX_TIMEOUT_MS,
    is_valid_request_id,
    validate_evaluate_request,
    validate_execute_request,
    validate_session_id,
)

if TYPE_CHECKING:
    from traigent.wrapper.service import TraigentService

logger = get_logger(__name__)


# API endpoint paths
CAPABILITIES_PATH = "/traigent/v1/capabilities"
CONFIG_SPACE_PATH = "/traigent/v1/config-space"
EXECUTE_PATH = "/traigent/v1/execute"
EVALUATE_PATH = "/traigent/v1/evaluate"
HEALTH_PATH = "/traigent/v1/health"
KEEP_ALIVE_PATH = "/traigent/v1/keep-alive"

#: Default cap on a request body, in bytes (10 MiB). Larger bodies get a 413
#: before they are fully buffered.
DEFAULT_MAX_BODY_BYTES = 10 * 1024 * 1024
#: Default per-app buffered-bytes budget, as a multiple of the body cap.
BUFFER_BUDGET_FACTOR = 8
#: Default cap on JSON container nesting depth. Deeper bodies get a 400.
DEFAULT_MAX_JSON_DEPTH = 64
#: Default deadline, in seconds, for receiving a whole request body. A slower
#: body gets a 408 and gives its buffered bytes back.
DEFAULT_BODY_READ_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class RequestLimits:
    """Request-size limits enforced before a body is parsed."""

    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    max_json_depth: int = DEFAULT_MAX_JSON_DEPTH
    #: Cap on request bytes held across all in-flight requests of one app;
    #: None means ``BUFFER_BUDGET_FACTOR`` times ``max_body_bytes``.
    max_buffered_bytes: int | None = None
    #: Deadline for receiving the whole body (not an idle timeout, so a client
    #: that trickles bytes cannot extend it).
    body_read_timeout_s: float = DEFAULT_BODY_READ_TIMEOUT_S

    def __post_init__(self) -> None:
        timeout = self.body_read_timeout_s
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, int | float)
            or not 0 < timeout < float("inf")
        ):
            raise ValueError("body_read_timeout_s must be a positive number")
        names = ["max_body_bytes", "max_json_depth"]
        if self.max_buffered_bytes is not None:
            names.append("max_buffered_bytes")
        for name in names:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"{name} must be a positive integer"
                )  # no-echo-ok: own limit field name only
        if (
            self.max_buffered_bytes is not None
            and self.max_buffered_bytes < self.max_body_bytes
        ):
            raise ValueError("max_buffered_bytes must be at least max_body_bytes")

    @property
    def buffer_budget_bytes(self) -> int:
        """The effective per-app buffered-bytes budget."""
        if self.max_buffered_bytes is not None:
            return self.max_buffered_bytes
        return BUFFER_BUDGET_FACTOR * self.max_body_bytes


class _LimitedReceive:
    """ASGI ``receive`` wrapper that carries the request limits.

    Handlers only see ``receive``; this lets ``_parse_request`` find the limits
    (and the declared Content-Length) without changing every handler signature.
    """

    def __init__(
        self,
        receive: Callable,
        limits: RequestLimits,
        declared_length: int | None,
        budget: _BufferBudget | None = None,
    ) -> None:
        self._receive = receive
        self.limits = limits
        self.declared_length = declared_length
        self.budget = budget or _BufferBudget(limits.buffer_budget_bytes)
        # Held from the first body chunk until the response has been sent.
        self.reservation = _BodyReservation(self.budget)

    async def __call__(self) -> Any:
        return await self._receive()


def _declared_content_length(scope: dict[str, Any]) -> int | None:
    """Return the Content-Length header as an int, or None if absent/garbled."""
    for header_name, header_value in scope.get("headers", []):
        if header_name.lower() == b"content-length":
            try:
                value = int(header_value)
            except ValueError:
                return None
            return value if value >= 0 else None
    return None


class ClientDisconnectedError(Exception):
    """The client went away before the whole body arrived; nothing to answer."""


class _BufferBudget:
    """Count of request bytes held by the in-flight requests of one app.

    Each ``create_app`` call owns one, so apps with different limits in one
    process do not charge each other. A thread lock (not an asyncio one)
    guards it, so it stays correct if several event loops or threads serve
    requests, and when a parse worker releases bytes from its own thread.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._lock = threading.Lock()
        self.used = 0
        self.epoch = 0
        _ALL_BUDGETS.add(self)

    def try_reserve(self, nbytes: int) -> bool:
        with self._lock:
            if self.used + nbytes > self.limit:
                return False
            self.used += nbytes
            return True

    def release(self, nbytes: int, epoch: int) -> None:
        with self._lock:
            # Bytes reserved before a fork were counted by the parent only.
            if epoch == self.epoch:
                self.used -= nbytes

    def _reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        self.used = 0
        self.epoch += 1


_ALL_BUDGETS: weakref.WeakSet[_BufferBudget] = weakref.WeakSet()
# Bodies up to this size are not charged to the budget, so small control
# requests (keep-alive, health-sized bodies) still get through while large
# uploads hold the budget. Their number is bounded by connections, not bytes.
_BUDGET_FREE_BYTES = 64 * 1024


class _BodyReservation:
    """Bytes one request holds against its app's budget.

    A body is charged once it exceeds ``_BUDGET_FREE_BYTES`` (the whole body
    at that point, then each chunk). The charge stays for the life of the
    request: the parsed request is weighted by the size of the body it came
    from and held until the response is sent, so the budget bounds the wire
    bytes of concurrently held requests (not their parsed size, and not bodies
    under the exemption). ``release`` (called in a ``finally``) returns
    it, but a parse still running on a worker thread pins it: the bytes come
    back from that worker's done-callback, not from a cancelled await.
    """

    def __init__(self, budget: _BufferBudget) -> None:
        self._budget = budget
        self._epoch = budget.epoch
        self._lock = threading.Lock()
        self._pins = 0
        self._released = False
        self.total = 0
        self.held = 0

    def add(self, nbytes: int) -> None:
        self.total += nbytes
        wanted = self.total if self.total > _BUDGET_FREE_BYTES else 0
        with self._lock:
            delta = wanted - self.held
            if delta <= 0:
                return
            if not self._budget.try_reserve(delta):
                raise ServiceUnavailableError(  # no-echo-ok: module constant fixed text
                    _BUFFER_BUSY_MESSAGE,
                    retry_after=1,
                    error_code="TOO_MANY_BUFFERED_BYTES",
                )
            self.held = wanted

    def pin(self) -> None:
        with self._lock:
            self._pins += 1

    def unpin(self, _future: Any = None) -> None:
        with self._lock:
            self._pins -= 1
            self._give_back()

    def release(self) -> None:
        with self._lock:
            self._released = True
            self._give_back()

    def _give_back(self) -> None:
        if self._released and self._pins == 0 and self.held:
            held, self.held = self.held, 0
            self._budget.release(held, self._epoch)


_BUFFER_BUSY_MESSAGE = "Server is busy buffering other requests; retry shortly"


def _body_too_large(max_bytes: int) -> HybridAPIError:
    return HybridAPIError(
        "Request body too large",
        status_code=413,
        error_code="PAYLOAD_TOO_LARGE",
        details={"max_body_bytes": max_bytes},
    )


# One whole JSON string, or an unterminated one running to the end of the text.
# Possessive (Python 3.11+), so it never backtracks. The unterminated branch
# consumes the whole tail in one match and keeps its opening quote (group 1), so
# a failed string never makes the engine retry from each escaped quote after it
# (that retry was quadratic). A lone trailing backslash is part of the tail.
_JSON_STRING_RE = re.compile(
    r'"(?:[^"\\]++|\\.)*+"|(")(?:[^"\\]++|\\.)*+\\?\Z', re.DOTALL
)
# Keep only container delimiters (+1 open, -1 close) and, as 2, any quote that
# survived string removal (an unterminated string).
_DEPTH_STEP = bytearray(range(256))
_DEPTH_STEP[ord("[")] = _DEPTH_STEP[ord("{")] = 1
_DEPTH_STEP[ord("]")] = _DEPTH_STEP[ord("}")] = 255  # -1 as a signed byte
_DEPTH_STEP[ord('"')] = 2
_DEPTH_STEP_TABLE = bytes(_DEPTH_STEP)
_DEPTH_DELETE = bytes(
    b for b in range(256) if b not in (1, 2, 255) and chr(b) not in '[]{}"'
)
_DEPTH_CHUNK = 1 << 16
_JSON_TOO_DEEP = "JSON nesting too deep"
_INLINE_PARSE_BYTES = 64 * 1024
# json.loads holds the GIL, so unbounded off-loop parses would multiply peak
# memory (and starve other worker-thread users) without relieving the loop.
# One process-wide pool bounds large parses at two at a time; it stores no
# event loop, and a cancelled queued parse never starts.
_MAX_CONCURRENT_LARGE_PARSES = 2
# Bodies up to this size use the default thread path and never queue behind
# large ones; only bodies above it go through the bounded pool.
_BOUNDED_PARSE_BYTES = 1024 * 1024
_large_parse_executor: ThreadPoolExecutor | None = None
_large_parse_executor_lock = threading.Lock()
# Medium bodies (above the inline size, up to _BOUNDED_PARSE_BYTES) get their
# own pool, sized like asyncio's default executor, so their parse is a plain
# future whose done-callback can give the request's budget back.
_medium_parse_executor: ThreadPoolExecutor | None = None


def _large_parse_pool() -> ThreadPoolExecutor:
    """Return the lazily created process-wide large-body parse pool."""
    global _large_parse_executor
    with _large_parse_executor_lock:
        if _large_parse_executor is None:
            _large_parse_executor = ThreadPoolExecutor(
                max_workers=_MAX_CONCURRENT_LARGE_PARSES,
                thread_name_prefix="traigent-large-parse",
            )
        return _large_parse_executor


def _medium_parse_pool() -> ThreadPoolExecutor:
    """Return the lazily created process-wide medium-body parse pool."""
    global _medium_parse_executor
    with _large_parse_executor_lock:
        if _medium_parse_executor is None:
            _medium_parse_executor = ThreadPoolExecutor(
                max_workers=min(32, (os.cpu_count() or 1) + 4),
                thread_name_prefix="traigent-medium-parse",
            )
        return _medium_parse_executor


def _reset_large_parse_pool_after_fork() -> None:
    """Drop the inherited pool in a forked child.

    Worker threads do not survive ``fork``, so an inherited executor would
    queue every large parse in the child onto dead workers and hang. The lock
    is recreated too: another thread may have held it at fork time.
    """
    global _large_parse_executor, _large_parse_executor_lock
    global _medium_parse_executor
    _large_parse_executor = None
    _medium_parse_executor = None
    _large_parse_executor_lock = threading.Lock()
    for budget in list(_ALL_BUDGETS):
        budget._reset_after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_large_parse_pool_after_fork)


def _too_deep(max_depth: int) -> BadRequestError:
    return BadRequestError(
        _JSON_TOO_DEEP,
        error_code="INVALID_JSON",
        details={"max_json_depth": max_depth},
    )


def _strip_json_strings(text: str) -> str:
    """Remove whole JSON strings and everything after an unterminated one.

    The escape-aware path leaves the unterminated string's opening quote in
    place (the caller truncates there); the escape-free path drops the tail.
    """
    if "\\" not in text:
        # Without escapes the quotes pair up, so the even-indexed pieces are
        # exactly the text outside strings. With an odd quote count the last
        # piece follows an unterminated string and is dropped by the stride.
        return "".join(text.split('"')[0::2])
    return _JSON_STRING_RE.sub(r"\1", text)


def _check_json_depth(text: str, max_depth: int) -> None:
    """Reject JSON text nested deeper than ``max_depth`` before parsing it.

    Linear and C-speed: whole strings are removed by a non-backtracking
    pattern, everything but the delimiters is deleted, and the depth walk runs
    over prefix sums. An unterminated string ends the scan (the parser rejects
    it anyway), so no input makes any position be rescanned. A closer at depth
    zero is ignored (depth never goes below zero).
    """
    # Fast path: fewer openers than the limit cannot nest too deeply.
    if text.count("[") + text.count("{") <= max_depth:
        return
    steps = (
        _strip_json_strings(text)
        .encode("utf-8", "surrogatepass")
        .translate(_DEPTH_STEP_TABLE, _DEPTH_DELETE)
    )
    unterminated = steps.find(b"\x02")
    if unterminated >= 0:
        steps = steps[:unterminated]
    depth = 0
    view = memoryview(steps)
    for start in range(0, len(steps), _DEPTH_CHUNK):
        prefix = list(accumulate(view[start : start + _DEPTH_CHUNK].cast("b")))
        if min(prefix) >= -depth:
            # No closer reaches below zero in this chunk: depth is exact.
            peak = depth + max(prefix)
            depth += prefix[-1]
        else:
            # depth_i = prefix_i + max(depth, -running_min_i)
            floor = list(accumulate(prefix, min))
            peak = max(depth + max(prefix), max(map(sub, prefix, floor)))
            depth = prefix[-1] + max(depth, -floor[-1])
        if peak > max_depth:
            raise _too_deep(max_depth)  # no-echo-ok: depth limit only


class _RequestValueError(ValueError):
    """A ValueError raised by this module with a fixed, client-safe message."""


def _make_error_response(
    code: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build contract-compliant error payload."""
    error: dict[str, Any] = {"code": code, "message": message}
    if details:
        error["details"] = details
    return {"error": error}


def _extract_trace_headers(scope: dict[str, Any]) -> dict[str, str]:
    """Extract W3C trace headers for optional trace propagation."""
    headers: dict[str, str] = {}
    for header_name, header_value in scope.get("headers", []):
        name = header_name.decode("latin-1").lower()
        if name in {"traceparent", "tracestate"}:
            headers[name] = header_value.decode("latin-1")
    return headers


def _parse_query(scope: dict[str, Any]) -> dict[str, str]:
    """Return the first value of each non-empty query parameter."""
    raw = scope.get("query_string") or b""
    parsed = parse_qs(raw.decode("latin-1"), keep_blank_values=False)
    return {name: values[0] for name, values in parsed.items() if values}


def _response_headers_with_request_id(
    headers: dict[str, str],
    request_id: Any | None,
) -> dict[str, str]:
    """Attach correlation header when request_id is available."""
    merged = dict(headers)
    if request_id is not None:
        merged["x-traigent-request-id"] = str(request_id)
    return merged


def _get_timeout_ms(
    request: dict[str, Any],
    *,
    default_ms: int | None,
) -> int | None:
    """Parse timeout_ms field with contract-compliant validation."""
    if "timeout_ms" not in request:
        return default_ms

    timeout_ms = request.get("timeout_ms")
    if timeout_ms is None:
        return default_ms

    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int):
        raise _RequestValueError("timeout_ms must be an integer")

    if timeout_ms < 1000:
        raise _RequestValueError("timeout_ms must be >= 1000")

    if timeout_ms > MAX_TIMEOUT_MS:
        raise _RequestValueError("timeout_ms must be <= 600000")

    return int(timeout_ms)


def _decode_and_load(body: bytes, max_json_depth: int) -> Any:
    """Decode a body as UTF-8 JSON, enforcing the nesting limit."""
    try:
        text = body.decode(
            "utf-8-sig"
        )  # strict; tolerates a BOM: scan and parser see the same text
    except UnicodeDecodeError:
        raise BadRequestError(
            "Request body must be UTF-8 encoded JSON", error_code="INVALID_JSON"
        ) from None
    _check_json_depth(text, max_json_depth)
    try:
        return json.loads(text)
    except RecursionError:
        # Defence in depth if the depth pre-scan was bypassed.
        raise _too_deep(max_json_depth) from None  # no-echo-ok: depth limit only


_BODY_TIMEOUT_MESSAGE = "Timed out waiting for the request body"


async def _parse_request(receive: Callable) -> dict[str, Any]:
    """Read and decode a JSON request body."""
    limits: RequestLimits = getattr(receive, "limits", None) or RequestLimits()
    declared: int | None = getattr(receive, "declared_length", None)
    if declared is not None and declared > limits.max_body_bytes:
        raise _body_too_large(limits.max_body_bytes)  # no-echo-ok: byte limit only
    # The reservation lives for the whole request (the server releases it after
    # the response is sent). A bare receive callable has none: own a local one.
    reservation: _BodyReservation | None = getattr(receive, "reservation", None)
    owned = reservation is None
    if reservation is None:
        reservation = _BodyReservation(_BufferBudget(limits.buffer_budget_bytes))
    try:
        try:
            async with asyncio.timeout(limits.body_read_timeout_s) as deadline:
                body = await read_body(
                    receive, max_bytes=limits.max_body_bytes, reservation=reservation
                )
        except TimeoutError:
            if not deadline.expired():
                raise
            raise RequestTimeoutError(
                _BODY_TIMEOUT_MESSAGE
            ) from None  # no-echo-ok: module constant fixed text
        return await _parse_body(body, limits, reservation)
    finally:
        if owned:
            reservation.release()


async def _parse_body(
    body: bytes, limits: RequestLimits, reservation: _BodyReservation
) -> dict[str, Any]:
    if not body:
        return {}
    # Decode, depth scan and parse are linear but pure CPU. Bodies above the
    # inline size run off the loop; those above _BOUNDED_PARSE_BYTES go through
    # a pool of _MAX_CONCURRENT_LARGE_PARSES workers.
    if len(body) <= _INLINE_PARSE_BYTES:
        parsed = _decode_and_load(body, limits.max_json_depth)
    else:
        pool = (
            _large_parse_pool()
            if len(body) > _BOUNDED_PARSE_BYTES
            else _medium_parse_pool()
        )
        # A worker keeps the body alive until it finishes, even if this await
        # is cancelled, so the pin is dropped by the future's done-callback.
        reservation.pin()
        try:
            future = pool.submit(_decode_and_load, body, limits.max_json_depth)
        except BaseException:
            reservation.unpin()
            raise
        future.add_done_callback(reservation.unpin)
        parsed = await asyncio.wrap_future(future)
    if not isinstance(parsed, dict):
        raise _RequestValueError("Request body must be a JSON object")
    return parsed


async def _run_with_timeout(
    operation: Any,
    timeout_ms: int | None,
    endpoint: str,
) -> dict[str, Any]:
    """Await an operation with optional contract-compliant timeout handling."""
    result: Any
    if timeout_ms is None:
        result = await operation
    else:
        try:
            result = await asyncio.wait_for(operation, timeout=timeout_ms / 1000.0)
        except TimeoutError as exc:
            raise RequestTimeoutError(
                f"Request timed out after {timeout_ms}ms",
                details={"endpoint": endpoint, "timeout_ms": timeout_ms},
            ) from exc

    if not isinstance(result, dict):
        raise _RequestValueError("Wrapper service handler must return a JSON object")
    return result


async def _send_with_request_id(
    send: Callable,
    response: dict[str, Any],
    trace_headers: dict[str, str],
    request_id: Any | None,
) -> None:
    """Send a JSON response with request correlation headers when present."""
    response_headers = _response_headers_with_request_id(trace_headers, request_id)
    await send_json_response(send, 200, response, headers=response_headers)


async def _handle_keep_alive(
    service: TraigentService,
    request: dict[str, Any],
    send: Callable,
    trace_headers: dict[str, str],
) -> None:
    """Handle keep-alive requests for wrapper sessions."""
    session_id = request.get("session_id", "")
    validate_session_id(session_id)
    if service.handle_keep_alive(session_id):
        await send_json_response(
            send,
            200,
            {"status": "alive", "session_id": session_id},
            headers=trace_headers,
        )
        return

    await send_json_response(
        send,
        404,
        _make_error_response("SESSION_NOT_FOUND", "Session not found"),
        headers=trace_headers,
    )


async def _route_capabilities(
    service: TraigentService,
    receive: Callable,
    send: Callable,
    trace_headers: dict[str, str],
    request_box: list[dict[str, Any] | None],
    query: dict[str, str],
) -> None:
    capabilities = service.get_capabilities()
    limits: RequestLimits = getattr(receive, "limits", None) or RequestLimits()
    # Report the cap this server enforces, not the service's "unknown".
    if isinstance(capabilities, dict) and "max_payload_bytes" in capabilities:
        capabilities = {
            **capabilities,
            "max_payload_bytes": limits.max_body_bytes,
        }
    await send_json_response(send, 200, capabilities, headers=trace_headers)


async def _route_config_space(
    service: TraigentService,
    receive: Callable,
    send: Callable,
    trace_headers: dict[str, str],
    request_box: list[dict[str, Any] | None],
    query: dict[str, str],
) -> None:
    requested = query.get("tunable_id")
    config_space = (
        service.get_config_space()
        if requested is None
        else service.get_config_space(requested)
    )
    await send_json_response(send, 200, config_space, headers=trace_headers)


async def _route_execute(
    service: TraigentService,
    receive: Callable,
    send: Callable,
    trace_headers: dict[str, str],
    request_box: list[dict[str, Any] | None],
    query: dict[str, str],
) -> None:
    request = await _parse_request(receive)
    _validate_or_reject(request, request_box, validate_execute_request)
    response = await _run_with_timeout(
        service.handle_execute(request),
        _get_timeout_ms(request, default_ms=30000),
        EXECUTE_PATH,
    )
    await _send_with_request_id(
        send, response, trace_headers, response.get("request_id")
    )


def _validate_or_reject(
    request: dict[str, Any],
    request_box: list[dict[str, Any] | None],
    validator: Callable[[dict[str, Any]], None],
) -> None:
    """Run request-schema validation; never echo an invalid request_id."""
    request_box[0] = request if is_valid_request_id(request.get("request_id")) else None
    validator(request)


async def _route_evaluate(
    service: TraigentService,
    receive: Callable,
    send: Callable,
    trace_headers: dict[str, str],
    request_box: list[dict[str, Any] | None],
    query: dict[str, str],
) -> None:
    request = await _parse_request(receive)
    _validate_or_reject(request, request_box, validate_evaluate_request)
    response = await _run_with_timeout(
        service.handle_evaluate(request),
        _get_timeout_ms(request, default_ms=None),
        EVALUATE_PATH,
    )
    await _send_with_request_id(
        send, response, trace_headers, response.get("request_id")
    )


async def _route_health(
    service: TraigentService,
    receive: Callable,
    send: Callable,
    trace_headers: dict[str, str],
    request_box: list[dict[str, Any] | None],
    query: dict[str, str],
) -> None:
    await send_json_response(send, 200, service.get_health(), headers=trace_headers)


async def _route_keep_alive(
    service: TraigentService,
    receive: Callable,
    send: Callable,
    trace_headers: dict[str, str],
    request_box: list[dict[str, Any] | None],
    query: dict[str, str],
) -> None:
    request = await _parse_request(receive)
    request_box[0] = request if is_valid_request_id(request.get("request_id")) else None
    await _handle_keep_alive(service, request, send, trace_headers)


# (method, path) -> handler. Matched by equality, in order.
_ROUTES: tuple[tuple[str, str, Callable[..., Any]], ...] = (
    ("GET", CAPABILITIES_PATH, _route_capabilities),
    ("GET", CONFIG_SPACE_PATH, _route_config_space),
    ("POST", EXECUTE_PATH, _route_execute),
    ("POST", EVALUATE_PATH, _route_evaluate),
    ("GET", HEALTH_PATH, _route_health),
    ("POST", KEEP_ALIVE_PATH, _route_keep_alive),
)


async def _dispatch(
    service: TraigentService,
    path: str,
    method: str,
    receive: Callable,
    send: Callable,
    trace_headers: dict[str, str],
    request_box: list[dict[str, Any] | None],
    query: dict[str, str],
) -> None:
    for route_method, route_path, handler in _ROUTES:
        if path == route_path and method == route_method:
            await handler(service, receive, send, trace_headers, request_box, query)
            return

    await send_json_response(
        send,
        404,
        _make_error_response("NOT_FOUND", f"Not found: {method} {path}"),
        headers=trace_headers,
    )


def _error_headers(
    trace_headers: dict[str, str], request: dict[str, Any] | None
) -> dict[str, str]:
    return _response_headers_with_request_id(
        trace_headers,
        request.get("request_id") if request else None,
    )


async def _send_hybrid_error(
    send: Callable,
    e: HybridAPIError,
    trace_headers: dict[str, str],
    request: dict[str, Any] | None,
) -> None:
    logger.warning(
        "Hybrid API handler returned explicit error: status=%s code=%s message=%s",
        e.status_code,
        e.error_code,
        str(e),
    )
    error_headers = _error_headers(trace_headers, request)
    if e.headers:
        error_headers.update(e.headers)
    await send_json_response(
        send,
        e.status_code,
        _make_error_response(e.error_code, str(e), details=e.details),
        headers=error_headers,
    )


def create_app(
    service: TraigentService,
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    max_json_depth: int = DEFAULT_MAX_JSON_DEPTH,
    max_buffered_bytes: int | None = None,
    body_read_timeout_s: float = DEFAULT_BODY_READ_TIMEOUT_S,
) -> Callable[..., Any]:
    """Create ASGI application for TraigentService.

    Args:
        service: TraigentService instance to wrap.
        max_body_bytes: Largest accepted request body; larger gets 413.
        max_json_depth: Deepest accepted JSON nesting; deeper gets 400.
        max_buffered_bytes: Budget for request bytes held by this app's
            in-flight requests (None means 8 times ``max_body_bytes``); a
            request that would exceed it gets 503. Bodies of 64 KiB or less
            are not charged.
        body_read_timeout_s: Deadline for receiving a whole body; a slower
            one gets 408 and returns its bytes to the budget.

    Returns:
        ASGI application callable.
    """
    limits = RequestLimits(
        max_body_bytes, max_json_depth, max_buffered_bytes, body_read_timeout_s
    )
    budget = _BufferBudget(limits.buffer_budget_bytes)

    async def app(scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        """ASGI application entry point."""
        if scope["type"] != "http":
            return

        path = scope["path"]
        method = scope["method"]
        trace_headers = _extract_trace_headers(scope)
        # Holds the parsed request (once available) for error correlation.
        request_box: list[dict[str, Any] | None] = [None]
        query = _parse_query(scope)
        limited_receive = _LimitedReceive(
            receive, limits, _declared_content_length(scope), budget
        )

        # The request's budget reservation is returned once the response has
        # been sent (or the request failed), never earlier.
        try:
            try:
                await _dispatch(
                    service,
                    path,
                    method,
                    limited_receive,
                    send,
                    trace_headers,
                    request_box,
                    query,
                )

            except ClientDisconnectedError:
                logger.debug("Client disconnected before the request body ended")

            except HybridAPIError as e:
                await _send_hybrid_error(send, e, trace_headers, request_box[0])

            except json.JSONDecodeError as e:
                logger.exception(
                    f"Invalid JSON in request: {e}"
                )  # no-echo-ok: JSON parser phrase and position only
                await send_json_response(
                    send,
                    400,
                    _make_error_response("INVALID_JSON", f"Invalid JSON: {e}"),
                    headers=trace_headers,
                )

            except ValueError as e:
                logger.exception(
                    f"Request error: {e}"
                )  # no-echo-ok: the operator's own server log; the client gets fixed text
                # Only messages written in this module are client-safe; a
                # ValueError from a service handler may carry arbitrary text.
                message = (
                    str(e) if isinstance(e, _RequestValueError) else "Invalid request"
                )
                await send_json_response(
                    send,
                    400,
                    _make_error_response("INVALID_REQUEST", message),
                    headers=_error_headers(trace_headers, request_box[0]),
                )

            except Exception as e:
                logger.exception(
                    f"Internal error: {e}"
                )  # no-echo-ok: the operator's own server log; the client gets fixed text
                await send_json_response(
                    send,
                    500,
                    _make_error_response("INTERNAL_ERROR", "Internal server error"),
                    headers=_error_headers(trace_headers, request_box[0]),
                )
        finally:
            limited_receive.reservation.release()

    # Exposed so callers and tests can read the app's own budget.
    setattr(app, "buffer_budget", budget)  # noqa: B010
    return app


async def read_body(
    receive: Callable,
    max_bytes: int | None = None,
    reservation: _BodyReservation | None = None,
) -> bytes:
    """Read the request body from ASGI receive.

    Args:
        receive: ASGI receive callable.
        max_bytes: Stop and raise a 413 error as soon as the running total
            exceeds this many bytes, whatever Content-Length claimed. None
            disables the cap (library callers only; the server always sets it).
        reservation: Charges the body against the app's buffered-bytes
            budget once it exceeds 64 KiB and raises a 503 when it is exhausted. The caller releases it.

    Raises:
        ClientDisconnectedError: The client disconnected before the body ended.
    """
    buf = bytearray()
    more_body = True

    while more_body:
        message = await receive()
        if message.get("type") == "http.disconnect":
            raise ClientDisconnectedError("client disconnected mid-body")
        chunk = message.get("body", b"")
        if max_bytes is not None and len(buf) + len(chunk) > max_bytes:
            raise _body_too_large(max_bytes)  # no-echo-ok: byte limit only
        if reservation is not None:
            reservation.add(len(chunk))
        buf += chunk
        more_body = message.get("more_body", False)

    return bytes(buf)


async def send_json_response(
    send: Callable,
    status: int,
    data: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> None:
    """Send JSON response via ASGI send."""
    body = json.dumps(data).encode("utf-8")
    response_headers: list[list[bytes]] = [
        [b"content-type", b"application/json"],
        [b"content-length", str(len(body)).encode()],
    ]
    if headers:
        for name, value in headers.items():
            response_headers.append(
                [name.encode("latin-1").lower(), str(value).encode("latin-1")]
            )

    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": response_headers,
        }
    )

    await send(
        {
            "type": "http.response.body",
            "body": body,
        }
    )


def run_server(
    app: Callable,
    host: str = "0.0.0.0",  # nosec B104 - intentional for server binding
    port: int = 8080,
    server: Literal["uvicorn", "hypercorn"] = "uvicorn",
) -> None:
    """Run ASGI server.

    The default host ``0.0.0.0`` listens on all interfaces; bind ``127.0.0.1``
    or put an authenticating, body-limiting proxy in front.

    Args:
        app: ASGI application to run.
        host: Host to bind to.
        port: Port to listen on.
        server: Server implementation to use.

    Raises:
        ImportError: If requested server is not installed.
    """
    logger.info(f"Starting Traigent API server on {host}:{port}")

    if server == "uvicorn":
        try:
            import uvicorn

            uvicorn.run(app, host=host, port=port, log_level="info")
        except ImportError as e:
            raise ImportError(
                "uvicorn is required to run the server. "
                "Install with: pip install uvicorn"
            ) from e

    elif server == "hypercorn":
        try:
            import asyncio

            from hypercorn.asyncio import serve
            from hypercorn.config import Config

            config = Config()
            config.bind = [f"{host}:{port}"]
            asyncio.run(serve(app, config))
        except ImportError as e:
            raise ImportError(
                "hypercorn is required to run the server. "
                "Install with: pip install hypercorn"
            ) from e

    else:
        raise ValueError(f"Unknown server: {server}")
