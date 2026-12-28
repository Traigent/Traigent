"""Request-size and nesting limits on the hybrid ASGI server."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

from traigent.wrapper.server import (
    EXECUTE_PATH,
    KEEP_ALIVE_PATH,
    create_app,
    read_body,
)

CHUNK = 64 * 1024
# Bodies above 64 KiB are charged to the buffered-bytes budget; smaller are not.
BIG = 100 * 1024


async def _drive(app, path, chunks, headers=()):
    """Run the app against a streamed body; return (status, json, bytes_consumed)."""
    messages = [
        {"type": "http.request", "body": c, "more_body": i < len(chunks) - 1}
        for i, c in enumerate(chunks)
    ]
    state = {"i": 0, "consumed": 0}
    sent: list[dict] = []

    async def receive():
        message = messages[state["i"]]
        state["i"] += 1
        state["consumed"] += len(message["body"])
        return message

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": path, "headers": list(headers)}
    await app(scope, receive, send)
    return sent[0]["status"], json.loads(sent[1]["body"]), state["consumed"]


def _service():
    service = MagicMock()
    service.handle_keep_alive.return_value = True
    return service


@pytest.mark.asyncio
async def test_oversized_stream_without_content_length_gets_413_early():
    app = create_app(_service(), max_body_bytes=1024 * 1024)
    chunks = [b"x" * CHUNK] * 1024  # 64 MiB
    status, body, consumed = await _drive(app, EXECUTE_PATH, chunks)
    assert status == 413
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert consumed <= 1024 * 1024 + CHUNK  # stopped reading, did not buffer all


@pytest.mark.asyncio
async def test_lying_content_length_is_still_capped():
    app = create_app(_service(), max_body_bytes=1024)
    headers = [(b"content-length", b"10")]
    status, _, consumed = await _drive(
        app, EXECUTE_PATH, [b"x" * 512] * 8, headers=headers
    )
    assert status == 413
    assert consumed <= 1024 + 512


@pytest.mark.asyncio
async def test_declared_oversize_content_length_rejected_without_reading():
    app = create_app(_service(), max_body_bytes=1024)
    headers = [(b"content-length", b"999999999")]
    status, _, consumed = await _drive(app, EXECUTE_PATH, [b"{}"], headers=headers)
    assert status == 413
    assert consumed == 0


@pytest.mark.asyncio
async def test_default_limit_rejects_huge_body():
    app = create_app(_service())
    status, _, consumed = await _drive(app, EXECUTE_PATH, [b"x" * CHUNK] * 1024)
    assert status == 413
    assert consumed < 11 * 1024 * 1024


@pytest.mark.asyncio
async def test_body_at_exact_limit_is_not_a_413():
    body = json.dumps({"session_id": "s"}).encode()
    app = create_app(_service(), max_body_bytes=len(body))
    # Streamed with no Content-Length, and also with one equal to the cap:
    # a body exactly at the limit is accepted both ways.
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [body])
    assert status == 200, payload
    headers = [(b"content-length", str(len(body)).encode())]
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [body], headers=headers)
    assert status == 200, payload


@pytest.mark.asyncio
async def test_deeply_nested_body_gets_400_not_500_and_no_leak():
    app = create_app(_service())
    body = b"[" * 100000 + b"]" * 100000
    status, payload, _ = await _drive(app, EXECUTE_PATH, [body])
    assert status == 400
    assert payload["error"]["code"] == "INVALID_JSON"
    assert "recursion" not in json.dumps(payload).lower()


@pytest.mark.asyncio
async def test_nesting_limit_is_configurable_and_exact():
    # depth 3, but 5 openers (> limit) so the comparison itself is exercised
    ok = b'{"session_id":"s","a":{"a":{"a":1}},"b":[],"c":[]}'
    bad = b'{"a":' * 4 + b"1" + b"}" * 4  # depth 4
    app = create_app(_service(), max_json_depth=3)
    status_ok, payload_ok, _ = await _drive(app, KEEP_ALIVE_PATH, [ok])
    assert status_ok == 200, payload_ok  # depth-3 body parsed
    status_bad, payload_bad, _ = await _drive(app, KEEP_ALIVE_PATH, [bad])
    assert status_bad == 400
    assert payload_bad["error"]["code"] == "INVALID_JSON"


@pytest.mark.asyncio
async def test_brackets_inside_strings_do_not_count_as_nesting():
    body = json.dumps(
        {"session_id": "s", "note": "[" * 500 + '\\"' + "{" * 500}
    ).encode()
    app = create_app(_service(), max_json_depth=4)
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [body])
    assert status == 200, payload


@pytest.mark.asyncio
async def test_internal_error_does_not_echo_exception_text():
    service = _service()
    service.handle_keep_alive.side_effect = RuntimeError("secret-internal-detail")
    app = create_app(service)
    body = json.dumps({"session_id": "s"}).encode()
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [body])
    assert status == 500
    assert "secret-internal-detail" not in json.dumps(payload)


@pytest.mark.asyncio
async def test_read_body_cap_applies_when_called_directly():
    receive = AsyncMock(side_effect=[{"body": b"x" * 10, "more_body": True}] * 5)
    with pytest.raises(Exception) as excinfo:
        await read_body(receive, max_bytes=25)
    assert getattr(excinfo.value, "status_code", None) == 413


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_body_bytes": 0},
        {"max_json_depth": -1},
        {"body_read_timeout_s": 0},
        {"body_read_timeout_s": -1.5},
        {"body_read_timeout_s": True},
        {"body_read_timeout_s": float("inf")},
        {"body_read_timeout_s": float("nan")},
        {"body_read_timeout_s": "5"},
    ],
)
def test_invalid_limits_fail_closed(kwargs):
    from traigent.wrapper.server import RequestLimits

    with pytest.raises(ValueError):
        RequestLimits(**kwargs)
    with pytest.raises(ValueError):
        create_app(_service(), **kwargs)


# A backtracking scan is a C regex that holds the GIL, so neither pytest-timeout
# nor SIGALRM can interrupt it in-process. Run the real request path in a child
# process and fail on its hard timeout instead.
_CHILD = """
import asyncio, json, sys
from unittest.mock import MagicMock
from traigent.wrapper.server import EXECUTE_PATH, create_app

body = {body}
service = MagicMock()
app = create_app(service)
sent = []
async def receive():
    return {{"type": "http.request", "body": body, "more_body": False}}
async def send(m):
    sent.append(m)
scope = {{"type": "http", "method": "POST", "path": EXECUTE_PATH, "headers": []}}
asyncio.run(app(scope, receive, send))
payload = json.loads(sent[1]["body"])
assert sent[0]["status"] == 400, sent
assert payload["error"]["code"] in {{"INVALID_JSON", "INVALID_REQUEST"}}, payload
"""


# Hard backstop for a scan that never returns; deliberately far above any
# load-induced slowdown of the child's interpreter start-up and imports.
_HARD_TIMEOUT_S = 120

_RATIO_CHILD = """
import asyncio, json, time
from unittest.mock import MagicMock
from traigent.wrapper.server import EXECUTE_PATH, create_app

app = create_app(MagicMock())
bodies = [
    b'[]' * 70 + b'"' + (b'a' * 40 + b'\\\\"') * reps + {suffix}
    for reps in ({small}, {large})
]

async def once(body):
    sent = []
    async def receive():
        return {{"type": "http.request", "body": body, "more_body": False}}
    async def send(m):
        sent.append(m)
    scope = {{"type": "http", "method": "POST", "path": EXECUTE_PATH, "headers": []}}
    started = time.perf_counter()
    await app(scope, receive, send)
    elapsed = time.perf_counter() - started
    payload = json.loads(sent[1]["body"])
    assert sent[0]["status"] == 400, sent
    assert payload["error"]["code"] in {{"INVALID_JSON", "INVALID_REQUEST"}}, payload
    return elapsed

async def main():
    # Interleave small and large so a load spike hits both, not just one.
    best = [float("inf")] * len(bodies)
    for _ in range(3):
        for i, b in enumerate(bodies):
            best[i] = min(best[i], await once(b))
    return best

print(json.dumps(asyncio.run(main())))
"""


def _assert_linear_in_child(body_expr: str) -> None:
    code = _CHILD.format(body=body_expr)
    try:
        subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            timeout=_HARD_TIMEOUT_S,
            capture_output=True,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"JSON depth scan is not linear (child exceeded {_HARD_TIMEOUT_S} s)"
        )
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or b"").decode(errors="replace")
        pytest.fail(f"child failed (exit {exc.returncode}):\n{stderr}")


# The second body ends in a lone backslash: the unterminated branch must also
# consume that tail in one match, or the retry from each escaped quote returns.
@pytest.mark.parametrize("suffix", ["b''", "b'\\\\'"])
def test_adversarial_string_escapes_are_linear_time(suffix):
    # Many openers (defeats the fast path), then an unterminated string made of
    # long plain runs separated by escapes. A scanner with a nested quantifier
    # backtracks exponentially and never finishes; the possessive scan is linear.
    # Both bodies exceed _INLINE_PARSE_BYTES so the threaded path is exercised.
    #
    # Load-robust: no absolute ceiling is asserted. The child times the same
    # request on a small and an 8x larger body (best of 3 each, same process and
    # moment, so machine load cancels out) and the parent bounds the ratio well
    # below the 64x a quadratic scan costs. Exponential backtracking never
    # returns, so only that case relies on the generous hard timeout.
    from traigent.wrapper.server import _INLINE_PARSE_BYTES

    small_reps, scale = 2500, 8
    code = _RATIO_CHILD.format(
        small=small_reps, large=small_reps * scale, suffix=suffix
    )
    code += f"assert min(len(b) for b in bodies) > {_INLINE_PARSE_BYTES}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            timeout=_HARD_TIMEOUT_S,
            capture_output=True,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"JSON depth scan did not finish (child exceeded {_HARD_TIMEOUT_S} s)"
        )
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or b"").decode(errors="replace")
        pytest.fail(f"child failed (exit {exc.returncode}):\n{stderr}")
    small_s, large_s = json.loads(proc.stdout.decode().strip().splitlines()[-1])
    # Linear is ~8x; quadratic is ~64x. 20x leaves room for noise either way.
    assert large_s < 20 * max(small_s, 1e-3), (
        f"{scale}x larger body took {large_s / max(small_s, 1e-3):.1f}x as long "
        f"(small {small_s:.4f} s, large {large_s:.4f} s)"
    )


@pytest.mark.parametrize("tail", [40, 4000])
def test_unterminated_string_after_openers_is_linear_time(tail):
    # An opener-heavy prefix defeats the fast path; the lone quote then starts an
    # unterminated string. A backtracking string pattern is exponential here.
    _assert_linear_in_child(f"b'[]' * 70 + b'\"' + b'a' * {tail}")


@pytest.mark.asyncio
async def test_read_body_memory_is_bounded_for_one_byte_chunks():
    import tracemalloc

    cap = 1024 * 1024
    chunks = iter([{"body": b"x", "more_body": True}] * cap + [{"body": b""}])

    async def receive():
        return next(chunks)

    tracemalloc.start()
    try:
        body = await read_body(receive, max_bytes=cap)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(body) == cap
    # A list of 1-byte chunks costs tens of bytes per body byte.
    assert peak < 4 * cap, f"peak {peak} bytes for a {cap}-byte body"


@pytest.mark.asyncio
async def test_large_body_decode_and_parse_run_on_a_worker_thread(monkeypatch):
    import asyncio
    import threading
    import time

    from traigent.wrapper import server as server_mod

    real_loads = json.loads
    threads: list[threading.Thread] = []

    def slow_loads(text, *args, **kwargs):
        if isinstance(text, str) and text.startswith('{"session_id"'):
            threads.append(threading.current_thread())  # request, not response
        if len(text) > 1000:
            time.sleep(0.5)  # releases the GIL, unlike a real C parse
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(server_mod.json, "loads", slow_loads)
    pad = "a" * (server_mod._INLINE_PARSE_BYTES + 10)
    body = json.dumps({"session_id": "s", "pad": pad}).encode()
    app = create_app(_service())

    gaps: list[float] = []
    stop = False

    async def ticker():
        last = time.perf_counter()
        while not stop:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    task = asyncio.create_task(ticker())
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [body])
    stop = True
    await task
    assert status == 200, payload
    assert threads and all(t is not threading.main_thread() for t in threads)
    assert max(gaps) < 0.25, f"event loop stalled {max(gaps):.3f}s"


@pytest.mark.asyncio
async def test_small_body_is_parsed_inline(monkeypatch):
    import threading

    from traigent.wrapper import server as server_mod

    real_loads = json.loads
    threads: list[threading.Thread] = []

    def spy(text, *args, **kwargs):
        if isinstance(text, str) and text.startswith('{"session_id"'):
            threads.append(threading.current_thread())  # request, not response
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(server_mod.json, "loads", spy)
    status, payload, _ = await _drive(
        create_app(_service()), KEEP_ALIVE_PATH, [b'{"session_id": "s"}']
    )
    assert status == 200, payload
    assert threads == [threading.main_thread()]


@pytest.mark.asyncio
async def test_recursion_error_with_huge_depth_limit_maps_to_400():
    # The depth scan is bypassed with a huge limit; the parser's RecursionError
    # must still map to a clean 400, not a 500.
    app = create_app(_service(), max_json_depth=10**9)
    body = b"[" * 200000 + b"]" * 200000
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [body])
    assert status == 400, payload
    assert payload["error"]["code"] == "INVALID_JSON"
    assert "recursion" not in json.dumps(payload).lower()


@pytest.mark.asyncio
async def test_large_body_with_many_brackets_is_scanned_correctly():
    inner = json.dumps({"a": [[{"b": i}] for i in range(20000)]})
    body = f'{{"session_id": "s", "x": {inner}}}'.encode()
    app = create_app(_service(), max_body_bytes=len(body) + 1)
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [body])
    assert status == 200, payload


@pytest.mark.asyncio
async def test_utf16_body_is_rejected_with_400():
    body = json.dumps({"session_id": "s"}).encode("utf-16")
    app = create_app(_service())
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [body])
    assert status == 400
    assert payload["error"]["code"] == "INVALID_JSON"


@pytest.mark.asyncio
async def test_non_utf8_bytes_are_rejected_with_400():
    app = create_app(_service())
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [b'{"session_id": "\xff"}'])
    assert status == 400
    assert payload["error"]["code"] == "INVALID_JSON"


@pytest.mark.asyncio
async def test_service_value_error_text_is_not_echoed():
    service = _service()
    service.handle_keep_alive.side_effect = ValueError("secret-internal-detail")
    app = create_app(service)
    body = json.dumps({"session_id": "s"}).encode()
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [body])
    assert status == 400
    assert "secret-internal-detail" not in json.dumps(payload)


_REQ_ID = "550e8400-e29b-41d4-a716-446655440000"


def _real_service():
    from traigent.wrapper.service import TraigentService

    svc = TraigentService(tunable_id="svc-1", max_batch_size=2)

    @svc.execute
    def _execute(*_args):
        return {"outputs": []}

    @svc.evaluate
    def _evaluate(a, b):
        return {"results": []}

    return svc


async def _post_service(path, payload):
    app = create_app(_real_service())
    status, body, _ = await _drive(app, path, [json.dumps(payload).encode()])
    return status, body


@pytest.mark.asyncio
async def test_execute_tunable_id_mismatch_message_reaches_client():
    status, body = await _post_service(
        EXECUTE_PATH,
        {
            "request_id": _REQ_ID,
            "tunable_id": "other",
            "config": {},
            "examples": [{"example_id": "e1"}],
        },
    )
    assert status == 400
    assert body["error"]["code"] == "INVALID_REQUEST"
    assert body["error"]["message"] == (
        "tunable_id mismatch: the request's tunable_id does not match this service"
    )
    assert "other" not in body["error"]["message"]  # caller input not echoed


@pytest.mark.asyncio
async def test_execute_batch_too_large_message_reaches_client():
    status, body = await _post_service(
        EXECUTE_PATH,
        {
            "request_id": _REQ_ID,
            "tunable_id": "svc-1",
            "config": {},
            "examples": [{"example_id": f"e{i}"} for i in range(3)],
        },
    )
    assert status == 400
    assert body["error"]["code"] == "INVALID_REQUEST"
    assert body["error"]["message"] == "Batch size 3 exceeds max_batch_size 2"


@pytest.mark.asyncio
async def test_evaluate_tunable_id_mismatch_message_reaches_client():
    status, body = await _post_service(
        "/traigent/v1/evaluate",
        {
            "request_id": _REQ_ID,
            "tunable_id": "other",
            "evaluations": [],
        },
    )
    assert status == 400
    assert body["error"]["code"] == "INVALID_REQUEST"
    assert body["error"]["message"].startswith("tunable_id mismatch")
    assert "svc-1" not in body["error"]["message"]


@pytest.mark.asyncio
async def test_utf8_bom_body_is_accepted():
    body = b"\xef\xbb\xbf" + json.dumps({"session_id": "s"}).encode()
    app = create_app(_service())
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [body])
    assert status == 200, payload


def test_service_run_passes_limits_to_create_app(monkeypatch):
    from traigent.wrapper import server as server_mod
    from traigent.wrapper.service import TraigentService

    captured = {}

    def fake_create_app(service, **kwargs):
        captured["kwargs"] = kwargs
        return "app"

    monkeypatch.setattr(server_mod, "create_app", fake_create_app)
    monkeypatch.setattr(server_mod, "run_server", lambda *a, **k: None)
    svc = TraigentService()
    svc.run(
        max_body_bytes=123,
        max_json_depth=7,
        max_buffered_bytes=999,
        body_read_timeout_s=2.5,
    )
    assert captured["kwargs"] == {
        "max_body_bytes": 123,
        "max_json_depth": 7,
        "max_buffered_bytes": 999,
        "body_read_timeout_s": 2.5,
    }
    svc.run()
    assert captured["kwargs"] == {}  # defaults come from create_app


def _counting_decoder(monkeypatch, server_mod, hold=0.2):
    import threading
    import time

    real = server_mod._decode_and_load
    lock = threading.Lock()
    state = {"active": 0, "peak": 0, "started": 0}

    def counting(body, depth):
        with lock:
            state["active"] += 1
            state["started"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            time.sleep(hold)
            return real(body, depth)
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(server_mod, "_decode_and_load", counting)
    return state


def _big_body(server_mod, extra=10):
    pad = "a" * (server_mod._BOUNDED_PARSE_BYTES + extra)
    return json.dumps({"session_id": "s", "pad": pad}).encode()


@pytest.mark.asyncio
async def test_large_body_parses_are_limited_to_two_at_a_time(monkeypatch):
    import asyncio

    from traigent.wrapper import server as server_mod

    state = _counting_decoder(monkeypatch, server_mod)
    body = _big_body(server_mod)
    app = create_app(_service())

    results = await asyncio.gather(
        *(_drive(app, KEEP_ALIVE_PATH, [body]) for _ in range(6))
    )
    assert all(status == 200 for status, _, _ in results)
    assert state["peak"] == 2, state


@pytest.mark.asyncio
async def test_cancelled_large_parses_do_not_raise_concurrency(monkeypatch):
    import asyncio

    from traigent.wrapper import server as server_mod

    state = _counting_decoder(monkeypatch, server_mod, hold=0.3)
    body = _big_body(server_mod)

    class Recv:
        limits = None
        declared_length = None

        async def __call__(self):
            return {"body": body, "more_body": False}

    async def req():
        return await server_mod._parse_request(Recv())

    first = [asyncio.create_task(req()) for _ in range(2)]
    queued = [asyncio.create_task(req()) for _ in range(6)]
    await asyncio.sleep(0.1)
    for t in first + queued:
        t.cancel()
    later = [asyncio.create_task(req()) for _ in range(4)]
    await asyncio.gather(*later, return_exceptions=True)
    await asyncio.sleep(0.4)
    assert state["peak"] <= 2, state
    # Cancelled queued futures never started: 2 running + at most 2 later ones.
    assert state["started"] <= 4 + 2, state


def test_no_event_loop_is_retained_by_contended_parses():
    import asyncio
    import gc
    import time
    import weakref

    from traigent.wrapper import server as server_mod

    body = _big_body(server_mod)

    class Recv:
        limits = None
        declared_length = None

        async def __call__(self):
            return {"body": body, "more_body": False}

    async def contend():
        await asyncio.gather(*(server_mod._parse_request(Recv()) for _ in range(4)))

    refs = []
    for _ in range(3):
        loop = asyncio.new_event_loop()
        loop.run_until_complete(contend())
        refs.append(weakref.ref(loop))
        loop.close()
        del loop
    # A pool thread may still hold its finished work item for a moment, so give
    # the references time to go; a retained loop is still there at the deadline.
    deadline = time.monotonic() + 5
    gc.collect()
    while any(r() is not None for r in refs) and time.monotonic() < deadline:
        time.sleep(0.05)
        gc.collect()
    assert [r() for r in refs] == [None, None, None]


@pytest.mark.asyncio
async def test_parse_routing_thresholds(monkeypatch):
    import threading

    from traigent.wrapper import server as server_mod

    seen: dict[str, str | None] = {}

    def spy(body, depth):
        seen["thread"] = threading.current_thread().name
        return {}

    monkeypatch.setattr(server_mod, "_decode_and_load", spy)

    class Recv:
        limits = None
        declared_length = None

        def __init__(self, n):
            self.n = n

        async def __call__(self):
            return {"body": b"x" * self.n, "more_body": False}

    async def run(n):
        seen.clear()
        await server_mod._parse_request(Recv(n))
        return seen["thread"]

    main = threading.current_thread().name
    assert await run(server_mod._INLINE_PARSE_BYTES) == main
    medium = await run(server_mod._INLINE_PARSE_BYTES + 1)
    assert medium != main and not medium.startswith("traigent-large-parse")
    assert not (await run(server_mod._BOUNDED_PARSE_BYTES)).startswith(
        "traigent-large-parse"
    )
    assert (await run(server_mod._BOUNDED_PARSE_BYTES + 1)).startswith(
        "traigent-large-parse"
    )


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_large_parse_works_in_forked_child_after_pool_use() -> None:
    """A child forked after the pool was used must not inherit dead workers."""
    script = """
import asyncio, json, os, sys
from traigent.wrapper import server as s
body = json.dumps({"pad": "a" * (s._BOUNDED_PARSE_BYTES + 10)}).encode()
class R:
    limits = None
    declared_length = None
    async def __call__(self):
        return {"body": body, "more_body": False}
async def one():
    return len(await s._parse_request(R()))
print("parent", asyncio.run(one()), flush=True)
pid = os.fork()
if pid == 0:
    async def child():
        try:
            print("child ok", await asyncio.wait_for(one(), timeout=5), flush=True)
        except asyncio.TimeoutError:
            print("child HUNG", flush=True)
    asyncio.run(child())
    os._exit(0)
os.waitpid(pid, 0)
"""
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "child ok" in result.stdout, result.stdout + result.stderr


# ---------------------------------------------------------------------------
# Scan equivalence and cost
# ---------------------------------------------------------------------------


def _reference_check_json_depth(text: str, max_depth: int) -> bool:
    """The previous token-by-token scan, kept as the oracle.

    Returns True when the text is rejected as nested too deeply.
    """
    import re

    scan = re.compile(r'"(?:[^"\\]++|\\.)*+"|["\[\]{}]', re.DOTALL)
    if text.count("[") + text.count("{") <= max_depth:
        return False
    depth = 0
    for match in scan.finditer(text):
        token = match.group()
        char = token[0]
        if char == '"':
            if len(token) == 1:
                return False
        elif char in "[{":
            depth += 1
            if depth > max_depth:
                return True
        else:
            depth = max(0, depth - 1)
    return False


def _rejects(text: str, max_depth: int) -> bool:
    from traigent.wrapper.errors import BadRequestError
    from traigent.wrapper.server import _check_json_depth

    try:
        _check_json_depth(text, max_depth)
    except BadRequestError:
        return True
    return False


_ADVERSARIAL = [
    '"',
    '"[[[[[',
    '[[[["',
    '[[[["]]]',
    '"\\"[[[[[[',
    '["\\"[[[[[]]]]]]',
    '["\\\\"[[[[[]]]]]]',
    '"abc\\',
    '[[["a\\',
    '"\\"',
    '"\\\\"[[[[[[[[',
    "]]]]][[[[[[",
    "]}]}{{{{{{{{",
    "[" * 9 + "]" * 9 + "[" * 3,
    '["[[[[[[[[[["]',
    '["]]]]"[[[[[[[[',
    '{"a":"\\u0022[[[[[[[["}',
    '{"é":"\\u00e9[[[[[[[["}[[[[[[[[',
    "[[[[[[\ud800[[[[[[",
    '[[[[[\\n\\"[[[[',
    '["x"]["y"][[[[[[[[[[',
    "\x00[[[[[[[[[[[[[",
    '"[[[[[[[[[[[[[[[["[[[[[',
]


def _random_corpus(count: int):
    import random

    rng = random.Random(20261122)
    alphabet = ["[", "]", "{", "}", '"', "\\", "a", ",", ":", "é", "\n"]
    weights = [6, 5, 6, 5, 4, 3, 2, 1, 1, 1, 1]
    for _ in range(count):
        length = rng.randint(1, 90)
        text = "".join(rng.choices(alphabet, weights, k=length))
        yield text, rng.randint(1, 6)


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 1 << 16])
def test_depth_scan_matches_reference_on_random_and_adversarial_inputs(
    monkeypatch, chunk
):
    from traigent.wrapper import server as server_mod

    monkeypatch.setattr(server_mod, "_DEPTH_CHUNK", chunk, raising=False)
    cases = [(text, depth) for text in _ADVERSARIAL for depth in range(1, 8)]
    cases += list(_random_corpus(3000))
    rejected = 0
    for text, depth in cases:
        expected = _reference_check_json_depth(text, depth)
        rejected += expected
        assert _rejects(text, depth) is expected, (text, depth)
    # The corpus must exercise both outcomes, or it proves nothing.
    assert 200 < rejected < len(cases) - 200


def test_depth_scan_costs_a_few_json_loads_at_most_on_bracket_heavy_bodies():
    import time

    from traigent.wrapper.server import _check_json_depth

    text = '{"x":[' + ",".join(["{}"] * (3 * 1024 * 1024 // 3)) + "]}"

    def cpu(fn):
        best = float("inf")
        for _ in range(3):
            start = time.process_time()
            fn()
            best = min(best, time.process_time() - start)
        return best

    scan = cpu(lambda: _check_json_depth(text, 64))
    load = cpu(lambda: json.loads(text))
    # The token-by-token scan this replaced cost about 7x json.loads here.
    assert scan < 3.5 * load, f"scan {scan:.3f}s vs json.loads {load:.3f}s"


# ---------------------------------------------------------------------------
# read_body: CPU bound, disconnects, process-wide buffered-bytes budget
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_body_cpu_time_is_linear_for_one_byte_chunks():
    import time

    cap = 1024 * 1024
    sent = 0
    start = time.process_time()

    async def receive():
        nonlocal sent
        sent += 1
        if sent % 8192 == 0:
            # Fail fast: quadratic buffering would otherwise run for minutes.
            assert time.process_time() - start < 8, f"{sent} chunks took >8s CPU"
        if sent > cap:
            return {"body": b"", "more_body": False}
        return {"body": b"x", "more_body": True}

    body = await read_body(receive, max_bytes=cap)
    assert len(body) == cap
    assert time.process_time() - start < 8


@pytest.mark.asyncio
async def test_disconnect_mid_body_never_reaches_the_parser(monkeypatch):
    from traigent.wrapper import server as server_mod

    def forbidden(*_args, **_kwargs):
        raise AssertionError("a disconnected body reached the depth scan or parser")

    monkeypatch.setattr(server_mod, "_decode_and_load", forbidden)
    monkeypatch.setattr(server_mod, "_check_json_depth", forbidden)
    messages = iter(
        [
            {"type": "http.request", "body": b" " * BIG, "more_body": True},
            {"type": "http.disconnect"},
        ]
    )
    sent: list[dict] = []

    async def receive():
        return next(messages)

    async def send(message):
        sent.append(message)

    app = create_app(_service())
    scope = {"type": "http", "method": "POST", "path": KEEP_ALIVE_PATH, "headers": []}
    await app(scope, receive, send)
    assert sent == []  # nobody is listening: no response is written
    assert app.buffer_budget.used == 0


@pytest.mark.asyncio
async def test_read_body_raises_on_disconnect():
    from traigent.wrapper.server import ClientDisconnectedError

    messages = iter(
        [
            {"type": "http.request", "body": b"{", "more_body": True},
            {"type": "http.disconnect"},
        ]
    )

    async def receive():
        return next(messages)

    with pytest.raises(ClientDisconnectedError):
        await read_body(receive, max_bytes=100)


def test_buffer_budget_defaults_and_validation():
    from traigent.wrapper.server import RequestLimits

    assert RequestLimits(max_body_bytes=100).buffer_budget_bytes == 800
    limits = RequestLimits(max_body_bytes=100, max_buffered_bytes=250)
    assert limits.buffer_budget_bytes == 250
    for bad in (0, -1, True, 1.5, 99):
        with pytest.raises(ValueError):
            RequestLimits(max_body_bytes=100, max_buffered_bytes=bad)


class _Gate(asyncio.Event):
    disconnect = False


async def _stalled_request(app, cap, gate, started):
    """POST a cap-sized first chunk, then stall until ``gate`` is set."""
    sent: list[dict] = []
    state = {"step": 0}

    async def receive():
        state["step"] += 1
        if state["step"] == 1:
            started.set()
            return {"type": "http.request", "body": b" " * cap, "more_body": True}
        await gate.wait()
        if gate.disconnect:
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": KEEP_ALIVE_PATH, "headers": []}
    await app(scope, receive, send)
    return sent


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True])
async def test_buffered_bytes_budget_rejects_the_request_over_budget(disconnect):
    cap, fits = BIG, 3
    app = create_app(_service(), max_body_bytes=cap, max_buffered_bytes=fits * cap)
    assert app.buffer_budget.used == 0
    gate = _Gate()
    gate.disconnect = disconnect
    tasks = []
    for _ in range(fits):
        started = asyncio.Event()
        tasks.append(asyncio.create_task(_stalled_request(app, cap, gate, started)))
        await started.wait()
    assert app.buffer_budget.used == fits * cap

    # The (budget / cap + 1)th body is refused as soon as its chunk arrives.
    over = await _stalled_request(app, cap, gate, asyncio.Event())
    assert over[0]["status"] == 503
    body = json.loads(over[1]["body"])
    assert body["error"]["code"] == "TOO_MANY_BUFFERED_BYTES"
    assert body["error"]["message"] == (
        "Server is busy buffering other requests; retry shortly"
    )
    assert [1 for name, _ in over[0]["headers"] if name == b"retry-after"]
    assert app.buffer_budget.used == fits * cap  # the refused one holds none

    gate.set()
    results = await asyncio.gather(*tasks)
    if disconnect:
        assert all(r == [] for r in results)
    else:
        assert all(r[0]["status"] != 503 for r in results)
    assert app.buffer_budget.used == 0

    # Capacity is back: a new request is admitted.
    again = await _stalled_request(app, cap, gate, asyncio.Event())
    assert again == [] or again[0]["status"] != 503
    assert app.buffer_budget.used == 0


@pytest.mark.asyncio
async def test_budget_is_held_until_the_body_is_parsed_and_released_after(monkeypatch):
    from traigent.wrapper import server as server_mod

    seen = []
    real = server_mod._decode_and_load
    body = json.dumps({"session_id": "s", "pad": "a" * BIG}).encode()
    app = create_app(_service())
    seen.clear()

    def spy2(body, depth):
        seen.append(app.buffer_budget.used)
        return real(body, depth)

    monkeypatch.setattr(server_mod, "_decode_and_load", spy2)
    status, _, _ = await _drive(app, KEEP_ALIVE_PATH, [body])
    assert status == 200
    assert seen == [len(body)]
    assert app.buffer_budget.used == 0


@pytest.mark.asyncio
async def test_budget_returns_to_zero_after_a_413_and_a_parse_error():
    app = create_app(_service(), max_body_bytes=2 * BIG)
    status, _, _ = await _drive(app, EXECUTE_PATH, [b"x" * BIG] * 3)
    assert status == 413
    status, _, _ = await _drive(app, EXECUTE_PATH, [b"{not" + b" " * BIG])
    assert status == 400
    assert app.buffer_budget.used == 0


# ---------------------------------------------------------------------------
# Body-read deadline, per-app budget, parsed-request reservation
# ---------------------------------------------------------------------------


async def _stalled_partial_body(app, nbytes, hold, started=None):
    """Send ``nbytes`` of a body, then never send the rest (until ``hold`` is set)."""
    sent: list[dict] = []
    state = {"step": 0}

    async def receive():
        state["step"] += 1
        if state["step"] == 1:
            if started is not None:
                started.set()
            return {"type": "http.request", "body": b" " * nbytes, "more_body": True}
        await hold.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": KEEP_ALIVE_PATH, "headers": []}
    await app(scope, receive, send)
    return sent


@pytest.mark.asyncio
async def test_stalled_partial_body_gets_408_at_the_deadline_and_frees_the_budget():
    cap, fits = BIG, 2
    app = create_app(
        _service(),
        max_body_bytes=cap,
        max_buffered_bytes=fits * cap,
        body_read_timeout_s=0.3,
    )
    never = asyncio.Event()
    started = [asyncio.Event() for _ in range(fits)]
    stalled = [
        asyncio.create_task(_stalled_partial_body(app, cap, never, ev))
        for ev in started
    ]
    for ev in started:
        await ev.wait()
    assert app.buffer_budget.used == fits * cap
    # While the stalled bodies hold the whole budget, another large body is
    # refused ...
    over = await _stalled_partial_body(app, cap, asyncio.Event())
    assert over[0]["status"] == 503
    # ... but a small control request is not charged and still succeeds.
    status, payload, _ = await _drive(app, KEEP_ALIVE_PATH, [b'{"session_id":"s"}'])
    assert status == 200, payload

    results = await asyncio.wait_for(asyncio.gather(*stalled), timeout=5)
    for sent in results:
        assert sent[0]["status"] == 408
        error = json.loads(sent[1]["body"])["error"]
        assert error["code"] == "REQUEST_TIMEOUT"
        assert error["message"] == "Timed out waiting for the request body"
    assert app.buffer_budget.used == 0  # the lockout ends at the deadline
    again = await _stalled_partial_body(app, cap, asyncio.Event())
    assert again[0]["status"] == 408  # admitted (then timed out), not 503
    assert app.buffer_budget.used == 0


@pytest.mark.asyncio
async def test_trickling_body_cannot_extend_the_deadline():
    app = create_app(_service(), max_body_bytes=BIG, body_read_timeout_s=0.3)
    sent: list[dict] = []

    async def receive():
        await asyncio.sleep(0.1)  # always "making progress"
        return {"type": "http.request", "body": b" ", "more_body": True}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": KEEP_ALIVE_PATH, "headers": []}
    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    assert sent[0]["status"] == 408


@pytest.mark.asyncio
async def test_a_timeout_raised_by_receive_itself_is_not_a_408():
    app = create_app(_service(), body_read_timeout_s=30)
    sent: list[dict] = []

    async def receive():
        raise TimeoutError("transport")

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": KEEP_ALIVE_PATH, "headers": []}
    await app(scope, receive, send)
    assert sent[0]["status"] == 500


def test_small_post_succeeds_after_the_deadline_on_a_real_server():
    """Real uvicorn: stalled partial bodies hold the budget only until the deadline."""
    import socket
    import threading
    import time

    uvicorn = pytest.importorskip("uvicorn")
    kb = 1024
    app = create_app(
        _service(),
        max_body_bytes=256 * kb,
        max_buffered_bytes=512 * kb,
        body_read_timeout_s=1.0,
    )
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started
    port = server.servers[0].sockets[0].getsockname()[1]

    def post(body):
        request = (
            b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n"
            % (KEEP_ALIVE_PATH.encode(), len(body))
        ) + body
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            sock.sendall(request)
            data = b""
            while b"\r\n\r\n" not in data or not data.split(b"\r\n\r\n", 1)[1]:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                data += chunk
        return data.split(b"\r\n")[0]

    attackers = []
    try:
        for _ in range(2):
            sock = socket.create_connection(("127.0.0.1", port))
            sock.sendall(
                b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n"
                % (KEEP_ALIVE_PATH.encode(), 256 * kb)
                + b" " * (256 * kb - 1)
            )
            attackers.append(sock)
        time.sleep(0.4)
        assert app.buffer_budget.used == 512 * kb - 2
        assert b"200" in post(b'{"session_id":"s"}')  # small: never charged
        assert b"503" in post(b" " * (100 * kb))  # large: budget held
        time.sleep(1.5)  # past the deadline; the attackers are still connected
        assert app.buffer_budget.used == 0
        assert b"200" in post(b'{"session_id":"s", "pad": "%s"}' % (b"a" * 100000))
    finally:
        for sock in attackers:
            sock.close()
        server.should_exit = True
        thread.join(10)
    assert not thread.is_alive()


@pytest.mark.asyncio
async def test_parsed_requests_stay_charged_until_the_handler_finishes():
    mib = 1024 * 1024
    service = _service()
    release = asyncio.Event()
    entered = 0

    # Park each request inside the handler via the send callback: the response
    # is written before the reservation is released, so block there.
    app = create_app(service, max_body_bytes=mib, max_buffered_bytes=2 * mib)
    body = json.dumps({"session_id": "s", "pad": "a" * (mib - 100)}).encode()
    assert len(body) <= mib

    async def one():
        sent: list[dict] = []

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            nonlocal entered
            sent.append(message)
            if message["type"] == "http.response.start" and message["status"] == 200:
                entered += 1
                await release.wait()  # handler "still running" until released

        scope = {
            "type": "http",
            "method": "POST",
            "path": KEEP_ALIVE_PATH,
            "headers": [],
        }
        await app(scope, receive, send)
        return sent

    # Two requests are parsed and now sit in their handlers ...
    first = [asyncio.create_task(one()) for _ in range(2)]
    for _ in range(500):
        if entered == 2:
            break
        await asyncio.sleep(0.01)
    assert entered == 2
    assert app.buffer_budget.used == 2 * len(body)
    # ... so the 22 that arrive while they run are refused, though the first
    # two finished parsing long ago.
    late = await asyncio.gather(*(one() for _ in range(22)))
    assert all(r[0]["status"] == 503 for r in late)
    assert app.buffer_budget.used == 2 * len(body)
    release.set()
    results = await asyncio.gather(*first)
    assert [r[0]["status"] for r in results] == [200, 200]
    assert app.buffer_budget.used == 0


@pytest.mark.asyncio
async def test_cancelled_pool_parse_keeps_the_budget_until_the_worker_finishes(
    monkeypatch,
):
    import threading

    from traigent.wrapper import server as server_mod

    started = threading.Event()
    proceed = threading.Event()
    real = server_mod._decode_and_load

    def blocking(body, depth):
        started.set()
        proceed.wait(10)
        return real(body, depth)

    monkeypatch.setattr(server_mod, "_decode_and_load", blocking)
    body = _big_body(server_mod)
    app = create_app(_service(), max_body_bytes=len(body) + 1)

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        pass

    scope = {"type": "http", "method": "POST", "path": KEEP_ALIVE_PATH, "headers": []}
    task = asyncio.create_task(app(scope, receive, send))
    while not started.is_set():
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The awaiting task is gone but the worker still holds the body.
    assert app.buffer_budget.used == len(body)
    proceed.set()
    for _ in range(200):
        if app.buffer_budget.used == 0:
            break
        await asyncio.sleep(0.02)
    assert app.buffer_budget.used == 0


@pytest.mark.asyncio
async def test_cancelled_queued_pool_parse_returns_its_budget(monkeypatch):
    from traigent.wrapper import server as server_mod

    state = _counting_decoder(monkeypatch, server_mod, hold=0.3)
    body = _big_body(server_mod)
    app = create_app(_service(), max_body_bytes=len(body) + 1)

    async def one():
        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            pass

        scope = {
            "type": "http",
            "method": "POST",
            "path": KEEP_ALIVE_PATH,
            "headers": [],
        }
        await app(scope, receive, send)

    tasks = [asyncio.create_task(one()) for _ in range(6)]
    await asyncio.sleep(0.1)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.sleep(0.8)
    assert app.buffer_budget.used == 0
    assert state["started"] <= 2, state  # queued parses never ran


@pytest.mark.asyncio
async def test_two_apps_have_independent_budgets():
    cap = BIG
    small = create_app(_service(), max_body_bytes=cap, max_buffered_bytes=cap)
    large = create_app(_service(), max_body_bytes=cap, max_buffered_bytes=4 * cap)
    assert small.buffer_budget is not large.buffer_budget
    gate = _Gate()
    started = asyncio.Event()
    holder = asyncio.create_task(_stalled_request(small, cap, gate, started))
    await started.wait()
    assert small.buffer_budget.used == cap
    assert large.buffer_budget.used == 0
    # The small app is full ...
    assert (await _stalled_request(small, cap, gate, asyncio.Event()))[0][
        "status"
    ] == 503
    # ... but the large app, in the same process, is not affected by it,
    held = [
        asyncio.create_task(_stalled_request(large, cap, gate, ev))
        for ev in [asyncio.Event() for _ in range(4)]
    ]
    await asyncio.sleep(0.1)
    assert large.buffer_budget.used == 4 * cap
    assert small.buffer_budget.used == cap  # and charges nothing to the small one
    gate.set()
    await asyncio.gather(holder, *held)
    assert small.buffer_budget.used == large.buffer_budget.used == 0


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_budget_is_reset_in_a_forked_child() -> None:
    script = """
import os
from unittest.mock import MagicMock
from traigent.wrapper.server import create_app, _BodyReservation
app = create_app(MagicMock())
r = _BodyReservation(app.buffer_budget)
r.add(200 * 1024)
assert app.buffer_budget.used == 200 * 1024
pid = os.fork()
if pid == 0:
    assert app.buffer_budget.used == 0, app.buffer_budget.used
    r.release()  # a pre-fork reservation must not drive the child negative
    assert app.buffer_budget.used == 0, app.buffer_budget.used
    os._exit(0)
_, status = os.waitpid(pid, 0)
assert status == 0, status
r.release()
assert app.buffer_budget.used == 0
print("ok")
"""
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr


# ---------------------------------------------------------------------------
# One fingerprint per request
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_request_fingerprint_is_computed_once_per_request(monkeypatch):
    from traigent.wrapper.service import TraigentService

    svc = TraigentService()

    @svc.execute
    def run(example_id, data, config):
        return {"output": "o"}

    @svc.evaluate
    def score(output, target, config):
        return {"accuracy": 1.0}

    calls = []
    real = svc._fingerprint_request

    def counting(request):
        calls.append(request.get("request_id"))
        return real(request)

    monkeypatch.setattr(svc, "_fingerprint_request", counting)
    await svc.handle_execute(
        {
            "request_id": "fp-exec",
            "config": {},
            "examples": [{"example_id": "i1", "data": {}}],
        }
    )
    await svc.handle_evaluate(
        {
            "request_id": "fp-eval",
            "config": {},
            "evaluations": [{"example_id": "e1", "output": "a", "target": "a"}],
        }
    )
    assert calls == ["fp-exec", "fp-eval"]
