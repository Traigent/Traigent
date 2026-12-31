"""Side-channel for per-response latency that never mutates the response.

Pydantic provider responses (LiteLLM's ``ModelResponse``) are serialised on a
background thread by LiteLLM's success handler (``model_dump`` in
``pydantic-core``) while the caller already holds the object. Assigning a new
attribute to such a response (``response.response_time_ms = ...``) inserts into
the model's extras dict and, if it lands mid-serialisation, pydantic-core's
Rust iterator panics with ``dictionary changed size during iteration``
(Traigent#1812). Latency for those responses is therefore recorded here,
keyed by object identity, instead of on the response.
"""

from __future__ import annotations

import collections
import threading
import weakref
from typing import Any

#: ``ExampleResult.metadata`` key holding the latency the agent reported itself
#: through ``with_usage(response_time_ms=...)``. ``execution_time`` stays the
#: SDK's own wall time, so latency readers go through this key first.
REPORTED_RESPONSE_TIME_METADATA = "_traigent_reported_response_time_ms"

_LOCK = threading.Lock()
# id(response) -> (weakref to response, latency in ms).
_TIMES: dict[int, tuple[weakref.ref[Any], float]] = {}
# Ids of collected responses. The weakref callback may fire from cyclic GC at
# any allocation, including while ``_LOCK`` is held on the same thread, so it
# must never take the lock: it only appends here (atomic) and the next
# record/read drains the queue under the lock.
_DEAD: collections.deque[tuple[int, weakref.ref[Any]]] = collections.deque()


def _drain_dead_locked() -> None:
    while True:
        try:
            key, ref = _DEAD.popleft()
        except IndexError:
            return
        entry = _TIMES.get(key)
        if entry is not None and entry[0] is ref:
            del _TIMES[key]


def _is_pydantic_model(response: Any) -> bool:
    return hasattr(type(response), "model_dump") and hasattr(
        type(response), "__pydantic_serializer__"
    )


def record_response_time_ms(response: Any, response_time_ms: float) -> None:
    """Attach latency to ``response`` without mutating a pydantic response."""
    if _is_pydantic_model(response):
        key = id(response)

        def _drop(ref: Any, key: int = key) -> None:
            _DEAD.append((key, ref))

        try:
            ref = weakref.ref(response, _drop)
        except TypeError:
            return  # cannot track safely; latency stays unknown, never guessed
        with _LOCK:
            _drain_dead_locked()
            _TIMES[key] = (ref, float(response_time_ms))
        return
    try:
        response.response_time_ms = response_time_ms
    except Exception:  # noqa: BLE001 - timing is best-effort metadata
        pass


def recorded_response_time_ms(response: Any) -> float | None:
    """Latency recorded by :func:`record_response_time_ms`, else ``None``."""
    with _LOCK:
        _drain_dead_locked()
        entry = _TIMES.get(id(response))
    if entry is None or entry[0]() is not response:
        return None
    return entry[1]


def reported_response_time_ms(example_result: Any) -> float | None:
    """The latency the agent reported for this row, if it reported a valid one."""
    if isinstance(example_result, dict):
        metadata = example_result.get("metadata")
    else:
        metadata = getattr(example_result, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    reported = metadata.get(REPORTED_RESPONSE_TIME_METADATA)
    if isinstance(reported, bool) or not isinstance(reported, (int, float)):
        return None
    return float(reported)


def row_response_time_ms(example_result: Any) -> float | None:
    """One row's latency: the agent's own report, else the timed wall time."""
    reported = reported_response_time_ms(example_result)
    if reported is not None:
        return reported
    execution_time = getattr(example_result, "execution_time", 0)
    if execution_time > 0:
        return float(execution_time) * 1000.0
    return None
