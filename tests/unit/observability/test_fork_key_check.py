"""A process forked while an API key is being checked checks the key itself."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Callable

import pytest

from tests.unit.observability.fork_helpers import in_forked_child
from traigent.cloud.auth import AuthManager
from traigent.utils import optimization_only_egress as oo_egress

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")

ENDPOINT = "https://portal.traigent.ai"


@pytest.fixture(autouse=True)
def _online(monkeypatch):
    for name in ("TRAIGENT_OFFLINE_MODE", "TRAIGENT_OFFLINE", "TRAIGENT_MOCK_LLM"):
        monkeypatch.setenv(name, "false")
    monkeypatch.delenv("TRAIGENT_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("TRAIGENT_OPTIMIZATION_ONLY", raising=False)
    oo_egress.reset_trace_gate()
    yield
    oo_egress.reset_trace_gate()


def _key_check(monkeypatch, check: Callable[[str], str | None]) -> None:
    async def validate(self, api_key):
        while (reason := check(api_key)) == "wait":
            await asyncio.sleep(0.01)
        self._key_validation_unrestricted = reason is None
        return reason

    monkeypatch.setattr(AuthManager, "_validate_api_key_with_backend", validate)


def test_a_child_forked_during_the_key_check_checks_the_key_itself(monkeypatch):
    parent = os.getpid()
    entered, release = threading.Event(), threading.Event()

    def check(api_key: str) -> str | None:
        if os.getpid() != parent or release.is_set():
            return None
        entered.set()
        return "wait"

    _key_check(monkeypatch, check)
    monkeypatch.setattr(oo_egress, "TRACE_PREFLIGHT_DEADLINE_S", 5.0)
    answers: list[bool] = []
    checker = threading.Thread(
        target=lambda: answers.append(
            oo_egress.ensure_trace_egress_allowed("fork-key", ENDPOINT)
        ),
        daemon=True,
    )
    checker.start()
    assert entered.wait(5)

    try:
        assert (
            in_forked_child(
                lambda: oo_egress.ensure_trace_egress_allowed("fork-key", ENDPOINT)
            )
            is True
        )
    finally:
        release.set()
        checker.join(10)
    assert answers == [True]


def test_a_child_does_not_reuse_the_answer_its_parent_got(monkeypatch):
    parent = os.getpid()
    _key_check(
        monkeypatch,
        lambda api_key: None if os.getpid() == parent else "invalid API key",
    )
    assert oo_egress.ensure_trace_egress_allowed("fork-key", ENDPOINT) is True

    assert (
        in_forked_child(
            lambda: oo_egress.ensure_trace_egress_allowed("fork-key", ENDPOINT)
        )
        is False
    )
    assert oo_egress.ensure_trace_egress_allowed("fork-key", ENDPOINT) is True


def test_a_child_forked_while_the_gate_is_locked_does_not_hang():
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with oo_egress._trace_gate_lock:
            held.set()
            release.wait(30)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(5)
    try:
        assert (
            in_forked_child(lambda: oo_egress.trace_key_verdict("fork-key", ENDPOINT))
            is None
        )
    finally:
        release.set()
        holder.join(5)


def test_a_child_forked_while_the_latch_is_locked_keeps_the_latch():
    held, release = threading.Event(), threading.Event()
    oo_egress.latch_on("origin|fork-scope")

    def hold() -> None:
        with oo_egress._latch_lock:
            held.set()
            release.wait(30)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(5)
    try:
        assert (
            in_forked_child(lambda: oo_egress.is_latched("origin|fork-scope")) is True
        )
    finally:
        release.set()
        holder.join(5)
        oo_egress.reset_latch()


def test_old_key_decisions_are_dropped_and_the_key_is_checked_again(monkeypatch):
    checked: list[str] = []
    refused: set[str] = set()

    def check(api_key: str) -> str | None:
        checked.append(api_key)
        return "invalid API key" if api_key in refused else None

    _key_check(monkeypatch, check)
    monkeypatch.setattr(oo_egress, "_MAX_TRACE_DECISIONS", 3)
    for index in range(5):
        assert oo_egress.ensure_trace_egress_allowed(f"key-{index}", ENDPOINT)
    assert len(oo_egress._trace_decisions) == 3

    refused.add("key-0")
    assert oo_egress.ensure_trace_egress_allowed("key-0", ENDPOINT) is False
    assert checked.count("key-0") == 2
    assert oo_egress.ensure_trace_egress_allowed("key-4", ENDPOINT) is True
    assert checked.count("key-4") == 1
