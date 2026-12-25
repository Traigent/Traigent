"""Run code in a real fork, ending by itself if the child hangs."""

from __future__ import annotations

import json
import os
import select
import signal
import time
import warnings
from collections.abc import Callable
from typing import Any

CHILD_SECONDS = 15


def in_forked_child(child: Callable[[], Any]) -> Any:
    """Run ``child`` in a real fork and return its result; a hung child is killed."""
    read_fd, write_fd = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        try:
            os.close(read_fd)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.alarm(CHILD_SECONDS)
            try:
                payload = {"result": child()}
            except BaseException as exc:  # noqa: BLE001 - reported to the parent
                payload = {"raised": repr(exc)}
            os.write(write_fd, json.dumps(payload).encode())
        finally:
            os._exit(0)
    os.close(write_fd)
    received = b""
    deadline = time.monotonic() + CHILD_SECONDS + 5
    try:
        while time.monotonic() < deadline:
            if select.select([read_fd], [], [], 0.1)[0]:
                chunk = os.read(read_fd, 65536)
                if not chunk:
                    break
                received += chunk
        else:
            os.kill(pid, signal.SIGKILL)
    finally:
        os.close(read_fd)
        os.waitpid(pid, 0)
    assert received, "the forked child hung"
    payload = json.loads(received)
    assert "raised" not in payload, payload["raised"]
    return payload["result"]
