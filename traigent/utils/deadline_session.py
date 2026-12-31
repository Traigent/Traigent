"""One deadline for a whole ``requests`` exchange: connect, headers and body.

A ``requests`` timeout limits one socket operation, so a server that sends a
byte now and then holds a request for ever. Here a timer shuts the connection
down when the time is up, which also ends a read that is already waiting.

The limit holds once connected. Not covered: the name lookup, connecting, and
connections through a SOCKS proxy. Those keep only the per-operation timeout the
caller passes; a host with several addresses gets the connect timeout for each in
turn, so unreachable addresses can take longer than the deadline.
"""

from __future__ import annotations

import contextlib
import socket
import threading
import time
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

from traigent.labels.transport_gate import gate_session

__all__ = ["deadline_session"]


class _Watch:
    """The connections of one exchange, shut down when its time is up."""

    def __init__(self) -> None:
        self.expired = False
        self._lock = threading.Lock()
        self._sockets: list[socket.socket] = []

    @property
    def connected(self) -> bool:
        return bool(self._sockets)

    def hold(self, sock: socket.socket) -> None:
        # A duplicate: TLS takes over the original object, not the connection.
        with self._lock:
            self._sockets.append(sock.dup())
            if self.expired:
                self._shut_down()

    def expire(self) -> None:
        with self._lock:
            self.expired = True
            self._shut_down()

    def close(self) -> None:
        with self._lock:
            for sock in self._sockets:
                sock.close()

    def _shut_down(self) -> None:
        for sock in self._sockets:
            with contextlib.suppress(OSError):  # silent-ok: already disconnected
                sock.shutdown(socket.SHUT_RDWR)


_WATCH: ContextVar[_Watch | None] = ContextVar("traigent_deadline", default=None)


def _held(sock: socket.socket) -> socket.socket:
    watch = _WATCH.get()
    if watch is not None:
        watch.hold(sock)
    return sock


class _Connection(HTTPConnection):
    def _new_conn(self) -> socket.socket:
        return _held(super()._new_conn())


class _TLSConnection(HTTPSConnection):
    def _new_conn(self) -> socket.socket:
        return _held(super()._new_conn())


class _Pool(HTTPConnectionPool):
    ConnectionCls = _Connection


class _TLSPool(HTTPSConnectionPool):
    ConnectionCls = _TLSConnection


_POOLS = {"http": _Pool, "https": _TLSPool}


class _Adapter(HTTPAdapter):
    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        super().init_poolmanager(*args, **kwargs)  # type: ignore[no-untyped-call]
        self.poolmanager.pool_classes_by_scheme = _POOLS

    def proxy_manager_for(self, proxy: str, **proxy_kwargs: Any) -> Any:
        manager = super().proxy_manager_for(proxy, **proxy_kwargs)
        if not proxy.lower().startswith("socks"):  # SOCKS has its own classes
            manager.pool_classes_by_scheme = _POOLS
        return manager


@contextlib.contextmanager
def deadline_session(deadline: float) -> Iterator[requests.Session]:
    """A session whose requests end by ``deadline`` (a ``time.monotonic`` value).

    This holds once connected: connecting to a host with several addresses can
    take the caller's connect timeout for each one.

    Send and read the body inside the ``with`` block. When the time ran out on
    an open connection, the block ends with ``requests.exceptions.ReadTimeout``,
    also if what was read by then looked like a complete answer.
    """
    watch = _Watch()
    timer = threading.Timer(max(0.0, deadline - time.monotonic()), watch.expire)
    timer.daemon = True
    token = _WATCH.set(watch)
    try:
        with gate_session(requests.Session()) as session:
            adapter = _Adapter()
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            timer.start()
            try:
                yield session
            except Exception:
                if not (watch.expired and watch.connected):
                    raise
            if watch.expired and watch.connected:
                raise requests.exceptions.ReadTimeout("request time limit reached")
    finally:
        timer.cancel()
        if timer.ident is not None:
            timer.join()
        watch.close()
        _WATCH.reset(token)
