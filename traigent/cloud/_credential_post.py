"""Single send path for credential-bearing POSTs that must never be redirected.

A POST that carries a password, API key, client secret or refresh token must
not be replayed by a redirect (307/308 re-send the body) and must not be
trusted when a server answers with a 3xx. Both transports share one rule here:
any 3xx is refused *before* its body is read, with one fixed message, so a
hostile, truncated or stalled redirect body can neither change the outcome nor
leak server text into an error.

* ``post_no_redirect_async`` - aiohttp: ``allow_redirects=False`` plus a status
  check before the caller's ``read`` callback ever touches the body.
* ``post_no_redirect_sync`` - requests: a response hook runs before
  ``Session.send`` prepares ``Response.next`` (which reads the redirect body
  even with ``allow_redirects=False``), closes the connection and aborts.

The refusal is terminal (``NonRetryableError``): callers must not retry, fall
back to a mock, or write any credential, token, cache or completion state.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, cast

import requests

from traigent.utils.bounded_read import prebuffer_requests_response
from traigent.utils.exceptions import NonRetryableError

REDIRECT_REFUSED_TEXT = "Backend redirect refused"


class CredentialRedirectRefused(NonRetryableError):
    """A credential POST was answered with a 3xx; nothing was followed or read."""

    def __init__(self) -> None:
        super().__init__(REDIRECT_REFUSED_TEXT)


class _Abort(Exception):
    """Private sentinel raised by the requests hook; never escapes this module."""


def _raise_if_egress_disabled(operation: str, no_egress: Any) -> None:
    from traigent.cloud.client import raise_if_cloud_egress_disabled

    raise_if_cloud_egress_disabled(operation, no_egress=no_egress)


def _is_redirect(status: Any) -> bool:
    return isinstance(status, int) and 300 <= status < 400


async def post_no_redirect_async[T](
    session: Any,
    url: str,
    *,
    read: Callable[[Any], Awaitable[T]],
    operation: str,
    no_egress: Any,
    **kwargs: Any,
) -> T:
    """POST with redirects disabled; refuse any 3xx before ``read`` runs.

    This is the send point, so it carries the egress policy guard itself: it
    fails closed before any byte leaves.
    """
    _raise_if_egress_disabled(operation, no_egress)
    async with session.post(url, allow_redirects=False, **kwargs) as response:
        if not _is_redirect(response.status):
            return await read(response)
        response.close()  # drop the connection with the body unread
    raise CredentialRedirectRefused()


def post_no_redirect_sync(
    post: Callable[..., Any],
    url: str,
    *,
    operation: str,
    no_egress: Any,
    **kwargs: Any,
) -> requests.Response:
    """POST via ``post`` (``requests.post`` / ``Session.post``), refusing any 3xx.

    Non-redirect responses are read in full before returning so the connection
    is released and a stalled body fails here, inside the caller's timeout.
    """

    def _refuse(resp: Any, *_a: Any, **_k: Any) -> None:
        if _is_redirect(resp.status_code):
            resp.close()
            raise _Abort

    _raise_if_egress_disabled(operation, no_egress)
    refused = False
    try:
        response = post(
            url,
            allow_redirects=False,
            stream=True,
            hooks={"response": [_refuse]},
            **kwargs,
        )
    except _Abort:
        refused = True
    if not refused and _is_redirect(response.status_code):
        response.close()  # defence in depth: a transport that skipped the hook
        refused = True
    if refused:
        raise CredentialRedirectRefused()  # outside the except: no __context__
    try:
        status = getattr(response, "status_code", None)
        # An error body is left unread for the caller's capped, truncating reader.
        if not (isinstance(status, int) and status >= 400):
            prebuffer_requests_response(response)  # an oversize body is refused
            response.content  # noqa: B018 - read fully; releases the connection
    except BaseException:
        response.close()
        raise
    return cast(requests.Response, response)
