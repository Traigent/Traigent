"""A ``PyJWKClient`` whose JWKS fetch is size-capped and depth-safe.

``PyJWKClient.fetch_data`` reads the JWKS endpoint with ``json.load(response)``:
no size cap and no nesting guard, so an oversized or deeply nested response from
a misconfigured or hostile issuer exhausts memory or raises ``RecursionError``.
This subclass reads the body through the shared response cap
(``TRAIGENT_MAX_RESPONSE_BYTES``), parses it depth-safely, refuses redirects and
sends through the transport gate. Failures surface as the PyJWT errors callers
already handle.
"""

from __future__ import annotations

import http.client
import time
import urllib.request
from typing import Any
from urllib.error import HTTPError, URLError

from jwt import PyJWKClient
from jwt.exceptions import PyJWKClientConnectionError, PyJWKClientError

from traigent.cloud.url_security import build_no_redirect_opener
from traigent.utils.bounded_read import (
    ResponseDepthError,
    ResponseTooLargeError,
    loads_json_depth_safe,
    read_response_bytes,
)

__all__ = ["CappedPyJWKClient"]


class CappedPyJWKClient(PyJWKClient):
    """``PyJWKClient`` with a bounded, depth-safe, redirect-refusing JWKS fetch."""

    def fetch_data(self) -> Any:
        try:
            request = urllib.request.Request(url=self.uri, headers=self.headers)
            handlers = (
                (urllib.request.HTTPSHandler(context=self.ssl_context),)
                if self.ssl_context is not None
                else ()
            )
            opener = build_no_redirect_opener(*handlers)
            with opener.open(request, timeout=self.timeout) as response:
                raw = read_response_bytes(response)
            jwk_set = loads_json_depth_safe(raw)
        except (URLError, TimeoutError, http.client.HTTPException) as exc:
            if isinstance(exc, HTTPError):
                exc.close()
            raise PyJWKClientConnectionError(  # no-echo-ok: exception class name and HTTP status only
                "Fail to fetch data from the url, err: "
                f"{type(exc).__name__} (status {getattr(exc, 'code', None)})"
            ) from exc
        except (ResponseTooLargeError, ResponseDepthError, ValueError) as exc:
            # ValueError covers malformed JSON and non-UTF-8 bodies.
            raise PyJWKClientError(  # no-echo-ok: exception class name only
                f"JWKS response could not be read safely: {type(exc).__name__}"
            ) from None

        jwk_set = self._as_jwk_set_payload(jwk_set)
        # Only a successful fetch updates the cache (an outage must not wipe it).
        if self.jwk_set_cache is not None:
            self.jwk_set_cache.put(jwk_set)
        self._last_successful_fetch = time.monotonic()
        return jwk_set
