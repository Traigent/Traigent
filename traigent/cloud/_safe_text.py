"""Remove credentials from text that may reach an error message or a log line (#3328).

Proxy diagnostics and backend response bodies can echo a credential: URL
userinfo (``user:password@host``) or an API key. ``scrub_credentials`` is the one
helper every cloud client uses before such text leaves the process.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

#: Traigent API key shapes (``uk_``, ``tg_`` and connector ``tk_`` tokens).
_TRAIGENT_KEY_PATTERN = re.compile(r"\b(?:uk|tg|tk)_[A-Za-z0-9._-]{16,}\b")

# ``<scheme>:`` followed by one or more slashes (any spelling, incl. ``http:/u:p@h``)
# or a bare ``//``, optional; then ``userinfo@``.
# Without a scheme (``user:pw@proxy:3128``) the userinfo token is still redacted.
_USERINFO_PATTERN = re.compile(
    r"(?P<pre>(?:[A-Za-z][A-Za-z0-9+.\-]*:/+|//)?)"
    r"[^\s/'\"<>()\[\]{}]+@"
)


def scrub_credentials(text: str, known: Iterable[str | None] = ()) -> str:
    """Return ``text`` with credentials replaced by fixed placeholders.

    Removes URL userinfo for any scheme spelling and scheme-less userinfo,
    Traigent API key shapes, and each literal value in ``known``.
    """
    scrubbed = text
    for value in known:
        if value:
            scrubbed = scrubbed.replace(value, "[REDACTED]")
    scrubbed = _TRAIGENT_KEY_PATTERN.sub("[REDACTED:api_key]", scrubbed)
    return _USERINFO_PATTERN.sub(lambda m: f"{m.group('pre')}[REDACTED]@", scrubbed)
