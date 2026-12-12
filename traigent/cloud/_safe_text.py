"""Remove credentials from text that may reach an error message or a log line (#3328).

Proxy diagnostics and backend response bodies can echo a credential: URL
userinfo (``user:password@host``) or an API key. ``scrub_credentials`` is the one
helper every cloud client uses before such text leaves the process.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

#: Traigent API key shapes (``uk_``, ``tg_`` and connector ``tk_`` tokens).
#: No left boundary: a key glued after a letter or digit (``abctk_<key>``) is removed too.
_TRAIGENT_KEY_PATTERN = re.compile(r"(?:uk|tg|tk|sk|ak)_[A-Za-z0-9._-]{16,}")

# An optional ``<scheme>:`` plus slashes (any spelling, incl. ``http:/u:p@h``) or a
# bare ``//``, then ``userinfo@``. The WHOLE token, scheme included, is replaced:
# a user name that a parser re-serialised as a "scheme" is not kept, and quotes or
# slashes inside userinfo are redacted too.
#
# Linear-time form. The old pattern was ``(?:[A-Za-z][A-Za-z0-9+.\-]*:/*|//)?[^\s@]+@``;
# every prefix character is also in ``[^\s@]``, so it always matched exactly "the run of
# non-space, non-@ characters that ends at an @", starting at the run's first
# character. This pattern consumes each such run once (the trailing ``@`` is optional,
# so it never fails and never backtracks); ``_redact_userinfo_run`` redacts only the
# runs that did end at an ``@``.
_USERINFO_RUN_PATTERN = re.compile(r"[^\s@]+@?")


def _redact_userinfo_run(match: re.Match[str]) -> str:
    run = match.group(0)
    return "[REDACTED]@" if run.endswith("@") else run


def _redact_userinfo(text: str) -> str:
    return _USERINFO_RUN_PATTERN.sub(_redact_userinfo_run, text)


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
    return _redact_userinfo(scrubbed)


#: ``@`` or an escaped spelling of it (JSON/unicode ``\\u0040``, ``\\x40``, ``&#64;``, ``%40``).
_AT_SIGN_PATTERN = re.compile(r"@|\\u0040|\\x40|&#0*64;|&#x0*40;|%40", re.IGNORECASE)


def safe_foreign_text(
    text: str, known: Iterable[str | None] = (), *, label: str = "Error"
) -> str:
    """Scrub ``text``; if an ``@`` is still present, drop the text entirely.

    Proxy userinfo cannot be reliably delimited when it contains spaces or lacks a
    scheme or host, so any remaining ``@`` fails closed to a fixed message naming
    only ``label`` (an exception class name or a fixed source name).
    """
    scrubbed = scrub_credentials(text, known)
    if _AT_SIGN_PATTERN.search(scrubbed):
        return f"{label}: details hidden (possible credentials)"
    return scrubbed
