"""The reference of a certificate build session."""

# Traceability: CONC-Layer-Infra CONC-Quality-Security FUNC-SECURITY

from __future__ import annotations

import re

#: ``bsn:`` and 43 URL-safe characters. Use ``fullmatch``.
BUILD_SESSION_REF_RE = re.compile(r"bsn:[A-Za-z0-9_-]{43}")
