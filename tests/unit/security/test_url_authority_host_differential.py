"""URL userinfo: no new leak, and the host shown is the real one.

A bounded deterministic slice of the differential acceptance check. For every
password shape below the redacted URL must read exactly
``<scheme>[REDACTED:userinfo]@<host><tail>``: the secret is gone and the host and
tail are untouched (a wrong host would hide where a credential was used).
"""

from __future__ import annotations

import itertools
import time

import pytest

from traigent.security.redaction import redact_credential_text

A, B = "Zq7xAAA", "Zq7xBBB"  # two halves of one secret  # pragma: allowlist secret
MARK = "[REDACTED:userinfo]@"

_SCHEMES = ["https://", "postgres://", "git+ssh://"]
_USERS = ["", "user", "me@corp.com", "TOKENTOKENTOKENTOKEN"]
_MIDS = [
    *["", "@", "/", ":", "%40", "!", "$", "&", "(", ")", "*", "+", "=", "~", "[", "]"],
    *["@@", "/@", "@/", "@/@", "/@/", "|", "{", "}", "`", "\\", "?", "#", ";", ","],
    *["?#", "#?", "@?", "?@", "@#", ";,", "@;", "?a=b", "#x@y", ":@", "?/@"],
]
_HOSTS = ["host:5432", "[::1]:5432"]
_TAILS = ["", "/p@x", "?e=a@b", "#a@b", "?next=me@example.com", "/d?e=a@b.com"]


def _documented_residual(user: str, mid: str) -> bool:
    # An e-mail user takes no "/" in the password (``git@github.com:org/repo@v1``
    # is a path, not userinfo): see the CHANGELOG known gaps.
    return "@" in user and "/" in mid


def _forms() -> list[tuple[str, str, str]]:
    forms = []
    for s, u, mid, h, t in itertools.product(
        _SCHEMES[:1], _USERS, _MIDS, _HOSTS, _TAILS
    ):
        if not _documented_residual(u, mid):
            forms.append((f"{s}{u}:{A}{mid}{B}@{h}{t}", s, h + t))
    for s, u, mid, h, t in itertools.product(
        _SCHEMES[1:], _USERS[:3], _MIDS[::5], _HOSTS[:1], _TAILS[::2]
    ):
        if not _documented_residual(u, mid):
            forms.append((f"{s}{u}:{A}{mid}{B}@{h}{t}", s, h + t))
    return forms


FORMS = _forms()


def test_url_forms_mask_the_secret_and_keep_the_real_host_exactly() -> None:
    assert 1000 <= len(FORMS) <= 3000
    start = time.perf_counter()
    wrong = [
        (url, out)
        for url, scheme, rest in FORMS
        if (out := redact_credential_text(url)) != f"{scheme}{MARK}{rest}"
    ]
    assert not wrong, wrong[:5]
    assert time.perf_counter() - start < 5.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Pass 1 (the password ends at an @ before any ? # ; ,) wins over pass 2.
        (
            "https://u:pw@host?next=me@example.com",  # pragma: allowlist secret
            f"https://{MARK}host?next=me@example.com",
        ),
        (
            "postgres://u:pw@db?x=a@b",  # pragma: allowlist secret
            f"postgres://{MARK}db?x=a@b",
        ),
        (
            "https://u:pw@host#a@b",  # pragma: allowlist secret
            f"https://{MARK}host#a@b",
        ),
        ("https://u:p#ss@h", f"https://{MARK}h"),
        # An @ in the user part only when it is an e-mail address.
        ("git+ssh://git@github.com:org/repo.git@v1.2", None),
        ("https://bob@host:abc@y", None),
        ("https://me@corp.com:pw@host", f"https://{MARK}host"),
        # An @ straight before an empty host is part of the password.
        ("https://:Zq7xAAA@Zq7xBBB@/p@x", f"https://{MARK}x"),
        (
            "postgres://u:Zq7xS0@ECRETq@/p@q",  # pragma: allowlist secret
            f"postgres://{MARK}q",
        ),
        # Port guard.
        ("https://u:12#Secretpart@host/db", f"https://{MARK}host/db"),
        ("https://u:2024?Secretpart@host", f"https://{MARK}host"),
        ("https://host:8080/path/@x", None),
        ("https://host:8080?e=a@b", None),
        ("hosts=redis://a:1,redis://b:2@h", f"hosts=redis://a:1,redis://{MARK}h"),
        ("scheme://user: SECRET@host", f"scheme://{MARK}host"),
        ("user: SECRET@host", None),
    ],
)
def test_url_userinfo_exact_output(text: str, expected: str | None) -> None:
    assert redact_credential_text(text) == (text if expected is None else expected)


@pytest.mark.xfail(
    strict=True,
    reason="Documented gap: an e-mail user whose password holds '/' is not read "
    "(git@github.com:org/repo.git@v1 must not be taken for userinfo).",
)
def test_email_user_with_a_slash_in_the_password_is_a_documented_gap() -> None:
    out = redact_credential_text("https://me@corp.com:Zq7xAAA/Zq7xBBB@host")
    assert A not in out and B not in out
