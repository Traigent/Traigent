"""Bounded differential grid for the free-text redactor, plus walk-budget boundaries.

The grids were derived from a differential run of the redactor against three earlier
revisions: every form below was masked by at least one of them, so a candidate that
leaks one is a regression. Quotes, angle brackets and whitespace inside a URL
password are documented residuals (they delimit the URL in the text around it) and
are not in the grids.
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass

import pytest

from traigent.security import redaction
from traigent.security.redaction import (
    LOG_REDACTION_MARKER,
    redact_credential_text,
    redact_mapping_for_log,
)

A, B = "Zq7xAAA", "Zq7xBBB"  # two halves of one secret  # pragma: allowlist secret


def _leaks(text: str) -> bool:
    return A in text or B in text


# --- URL userinfo -----------------------------------------------------------------
_SCHEMES = ["https://", "postgresql+psycopg2://", "redis://"]
_USERS = ["", "user", "me@corp.com"]
_MIDS = [
    *["", "@", "/", ":", "%40", "!", "$", "&", "(", ")", "*", "+", "=", "~", "[", "]"],
    *["@@", "/@", "@/", "|", "{", "}", "`", "\\", "?", "#", ";", ",", "?#", "#?", "@?"],
    *["?@", "@#", ";,", "?a=b", "#x@y"],
]
_HOSTS = ["host:5432", "[::1]:5432"]
_TAILS = ["", "/db?x=1", "#frag", "/p@x", "/d?e=a@b.com"]
_EMBED = {
    "plain": lambda u: u,
    "json": lambda u: json.dumps({"url": u}),
    "yaml": lambda u: f"url: {u}\n",
}


def _url_forms() -> list[str]:
    forms = []
    for s, u, mid, h, t in itertools.product(_SCHEMES, _USERS, _MIDS, _HOSTS, _TAILS):
        if "@" in u and "/" in mid:
            continue  # documented residual: see test_url_authority_host_differential
        url = f"{s}{u}:{A}{mid}{B}@{h}{t}"
        forms.extend(embed(url) for embed in _EMBED.values())
    return forms


URL_FORMS = _url_forms()


def test_url_password_differential_grid_never_leaks() -> None:
    assert 3000 <= len(URL_FORMS) <= 12000
    start = time.perf_counter()
    leaked = [f for f in URL_FORMS if _leaks(redact_credential_text(f))]
    assert not leaked, leaked[:5]
    assert time.perf_counter() - start < 5.0


@pytest.mark.parametrize(
    "text",
    [
        "postgresql://u:p#ss@h/db",
        "https://user:p;ss@h",
        "redis://:p,ss@h:6379",
        "https://u:Zq7?#x@h/db?z=1",
        "https://u:a@b?c#d@h/p",  # raw @ together with ? and #
        "https://me@corp.com:Zq7x?Zq7y@host:5432/db",
    ],
)
def test_url_password_with_query_fragment_or_list_delimiters_is_masked(
    text: str,
) -> None:
    out = redact_credential_text(text)
    assert "[REDACTED:userinfo]@" in out
    assert not any(part in out for part in ("p#ss", "p;ss", ":p,ss", "Zq7", "a@b"))


def test_url_password_with_raw_at_and_slash_masks_every_fragment() -> None:
    out = redact_credential_text(f"https://:{A}/@{B}@host:5432/db")
    assert out == "https://[REDACTED:userinfo]@host:5432/db"


@pytest.mark.xfail(
    strict=True,
    reason="Documented gap: a quote ends the URL in the text around it, so a "
    "password holding a quote, <, > or whitespace is cut there and the rest is not read.",
)
def test_url_password_with_a_quote_is_a_documented_residual() -> None:
    text = "mysql://admin:it'sHunter2x9secret@db/prod"
    assert "Hunter2x9secret" not in redact_credential_text(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "postgresql://u:p@/db?host=/var/run/x@y",
            "postgresql://[REDACTED:userinfo]@/db?host=/var/run/x@y",
        ),
        ("https://u:p@host/p@x", "https://[REDACTED:userinfo]@host/p@x"),
        ("https://u@h.com:8080/a@b", "https://u@h.com:8080/a@b"),
        ("https://host:8080/path/@x", "https://host:8080/path/@x"),
    ],
)
def test_url_userinfo_stops_at_the_authority(text: str, expected: str) -> None:
    assert redact_credential_text(text) == expected


def test_username_token_boundary_is_sixteen_characters() -> None:
    assert (
        redact_credential_text("https://" + "u" * 15 + "@h")
        == "https://" + "u" * 15 + "@h"
    )
    assert (
        redact_credential_text("https://" + "u" * 16 + "@h")
        == "https://[REDACTED:userinfo]@h"
    )


# --- Authorization on the next line ------------------------------------------------
_NAMES = ["Authorization", "proxy_authorization", "HTTP_AUTHORIZATION"]
_SEPS = [": ", "=", "=>", " :"]
_GAPS = ["", "\n  ", "\r\n\t", "\n \n  ", " |\n  ", " >-\n    "]
_VALUES = [f"Basic {A}{B}", f"{A}{B}", f"Bearer {A}{B}", f"Basic\n  {A}{B}"]


def _auth_forms() -> list[str]:
    forms = []
    for n, s, g, v in itertools.product(_NAMES, _SEPS, _GAPS, _VALUES):
        text = f"{n}{s}{g}{v}\nINFO next"
        forms.extend([text, "headers:\n  " + text.replace("\n", "\n  ")])
    return forms


AUTH_FORMS = _auth_forms()


def test_authorization_grid_never_leaks_and_keeps_the_next_line() -> None:
    leaked = [f for f in AUTH_FORMS if _leaks(redact_credential_text(f))]
    assert not leaked, leaked[:5]
    assert all("INFO next" in redact_credential_text(f) for f in AUTH_FORMS)


@pytest.mark.parametrize(
    "text",
    [
        f"Authorization:\n  {A}{B}",
        f"proxy_authorization:\n\t{A}{B}",
        f"HTTP_AUTHORIZATION=\r\n  {A}{B}",
        f"Authorization\n: Bearer {A}{B}",
        f"Authorization:\nBearer {A}{B}",
        f"Authorization: Basic\n  {A}{B}",
        f"Authorization:\n\n  {A}{B}",
    ],
)
def test_authorization_value_on_a_following_line_is_masked(text: str) -> None:
    assert not _leaks(redact_credential_text(text))


@pytest.mark.parametrize(
    "text",
    [
        "Authorization:\nINFO next",
        "Authorization:\n\nINFO next",
        "Authorization\nINFO next: x",
        "headers:\n  Authorization: Bearer abc\n  Content-Type: x",
    ],
)
def test_authorization_without_a_value_leaves_the_next_line(text: str) -> None:
    out = redact_credential_text(text)
    assert "INFO next" in out or "Content-Type: x" in out


# --- walk budget and masked subtrees -------------------------------------------------
def test_aliased_value_under_a_credential_key_is_bounded() -> None:
    value: object = ["x"]
    for _ in range(6):
        value = [value] * 16
    start = time.perf_counter()
    out = redact_mapping_for_log({"api_key": value})
    assert time.perf_counter() - start < 1.0
    assert "x" not in repr(out).replace("api_key", "")


def test_secret_used_as_a_key_under_a_credential_key_is_not_logged() -> None:
    secret = "sk_" + "live_REALSECRET123456"  # pragma: allowlist secret
    out = redact_mapping_for_log({"api_key": {secret: True}})
    assert secret not in repr(out)
    record = {"name": "password", "value": {secret: {"n": 1}}}
    assert secret not in repr(redact_mapping_for_log(record))


def test_self_referencing_container_under_a_credential_key_terminates() -> None:
    cyc: list[object] = []
    cyc.append(cyc)
    start = time.perf_counter()
    out = redact_mapping_for_log({"password": cyc})
    assert time.perf_counter() - start < 1.0
    assert LOG_REDACTION_MARKER in repr(out)


def test_empty_containers_are_not_charged_to_the_budget() -> None:
    walk = redaction._LogWalk()
    empty: list[object] = []
    walk.admit(empty)
    for _ in range(redaction._LOG_REWALK_BUDGET * 2):
        assert walk.admit(empty)
    assert walk.budget == redaction._LOG_REWALK_BUDGET


@dataclass
class _Three:
    a: int = 1
    b: int = 2
    c: int = 3


def test_dataclass_rewalk_charges_its_field_count() -> None:
    walk = redaction._LogWalk()
    item = _Three()
    assert walk.admit(item, 3)
    assert walk.admit(item, 3)
    assert walk.budget == redaction._LOG_REWALK_BUDGET - 4


def test_budget_threshold_is_inclusive_of_zero() -> None:
    walk = redaction._LogWalk()
    box = [0] * 9  # a re-walk costs len + 1 = 10
    walk.admit(box)
    walk.budget = 10
    assert walk.admit(box)  # budget lands on exactly 0: still paid for
    assert walk.budget == 0
    assert not walk.admit(box)  # next re-walk is over budget


def test_dataclass_aliased_many_times_is_eventually_masked() -> None:
    shared = _Three()
    out = redact_mapping_for_log({"rows": [shared] * 5000})
    assert LOG_REDACTION_MARKER in repr(out)
