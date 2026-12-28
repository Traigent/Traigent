"""Table-driven credential forms: the secret never survives any redactor.

Every combination of key, separator, quoting and string prefix is rendered as
free text and pushed through ``redact_credential_text``,
``redact_sensitive_text`` and ``redact_mapping_for_log``.
"""

from __future__ import annotations

import itertools
import time

import pytest

from traigent.security.redaction import (
    key_name_candidates,
    redact_credential_text,
    redact_mapping_for_log,
    redact_sensitive_text,
)

SECRET = "Zq7xNotARealSecret42"  # pragma: allowlist secret
SEPARATORS = ["=", ":", "=>", "==", ":=", "->"]
SPACINGS = ["", " "]
BS = "\\"

# (opening, closing) around the secret, as written in the log line.
QUOTES = [
    ("", ""),
    ("'", "'"),
    ('"', '"'),
    ("`", "`"),
    ('"""', '"""'),
    ("'''", "'''"),
    (f'{BS}"', f'{BS}"'),
    (f"{BS}'", f"{BS}'"),
    (f'{BS}"{BS}"{BS}"', f'{BS}"{BS}"{BS}"'),
    (f'{BS}{BS}"', f'{BS}{BS}"'),
]
PREFIXES = ["", "b", "u", "f", "rb", "BR"]
SCHEMES = ["", "Bearer ", "Negotiate ", "AWS4-HMAC-SHA256 "]


def _render(sep: str, space: str, prefix: str, quote: tuple[str, str]) -> str:
    return f"{space}{sep}{space}{prefix}{quote[0]}{{value}}{quote[1]}"


def _value_cases():
    for key in ("password", "API_KEY"):
        for sep, space, prefix, quote in itertools.product(
            SEPARATORS, SPACINGS, PREFIXES, QUOTES
        ):
            if prefix and quote[0] in ("", "`"):
                continue  # not string syntax: no quote to prefix
            tail = _render(sep, space, prefix, quote).format(value=SECRET)
            yield f"{key}{tail}"
            yield f'{{"{key}"{tail}}}'
            yield f"{key.upper()}{tail} next=1"


def _header_cases():
    names = ("Authorization", "Proxy-Authorization", "HTTP_AUTHORIZATION")
    for name, sep, space, scheme, prefix, quote in itertools.product(
        names, SEPARATORS, SPACINGS, SCHEMES, ["", "rb"], QUOTES
    ):
        if prefix and quote[0] in ("", "`"):
            continue
        inner = f"{scheme}{SECRET}"
        text = f"{name}{space}{sep}{space}{prefix}{quote[0]}{inner}{quote[1]}"
        yield text
        yield f'"{name}"{space}{sep}{space}{prefix}{quote[0]}{inner}{quote[1]}'


CASES = list(_value_cases()) + list(_header_cases())


def _ids(text: str) -> str:
    return text.replace("\\", "BS")


@pytest.mark.parametrize("text", CASES, ids=_ids)
def test_secret_never_survives(text: str) -> None:
    assert SECRET in text
    assert SECRET not in redact_credential_text(text)
    assert SECRET not in redact_sensitive_text(text)
    assert SECRET not in repr(redact_mapping_for_log({"message": text}))
    assert SECRET not in repr(redact_mapping_for_log([text]))


@pytest.mark.parametrize(
    "text",
    [
        f'Authorization: Digest username="u", realm="r", response="{SECRET}"',
        f"Authorization: AWS4-HMAC-SHA256 Credential=AKIA/20240101, Signature={SECRET}",
        f'Authorization: Bearer "{SECRET} tail"',
        f"Authorization: Bearer Bearer {SECRET}",
        f"Authorization: Negotiate Kerberos {SECRET}",
        f"Proxy-Authorization: Custom a b {SECRET}",
        f"HTTP_AUTHORIZATION=Bearer Bearer {SECRET}",
        f"Authorization: AWS4-HMAC-SHA256 Credential=a/b, SignedHeaders=h, Signature={SECRET}",
        f"https://user:pa/{SECRET}@host/x",
        f"https://user:{SECRET}/ss@host/x",
        f"postgres://u:{SECRET}/x@db:5432/d",
    ],
)
def test_structured_header_and_userinfo_forms(text: str) -> None:
    assert SECRET not in redact_credential_text(text)
    assert SECRET not in redact_sensitive_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "api_key: <your key>",
        "password: required",
        "Authorization header missing",
        "see https://example.com:8080/docs for details",
    ],
)
def test_benign_text_is_not_mangled_beyond_policy(text: str) -> None:
    out = redact_credential_text(text)
    if text.startswith("see https") or "header missing" in text:
        assert out == text


def test_key_names_flatten_iteratively_with_fail_closed_budget() -> None:
    deep: object = ("api_key",)
    for _ in range(5000):
        deep = (deep,)
    start = time.perf_counter()
    names = key_name_candidates(deep)
    assert time.perf_counter() - start < 0.1
    assert any(n == "secret" for n in names)  # depth cap hit: fail closed
    assert "hunter2" not in repr(redact_mapping_for_log({deep: "hunter2"}))


def test_credential_name_past_the_element_cap_is_still_sensitive() -> None:
    key = tuple(f"field{i}" for i in range(16)) + ("api_key",)
    assert "hunter2" not in repr(redact_mapping_for_log({key: "hunter2"}))
    frozen = frozenset(f"field{i}" for i in range(40)) | {"password"}
    assert "hunter2" not in repr(redact_mapping_for_log({frozen: "hunter2"}))


@pytest.mark.parametrize(("fan", "depth"), [(16, 6), (6, 8)])
def test_aliased_tuple_fanout_is_bounded(fan: int, depth: int) -> None:
    key: tuple = ("x",)
    for _ in range(depth):
        key = (key,) * fan
    start = time.perf_counter()
    names = key_name_candidates(key)
    assert time.perf_counter() - start < 0.1
    assert len(names) <= 65
    start = time.perf_counter()
    as_key = redact_mapping_for_log({key: "hunter2"})
    assert time.perf_counter() - start < 1.0
    assert "hunter2" not in repr(as_key)
    start = time.perf_counter()
    as_value = redact_mapping_for_log({"x": key, "y": [key, key]})
    assert time.perf_counter() - start < 1.0
    assert "x" in as_value


def test_aliased_value_fanout_fails_closed_not_slow() -> None:
    shared: dict = {"k": "v"}
    value: object = shared
    for _ in range(6):
        value = [value] * 16
    start = time.perf_counter()
    out = redact_mapping_for_log({"cfg": value})
    assert time.perf_counter() - start < 1.0
    assert "***REDACTED***" in repr(out)  # budget spent: masked, not walked


def test_modest_aliasing_is_still_logged_in_full() -> None:
    shared = {"lr": 0.1}
    out = redact_mapping_for_log({"a": shared, "b": [shared, shared]})
    assert out == {"a": {"lr": 0.1}, "b": [{"lr": 0.1}, {"lr": 0.1}]}


def test_non_string_key_with_unbounded_repr_is_masked() -> None:
    key = ((("a" * 10,) * 20,) * 20,)
    out = redact_mapping_for_log({key: 1})
    assert list(out) == ["***REDACTED***"]
    assert redact_mapping_for_log({("lr", 1): 2}) == {("lr", 1): 2} or list(
        redact_mapping_for_log({("lr", 1): 2})
    ) == ["('lr', 1)"]


def test_key_budget_alone_exhausted_without_depth_or_element_cap() -> None:
    # 16 x 16 plain strings, depth 2, no container over the element cap: only the
    # 64-node budget can stop the walk, and the credential name sits at node ~200.
    rows = [tuple(f"f{i}_{j}" for j in range(16)) for i in range(16)]
    rows[12] = rows[12][:-1] + ("api_key",)
    key = tuple(rows)
    assert "secret" in key_name_candidates(key)
    assert "hunter2" not in repr(redact_mapping_for_log({key: "hunter2"}))


def test_small_composite_keys_keep_exact_names() -> None:
    assert key_name_candidates(("a", ("b", b"c"))) == ("a", "b", "c")


BENIGN_URLS = [
    "http://a.b:80/x?email=me@corp.com",
    "https://api.example.com:443/v1/users/john@example.com",
    "https://registry.example.com:8443/@scope/pkg",
    "https://host:8080/users/@me",
    '{"url":"https://h:8080/x","user":"a@b.com","n":1}',
    "ssh://git@github.com/org/repo.git",
    "https://user@host/path",
    "see https://example.com:8080/docs for details",
    "Authorization:\nINFO next log line here",
]


@pytest.mark.parametrize("text", BENIGN_URLS)
def test_benign_urls_and_headers_are_left_alone(text: str) -> None:
    assert redact_credential_text(text) == text


def test_userinfo_never_crosses_a_query_to_a_later_at_sign() -> None:
    out = redact_credential_text("postgres://u:p@db/d?x=a@b")
    assert out == "postgres://[REDACTED:userinfo]@db/d?x=a@b"
    assert "pa" not in redact_credential_text(f"https://user:pa/{SECRET}@host/x")


@pytest.mark.parametrize(
    "text",
    [
        f"https://{SECRET}@host/x",
        f"https://user: {SECRET}@host/x",
        f"https://user:{SECRET}@host/x?a=b@c",
        f"see https://user:{SECRET}@host, then https://h/",
    ],
)
def test_token_and_spaced_userinfo_are_masked(text: str) -> None:
    assert SECRET not in redact_credential_text(text)
    assert SECRET not in redact_sensitive_text(text)


def test_authorization_separator_never_crosses_a_newline() -> None:
    text = "Authorization:\nINFO next log line here"
    assert redact_credential_text(text) == text
    out = redact_credential_text(f"Authorization: Bearer {SECRET}\nINFO next")
    assert SECRET not in out
    assert out.endswith("\nINFO next")


def test_authorization_diagnostic_prose_is_masked_to_end_of_its_line() -> None:
    # Documented over-redaction: a sentence after ``Authorization:`` reads as a
    # multi-word scheme value, so the rest of THAT line is masked (fail closed).
    # The next line is never touched.
    out = redact_credential_text(
        "Missing Authorization: header not provided by client\nINFO ok"
    )
    assert out == "Missing Authorization: [REDACTED]\nINFO ok"


def test_authorization_multiword_value_masks_to_end_of_line() -> None:
    # Fail-closed tail, accepted: every space-separated word on the SAME line
    # after the separator is part of the masked value, so a trailing remark on
    # that line is masked with it; the next line is untouched.
    out = redact_credential_text(
        f"Authorization: Custom a b {SECRET} trailing words\nnext"
    )
    assert SECRET not in out
    assert "trailing" not in out
    assert out.endswith("\nnext")


def test_authorization_triple_separator_still_masked() -> None:
    assert SECRET not in redact_credential_text(f"Authorization=>={SECRET}")
    assert SECRET not in redact_credential_text(f"Authorization==={SECRET}")
