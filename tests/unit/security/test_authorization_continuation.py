"""``Authorization`` values that start on a later line, and the schemes they open with."""

from __future__ import annotations

import itertools
import json
import time

import pytest

from traigent.security.redaction import (
    LOG_REDACTION_MARKER,
    redact_credential_text,
    redact_mapping_for_log,
)

S = "Zq7xSECRETvalue99"  # pragma: allowlist secret
M = "[REDACTED]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"Authorization:\n  {S}\nnext", f"Authorization:\n  {M}\nnext"),
        (f"Authorization:\r\n  {S}", f"Authorization:\r\n  {M}"),
        (f"Authorization:\r  {S}", f"Authorization:\r  {M}"),  # a bare CR is a newline
        (f"Authorization\n:\n  {S}", f"Authorization\n:\n  {M}"),
        (f"Authorization\n \n:\n  {S}", f"Authorization\n \n:\n  {M}"),
        (f"Authorization:\n\n\n  {S}\nnext", f"Authorization:\n\n\n  {M}\nnext"),
        (f"Authorization:\nBasic {S}\nnext", f"Authorization:\n{M}\nnext"),
        (f"Authorization:\nBasic\n  {S}\nnext", f"Authorization:\n{M}\nnext"),
        (f"Authorization:\nBasic\n\n  {S}", f"Authorization:\n{M}"),
        (f"Authorization: !!str\n  {S}", None),
        (f"Authorization: &a\n  {S}", f"Authorization: &a\n  {M}"),
        (f"Authorization: |\n  {S}", None),
        # Every scheme on the IANA list plus common vendor schemes.
        *[
            (f"Authorization: {scheme} {S}", f"Authorization: {M}")
            for scheme in [
                "DPoP",
                "OAuth",
                "GNAP",
                "PrivateToken",
                "Concealed",
                "SCRAM-SHA-1",
                "SCRAM-SHA-256",
                "HOBA",
                "Mutual",
                "Negotiate",
                "NTLM",
                "Digest",
                "Basic",
                "Bearer",
                "VAPID",
                "AWS4-HMAC-SHA256",
                "ApiKey",
                "SSWS",
                "SharedKey",
                "Key",
                "Bot",
                "Token",
                "Kerberos",
            ]
        ],
        *[
            (f"Authorization:\n{scheme} {S}", f"Authorization:\n{M}")
            for scheme in ["DPoP", "SSWS", "Bot", "Key", "ApiKey", "SCRAM-SHA-256"]
        ],
    ],
)
def test_authorization_value_forms(text: str, expected: str | None) -> None:
    out = redact_credential_text(text)
    assert S not in out
    if expected is not None:
        assert out == expected


@pytest.mark.parametrize(
    "text",
    [
        # A sibling key at the key's own indent is not the value.
        "  Authorization:\n  Content-Type: json",
        "headers:\n  Authorization:\n  Content-Type: json\n  Accept: x",
        "Authorization:\nINFO next line",
        "Authorization:\nContent-Type: json",
    ],
)
def test_sibling_or_unindented_next_line_is_left_alone(text: str) -> None:
    assert redact_credential_text(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Fail-closed by design (CHANGELOG): an indented prose or traceback line
        # right after a bare ``Authorization:`` is read as the value.
        (
            'Authorization:\n    File "x.py", line 3',
            f"Authorization:\n    {M}, line 3",
        ),
        ("Authorization:\nToken refresh failed for user bob", f"Authorization:\n{M}"),
    ],
)
def test_prose_after_a_bare_authorization_is_masked_by_design(
    text: str, expected: str
) -> None:
    assert redact_credential_text(text) == expected


def test_blank_line_bound_is_64_between_the_key_and_the_value() -> None:
    inside = "Authorization:" + "\n" * 65 + f"  {S}"  # 64 blank lines + the value line
    assert S not in redact_credential_text(inside)
    beyond = "Authorization:" + "\n" * 66 + f"  {S}"
    # Residual, listed in the CHANGELOG known gaps: more than 64 blank lines.
    assert redact_credential_text(beyond) == beyond


def test_authorization_forms_never_leak_in_a_bounded_grid() -> None:
    names = [
        "Authorization",
        "authorization",
        "Proxy-Authorization",
        "HTTP_AUTHORIZATION",
    ]
    seps = [": ", ":", "=", "=>", ":\n  ", ":\r\n  ", ":\r  ", "\n:\n  ", ": |2-\n  "]
    gaps = ["", "\n  ", "\r\n\t"]
    values = [
        f"Basic {S}",
        f"Bearer\n  {S}",
        f"DPoP {S}",
        f"AWS4-HMAC-SHA256 Credential={S}",
    ]
    start = time.perf_counter()
    leaked = []
    for n, sp, g, v in itertools.product(names, seps, gaps, values):
        text = f"{n}{sp}{g}{v}\nINFO next"
        if S in redact_credential_text(text):
            leaked.append(text)
    assert not leaked, leaked[:5]
    assert time.perf_counter() - start < 5.0


def test_aliased_zero_field_dataclass_with_custom_repr_is_not_free() -> None:
    import dataclasses

    @dataclasses.dataclass(repr=False)
    class Empty:
        def __repr__(self) -> str:
            return "Empty(x)"

    leaf = Empty()
    out = redact_mapping_for_log({"items": [leaf] * 20000})
    assert out["items"].count(LOG_REDACTION_MARKER) > 10000


@pytest.mark.parametrize("declared", [0, 500], ids=["no-model-fields", "declared"])
def test_aliased_pydantic_style_model_charges_its_field_count(declared: int) -> None:
    class Model:
        model_fields: dict[str, object] = {f"f{i}": None for i in range(declared)}
        dumps = 0

        def model_dump(self) -> dict[str, str]:
            type(self).dumps += 1
            return {f"f{i}": "x" for i in range(500)}

    shared = Model()
    start = time.perf_counter()
    out = redact_mapping_for_log({"items": [shared] * 32_000})
    masked = out["items"].count(LOG_REDACTION_MARKER)
    assert masked > 31_000
    # the budget pays for ~20 re-walks of 500 entries, then dumps stop
    assert Model.dumps <= 2  # one dump per model, reused by every re-walk
    assert time.perf_counter() - start < 5.0


def test_aliased_deep_pydantic_style_dump_is_bounded() -> None:
    class Model:
        model_fields: dict[str, object] = {"items": None}
        dumps = 0

        def model_dump(self) -> dict[str, list[str]]:
            type(self).dumps += 1
            return {"items": ["x"] * 20_000}

    shared = Model()
    start = time.perf_counter()
    out = redact_mapping_for_log({"m": [shared] * 2_000})
    assert out["m"].count(LOG_REDACTION_MARKER) > 1_900
    assert Model.dumps <= 2
    assert time.perf_counter() - start < 2.0


def test_aliased_extra_allow_pydantic_model_is_bounded() -> None:
    from pydantic import BaseModel, ConfigDict

    class Extra(BaseModel):
        model_config = ConfigDict(extra="allow")
        a: int = 1

    calls = 0
    real_dump = Extra.model_dump

    def counting_dump(self: Extra, *args: object, **kwargs: object) -> dict:
        nonlocal calls
        calls += 1
        return real_dump(self, *args, **kwargs)  # type: ignore[arg-type]

    Extra.model_dump = counting_dump  # type: ignore[method-assign]
    try:
        shared = Extra(**{f"f{i}": "x" for i in range(500)})
        out = redact_mapping_for_log({"items": [shared] * 32_000})
    finally:
        Extra.model_dump = real_dump  # type: ignore[method-assign]
    assert out["items"].count(LOG_REDACTION_MARKER) > 31_000
    assert calls <= 2


def test_aliased_zero_field_pydantic_style_model_is_not_free() -> None:
    class Empty:
        model_fields: dict[str, object] = {}

        def model_dump(self) -> dict[str, str]:
            return {}

    out = redact_mapping_for_log({"items": [Empty()] * 20000})
    assert out["items"].count(LOG_REDACTION_MARKER) > 10000


def test_exhausted_budget_stops_pydantic_style_model_dumps() -> None:
    calls = 0

    class Model:
        model_fields: dict[str, object] = {f"f{i}": None for i in range(500)}

        def model_dump(self) -> dict[str, str]:
            nonlocal calls
            calls += 1
            return {f"f{i}": "x" for i in range(500)}

    shared = Model()
    out = redact_mapping_for_log({"items": [shared] * 32_000})
    assert out["items"].count(LOG_REDACTION_MARKER) > 31_000
    assert calls < 100  # the budget pays for ~20 re-walks, then dumps stop


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: " + "!" * 5000,
        "Authorization: " + "&" * 5000 + "\nX",
        "Authorization: " + "!&|>" * 1250 + "\nX",
        "Authorization: " + "!" * 2500 + " " + "&" * 2500 + "\nX",
        ("Authorization: " + "!" * 40 + "\nX\n") * 100,
    ],
    ids=["bang", "amp", "mixed", "bang-amp", "many-lines"],
)
def test_yaml_header_run_is_linear(text: str) -> None:
    start = time.perf_counter()
    redact_credential_text(text)
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize(
    "text",
    [
        f"ProxyAuthorization:\n  {S}",
        f"proxyauthorization:\n  {S}",
        f"proxyAuthorization:\n  {S}",
        f"XAuthorization:\n    {S}",
        f"upstreamAuthorization =\n  {S}",
        f"headers:\n  ProxyAuthorization:\n    {S}",
    ],
)
def test_prefixed_authorization_key_masks_next_line_value(text: str) -> None:
    out = redact_credential_text(text)
    assert S not in out
    assert M in out


def test_real_authorization_key_still_ignores_unindented_next_line() -> None:
    text = "Authorization:\nINFO next line"
    assert redact_credential_text(text) == text


def test_email_user_password_before_comma_keeps_no_secret() -> None:
    out = redact_credential_text("https://me@corp.com:Zq7xAAA@,Zq7xBBB@host:5432")
    assert "Zq7x" not in out
    assert out.endswith("@host:5432")


@pytest.mark.xfail(
    strict=True,
    reason="known gap: a port followed by an e-mail reads as a digit password",
)
@pytest.mark.parametrize(
    "text",
    [
        "http://host:8080?me@example.com",
        "http://localhost:3000?email@x.io",
    ],
)
def test_port_followed_by_email_stays_a_port(text: str) -> None:
    assert redact_credential_text(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "http://host:8080?me@example.com",
            "http://[REDACTED:userinfo]@example.com",
        ),
        (
            "http://localhost:3000?email@x.io",
            "http://[REDACTED:userinfo]@x.io",
        ),
    ],
)
def test_port_followed_by_email_is_overmasked_known_gap(
    text: str, expected: str
) -> None:
    assert redact_credential_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("https://u:2024?Zq7xSECRETpart@host", "https://[REDACTED:userinfo]@host"),
        ("https://u:12#Zq7xSECRETpart@host", "https://[REDACTED:userinfo]@host"),
        (
            "https://u:12#Zq7xSECRETpart@db.example.com",
            "https://[REDACTED:userinfo]@db.example.com",
        ),
        (
            "postgres://u:2024?Zq7xpw@db.example.com",
            "postgres://[REDACTED:userinfo]@db.example.com",
        ),
    ],
)
def test_short_digit_password_before_query_or_fragment_is_masked(
    text: str, expected: str
) -> None:
    assert redact_credential_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # a second URL is never read as password text
        ("https://u:a#b://c@host", "https://[REDACTED:userinfo]@host"),
        (
            "hosts=redis://a:1,redis://b:2@h",
            "hosts=redis://a:1,redis://[REDACTED:userinfo]@h",
        ),
        (
            "https://u:Zq7xA#redis://v:Zq7xB@h",  # pragma: allowlist secret
            "https://[REDACTED:userinfo]@h",
        ),
    ],
)
def test_second_url_is_not_password_text(text: str, expected: str) -> None:
    assert redact_credential_text(text) == expected


def test_digit_host_list_without_userinfo_is_unchanged() -> None:
    text = "redis://a:1,redis://b:2"
    assert redact_credential_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "proxyAuthorization: Bearer Zq7xSECRET",
        "ProxyAuthorization=Bearer Zq7xSECRET",
        "ProxyAuthorization: Basic Zq7xSECRET",
        "XAuthorization: Bearer Zq7xSECRET",
        "upstreamAuthorization: Token Zq7xSECRET",
        "X-Api-Key: Bearer Zq7xSECRET",
        "proxyAuthorization:\n  Bearer Zq7xSECRET",
        "proxyAuthorization: |\n  Zq7xSECRET",
        "proxyAuthorization: &a\n  Zq7xSECRET",
        "api_key: |\n  Zq7xSECRET",
        "password: >-\n  Zq7xSECRET",
        "token: !!str\n  Zq7xSECRET",
    ],
)
def test_scheme_word_or_block_header_after_credential_key_is_masked(
    text: str,
) -> None:
    assert "Zq7xSECRET" not in redact_credential_text(text)


def test_block_header_does_not_swallow_a_sibling_key() -> None:
    text = "token: !!str\nname: demo"
    assert "name: demo" in redact_credential_text(text)


# --- URL password that holds a separator and a second ``scheme://`` -----------

_U = "[REDACTED:userinfo]"


_SEPARATORS = [",", ";", "&", "|", "=", "\\"]


@pytest.mark.parametrize("sep", _SEPARATORS)
@pytest.mark.parametrize(
    ("template", "expected"),
    [
        # the password run without ``/``: pass 1, then pass 2 (``#`` keeps pass 1 out)
        ("https://u:Zq7xS{sep}b://c@host", f"https://{_U}@host"),
        ("https://u:Zq7xS{sep}b://c@host/p", f"https://{_U}@host/p"),
        ("https://u:Zq7x#S{sep}b://c@host", f"https://{_U}@host"),
        ("https://u:Zq7x?S{sep}b://c@host", f"https://{_U}@host"),
        # the password run that holds a ``/``
        ("https://u:Zq7x/S{sep}b://c@host", f"https://{_U}@host"),
        ("https://u:Zq7x#/S{sep}b://c@host", f"https://{_U}@host"),
    ],
)
def test_url_password_holding_a_separator_and_a_scheme_is_masked_whole(
    template: str, expected: str, sep: str
) -> None:
    assert redact_credential_text(template.replace("{sep}", sep)) == expected


@pytest.mark.parametrize("sep", _SEPARATORS)
@pytest.mark.parametrize(
    ("template", "expected"),
    [
        # a one-to-five digit password before the separator is a port: a host list
        (
            "redis://a:1{sep}redis://b:Zq7xS@h",  # pragma: allowlist secret
            f"redis://a:1{{sep}}redis://{_U}@h",
        ),
        (
            "redis://a:12345{sep}redis://b:2@h/db",
            f"redis://a:12345{{sep}}redis://{_U}@h/db",
        ),
        ("redis://a:1{sep}redis://b:Zq7x/S@h", f"redis://a:1{{sep}}redis://{_U}@h"),
        ("redis://a:1{sep}redis://b:Zq7x#S@h", f"redis://a:1{{sep}}redis://{_U}@h"),
    ],
)
def test_digit_port_before_a_separator_and_a_scheme_is_a_host_list(
    template: str, expected: str, sep: str
) -> None:
    out = redact_credential_text(template.replace("{sep}", sep))
    assert out == expected.replace("{sep}", sep)


@pytest.mark.parametrize("sep", ["|", "&", "=", "\\"])
@pytest.mark.parametrize(
    "template",
    [
        "https://u:1{sep}x://Zq7xS@host",  # pragma: allowlist secret
        "https://u:65535{sep}http://Zq7xS@h",  # pragma: allowlist secret
        "https://u:12{sep}ab://Zq7xS@host",  # pragma: allowlist secret
    ],
)
def test_digits_before_a_separator_and_a_user_less_url_stay_masked(
    template: str, sep: str
) -> None:
    out = redact_credential_text(template.replace("{sep}", sep))
    assert "Zq7xS" not in out
    assert out.startswith(f"https://{_U}@")


@pytest.mark.parametrize(
    "text",
    [
        "https://u:Zq7xS,b://c@host",
        "https://u:Zq7xS;b://c@host",
        "https://u:Zq7x#S=redis://y@host",
        "https://u:Zq7x?a=http://y@host",
    ],
)
def test_second_url_after_a_separator_does_not_hide_the_password(text: str) -> None:
    assert redact_credential_text(text) == f"https://{_U}@host"


def test_url_password_scan_is_linear_in_the_text_length() -> None:
    """A per-character look-ahead made these quadratic; the guard is once per URL."""
    shapes = {
        "many-urls": lambda n: ("h://u:" + "," * 30) * (n // 36),
        "many-urls-semi": lambda n: ("h://u:" + ";" * 30) * (n // 36),
        "many-urls-amp": lambda n: ("h://u:" + "&" * 30) * (n // 36),
        "one-url-commas": lambda n: "https://u:" + "," * n,
        "one-url-pairs": lambda n: "h://u:" + ",a" * (n // 2) + "://",
        "digits-then-sep": lambda n: ("h://u:12" + "," * 28) * (n // 36),
    }
    for name, make in shapes.items():
        timings = {}
        for n in (40_000, 80_000):
            text = make(n)
            runs = []
            for _ in range(3):
                start = time.perf_counter()
                redact_credential_text(text)
                runs.append(time.perf_counter() - start)
            timings[n] = min(runs)
        assert timings[80_000] < 1.0, (name, timings)
        assert timings[80_000] < 3 * max(timings[40_000], 0.005), (name, timings)


# --- values that follow a credential-named key --------------------------------

_V = "Zq7xSECRET"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # block scalars: every deeper line is the value, blank lines inside included
        (f"password: |\n  line1{_V}\n  line2{_V}", f"password: {M}"),
        (f"password: |\n  first\n  {_V}", f"password: {M}"),
        (f"secret: >-\n  part one\n  {_V}", f"secret: {M}"),
        (f"password: |-\n  a\n\n  {_V}", f"password: {M}"),
        (f"api_key: |\n\n  {_V}", f"api_key: {M}"),
        (
            f"credentials: |\n  first line\n  {_V}\nname: x",
            f"credentials: {M}\nname: x",
        ),
        (f"api_key: |2-\n    {_V}\n    {_V}b\nnext: 1", f"api_key: {M}\nnext: 1"),
        (f"api_key: | # comment\n  {_V}", f"api_key: {M}"),
        (f"api_key: >+ # c\n  a\n\n  {_V}\n\nnext: 1", f"api_key: {M}\n\nnext: 1"),
        (f"token: !!str |\n  {_V}", f"token: {M}"),
        (f"api_key: &k |\n  {_V}\nother: *k", f"api_key: {M}\nother: *k"),
        (f"api_key:|\n  {_V}", f"api_key:{M}"),
        (f"api_key=|\n  {_V}", f"api_key={M}"),
        (
            f"headers:\n  X-Api-Key: |\n    {_V}\n    {_V}b\n  other: 1",
            f"headers:\n  X-Api-Key: {M}\n  other: 1",
        ),
        # a scheme-word value that continues on deeper lines
        (f"token: Bearer {_V}a\n  {_V}b", f"token: {M}"),
        (
            f"a:\n  token: Bearer {_V}a\n    {_V}b\n  other: SAFE",
            f"a:\n  token: {M}\n  other: SAFE",
        ),
        # a tag or anchor followed by the value on the same line
        ("password: !!str 12345678", f"password: {M}"),
        ('api_key: !!str "Zq7Q"', f"api_key: {M}"),
        ("password: !secret Zq7Z", f"password: {M}"),
        ("api_key: &anc Zq7INLINE", f"api_key: {M}"),
        (f"token: !!str &a {_V}", f"token: {M}"),
        # the Authorization header path reads a block scalar the same way
        (f"Authorization: |\n  line1\n  {_V}", f"Authorization: {M}"),
        (
            f"Authorization: | # c\n  {_V}\n  {_V}b\nx: 1",
            f"Authorization: {M}\nx: 1",
        ),
    ],
)
def test_value_after_credential_key_is_masked_to_its_end(
    text: str, expected: str
) -> None:
    assert redact_credential_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # a sibling key at the key's own indent ends the block
        ("token: !!str\nname: demo", f"token: {M}\nname: demo"),
        ("secret: |\nsibling: SAFE", f"secret: {M}\nsibling: SAFE"),
        ("  api_key: |\n  sibling: SAFE2", f"  api_key: {M}\n  sibling: SAFE2"),
        ("  api_key: !!str\n  sibling: SAFE5", f"  api_key: {M}\n  sibling: SAFE5"),
        ("  api_key: |\nsibling: SAFE3", f"  api_key: {M}\nsibling: SAFE3"),
        (
            "a:\n  api_key: |\n    x\n  sibling: SAFE4",
            f"a:\n  api_key: {M}\n  sibling: SAFE4",
        ),
        # a shallower line and the blank lines before it stay
        ("api_key: |\n  S1\n  S2\n   \nname: SAFE", f"api_key: {M}\n   \nname: SAFE"),
        (f"token: Bearer {_V}\nname: demo", f"token: {M}\nname: demo"),
        (
            f"h:\n  Authorization: Bearer {_V}\n  Other: SAFE",
            f"h:\n  Authorization: {M}\n  Other: SAFE",
        ),
    ],
)
def test_block_value_stops_at_a_line_at_the_key_indent_or_shallower(
    text: str, expected: str
) -> None:
    assert redact_credential_text(text) == expected


def test_block_header_masks_a_deeper_line_but_not_the_sibling() -> None:
    out = redact_credential_text("token: |\n  S1\n  S2\nname: demo")
    assert out == f"token: {M}\nname: demo"


def test_block_scalar_and_continuation_scans_are_linear() -> None:
    shapes = {
        "one-block": lambda n: "api_key: |\n" + "  x\n" * (n // 4),
        "blank-lines": lambda n: "api_key: |" + "\n" * n + "  x",
        "sibling-run": lambda n: "token: |\nname: x\n" * (n // 18),
        "nested": lambda n: "".join(
            f"{' ' * (i % 40)}k{i}_token: |\n" for i in range(n // 20)
        ),
        "scheme-run": lambda n: ("api_key: Bearer aaaaaaaaaa\n") * (n // 27),
        "tag-run": lambda n: "secret: &" + "!" * n + "\n  x",
        "comment": lambda n: "api_key: | #" + "#" * n + "\n  x",
        # many keys on one line, each with a header and a comment
        "keys-per-line": lambda n: "api_key: | #" + " api_key: | #" * (n // 13) + "\nX",
        "keys-per-line-no-newline": lambda n: (
            "api_key: | #" + " api_key: | #" * (n // 13)
        ),
        "escaped-keys-per-line": lambda n: "api_key: |\\n" * (n // 13),
    }
    for name, make in shapes.items():
        timings = {}
        for n in (20_000, 40_000):
            text = make(n)
            runs = []
            for _ in range(3):
                start = time.perf_counter()
                redact_credential_text(text)
                runs.append(time.perf_counter() - start)
            timings[n] = min(runs)
        assert timings[40_000] < 1.0, (name, timings)
        assert timings[40_000] < 3 * max(timings[20_000], 0.005), (name, timings)


def test_model_dump_state_is_not_masked_in_place() -> None:
    class Info:
        repr = False

    class Model:
        model_fields = {"secret": Info(), "name": object()}

        def __init__(self) -> None:
            self.state = {"secret": "kept", "name": "n"}  # pragma: allowlist secret

        def model_dump(self) -> dict[str, str]:
            return self.state  # hands back its own state

    model = Model()
    out = redact_mapping_for_log({"m": model})
    assert out["m"]["secret"] == LOG_REDACTION_MARKER
    assert model.state == {"secret": "kept", "name": "n"}  # pragma: allowlist secret


_AH = [
    # a value on a deeper later line, a block header, folded Digest parameters
    ("Authorization:\n  |\n  Zq7xS\n  Zq7xT", "Authorization:\n  {M}"),
    ("Authorization:\n  |\n    Zq7xS", "Authorization:\n  {M}"),
    ('Authorization: Digest username="u",\n  response="Zq7xS"', "Authorization: {M}"),
    (
        'Authorization: Digest username="u", nonce="n",\n    response="Zq7xS", opaque="Zq7xT"',
        "Authorization: {M}",
    ),
    ("Authorization: Bearer\n  Zq7xS\n  Zq7xT", "Authorization: {M}"),
    (
        "Authorization: Bearer Zq7xS\r\n  Zq7xT\r\nOther: SAFE",
        "Authorization: {M}\r\nOther: SAFE",
    ),
    (
        "headers:\n  Authorization: Bearer Zq7xS\n    Zq7xT\n  Other: SAFE",
        "headers:\n  Authorization: {M}\n  Other: SAFE",
    ),
    ("proxyAuthorization: Bearer Zq7xS,\n  Zq7xT", "proxyAuthorization: {M}"),
    ("token: Bearer Zq7xS\n  Zq7xT\nname: SAFE", "token: {M}\nname: SAFE"),
]


@pytest.mark.parametrize(("text", "expected"), _AH)
def test_authorization_value_continues_over_deeper_lines(
    text: str, expected: str
) -> None:
    assert redact_credential_text(text) == expected.replace("{M}", M)


def test_authorization_trailing_comma_stays_when_nothing_follows() -> None:
    assert redact_credential_text("Authorization: Digest a=b,\nOther: SAFE") == (
        f"Authorization: {M},\nOther: SAFE"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("password: !!str ab}Zq7xTAIL", f"password: {M}"),
        ("api_key: Bearer ab}Zq7xTAIL", f"api_key: {M}"),
        ("api_key: &a ab}Zq7xTAIL", f"api_key: {M}"),
        ("token: Bearer ab}Zq7xTAIL\nname: SAFE", f"token: {M}\nname: SAFE"),
    ],
)
def test_tag_and_scheme_values_mask_the_whole_opaque_run(
    text: str, expected: str
) -> None:
    assert redact_credential_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"h": "api_key: |\\n  Zq7xS\\n  Zq7xT"}', f'{{"h": "api_key: {M}"}}'),
        (
            '{"h": "x\\n  api_key: |\\n    Zq7xS\\n  other: SAFE"}',
            f'{{"h": "x\\n  api_key: {M}\\n  other: SAFE"}}',
        ),
        ('{"h": "api_key: >-\\r\\n  Zq7xS"}', f'{{"h": "api_key: {M}"}}'),
    ],
)
def test_json_escaped_block_scalar_is_masked(text: str, expected: str) -> None:
    assert redact_credential_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # a scheme word opens a later line at the key's indent: still the value
        (
            "ProxyAuthorization: |2-\n  \nBasic Zq7xS\nINFO next",
            f"ProxyAuthorization: {M}\nINFO next",
        ),
        (
            "headers:\n  ProxyAuthorization: |\n\n  Bearer Zq7xS\n  INFO next",
            f"headers:\n  ProxyAuthorization: {M}\n  INFO next",
        ),
        # a JSON-escaped tab counts as indent, an escaped CRLF as one blank line
        (
            '{"h": "ProxyAuthorization: !!str\\n   |\\n  Bearer\\r\\n\\tZq7xS\\nINFO next"}',
            f'{{"h": "ProxyAuthorization: {M}\\nINFO next"}}',
        ),
    ],
)
def test_block_header_before_a_scheme_line_or_escaped_tab_is_masked(
    text: str, expected: str
) -> None:
    assert redact_credential_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # the key's column, not its line's indent, bounds a list-item value
        (
            "- token: |\n    S1\n    S2\n  user: visible\n- x: y",
            f"- token: {M}\n  user: visible\n- x: y",
        ),
        (
            "- token: Bearer S1\n  name: SAFE_SIB",
            f"- token: {M}\n  name: SAFE_SIB",
        ),
        (
            "- token: !!str S1\n    S2\n  name: SAFE_SIB",
            f"- token: {M}\n  name: SAFE_SIB",
        ),
        ("- - token: |\n      S1\n    sib: SAFE", f"- - token: {M}\n    sib: SAFE"),
        # a key after other text keeps its line's indent
        ("x=1 token: |\n  S1\nsib: SAFE", f"x=1 token: {M}\nsib: SAFE"),
    ],
)
def test_list_item_value_ends_at_the_first_line_no_deeper_than_the_key(
    text: str, expected: str
) -> None:
    assert redact_credential_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("password: &S1ANCHORONLY", f"password: {M}"),
        ("password: !S1TAGONLY\nnext: v", f"password: {M}\nnext: v"),
        ("password: S1\n  S2\nnext: v", f"password: {M}\nnext: v"),
        ("a:\n  password: S1\n    S2\n  b: v", f"a:\n  password: {M}\n  b: v"),
        # a tag's value on a deeper line is masked (kills "no tag extension")
        ("token: !!str S1\n  S2\nn: v", f"token: {M}\nn: v"),
        ("api_key: &a S1\n  S2\n  S3\nn: v", f"api_key: {M}\nn: v"),
        # a whole existing mask is kept; a mask with a tail glued on is not
        (f"token: !!str {M}", f"token: {M} {M}"),
        (f"token: !!str {M}ST12", f"token: {M}"),
        ("api_key: !!str ab}ST14", f"api_key: {M}"),
    ],
)
def test_plain_anchor_and_tag_values_are_masked_whole(text: str, expected: str) -> None:
    assert redact_credential_text(text) == expected


def test_line_start_lookup_is_linear_on_long_lf_text() -> None:
    shapes = {
        "scheme-lines": lambda n: "token: Bearer x\n" * (n // 16),
        "block-lines": lambda n: "api_key: |\n  S\n" * (n // 15),
        "list-keys": lambda n: "- token: |\n    S\n" * (n // 19),
    }
    for name, make in shapes.items():
        timings = {}
        for n in (1_000_000, 2_000_000):
            text = make(n)
            runs = []
            for _ in range(2):
                start = time.perf_counter()
                redact_credential_text(text)
                runs.append(time.perf_counter() - start)
            timings[n] = min(runs)
        # linear is ~2x for 2x the input; the quadratic scan back to offset 0 is ~4x
        assert timings[2_000_000] < 3 * timings[1_000_000], (name, timings)


_SV = "Zq7xSECRETvalue99"  # pragma: allowlist secret


@pytest.mark.parametrize(
    "text",
    [
        f"- Authorization:\n  {_SV}",
        f"- Proxy-Authorization:\n  {_SV}",
        f"headers:\n  - Authorization:\n    {_SV}",
        f"- token: !!str\n  {_SV}",
        f"- token: &a\n  {_SV}",
        "Authorization:\n" + " " * 5000 + _SV,
        "token: &a\n" + " " * 5000 + _SV,
        "token: !!str\n" + " " * 5000 + _SV,
    ],
    ids=lambda t: t if len(t) < 60 else f"{t[:12]!r}+{len(t)}chars",
)
def test_list_item_key_and_far_indent_values_are_masked(text: str) -> None:
    assert _SV not in redact_credential_text(text)


@pytest.mark.parametrize("indent", [2, 4])
def test_block_scalar_in_pretty_printed_json_string_is_masked(indent: int) -> None:
    for payload in (
        {"h": "api_key: |\n  S1\n  S2"},
        {"outer": {"h": "api_key: |\n  S1\n  S2"}},
    ):
        out = redact_credential_text(json.dumps(payload, indent=indent))
        assert "S1" not in out
        assert "S2" not in out


def test_escaped_quote_in_json_block_line_is_masked_and_json_stays_valid() -> None:
    text = json.dumps({"h": 'api_key: |\n  ab"S\n  more'})
    out = redact_credential_text(text)
    assert "S" not in out.replace("[REDACTED]", "").replace("api_key", "")
    assert "more" not in out
    json.loads(out)


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: Bearer ab}S1",
        "HTTP_AUTHORIZATION=Bearer ab}S1",
        "Proxy-Authorization: Basic ab}S1",
    ],
)
def test_header_value_is_masked_to_the_end_of_its_opaque_run(text: str) -> None:
    out = redact_credential_text(text)
    assert "S1" not in out
    assert "ab}" not in out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("password=&S1", f"password={M}"),
        ("DB_PASSWORD=&S1", f"DB_PASSWORD={M}"),
        ("api_key=&S1&x=1", f"api_key={M}"),
        ("password=!S1\n  S2\nn=1", f"password={M}\nn=1"),
    ],
)
def test_bare_property_after_equals_is_masked(text: str, expected: str) -> None:
    assert redact_credential_text(text) == expected


def test_bare_property_after_arrow_separator_is_not_a_property_mask() -> None:
    # `->` is not a key/value separator for a property value: unchanged by that path
    assert redact_credential_text("password -> &S1") == "password -> &S1"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"token= !!str\n  {M}{_SV}", f"token= {M}"),
        (f"token = &a\n  {M}{_SV}", f"token = {M}"),
        (f"token=!!str\n    {M}{_SV}\nnext=1", "token=[REDACTED]\nnext=1"),
        (f"token => !!str\n  {M}{_SV}", f"token => {M}"),
        (f"token=&a\n  '{M}'{_SV}", f"token={M}"),
    ],
)
def test_marker_glued_to_a_secret_after_a_property_header_is_masked(
    text: str, expected: str
) -> None:
    assert redact_credential_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "api_key: Bearer S1}token: Bearer SECRET2",
        "{x_api_key: Bearer S1}{token: Bearer SECRET6}",
        "token: !!str ab}password: SECRET4",
        "x-api-key: Bearer S1}secret: Token SECRET8",
        "password: S1}token: SECRETP",
        "Authorization: Bearer S1}token: Bearer SECRET9",
        "password: &a S1}api_key: SECRETQ",
        "token=S1}password=SECRETR",
    ],
)
def test_opaque_run_stops_before_the_next_credential_key(text: str) -> None:
    out = redact_credential_text(text)
    for leaked in ("S1", "SECRET"):
        assert leaked not in out, out


@pytest.mark.parametrize(
    "text",
    [
        "password: &S1CM, next: vis",
        "password: !S1CM, next: vis",
        "password: &" + "x" * 200 + " SECRETLONG",
        "password: !!str " + "x" * 200 + "\n  SECRETLONG",
        "password=&" + "x" * 200 + "\n  SECRETLONG",
    ],
)
def test_property_token_cap_does_not_unmask_the_value(text: str) -> None:
    out = redact_credential_text(text)
    for leaked in ("S1CM", "SECRETLONG"):
        assert leaked not in out, out


def test_escaped_lookback_does_not_cross_the_opening_quote_of_the_json_string() -> None:
    text = '{"msg": "boom\\n      at x", "cfg": "api_key: |\\n  SECRETJ1\\n  SECRETJ2"}'
    out = redact_credential_text(text)
    assert "SECRETJ1" not in out
    assert "SECRETJ2" not in out


def test_property_token_scan_ratio_is_linear() -> None:
    def run(n: int) -> float:
        text = "password:!x," * n
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            redact_credential_text(text)
            best = min(best, time.perf_counter() - start)
        return best

    small, large = run(1_500), run(6_000)
    assert large / max(small, 1e-3) < 9, (small, large)  # 4x input
