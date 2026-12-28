"""A diagnostic word, placeholder, call or existing mask is exempt only when it ENDS the value.

``password: none)TAIL``: the exemption is for the whole value, so closers glued to more
text (``)TAIL``) mean the value is not a diagnostic and the run is masked. Separators
(``, ; & " '``) and whitespace end a value for masked and exempt values alike (contract
tests below); a double-JSON-encoded block scalar is a documented residual.
"""

from __future__ import annotations

import itertools
import json
import re
import time

import pytest

from traigent.security import redaction
from traigent.security.redaction import redact_credential_text, redact_sensitive_text

REDACTORS = [redact_credential_text, redact_sensitive_text]

EXEMPT_VALUES = ["none", "missing", "${X}", "<your key>", "f()", "[REDACTED]"]
CLOSER_TAILS = [")TAIL", "]TAIL", "}TAIL", "))TAIL", ").TAIL"]


@pytest.mark.parametrize("redact", REDACTORS)
@pytest.mark.parametrize("value", EXEMPT_VALUES)
@pytest.mark.parametrize("tail", CLOSER_TAILS)
@pytest.mark.parametrize("key", ["password: ", "token:", "api_key: "])
def test_exempt_value_glued_to_closers_and_text_masks_the_text(
    redact, value: str, tail: str, key: str
) -> None:
    out = redact(f"{key}{value}{tail}")
    assert "TAIL" not in out, out


@pytest.mark.parametrize("redact", REDACTORS)
@pytest.mark.parametrize(
    "text",
    [
        "password: none)",
        "password: none) tail",
        "error(password: missing) while connecting",
        "password: missing (see docs)",
        "password: none, user: bob",
        "invalid password: expired",
        "api_key: <your key>",
        "api_key: ${X}) next",
        "token: f()) next",
        "password: [REDACTED]) next",
        "password: none.",
        "password: none)\nuser: bob",
    ],
)
def test_readable_controls_keep_their_exemption(redact, text: str) -> None:
    assert redact(text) == text


@pytest.mark.parametrize("redact", REDACTORS)
def test_chained_header_value_cut_before_next_key_masks_the_tail(redact) -> None:
    out = redact("api_key: Bearer ab}x/token:none)TAIL")
    assert "TAIL" not in out, out
    assert out.startswith("api_key: [REDACTED]"), out


@pytest.mark.parametrize("redact", REDACTORS)
@pytest.mark.parametrize(
    "text",
    [
        "password: )SECRET",
        "password: ]SECRET",
        "password: }SECRET",
        "password=)SECRET",
        "password: )))SECRET",
        "password: &}SECRET",
        "password: !)SECRET",
        "password: &S1 , SECRET",
        "password: &ab\x0bSECRET",
        "password: &ab\xa0SECRET",
    ],
)
def test_value_opening_with_a_closer_or_property_glued_to_text_is_masked(
    redact, text: str
) -> None:
    out = redact(text)
    assert "SECRET" not in out, out


@pytest.mark.parametrize("redact", REDACTORS)
@pytest.mark.parametrize(
    "text", ["password: )", "(password: )", "password: }", "foo(password=) x"]
)
def test_lone_closer_value_is_left_readable(redact, text: str) -> None:
    assert redact(text) == text


# Contract: ``, ; & " '`` and Unicode whitespace END a value, for masked values
# (``[REDACTED],SECRET``) and for the forms below alike. These pin the documented
# residual: text after such a separator is a different field, not part of the value.
@pytest.mark.parametrize("redact", REDACTORS)
@pytest.mark.parametrize(
    "text, expected",
    [
        ("password: abc,SECRET", "password: [REDACTED],SECRET"),
        ("password: abc;SECRET", "password: [REDACTED];SECRET"),
        ("password: abc\xa0SECRET", "password: [REDACTED]\xa0SECRET"),
        ("password: abc\u2028SECRET", "password: [REDACTED]\u2028SECRET"),
        ("password: ,SECRET", "password: ,SECRET"),
        ("password: ;SECRET", "password: ;SECRET"),
        ("password: &,SECRET", "password: &,SECRET"),
        ("password: none,SECRET", "password: none,SECRET"),
        ("password: none;SECRET", "password: none;SECRET"),
    ],
)
def test_separators_and_unicode_whitespace_end_a_value_by_contract(
    redact, text: str, expected: str
) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize("redact", REDACTORS)
def test_double_json_encoded_block_scalar_is_a_documented_residual(redact) -> None:
    inner = json.dumps(
        {"a": "q\n          deep", "b": "  token: |\n    S1\n  user: bob"}
    )
    out = redact(json.dumps(inner))
    # Not parsed past one JSON layer: pinned so a change is noticed, not endorsed.
    assert "S1" in out, out


def _after_last_open_quote_loop(text: str, low: int, key_start: int) -> int:
    """The loop ``_after_last_open_quote`` used before it became one regex scan."""
    hi = key_start
    while True:
        q = text.rfind('"', low, hi)
        if q < 0:
            return low
        slashes = 0
        while q - slashes - 1 >= low and text[q - slashes - 1] == "\\":
            slashes += 1
        if slashes % 2 == 0:
            return q + 1
        hi = q


def test_after_last_open_quote_matches_the_reference_loop() -> None:
    for n in range(0, 8):
        for chars in itertools.product('\\"a\n', repeat=n):
            text = "".join(chars)
            for low in range(len(text) + 1):
                for key_start in range(low, len(text) + 1):
                    assert redaction._after_last_open_quote(
                        text, low, key_start
                    ) == _after_last_open_quote_loop(text, low, key_start), (
                        text,
                        low,
                        key_start,
                    )


def test_dense_escaped_quote_run_is_fast() -> None:
    text = '{"x": "' + ('\\"a' * 70_000) + ' token: abc"}'
    start = time.perf_counter()
    out = redact_credential_text(text)
    assert time.perf_counter() - start < 0.5
    assert re.search(r"token: \[REDACTED\]", out)
