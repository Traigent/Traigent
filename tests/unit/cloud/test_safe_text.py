"""scrub_credentials removes URL userinfo, key shapes and known values (#3328)."""

from __future__ import annotations

import pytest

from traigent.cloud._safe_text import scrub_credentials

USER = "LEAKUSER"
PASSWORD = "LEAKPASS0"  # pragma: allowlist secret


@pytest.mark.parametrize(
    "text",
    [
        f"http://{USER}:{PASSWORD}@proxy:3128",
        f"http:/{USER}:{PASSWORD}@proxy:3128",
        f"HTTPS://{USER}:{PASSWORD}@proxy:3128",
        f"socks5h://{USER}:{PASSWORD}@proxy:1080/path",
        f"{USER}:{PASSWORD}@proxy:3128",
        f"//{USER}:{PASSWORD}@proxy:3128",
        f"proxy 'http://{USER}:{PASSWORD}@h:1' failed",
        f"http://{USER}:pa'{PASSWORD}@proxy:3128",
        f"http:/{USER}:pw/{PASSWORD}'@proxy",
    ],
    ids=[
        "http",
        "one-slash",
        "upper-https",
        "socks5h",
        "scheme-less",
        "double-slash",
        "quoted",
        "apostrophe",
        "slash-quote",
    ],
)
def test_url_userinfo_is_removed_for_any_spelling(text: str) -> None:
    out = scrub_credentials(text)

    leaked = USER in out or PASSWORD in out
    assert not leaked, "userinfo survived scrubbing"
    keeps_host = "proxy" in out or "h:1" in out
    assert keeps_host, "host was removed along with userinfo"
    leaked_fragment = "pa'" in out or "pw/" in out
    assert not leaked_fragment, "part of the userinfo survived scrubbing"


@pytest.mark.parametrize("prefix", ["uk_", "tg_", "tk_", "sk_", "ak_"])
def test_key_shapes_are_removed(prefix: str) -> None:
    key = prefix + "a1b2c3d4e5f6g7h8i9"  # pragma: allowlist secret

    out = scrub_credentials(f"rejected {key} today")

    survived = key in out
    assert not survived, "key shape survived scrubbing"
    assert "rejected" in out, "surrounding text was lost"


def test_known_values_are_removed_literally() -> None:
    out = scrub_credentials("value=ab+c.d? end", known=("ab+c.d?", None, ""))

    survived = "ab+c.d?" in out
    assert not survived, "known value survived scrubbing"
    assert out.endswith("end"), "surrounding text was lost"


def test_plain_text_is_unchanged() -> None:
    text = "proxy URL with no authority: 'http:/no-authority'"

    unchanged = scrub_credentials(text) == text
    assert unchanged, "text without credentials was altered"


@pytest.mark.parametrize(
    "text",
    [
        "api_key_tk_a1b2c3d4e5f6g7h8i9",
        "sk__a1b2c3d4e5f6g7h8i9",
        "x-tg_a1b2c3d4e5f6g7h8i9",
    ],
    ids=["glued-after-word", "underscore-payload", "after-hyphen"],
)
def test_keys_glued_after_other_text_are_removed(text: str) -> None:
    out = scrub_credentials(text)

    survived = "a1b2c3d4e5f6g7h8i9" in out
    assert not survived, "key payload survived scrubbing"


@pytest.mark.parametrize(
    "text",
    ["abctk_a1b2c3d4e5f6g7h8i9", "9sk__a1b2c3d4e5f6g7h8i9"],
    ids=["letters-then-key", "digit-then-key"],
)
def test_key_glued_after_a_letter_or_digit_is_removed(text: str) -> None:
    out = scrub_credentials(text)

    survived = "a1b2c3d4e5f6g7h8i9" in out
    assert not survived, "glued key payload survived scrubbing"


def test_safe_foreign_text_drops_text_with_a_remaining_at_sign() -> None:
    from traigent.cloud._safe_text import safe_foreign_text

    out = safe_foreign_text("bad proxy 123:my pass@proxy:99999", label="ValueError")

    is_fixed = out == "ValueError: details hidden (possible credentials)"
    assert is_fixed, "text with a remaining @ was not replaced by the fixed message"


def test_safe_foreign_text_keeps_text_without_an_at_sign() -> None:
    from traigent.cloud._safe_text import safe_foreign_text

    text = "connection refused"

    kept = safe_foreign_text(text, label="URLError") == text
    assert kept, "text without credentials was altered"


@pytest.mark.parametrize(
    "text",
    ["a\\u0040b", "a\\U0040b", "a\\x40b", "a&#64;b", "a&#x40;b", "a&#X40;b", "a%40b"],
    ids=[
        "json",
        "json-upper",
        "hex",
        "entity",
        "hex-entity",
        "hex-entity-upper",
        "percent",
    ],
)
def test_safe_foreign_text_fails_closed_on_escaped_at_sign(text: str) -> None:
    from traigent.cloud._safe_text import safe_foreign_text

    out = safe_foreign_text(text, label="X")

    is_fixed = out == "X: details hidden (possible credentials)"
    assert is_fixed, "escaped @ was not replaced by the fixed message"


class TestUserinfoPatternLinearTime:
    """The userinfo pattern must not backtrack super-linearly (Sonar S8786)."""

    def test_adversarial_long_input_without_at_is_fast(self) -> None:
        import time

        from traigent.cloud._safe_text import scrub_credentials

        text = "a" * 200_000
        start = time.perf_counter()
        assert scrub_credentials(text) == text
        assert time.perf_counter() - start < 2.0

    def test_adversarial_long_run_ending_in_at_is_fast(self) -> None:
        import time

        from traigent.cloud._safe_text import scrub_credentials

        start = time.perf_counter()
        assert scrub_credentials("x:/" * 60_000 + "@h") == "[REDACTED]@h"
        assert time.perf_counter() - start < 2.0

    def test_matches_equal_the_previous_pattern(self) -> None:
        import re

        from traigent.cloud._safe_text import _redact_userinfo

        old = re.compile(r"(?:[A-Za-z][A-Za-z0-9+.\-]*:/*|//)?[^\s@]+@")
        samples = [
            "https://user:pw@host/x",  # pragma: allowlist secret
            "http:/u:p@h",
            "//u:p@h",
            "u:p@h and v@w",
            "a b@c",
            "@@",
            "x@@y@",
            "no creds here",
            "ftp://a'b\"c/d:e@host",
            "tab\tuser@h\nline2:p@q",
            "",
            "a@b@c",
            "u:p@h @x",
        ]
        for text in samples:
            assert _redact_userinfo(text) == old.sub("[REDACTED]@", text), text
