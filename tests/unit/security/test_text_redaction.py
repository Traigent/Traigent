"""Tests for traigent.security.redaction."""

from __future__ import annotations

import time

import pytest

from traigent.security.redaction import (
    CONTENT_KEY_FRAGMENTS,
    CREDENTIAL_KEY_FRAGMENTS,
    _normalize_key_name,
    is_content_key_name,
    is_credential_key_name,
    is_numeric_token_telemetry,
    redact_credential_text,
    redact_mapping_for_log,
    redact_sensitive_data,
    redact_sensitive_text,
)


class TestCreditCardRedaction:
    @pytest.mark.parametrize(
        "pan",
        [
            "4111-1111-1111-1111",  # Visa test PAN, valid Luhn
            "4111111111111111",  # same without separators
            "4111 1111 1111 1111",  # space separators
            "5555555555554444",  # Mastercard test PAN, valid Luhn
            "378282246310005",  # Amex test PAN, valid Luhn
        ],
    )
    def test_valid_pan_is_redacted(self, pan: str) -> None:
        out = redact_sensitive_text(f"card: {pan} end")
        assert "[REDACTED:credit_card]" in out
        assert pan not in out

    @pytest.mark.parametrize(
        "timestamp",
        [
            "20260523-010956",  # YYYYMMDD-HHMMSS — was the false positive
            "20260524-210743",  # valid Luhn if separators are stripped
            "walkthrough-mock-tiny-20260523-010956-abc123",
            "walkthrough-mock-tiny-20260524-210743-abc123",
            "logs-2026-05-23-01-09-56",
        ],
    )
    def test_timestamp_is_not_redacted(self, timestamp: str) -> None:
        out = redact_sensitive_text(timestamp)
        assert "REDACTED" not in out, f"timestamp false-positive: {out!r}"

    def test_random_luhn_failing_digit_run_not_redacted(self) -> None:
        # Sequential digits — does NOT pass Luhn
        out = redact_sensitive_text("order id 1234567890123 created")
        assert "REDACTED" not in out


class TestOtherPatternsStillWork:
    def test_email_redacted(self) -> None:
        assert "[REDACTED:email]" in redact_sensitive_text("contact: alice@example.com")

    def test_ssn_redacted(self) -> None:
        assert "[REDACTED:ssn]" in redact_sensitive_text("ssn 123-45-6789")

    def test_bearer_token_redacted(self) -> None:
        assert "[REDACTED:bearer_token]" in redact_sensitive_text(
            "Bearer eyJhbGciOiJIUzI1NiIs"
        )

    def test_api_key_redacted(self) -> None:
        assert "[REDACTED:api_key]" in redact_sensitive_text(
            "X-Api-Key: sk-abcd1234abcd1234"
        )


class TestCanonicalKeyNameSets:
    """The two canonical key-name sets consumed by the three
    formerly-divergent SDK sanitizers (dataset_converter, observability
    decorators, agent_spans). See issue #1649.

    Deliberately two tiers: the credential set applies on every sanitizer
    path; the content-marker set only where content-shaped fields must be
    dropped entirely (agent_spans) — NOT on tuned-config surfaces, where a
    key literally named "prompt" is a variant label the portal must show.
    """

    @pytest.mark.parametrize(
        "key",
        [
            # Union member from traigent.cloud.dataset_converter's old regex
            "authorization",
            "credit_card",
            "creditcard",
            # Union member from traigent.observability.decorators' old list
            "credential",
            "private_key",
            "apikey",
            "auth_header",
            "password",
            "secret",
            "token",
        ],
    )
    def test_credential_union_member_flagged(self, key: str) -> None:
        assert is_credential_key_name(key) is True

    @pytest.mark.parametrize(
        "key",
        ["prompt", "response", "actual_output", "expected", "completion", "output"],
    )
    def test_content_marker_flagged_as_content_not_credential(self, key: str) -> None:
        assert is_content_key_name(key) is True
        # Content markers must NOT be treated as credentials — tuned config
        # variables are routinely named "prompt"/"response_format" etc.
        assert is_credential_key_name(key) is False

    def test_ordinary_key_not_flagged(self) -> None:
        assert is_credential_key_name("model_name") is False
        assert is_content_key_name("model_name") is False
        assert is_credential_key_name("safe_score") is False
        assert is_content_key_name("safe_score") is False

    def test_fragment_sets_are_frozen_nonempty_and_disjoint(self) -> None:
        assert isinstance(CREDENTIAL_KEY_FRAGMENTS, frozenset)
        assert isinstance(CONTENT_KEY_FRAGMENTS, frozenset)
        assert CREDENTIAL_KEY_FRAGMENTS
        assert CONTENT_KEY_FRAGMENTS
        assert not (CREDENTIAL_KEY_FRAGMENTS & CONTENT_KEY_FRAGMENTS)


class TestNestedRedaction:
    def test_dict_recursive(self) -> None:
        out = redact_sensitive_data({"k": "alice@example.com", "n": 1})
        assert out["k"] == "[REDACTED:email]"
        assert out["n"] == 1

    def test_credential_key_redacts_low_entropy_value(self) -> None:
        out = redact_sensitive_data(
            {
                "metadata": {
                    "api_key": "top-secret",  # pragma: allowlist secret
                    "prompt": "variant-a",
                }
            },
            redact_credential_keys=True,
        )

        assert out["metadata"]["api_key"] == "[REDACTED]"
        assert out["metadata"]["prompt"] == "variant-a"

    def test_numeric_token_counts_survive_credential_key_match(self) -> None:
        """`is_credential_key_name` matches the substring ``token``, so
        ``*_tokens`` telemetry keys trip the credential check. M5: numeric
        values under such keys survive ONLY at the approved exemption paths
        -- ``usage.{prompt_tokens,completion_tokens,total_tokens}`` and a
        bare ``max_tokens`` -- not merely by being numeric (see
        `test_numeric_secret_under_credential_key_is_masked` and
        `TestApprovedNumericCounterExemption` for the negative cases)."""
        out = redact_sensitive_data(
            {
                "usage": {
                    "total_tokens": 1234,
                    "max_tokens": 4096,
                    "prompt_tokens": 50,
                    "completion_tokens": 7,
                },
                "credentials": {
                    "api_key": "mylowentropykey"  # pragma: allowlist secret
                },  # pragma: allowlist secret
            },
            redact_credential_keys=True,
        )

        assert out["usage"] == {
            "total_tokens": 1234,
            "max_tokens": 4096,
            "prompt_tokens": 50,
            "completion_tokens": 7,
        }
        # Nested string secret under a credential key is still masked.
        assert out["credentials"]["api_key"] == "[REDACTED]"

    def test_secret_nested_in_credential_key_container_is_masked(self) -> None:
        """A secret one level down under a credential key -- as a dict or list
        value -- must not slip through under an innocuous inner key."""
        out = redact_sensitive_data(
            {
                "api_key": {"value": "mylowentropykey"},  # pragma: allowlist secret
                "authorization": ["mylowentropykey", 5],  # pragma: allowlist secret
            },
            redact_credential_keys=True,
        )
        assert out["api_key"]["value"] == "[REDACTED]"
        # M5: sensitivity is inherited by every descendant under a credential
        # key -- both string and numeric leaves are masked; only booleans and
        # None pass through unchanged (see the sibling class below).
        assert out["authorization"] == ["[REDACTED]", "[REDACTED]"]

    def test_redacted_prefixed_value_is_not_trusted(self) -> None:
        """A value crafted to start with ``[REDACTED`` must NOT be passed
        through as already-safe (that was a bypass)."""
        out = redact_sensitive_data(
            {"api_key": "[REDACTED]stillsecret"},  # pragma: allowlist secret
            redact_credential_keys=True,
        )
        assert out["api_key"] == "[REDACTED]"
        assert "stillsecret" not in out["api_key"]

    def test_mixed_matched_and_unmatched_secret_is_fully_masked(self) -> None:
        """Under a credential key the whole string is masked -- partial
        value-regex redaction would leak the adjacent unmatched portion."""
        out = redact_sensitive_data(
            {
                "api_key": "mylowentropykey sk-abcd1234abcd1234"  # pragma: allowlist secret
            },  # pragma: allowlist secret
            redact_credential_keys=True,
        )
        assert out["api_key"] == "[REDACTED]"
        assert "mylowentropykey" not in out["api_key"]

    def test_default_does_not_redact_by_key_name(self) -> None:
        """Key-name redaction is OPT-IN. By default (typed/bounded call sites)
        a value under a credential-substring key is only value-scanned, so
        legitimate non-secret fields such as ``auth_source: "device"`` or a
        numeric-shaped string survive -- avoiding the ``auth``/``token``
        substring over-redaction."""
        out = redact_sensitive_data({"auth_source": "device", "token_type": "Bearer"})
        assert out["auth_source"] == "device"
        assert out["token_type"] == "Bearer"

        # ...but with the opt-in flag, the same fields are masked (egress bag).
        hardened = redact_sensitive_data(
            {"auth_source": "device"}, redact_credential_keys=True
        )
        assert hardened["auth_source"] == "[REDACTED]"

    def test_numeric_secret_under_credential_key_is_masked(
        self,
    ) -> None:
        """M5 fix (was a documented limitation): a numeric-valued secret
        under a credential-shaped key (e.g. a PIN-like password, or a PAN
        stored as an int) is masked just like a string secret. Real usage
        counters survive only at the approved M5 exemption paths -- see
        `TestApprovedNumericCounterExemption` below -- never merely by
        being numeric."""
        out = redact_sensitive_data(
            {
                "password": 123456,
                "api_key": "sk-secretstring",  # pragma: allowlist secret
            },  # pragma: allowlist secret
            redact_credential_keys=True,
        )
        assert out["api_key"] == "[REDACTED]"
        assert out["password"] == "[REDACTED]"

    def test_list_recursive(self) -> None:
        out = redact_sensitive_data(["alice@example.com", "plain"])
        assert out[0] == "[REDACTED:email]"
        assert out[1] == "plain"

    def test_none_passthrough(self) -> None:
        assert redact_sensitive_text(None) is None

    def test_bool_and_none_under_credential_key_are_unchanged(self) -> None:
        """M5: only strings and numbers are masked under a credential-like
        key; booleans and ``None`` pass through unchanged."""
        out = redact_sensitive_data(
            {"api_key": {"is_active": True, "rotated": False, "backup": None}},
            redact_credential_keys=True,
        )
        assert out["api_key"] == {
            "is_active": True,
            "rotated": False,
            "backup": None,
        }

    def test_cookie_key_is_credential_like(self) -> None:
        """M5: the union of both SDKs' key-root lists includes ``cookie``."""
        assert is_credential_key_name("cookie")
        assert is_credential_key_name("session_cookie")
        out = redact_sensitive_data(
            {"cookie": "sessionid=abc123"}, redact_credential_keys=True
        )
        assert out["cookie"] == "[REDACTED]"


class TestB1NormalizationAndAuthPrefix:
    """ADDENDUM R3 B1: normalization strips EVERY character outside
    [a-z0-9] (not just "_"/"-"/"."), canonical roots match as SUBSTRINGS,
    and `auth` is the one exception -- it matches as a PREFIX of the
    normalized key only. astra's second REJECT (out-astra-privacy-r2.md
    finding 5) confirmed Python previously matched `auth` anywhere
    (over-redacting a plausible non-secret key like `oauthClient`) and
    normalized only "_-." (under-normalizing a key like `private.key`
    spelled with a different punctuation mix than the roots covered)."""

    @pytest.mark.parametrize(
        ("raw", "normalized"),
        [
            ("private_key", "privatekey"),
            ("privateKey", "privatekey"),
            ("private-key", "privatekey"),
            ("private.key", "privatekey"),
            ("private key", "privatekey"),
            ("PRIVATE__KEY!!", "privatekey"),
            ("api-Key_1", "apikey1"),
        ],
    )
    def test_normalize_strips_every_non_alphanumeric_character(
        self, raw: str, normalized: str
    ) -> None:
        assert _normalize_key_name(raw) == normalized

    @pytest.mark.parametrize(
        "key",
        [
            "auth",
            "authorization",
            "authStuff",
            "auth_header",
            "AUTH-STUFF",
            "auth.header",
        ],
    )
    def test_auth_prefix_matches_are_flagged(self, key: str) -> None:
        assert is_credential_key_name(key) is True

    @pytest.mark.parametrize(
        "key",
        [
            "oauthClient",
            "oauth_client",
            "coauthor",
            "unauthorized_count",  # starts with "un", not "auth"
        ],
    )
    def test_auth_substring_not_at_prefix_is_not_flagged_by_auth_rule(
        self, key: str
    ) -> None:
        """None of these normalized keys START with "auth", so the auth
        PREFIX rule does not flag them. `unauthorized_count` also does not
        substring-match any other canonical root (it is not "authorized"
        with an auth-prefix; the normalized form is "unauthorizedcount",
        which starts with "un", not "auth")."""
        assert is_credential_key_name(key) is False

    @pytest.mark.parametrize(
        "key",
        ["nested_pwd", "top.nested_pwd", "nested-pwd-value"],
    )
    def test_pwd_root_matches_as_substring_anywhere(self, key: str) -> None:
        assert is_credential_key_name(key) is True

    @pytest.mark.parametrize(
        "key",
        ["nested_access_key", "the_access_key_here"],
    )
    def test_accesskey_root_matches_as_substring_anywhere(self, key: str) -> None:
        assert is_credential_key_name(key) is True

    def test_auth_root_is_not_in_the_substring_set(self) -> None:
        assert "auth" not in CREDENTIAL_KEY_FRAGMENTS

    @pytest.mark.parametrize("key", ["pass", "Pass", "PASS", "  pass  "])
    def test_pass_exact_match_is_flagged(self, key: str) -> None:
        """ADDENDUM R3.1 (captain ruling, TS parity): `pass` is a common
        password field name and must be masked -- but as an EXACT match of
        the normalized key, never a substring root (see
        `test_pass_substring_is_not_flagged` below)."""
        assert is_credential_key_name(key) is True

    @pytest.mark.parametrize("key", ["passenger", "bypass", "passthrough", "compass"])
    def test_pass_substring_is_not_flagged(self, key: str) -> None:
        """`pass` (ADDENDUM R3.1) matches by EXACT normalized-key equality
        only, unlike every root in `CREDENTIAL_KEY_FRAGMENTS` (substring
        roots) -- a substring match would over-redact ordinary,
        non-secret keys that merely contain the word "pass"."""
        assert is_credential_key_name(key) is False

    @pytest.mark.parametrize("key", ["oauthAuthorization", "pre_authorization"])
    def test_authorization_is_not_a_substring_root(self, key: str) -> None:
        """ADDENDUM R3.1 (parity confirmation): `authorization` is not a
        substring root in Python either -- only the `auth` PREFIX rule
        applies, and neither normalized key here starts with "auth"."""
        assert is_credential_key_name(key) is False


class TestApprovedNumericCounterExemption:
    """M5: the exemption is scoped to exact (parent, key) shapes -- never to
    "any number under a credential-like key" -- so a numeric secret cannot
    hide behind a plausible-looking counter key name."""

    def test_usage_counters_survive_only_directly_under_usage(self) -> None:
        out = redact_sensitive_data(
            {
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 20,
                    "total_tokens": 70,
                },
                # Same key name, wrong parent: NOT exempt.
                "total_tokens": 999,
                "billing": {"total_tokens": 111},
            },
            redact_credential_keys=True,
        )
        assert out["usage"] == {
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "total_tokens": 70,
        }
        assert out["total_tokens"] == "[REDACTED]"
        assert out["billing"]["total_tokens"] == "[REDACTED]"

    def test_max_tokens_survives_at_any_parent(self) -> None:
        out = redact_sensitive_data(
            {
                "max_tokens": 4096,
                "model_parameters": {"max_tokens": 2048},
            },
            redact_credential_keys=True,
        )
        assert out["max_tokens"] == 4096
        assert out["model_parameters"]["max_tokens"] == 2048

    def test_exemption_nested_inside_credential_subtree_is_not_honored(self) -> None:
        """A `usage.total_tokens`-shaped value nested inside an already
        credential-flagged subtree (e.g. under ``api_key``) is adversarial
        shaped, not legitimate telemetry -- it stays masked."""
        out = redact_sensitive_data(
            {"api_key": {"usage": {"total_tokens": 5}}},
            redact_credential_keys=True,
        )
        assert out["api_key"]["usage"]["total_tokens"] == "[REDACTED]"

    def test_non_numeric_value_at_approved_path_is_still_masked(self) -> None:
        """A stray string at an approved path is masked, safe-side -- the
        exemption is for numeric telemetry, not for the key name alone."""
        out = redact_sensitive_data(
            {"usage": {"total_tokens": "not-a-number"}},
            redact_credential_keys=True,
        )
        assert out["usage"]["total_tokens"] == "[REDACTED]"


_UNTERMINATED = "Uq2UNTERMINATEDsecretVAL9"  # pragma: allowlist secret


class TestUnterminatedQuotedValue:
    @pytest.mark.parametrize(
        "text",
        [
            f'error: {{"password": "{_UNTERMINATED}',
            f'password="{_UNTERMINATED}',
            f'api_key="{_UNTERMINATED} (truncated',
            f"api_key='{_UNTERMINATED} (truncated",
            f"curl --password '{_UNTERMINATED}",
            f'curl --password "{_UNTERMINATED}',
            f'https://h/x?password="{_UNTERMINATED}',
            f'"secret": "{_UNTERMINATED}\nnext line',
        ],
    )
    def test_value_without_closing_quote_is_masked(self, text: str) -> None:
        assert _UNTERMINATED not in redact_credential_text(text)
        assert _UNTERMINATED not in redact_sensitive_text(text)

    def test_next_line_is_left_alone(self) -> None:
        out = redact_credential_text(f'password="{_UNTERMINATED}\nmodel=gpt-4o')
        assert _UNTERMINATED not in out
        assert "model=gpt-4o" in out


_TELEMETRY_KEYS = [
    "token_breakdown",
    "prompt_token_count",
    "input_token_count",
    "output_token_count",
    "total_token_count",
    "token_cost",
    "cost_per_token",
    "tokens_in",
    "tokens_out",
    "tokens_total",
    "max_new_tokens",
    "context_tokens",
    "prompt_tokens_details",
    "completion_tokens_details",
    "input_tokens_details",
    "accepted_prediction_tokens",
    "rejected_prediction_tokens",
]


class TestTokenUsageTelemetry:
    @pytest.mark.parametrize("key", _TELEMETRY_KEYS)
    def test_numbers_kept_strings_masked(self, key: str) -> None:
        assert redact_mapping_for_log({key: 512}) == {key: 512}
        assert redact_mapping_for_log({key: 0.25}) == {key: 0.25}
        assert redact_mapping_for_log({key: {"a": 1, "b": {"c": None}}}) == {
            key: {"a": 1, "b": {"c": None}}
        }
        masked = redact_mapping_for_log({key: "Ss9STRINGsecret"})
        assert "Ss9STRINGsecret" not in str(masked)
        mixed = redact_mapping_for_log({key: {"a": 1, "b": "Ss9STRINGsecret"}})
        assert "Ss9STRINGsecret" not in str(mixed)

    def test_usage_shapes_survive(self) -> None:
        usage = {
            "usage": {
                "prompt_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens_details": {"reasoning_tokens": 3},
            },
            "tokens": {"input": None, "output": 7},
        }
        assert redact_mapping_for_log(usage) == usage

    @pytest.mark.parametrize(
        "key", ["tokenSecret", "api_tokens", "tokens", "refresh_tokens", "tokenString"]
    )
    def test_string_values_stay_masked(self, key: str) -> None:
        assert redact_mapping_for_log({key: "Ss9STRINGsecret"}) == {
            key: "***REDACTED***"
        }

    @pytest.mark.parametrize(
        "key", ["token", "access_token", "apiToken", "tokenSecret", "api_key"]
    )
    def test_credential_names_stay_masked_even_when_numeric(self, key: str) -> None:
        assert redact_mapping_for_log({key: 123456}) == {key: "***REDACTED***"}
        assert not is_numeric_token_telemetry(key, 123456)

    def test_name_value_record_masks_value(self) -> None:
        data = {
            "variables": [
                {"name": "api_key", "value": "Ss9STRINGsecret"},
                {"name": "model", "value": "gpt-4o"},
            ]
        }
        out = redact_mapping_for_log(data)
        assert out["variables"][0]["value"] == "***REDACTED***"
        assert out["variables"][1]["value"] == "gpt-4o"

    def test_bool_leaf_is_not_a_number(self) -> None:
        assert redact_mapping_for_log({"tokens": {"a": True}}) == {
            "tokens": {"a": True}
        }
        assert not is_numeric_token_telemetry("tokens", {"a": True})


class TestGluedPropertyValue:
    @pytest.mark.parametrize("fn", [redact_credential_text, redact_sensitive_text])
    @pytest.mark.parametrize(
        "text",
        [
            "password: &S1,Zq7xSECRET",
            "password: &S1;Zq7xSECRET",
            "password: !tag,Zq7xSECRET",
            "api_key=&S1,Zq7xSECRET",
            "x=1 password: &a,Zq7xSECRET",
        ],
    )
    def test_property_glued_to_value_masks_whole_run(self, fn, text: str) -> None:
        assert "Zq7xSECRET" not in fn(text)


class TestJoinedEmailAddresses:
    @pytest.mark.parametrize("joiner", ["%2C", "+", "-", ".", "%", "%3B", ",", " "])
    def test_every_joined_address_is_masked(self, joiner: str) -> None:
        text = joiner.join(
            ["alice@example.com", "bob@example.org", "carol@example.net"]
        )
        redacted = redact_sensitive_text(f"to={text} end")
        for name in ("alice", "bob", "carol"):
            assert name not in redacted
        assert "example" not in redacted
        assert redacted.endswith(" end")

    def test_text_around_one_address_is_kept(self) -> None:
        assert (
            redact_sensitive_text("mail alice@example.com, then wait")
            == "mail [REDACTED:email], then wait"
        )

    def test_long_joined_text_stays_linear(self) -> None:
        # Quadratic matching would need minutes here; the limit is only a backstop.
        started = time.perf_counter()
        for unit in ("a@b.co", "a@b.co%", "a.", "a@", "a@b."):
            redact_sensitive_text(unit * 20_000)
        assert time.perf_counter() - started < 30
