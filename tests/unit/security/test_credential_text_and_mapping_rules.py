"""Follow-up guards for the text and mapping redactors."""

from __future__ import annotations

import dataclasses
import json
import time

import pytest

from traigent.security.redaction import (
    credential_record_value_keys,
    redact_credential_text,
    redact_mapping_for_log,
)
from traigent.utils.optimization_logger import sanitize_for_logging

C = "Zq9CANARYsecretVALUE77"  # pragma: allowlist secret
MASK = "***REDACTED***"


class TestCliFlagUnterminatedQuote:
    def test_non_secret_unterminated_quote_does_not_hide_later_secret_flag(
        self,
    ) -> None:
        out = redact_credential_text(f'run --name "my run --password {C}')
        assert C not in out
        assert out.startswith('run --name "my run --password')

    def test_non_secret_flag_value_is_kept(self) -> None:
        assert redact_credential_text("run --name demo --mode fast") == (
            "run --name demo --mode fast"
        )

    def test_terminated_non_secret_value_then_secret_flag(self) -> None:
        out = redact_credential_text(f'run --name "my run" --password {C}')
        assert C not in out and '--name "my run"' in out

    def test_secret_flag_unterminated_quote_masks_to_end_of_line(self) -> None:
        assert C not in redact_credential_text(f'run --password "{C}')


class TestEscapedQuoteText:
    @pytest.mark.parametrize("levels", [1, 2, 3, 4, 5])
    def test_json_encoded_json_is_masked(self, levels: int) -> None:
        text = json.dumps({"api_key": C, "model": "m1"})
        for _ in range(levels):
            text = json.dumps(text)
        out = redact_credential_text(text)
        assert C not in out
        assert "m1" in out

    def test_escaped_authorization_header(self) -> None:
        text = json.dumps(json.dumps({"Authorization": f"Bearer {C}"}))
        assert C not in redact_credential_text(text)

    def test_escaped_unterminated_value_masks_to_end_of_line(self) -> None:
        assert C not in redact_credential_text(f'{{\\"api_key\\": \\"{C}')

    def test_escaped_non_secret_value_kept(self) -> None:
        text = json.dumps(json.dumps({"model": "gpt-4o"}))
        assert redact_credential_text(text) == text

    @pytest.mark.parametrize(
        "make",
        [
            lambda n: '{\\"api_key\\": \\"x ' * (n // 16),
            lambda n: 'api_key=\\"' + "\\" * n,
            lambda n: "\\" * n + 'api_key": x',
            lambda n: 'authorization\\": \\"' + "\\" * n,
        ],
    )
    def test_escaped_forms_stay_linear(self, make) -> None:
        def cost(n: int) -> float:
            text = make(n)
            start = time.perf_counter()
            redact_credential_text(text)
            return time.perf_counter() - start

        cost(5000)  # warm up
        small, large = cost(20000), cost(160000)
        # 8x the input: linear is ~8x; allow generous noise, reject quadratic (64x).
        assert large < max(small, 0.002) * 40


class TestNameValueRecords:
    @pytest.mark.parametrize(
        "record",
        [
            {"key": "password", "value": C},
            {"name": "API_KEY", "value": C},
            {"Name": "api_key", "Value": C},
            {"NAME": "api_key", "VALUE": C},
            {"header": "Authorization", "value": C},
            {"Header": "X-Api-Key", "Value": C},
        ],
    )
    def test_both_redactors_mask_the_value(self, record: dict) -> None:
        for out in (redact_mapping_for_log(record), sanitize_for_logging(record)):
            assert C not in json.dumps(out)
            assert out[next(k for k in record if k.lower() == "value")] == MASK

    def test_non_secret_record_is_untouched(self) -> None:
        record = {"name": "model", "value": "gpt-4o"}
        assert redact_mapping_for_log(record) == record
        assert sanitize_for_logging(record) == record

    def test_helper_is_shared(self) -> None:
        assert credential_record_value_keys({"Key": "token", "Value": 1}) == {"Value"}
        assert credential_record_value_keys({"name": "model", "value": 1}) == set()
        assert credential_record_value_keys({"name": 1, "value": 1}) == set()


class TestLogRedactorLeaves:
    def test_dataclass_leaf_is_walked(self) -> None:
        @dataclasses.dataclass
        class Client:
            api_key: str
            model: str

        out = redact_mapping_for_log({"client": Client(C, "m1")})
        assert out == {"client": {"api_key": MASK, "model": "m1"}}

    def test_exception_leaf_is_scrubbed(self) -> None:
        out = redact_mapping_for_log({"err": RuntimeError(f"api_key={C}")})
        assert C not in json.dumps(out)
        assert "RuntimeError" in out["err"]

    def test_bytes_leaf_is_scrubbed(self) -> None:
        out = redact_mapping_for_log({"raw": f"password={C}".encode()})
        assert C not in json.dumps(out)

    def test_unknown_object_is_returned_untouched_without_str(self) -> None:
        class Odd:
            def __str__(self) -> str:  # pragma: no cover - must not be called
                raise AssertionError("str() called on an unknown leaf")

        odd = Odd()
        assert redact_mapping_for_log({"o": odd})["o"] is odd

    def test_harmless_leaves_keep_their_type(self) -> None:
        from pathlib import PurePosixPath

        data = {"n": 3, "f": 1.5, "b": True, "none": None, "p": PurePosixPath("/a")}
        assert redact_mapping_for_log(data) == data


class TestDepthCap:
    def test_deep_dict_does_not_raise_and_masks_beyond_limit(self) -> None:
        deep: dict = {}
        cur = deep
        for _ in range(3000):
            cur["a"] = {}
            cur = cur["a"]
        cur["leaf"] = C
        out = redact_mapping_for_log(deep)
        assert _deepest(out) == MASK  # cut off at the cap, leaf never reached

    def test_deep_list_and_secret_subtree(self) -> None:
        nested: list = []
        for _ in range(3000):
            nested = [nested]
        redact_mapping_for_log(nested)
        secret: dict = {"api_key": {}}
        cur = secret["api_key"]
        for _ in range(3000):
            cur["a"] = {}
            cur = cur["a"]
        redact_mapping_for_log(secret)

    def test_shallow_structures_are_unchanged(self) -> None:
        data = {"a": {"b": {"c": [1, 2, {"d": "x"}]}}}
        assert redact_mapping_for_log(data) == data


def _deepest(value: object) -> str:
    while isinstance(value, dict) and value:
        value = next(iter(value.values()))
    return str(value)
