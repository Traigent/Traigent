"""Ordinary names are never masked; key shapes are; masking never loses entries.

The keys are built at run time and no assertion message or test id holds one.
"""

from __future__ import annotations

import json

import pytest

from traigent.identity.content_identity import (
    ContentIdentityError,
    parse_strict_json,
)
from traigent.security.redaction import (
    contains_credential_shape,
    redact_embedded_credentials,
    redact_mapping_for_log,
    redact_sensitive_text,
)
from traigent.utils.optimization_logger import sanitize_for_logging

ORDINARY_NAMES = (
    "api_response_latency",
    "api_retry_strategy",
    "api_search_documents",
    "api_endpoint_url_setting",
    "api_operations.backend_config.get_backend_api_url",
    "api-dev.traigent.ai",
    "api_rate_limit_per_minute",
    "api_version_2024_01",
    "api_gpt4_turbo_fallback",
    "api-gateway-timeout-seconds",
    "api_internationalization_locale",
    "api_base_url_v2",
    "sk_retrieval_depth",
    "sk_learn_estimator",
    "sk_chunk_overlap_tokens",
    "sk_model_2024_stable",
    "sk_top5_reranker",
    "pk_column_name_order",
    "pk_customer_orders_v3",
    "pk-primary-key-lookup",
    "pk_sha256_of_document",
    "ak_attention_kernel_size",
    "ak_beam8_search_width",
    "ak-anthropic-haiku-mode",
    "rk_ranking_strategy",
    "rk_max_k_10_results",
    "rk-rerank-top-documents",
    "rk_score_threshold_0.75",
    "max_tokens_per_request",
    "retrieval.k_neighbors.default",
    "api_run_20261228093000",
)


def _mixed(length: int) -> str:
    return ("aB3xQ9mZ7kLp" * 12)[:length]


def _lower(length: int) -> str:
    return ("a1b2c3d4e5f6" * 12)[:length]  # pragma: allowlist secret


def _keys() -> list[str]:
    keys = []
    for prefix in ("sk_", "pk_", "pk-", "ak_", "ak-", "rk_", "rk-", "api_", "api-"):
        keys += [prefix + _mixed(24), prefix + "proj_" + _lower(16)]
    for prefix in ("sk-", "sk-proj-", "sk-ant-", "sk_live_", "sk_test_", "rk_live_"):
        keys += [prefix + _mixed(32), prefix + _lower(20)]
    keys += ["sk-" + "-".join(["only", "plain", "words", "here"])]
    keys += ["sk_test_" + "_".join(["secret", "1234567890"])]
    return keys


@pytest.mark.parametrize("name", ORDINARY_NAMES)
def test_an_ordinary_name_is_never_masked(name: str) -> None:
    for text in (name, f"Use the {name} tool."):
        assert redact_sensitive_text(text) == text
        assert redact_embedded_credentials(text) == text
        assert redact_mapping_for_log({name: 1.0, "note": text}) == {
            name: 1.0,
            "note": text,
        }
        # Masking a value by its key NAME is a separate rule; the name stays.
        assert list(sanitize_for_logging({name: 1.0})) == [name]
        assert sanitize_for_logging({"note": text}) == {"note": text}
    assert not contains_credential_shape(name)


@pytest.mark.parametrize("index", range(len(_keys())))
def test_a_key_shape_is_masked_in_text_and_as_a_key(index: int) -> None:
    key = _keys()[index]
    text = f"call failed for {key} today"
    outputs = (
        redact_sensitive_text(text),
        redact_embedded_credentials(f"sess_{key}"),
        json.dumps(redact_mapping_for_log({key: 1, "note": text})),
    )
    leaked = [number for number, out in enumerate(outputs) if key in out]
    assert not leaked, f"key {index} (length {len(key)}) survived"
    assert contains_credential_shape(text)


@pytest.mark.parametrize(
    "redact", [redact_mapping_for_log, sanitize_for_logging], ids=["log", "file"]
)
def test_two_masked_keys_keep_both_entries(redact) -> None:
    first, second, third = ("sk-" + letter + _mixed(24) for letter in "xyz")
    masked = redact({first: 1, second: 2, third: 3, "plain": 4})
    assert len(masked) == 4
    assert sorted(masked.values()) == [1, 2, 3, 4]
    nested = redact({"password": {first: "a", second: "b"}})
    assert len(nested["password"]) == 2


@pytest.mark.parametrize("separator", ["-", "_"])
def test_a_long_dotless_token_header_run_is_scanned_once(separator: str) -> None:
    # Quadratic scanning took seconds at this size; linear takes milliseconds.
    text = ("eyJabcde" + separator) * 200_000
    assert redact_embedded_credentials(text) == text
    assert redact_sensitive_text(text) == text


def test_a_signed_token_is_still_masked() -> None:
    token = ".".join(["eyJ" + _mixed(20), "eyJ" + _mixed(30), _mixed(40)])
    for text in (f"x {token} y", f"sess_{token}", f"a.b.{token}"):
        leaked = token in redact_embedded_credentials(text)
        assert not leaked
    leaked = token in redact_sensitive_text(f"x {token} y")
    assert not leaked


def test_deeply_nested_identity_json_is_the_typed_error() -> None:
    with pytest.raises(ContentIdentityError):
        parse_strict_json("[" * 200_000 + "]" * 200_000)
