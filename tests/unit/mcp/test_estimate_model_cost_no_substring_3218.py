"""Traigent#3218: MCP cost estimate must not substring-match unknown models."""

from __future__ import annotations

import pytest

from traigent.hooks.validator import DEFAULT_TOKENS_PER_QUERY, MODEL_COST_PER_1K
from traigent.mcp.tools import _estimate_model_cost_per_call, estimate_cost_tool
from traigent.utils.cost_calculator import (
    cost_from_tokens,
    model_has_nonzero_price_coverage,
)


@pytest.mark.parametrize(
    "name",
    ["gpt-4o-mini-high", "gemini-1.5-flash-8b", "gpt-4oo", "claude-haiku-4-5-typo"],
)
def test_unknown_stem_sharing_names_are_unpriced(name: str) -> None:
    assert _estimate_model_cost_per_call(name) == (None, None)


@pytest.mark.parametrize(
    "name", ["gpt-4o", "openai/gpt-4o", "OpenAI/GPT-4o", "gpt-4o-2024-08-06"]
)
def test_exact_prefixed_and_dated_names_get_the_base_estimate(name: str) -> None:
    base = _estimate_model_cost_per_call("gpt-4o")
    assert base[0] is not None and base[1] == "sdk_estimation_table"
    assert _estimate_model_cost_per_call(name) == base


def test_no_model_is_unpriced() -> None:
    assert _estimate_model_cost_per_call(None) == (None, None)


# --- estimate_cost agrees with the canonical pre-run price resolver ---------

CURRENT_GENERATION = [
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "gpt-5.6-terra",
    "gpt-5.6-sol",
]


@pytest.mark.parametrize("name", CURRENT_GENERATION)
def test_current_generation_models_are_priced_from_the_resolver(name: str) -> None:
    assert model_has_nonzero_price_coverage(name)
    per_call, source = _estimate_model_cost_per_call(name)
    inp, out = cost_from_tokens(1000, 0, name), cost_from_tokens(0, 1000, name)
    expected = (inp[0] + out[1]) / 2 * (DEFAULT_TOKENS_PER_QUERY / 1000)
    assert per_call is not None and per_call > 0
    assert per_call == pytest.approx(expected)
    assert source == "sdk_pricing_resolver"


@pytest.mark.parametrize("name", ["claude-haiku-5-5", "gpt-5.6-sol"])
def test_provider_prefix_behaves_like_the_bare_name(name: str) -> None:
    provider = "anthropic" if name.startswith("claude") else "openai"
    assert _estimate_model_cost_per_call(f"{provider}/{name}") == (
        _estimate_model_cost_per_call(name)
    )


@pytest.mark.parametrize(
    "name",
    ["not-a-real-model-xyz", "claude-haiku-5-5x", "gpt-5.6-terr", "claude-sonet-5-5"],
)
def test_made_up_and_near_miss_names_stay_unpriced(name: str) -> None:
    assert not model_has_nonzero_price_coverage(name)
    assert _estimate_model_cost_per_call(name) == (None, None)


def test_static_table_model_keeps_its_value_and_source() -> None:
    per_call, source = _estimate_model_cost_per_call("gpt-4o")
    assert source == "sdk_estimation_table"
    assert per_call == MODEL_COST_PER_1K["gpt-4o"] * (DEFAULT_TOKENS_PER_QUERY / 1000)


def test_every_resolver_priced_model_in_a_sample_is_estimated() -> None:
    import litellm

    sample = sorted(
        k
        for k in litellm.model_cost
        if k.startswith(("claude-", "gpt-5")) and "/" not in k
    )[:60]
    sample += CURRENT_GENERATION
    priced = [m for m in sample if model_has_nonzero_price_coverage(m)]
    assert priced
    for name in priced:
        per_call, source = _estimate_model_cost_per_call(name)
        assert per_call is not None and source is not None, name


def test_estimate_cost_tool_reports_the_source(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "eval.jsonl").write_text(
        '{"input": {"q": "a"}, "output": "b"}\n', encoding="utf-8"
    )
    result = estimate_cost_tool("eval.jsonl", 2, model="claude-haiku-5-5")
    assert result["ok"] and result["pricing_source"] == "sdk_pricing_resolver"
    assert result["estimated_total_cost_usd"] > 0
    unknown = estimate_cost_tool("eval.jsonl", 2, model="not-a-real-model-xyz")
    assert unknown["estimated_total_cost_usd"] is None
    assert unknown["pricing_source"] is None
