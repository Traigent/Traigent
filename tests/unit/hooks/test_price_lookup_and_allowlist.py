"""Regression tests for hooks price lookup and init allowlist (#2649)."""

# Traceability: CONC-Quality-Reliability REQ-ORCH-003

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from traigent.config.retired_models import is_retired_model
from traigent.hooks.config import create_default_config
from traigent.hooks.validator import MODEL_COST_PER_1K, AgentValidator
from traigent.utils.cost_calculator import cost_from_tokens


def test_default_init_allowlist_has_no_retired_or_unpriced_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = create_default_config(tmp_path / "traigent.yml")
    allowed = yaml.safe_load(path.read_text())["constraints"]["allowed_models"]
    assert allowed
    for model in allowed:
        assert not is_retired_model(model), model
        assert AgentValidator._lookup_cost_per_1k(model) is not None, model


@pytest.mark.parametrize("name", ["gpt", "claude", "g", "gpt-", "o"])
def test_loose_substrings_are_not_priced(name: str) -> None:
    assert AgentValidator._lookup_cost_per_1k(name) is None


@pytest.mark.parametrize(
    ("name", "expected_key"),
    [
        ("gpt-4o-mini-2024-07-18", "gpt-4o-mini"),
        ("gpt-4-turbo-2024-04-09", "gpt-4-turbo"),
        ("GPT-4O", "gpt-4o"),
    ],
)
def test_versioned_names_use_longest_known_prefix(name: str, expected_key: str) -> None:
    assert AgentValidator._lookup_cost_per_1k(name) == MODEL_COST_PER_1K[expected_key]


def test_default_init_allowlist_uses_current_sdk_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = create_default_config(tmp_path / "traigent.yml")
    allowed = yaml.safe_load(path.read_text())["constraints"]["allowed_models"]
    assert "claude-haiku-4-5-20251001" in allowed
    assert "claude-sonnet-4-6" in allowed


def test_haiku_45_snapshot_is_not_priced_as_haiku_3() -> None:
    haiku45 = AgentValidator._lookup_cost_per_1k("claude-haiku-4-5-20251001")
    assert haiku45 is not None
    # Haiku 4.5: $1/M in, $5/M out -> blended $3/M -> 0.003 per 1K
    assert haiku45 == pytest.approx(0.003)
    assert haiku45 != MODEL_COST_PER_1K["claude-haiku"]
    assert AgentValidator._lookup_cost_per_1k("claude-sonnet-4-6") == pytest.approx(
        0.009
    )


def test_dated_snapshot_of_same_id_is_priced() -> None:
    assert AgentValidator._lookup_cost_per_1k(
        "claude-haiku-4-5-20260101"
    ) == AgentValidator._lookup_cost_per_1k("claude-haiku-4-5")


@pytest.mark.parametrize(
    ("name", "sibling"),
    [
        ("gpt-5", "gpt-4o"),
        ("gpt-5.6-luna", "gpt-4o-mini"),
        ("claude-haiku-5-5", "claude-haiku"),
        ("claude-haiku-5-5", "claude-haiku-4-5"),
    ],
)
def test_other_generations_get_their_own_price(name: str, sibling: str) -> None:
    assert name not in MODEL_COST_PER_1K
    price = AgentValidator._lookup_cost_per_1k(name)
    input_per_1k, _ = cost_from_tokens(1000, 0, name, strict=True)
    _, output_per_1k = cost_from_tokens(0, 1000, name, strict=True)
    assert price == pytest.approx((input_per_1k + output_per_1k) / 2)
    assert price != pytest.approx(MODEL_COST_PER_1K[sibling])


@pytest.mark.parametrize(
    "name",
    [
        "claude-sonnet-9",
        "claude-haiku-5-5x",
        "gpt-5.6-lun",
        "no-such-model-xyz",
        "made-up-host/gpt-5",  # never priced as the bare model
        "made-up:gpt-5",
    ],
)
def test_unknown_and_near_miss_names_are_unpriced(name: str) -> None:
    assert AgentValidator._lookup_cost_per_1k(name) is None


def test_a_zero_price_is_reported_as_unpriced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "traigent.hooks.validator.cost_from_tokens", lambda *a, **k: (0.0, 0.0)
    )
    assert AgentValidator._lookup_cost_per_1k("some-free-model") is None


def test_unreadable_custom_pricing_is_reported_as_unpriced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRAIGENT_CUSTOM_MODEL_PRICING_JSON", "{not json")
    assert AgentValidator._lookup_cost_per_1k("my-own-model") is None
