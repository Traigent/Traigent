"""YAML loading bounds: text size, nesting depth, per-document merge budget."""

from __future__ import annotations

import sys
import time
import types

import pytest

from traigent.tvl import spec_loader
from traigent.tvl.spec_loader import TVLValidationError, _safe_load_yaml


def test_text_over_one_mib_is_rejected_before_parsing() -> None:
    text = "a: 1\n#" + "x" * (1024 * 1024)  # a comment: no string value to trip
    with pytest.raises(TVLValidationError, match="characters of text"):
        _safe_load_yaml(text)


def test_text_at_the_limit_is_still_parsed() -> None:
    text = "a: " + "x" * (1024 * 1024 - 3)
    assert len(text) == 1024 * 1024
    assert _safe_load_yaml(text)["a"].startswith("xxx")


def test_error_names_the_source() -> None:
    with pytest.raises(TVLValidationError, match="The registry file"):
        _safe_load_yaml("#" * (1024 * 1024 + 1), source="the registry file")


@pytest.mark.parametrize("depth", [2000, 101])
def test_deep_flow_sequence_is_a_typed_error_and_fast(
    depth: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Count compose_node calls instead of timing: the depth limit must stop the
    # descent after ~limit levels however deep the text is (without it the
    # parser recurses to the interpreter limit), and load cannot skew a count.
    calls = [0]
    real = spec_loader._BoundedSafeLoader.compose_node

    def counting(self, parent, index):
        calls[0] += 1
        return real(self, parent, index)

    monkeypatch.setattr(spec_loader._BoundedSafeLoader, "compose_node", counting)
    text = "a: " + "[" * depth + "]" * depth
    with pytest.raises(TVLValidationError, match="limited to 100 levels"):
        _safe_load_yaml(text)
    assert calls[0] <= spec_loader._MAX_YAML_NESTING_DEPTH + 2, calls[0]


def test_deep_flow_mapping_and_block_nesting_are_typed_errors() -> None:
    with pytest.raises(TVLValidationError, match="limited to 100 levels"):
        _safe_load_yaml("a: " + "{b: " * 500 + "1" + "}" * 500)
    block = "".join(" " * i + "k:\n" for i in range(300)) + " " * 300 + "v: 1\n"
    with pytest.raises(TVLValidationError, match="limited to 100 levels"):
        _safe_load_yaml(block)


def test_nesting_within_the_limit_loads() -> None:
    # root mapping + value at depth 100 is the deepest accepted document
    text = "a: " + "[" * 99 + "]" * 99
    assert _safe_load_yaml(text) is not None
    with pytest.raises(TVLValidationError):
        _safe_load_yaml("a: " + "[" * 100 + "]" * 100)


def test_recursion_error_is_translated(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a, **_k):
        raise RecursionError("deep")

    monkeypatch.setattr(spec_loader.yaml, "load", boom)
    with pytest.raises(TVLValidationError, match="limited to 100 levels"):
        _safe_load_yaml("a: 1")


def _merge_doc(unions: int, refs: int, keys: int = 1000) -> str:
    anchor = "a: &A {" + ", ".join(f"k{j}: 1" for j in range(keys)) + "}\n"
    refs_text = "[" + ",".join(["*A"] * refs) + "]"
    return anchor + "".join(f"u{n}: {{<<: {refs_text}}}\n" for n in range(unions))


def test_merge_budget_is_per_document_not_per_mapping() -> None:
    # Each mapping merges 60 x 1000 = 60k entries (< 65536), yet 1500 of them
    # in one 300 KB document is 90M entries of work.
    text = _merge_doc(unions=1500, refs=60)
    assert len(text) < 1024 * 1024
    start = time.monotonic()
    with pytest.raises(TVLValidationError, match="merge keys"):
        _safe_load_yaml(text)
    assert time.monotonic() - start < 5.0


def test_merge_budget_resets_between_documents() -> None:
    text = _merge_doc(unions=1, refs=40)  # 40k merged entries
    for _ in range(3):
        assert len(_safe_load_yaml(text)) == 2


def test_small_merges_in_one_document_still_load() -> None:
    text = _merge_doc(unions=20, refs=2, keys=50)
    assert len(_safe_load_yaml(text)) == 21


def _plugin_with(monkeypatch: pytest.MonkeyPatch, issues: object) -> str:
    class _Returns:
        def validate_structural_constraints(self, constraints, parameters):
            return issues

    plugins = types.ModuleType("traigent_validation.plugins")
    plugins.get_validator = lambda name: _Returns()  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "traigent_validation", types.ModuleType("traigent_validation")
    )
    monkeypatch.setitem(sys.modules, "traigent_validation.plugins", plugins)
    monkeypatch.setattr(
        spec_loader,
        "_extract_structural_constraints_for_validation",
        lambda section: [object()],
    )
    with pytest.raises(TVLValidationError) as info:
        spec_loader._validate_structural_constraints_if_enabled(
            constraints_section={},
            configuration_space={},
            validate_constraints=True,
            validator_name="v",
        )
    return str(info.value)


def test_validator_returning_false_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "Structural constraint validation failed" in _plugin_with(monkeypatch, False)


def test_available_parameters_text_sorts_mixed_name_types() -> None:
    text = spec_loader._available_parameters_text({1, "a", 2, "b"})
    assert text == "['1', '2', 'a', 'b']"
