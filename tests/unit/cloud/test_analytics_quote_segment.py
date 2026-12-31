"""``_quote_segment`` refuses dot segments that URL normalisation would resolve."""

from __future__ import annotations

import pytest

from traigent.cloud.analytics_client import _quote_segment


@pytest.mark.parametrize("value", [".", "..", " . ", " .. ", "\t..\n"])
def test_dot_segments_are_rejected_without_echo(value: str) -> None:
    with pytest.raises(ValueError) as info:
        _quote_segment(value, field="run_id")
    assert "run_id" in str(info.value)
    assert ".." not in str(info.value)


@pytest.mark.parametrize("value", ["", "   ", None])
def test_empty_values_are_still_rejected(value) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _quote_segment(value, field="run_id")


def test_ordinary_and_dotted_ids_are_still_quoted() -> None:
    assert _quote_segment(" run-1 ", field="run_id") == "run-1"
    assert _quote_segment("a/b", field="run_id") == "a%2Fb"
    assert _quote_segment("v1.2", field="run_id") == "v1.2"
    assert _quote_segment("...", field="run_id") == "..."
    assert _quote_segment(".hidden", field="run_id") == ".hidden"
