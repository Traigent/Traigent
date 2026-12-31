"""Deeply nested stored JSON is a typed refusal, never a ``RecursionError``."""

from __future__ import annotations

import pytest

from traigent.snapshot import (
    SnapshotErrorCode,
    SnapshotStoreError,
    capture,
    manifest,
    values,
)
from traigent.snapshot.completeness import snapshot_reasons
from traigent.utils.bounded_read import MAX_JSON_DEPTH

_DEPTHS = (MAX_JSON_DEPTH + 1, 200_000)


def _nested(depth: int) -> bytes:
    return b"[" * depth + b"]" * depth


@pytest.mark.parametrize("depth", _DEPTHS)
def test_a_deeply_nested_manifest_is_corrupt(depth: int) -> None:
    data = b'{"x":' + _nested(depth) + b"}"
    with pytest.raises(SnapshotStoreError) as info:
        manifest.parse_manifest(data)
    assert info.value.code is SnapshotErrorCode.CORRUPT


def _config_space_snapshot(depth: int):
    class _Snapshot:
        parts = {
            "config/config_space.json": b'{"knob":' + _nested(depth) + b"}",
        }

    return _Snapshot()


def test_a_part_past_the_response_limit_is_read() -> None:
    snapshot = _config_space_snapshot(MAX_JSON_DEPTH + 1)
    assert list(values.rebuild_config_space(snapshot)) == ["knob"]  # type: ignore[arg-type]


def test_a_part_too_deep_to_parse_is_refused() -> None:
    with pytest.raises(ValueError, match="nested too deeply"):
        values.rebuild_config_space(_config_space_snapshot(200_000))  # type: ignore[arg-type]


@pytest.mark.parametrize("path", [capture.GIT_PATH, capture.SETTINGS_PATH])
def test_a_stored_record_too_deep_to_parse_is_refused(path: str) -> None:
    manifest_value = {"parts": {}, "snapshot_coverage": {"agent_gaps": []}}
    parts = {path: b'{"x":' + _nested(200_000) + b"}"}
    with pytest.raises(ValueError, match="nested too deeply"):
        snapshot_reasons(manifest_value, parts)
