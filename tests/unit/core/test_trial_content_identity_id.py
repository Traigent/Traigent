"""A trial's content identity names the trial ID it is submitted under."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.unit.core.test_identity_completion import _Backend, _env, _run, grant
from traigent.config.types import TraigentConfig
from traigent.core.backend_session_manager import _rebind_content_identity

__all__ = ["_env", "grant"]  # fixtures shared with the completion tests


def _sent_metadata(backend: _Backend) -> list[tuple[str, dict[str, Any]]]:
    calls = backend.client._submit_trial_result_via_session.call_args_list
    return [(call.kwargs["trial_id"], call.kwargs["metadata"]) for call in calls]


@pytest.mark.usefixtures("grant")
def test_the_submitted_block_names_the_backend_trial_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _Backend(monkeypatch)
    result = _run(tmp_path, snapshot_store=None)

    sent = _sent_metadata(backend)
    assert [trial_id for trial_id, _ in sent] == ["trial-0", "trial-1"]
    for trial_id, metadata in sent:
        block = metadata["content_identity"]
        assert block["trial_id"] == trial_id
        assert block["evaluated"]["trial_id"] == trial_id
    for trial in result.trials:
        block = trial.metadata["content_identity"]
        assert block["trial_id"] == trial.trial_id
        assert block["evaluated"]["trial_id"] == trial.trial_id


def test_a_trial_without_a_block_gains_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _Backend(monkeypatch)
    _run(tmp_path, snapshot_store=None)

    sent = _sent_metadata(backend)
    assert sent
    assert all("content_identity" not in metadata for _, metadata in sent)


def test_only_the_trial_ids_change_and_earlier_copies_are_left_alone() -> None:
    block = {
        "trial_id": "local",
        "candidate": None,
        "evaluated": {"trial_id": "local", "evaluated_root": "r"},
    }
    metadata = {"content_identity": block, "other": 1}

    _rebind_content_identity(metadata, "issued")

    assert metadata == {
        "content_identity": {
            "trial_id": "issued",
            "candidate": None,
            "evaluated": {"trial_id": "issued", "evaluated_root": "r"},
        },
        "other": 1,
    }
    assert block["trial_id"] == block["evaluated"]["trial_id"] == "local"


@pytest.mark.parametrize("evaluated", [None, {"evaluated_root": "r"}])
def test_no_evaluated_trial_id_is_added(evaluated: dict[str, str] | None) -> None:
    metadata = {"content_identity": {"trial_id": "local", "evaluated": evaluated}}

    _rebind_content_identity(metadata, "issued")

    assert metadata["content_identity"] == {
        "trial_id": "issued",
        "evaluated": evaluated,
    }


@pytest.mark.usefixtures("grant")
def test_privacy_mode_still_sends_no_block(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The decorator option is deprecated, so the run's config is made private here.
    monkeypatch.setattr(
        TraigentConfig,
        "privacy_enabled",
        property(lambda _self: True, lambda _self, _value: None),
        raising=False,
    )
    backend = _Backend(monkeypatch)
    result = _run(tmp_path, snapshot_store=None)

    assert result.trials
    # Privacy mode submits no trial at all, so there is no block to inspect.
    assert _sent_metadata(backend) == []
    assert backend.client._submit_summary_stats.call_args_list == []
    assert "content_identity" not in backend.create_kwargs
    assert "complete" not in backend.events
    assert "identity_record_state" not in result.metadata
