"""Security-focused tests for local CLI commands."""

from __future__ import annotations

from click.testing import CliRunner

from traigent.cli.local_commands import local_commands
from traigent.storage.local_storage import LocalStorageManager


def _create_session(storage: LocalStorageManager) -> str:
    session_id = storage.create_session("demo_function")
    storage.finalize_session(session_id)
    return session_id


def test_export_session_default_path_within_storage(tmp_path, monkeypatch):
    """Export should write inside the storage exports directory by default."""
    storage_root = tmp_path / "storage"
    env = {
        "TRAIGENT_RESULTS_FOLDER": str(storage_root),
    }

    storage = LocalStorageManager(str(storage_root))
    session_id = _create_session(storage)

    runner = CliRunner()
    result = runner.invoke(local_commands, ["export", session_id], env=env)

    assert result.exit_code == 0
    exported_file = storage_root / "exports" / f"{session_id}.json"
    assert exported_file.exists()


def test_export_session_rejects_path_outside_storage(tmp_path, monkeypatch):
    """Export should refuse to write files outside the storage directory."""
    storage_root = tmp_path / "storage"
    env = {
        "TRAIGENT_RESULTS_FOLDER": str(storage_root),
    }

    storage = LocalStorageManager(str(storage_root))
    session_id = _create_session(storage)

    outside_path = tmp_path.parent / f"{session_id}.json"
    if outside_path.exists():
        outside_path.unlink()

    runner = CliRunner()
    result = runner.invoke(
        local_commands,
        ["export", session_id, "--output", str(outside_path)],
        env=env,
    )

    assert result.exit_code != 0
    assert "Output path must reside within the local storage directory" in result.output
    assert not outside_path.exists()


def test_show_json_masks_credentials_in_trial_configs(tmp_path):
    """The JSON view masks trial configs as it masks the best config."""
    secret = "sk-proj-" + "Z" * 40  # pragma: allowlist secret
    storage_root = tmp_path / "storage"
    storage = LocalStorageManager(str(storage_root))
    session_id = storage.create_session("demo_function")
    storage.add_trial_result(session_id, {"api_key": secret, "temperature": 0.5}, 1.0)
    storage.finalize_session(session_id)

    result = CliRunner().invoke(
        local_commands,
        ["show", session_id, "--format", "json"],
        env={"TRAIGENT_RESULTS_FOLDER": str(storage_root)},
    )

    assert result.exit_code == 0
    printed_secret = secret in result.output
    assert not printed_secret, "a trial config credential was printed"
    assert '"temperature": 0.5' in result.output


def test_show_json_masks_credentials_in_trial_errors(tmp_path):
    """A provider error that echoes a key is masked like the trial config."""
    secret = "sk-proj-" + "Z" * 40  # pragma: allowlist secret
    storage_root = tmp_path / "storage"
    storage = LocalStorageManager(str(storage_root))
    session_id = storage.create_session("demo_function")
    storage.add_trial_result(
        session_id, {"temperature": 0.5}, None, error=f"401 for key {secret} rejected"
    )
    storage.finalize_session(session_id)

    result = CliRunner().invoke(
        local_commands,
        ["show", session_id, "--format", "json"],
        env={"TRAIGENT_RESULTS_FOLDER": str(storage_root)},
    )

    assert result.exit_code == 0
    printed_secret = secret in result.output
    assert not printed_secret, "a credential in a trial error was printed"
    assert "rejected" in result.output
