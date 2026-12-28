"""
Comprehensive test suite for LocalStorageManager.
Covers edge cases, error handling, and file I/O operations.
"""

import json
import shutil
import tempfile
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from traigent.storage.local_storage import (
    LocalStorageManager,
    OptimizationSession,
    TrialResult,
)
from traigent.utils.exceptions import TraigentStorageError


class TestLocalStorageManager:
    """Test suite for LocalStorageManager with comprehensive edge cases."""

    def setup_method(self):
        """Set up test environment with temporary storage."""
        self.temp_dir = tempfile.mkdtemp()
        self.storage_path = Path(self.temp_dir)
        self.storage = LocalStorageManager(str(self.storage_path))

    def teardown_method(self):
        """Clean up temporary storage."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_initialization_default_path(self):
        """Test storage manager initialization with default path."""
        storage = LocalStorageManager()
        assert storage.storage_path.exists()
        assert storage.storage_path.name == ".traigent"

    def test_initialization_custom_path(self):
        """Test storage manager initialization with custom path."""
        assert self.storage.storage_path == self.storage_path
        assert (self.storage_path / "sessions").exists()
        assert (self.storage_path / "cache").exists()

    def test_initialization_env_variable(self):
        """Test storage path from environment variable."""
        env_path = str(Path(self.temp_dir) / "custom_env_path")
        with patch.dict("os.environ", {"TRAIGENT_RESULTS_FOLDER": env_path}):
            storage = LocalStorageManager()
            assert str(storage.storage_path) == env_path

    def test_create_session_basic(self):
        """Test basic session creation."""
        session_id = self.storage.create_session(
            function_name="test_func",
            optimization_config={"test": "config"},
            metadata={"key": "value"},
        )

        assert isinstance(session_id, str)
        assert len(session_id) > 0

        # Verify session file exists
        session_file = self.storage_path / "sessions" / f"{session_id}.json"
        assert session_file.exists()

    def test_create_session_ids_are_unique_even_with_same_timestamp(self):
        """Session IDs should remain unique when creation time is identical."""
        fixed_time = datetime(2026, 1, 1, tzinfo=UTC)

        class FrozenDateTime(datetime):
            @classmethod
            def now(cls, tz=None):  # type: ignore[override]
                return fixed_time

        with patch("traigent.storage.local_storage.datetime", FrozenDateTime):
            first = self.storage.create_session("duplicate_func")
            second = self.storage.create_session("duplicate_func")

        assert first != second

    def test_create_session_minimal_params(self):
        """Test session creation with minimal parameters."""
        session_id = self.storage.create_session("minimal_func")

        session = self.storage.load_session(session_id)
        assert session.function_name == "minimal_func"
        assert session.optimization_config is None
        assert session.metadata == {}
        assert session.status == "pending"

    def test_create_session_ids_are_unique(self):
        """Session IDs should not collide for rapid consecutive sessions."""
        session_id_1 = self.storage.create_session("same_func")
        session_id_2 = self.storage.create_session("same_func")

        assert session_id_1 != session_id_2

    def test_create_session_with_metadata(self):
        """Test session creation with comprehensive metadata."""
        metadata = {
            "version": "1.0.0",
            "environment": "test",
            "user": "test_user",
            "nested": {"data": [1, 2, 3]},
        }

        session_id = self.storage.create_session(
            function_name="meta_func",
            optimization_config={"param": "value"},
            metadata=metadata,
        )

        session = self.storage.load_session(session_id)
        assert session.metadata == metadata

    def test_load_session_existing(self):
        """Test loading an existing session."""
        session_id = self.storage.create_session("load_test")
        loaded_session = self.storage.load_session(session_id)

        assert loaded_session is not None
        assert loaded_session.session_id == session_id
        assert loaded_session.function_name == "load_test"

    def test_load_session_nonexistent(self):
        """Test loading a non-existent session."""
        fake_id = "non_existent_session"
        session = self.storage.load_session(fake_id)
        assert session is None

    def test_load_session_corrupted_file(self):
        """Test loading session with corrupted JSON file."""
        session_id = str(uuid.uuid4())
        session_file = self.storage_path / "sessions" / f"{session_id}.json"

        # Create corrupted JSON file
        session_file.write_text("invalid json content {")

        session = self.storage.load_session(session_id)
        assert session is None

    def test_add_trial_result_success(self):
        """Test adding successful trial result."""
        session_id = self.storage.create_session("trial_test")

        self.storage.add_trial_result(
            session_id=session_id,
            config={"param1": "value1"},
            score=0.85,
            metadata={"duration": 1.5},
        )

        session = self.storage.load_session(session_id)
        assert len(session.trials) == 1

        trial = session.trials[0]
        assert trial.config == {"param1": "value1"}
        assert trial.score == 0.85
        assert trial.error is None
        assert trial.metadata == {"duration": 1.5}

    def test_add_trial_result_with_error(self):
        """Test adding trial result with error."""
        session_id = self.storage.create_session("error_test")

        self.storage.add_trial_result(
            session_id=session_id,
            config={"param": "bad_value"},
            score=0.0,
            error="Configuration failed validation",
        )

        session = self.storage.load_session(session_id)
        trial = session.trials[0]
        assert trial.error == "Configuration failed validation"
        assert trial.score == 0.0

    def test_add_trial_result_nonexistent_session(self):
        """Test adding trial to non-existent session."""
        with pytest.raises(TraigentStorageError, match="Session .* not found"):
            self.storage.add_trial_result(session_id="fake_id", config={}, score=0.5)

    def test_add_trial_result_updates_best(self):
        """Test that best score and config are updated correctly."""
        session_id = self.storage.create_session("best_test")

        # Add first trial
        self.storage.add_trial_result(session_id, {"x": 1}, 0.7)
        session = self.storage.load_session(session_id)
        assert session.best_score == 0.7
        assert session.best_config == {"x": 1}

        # Add better trial
        self.storage.add_trial_result(session_id, {"x": 2}, 0.9)
        session = self.storage.load_session(session_id)
        assert session.best_score == 0.9
        assert session.best_config == {"x": 2}

        # Add worse trial (shouldn't update best)
        self.storage.add_trial_result(session_id, {"x": 3}, 0.6)
        session = self.storage.load_session(session_id)
        assert session.best_score == 0.9
        assert session.best_config == {"x": 2}

    def test_finalize_session_success(self):
        """Test successful session finalization."""
        session_id = self.storage.create_session("finalize_test")
        self.storage.add_trial_result(session_id, {"x": 1}, 0.8)

        finalized = self.storage.finalize_session(session_id, "completed")

        assert finalized.status == "completed"
        assert finalized.updated_at != finalized.created_at

    def test_finalize_session_nonexistent(self):
        """Test finalizing non-existent session."""
        result = self.storage.finalize_session("fake_id", "completed")
        assert result is None

    def test_list_sessions_empty(self):
        """Test listing sessions when none exist."""
        sessions = self.storage.list_sessions()
        assert sessions == []

    def test_list_sessions_multiple(self):
        """Test listing multiple sessions."""
        session_ids = []
        for i in range(3):
            session_id = self.storage.create_session(f"func_{i}")
            session_ids.append(session_id)

        sessions = self.storage.list_sessions()
        assert len(sessions) == 3

        # Should be sorted by creation time (newest first)
        assert sessions[0].session_id == session_ids[2]
        assert sessions[1].session_id == session_ids[1]
        assert sessions[2].session_id == session_ids[0]

    def test_list_sessions_with_status_filter(self):
        """Test listing sessions with status filter."""
        # Create sessions with different statuses
        completed_id = self.storage.create_session("completed_func")
        self.storage.finalize_session(completed_id, "completed")

        pending_id = self.storage.create_session("pending_func")

        # Test filtering
        completed_sessions = self.storage.list_sessions(status="completed")
        assert len(completed_sessions) == 1
        assert completed_sessions[0].session_id == completed_id

        pending_sessions = self.storage.list_sessions(status="pending")
        assert len(pending_sessions) == 1
        assert pending_sessions[0].session_id == pending_id

    def test_get_session_summary_complete(self):
        """Test getting summary of completed session."""
        session_id = self.storage.create_session("summary_test")

        # Add multiple trials
        self.storage.add_trial_result(session_id, {"x": 1}, 0.6)
        self.storage.add_trial_result(session_id, {"x": 2}, 0.8, error="minor error")
        self.storage.add_trial_result(session_id, {"x": 3}, 0.9)

        # Set baseline score
        session = self.storage.load_session(session_id)
        session.baseline_score = 0.5
        self.storage._save_session(session)

        self.storage.finalize_session(session_id, "completed")

        summary = self.storage.get_session_summary(session_id)

        assert summary["session_id"] == session_id
        assert summary["function_name"] == "summary_test"
        assert summary["status"] == "completed"
        assert summary["completed_trials"] == 3
        assert summary["successful_trials"] == 2  # One had error
        assert summary["best_score"] == 0.9
        assert summary["improvement"] == 0.8  # (0.9 - 0.5) / 0.5

    def test_get_session_summary_nonexistent(self):
        """Test getting summary of non-existent session."""
        summary = self.storage.get_session_summary("fake_id")
        assert summary is None

    def test_delete_session_success(self):
        """Test successful session deletion."""
        session_id = self.storage.create_session("delete_test")

        # Verify session exists
        assert self.storage.load_session(session_id) is not None

        # Delete session
        result = self.storage.delete_session(session_id)
        assert result is True

        # Verify session no longer exists
        assert self.storage.load_session(session_id) is None

    def test_delete_session_nonexistent(self):
        """Test deleting non-existent session."""
        result = self.storage.delete_session("fake_id")
        assert result is False

    def test_cleanup_old_sessions(self):
        """Test cleaning up old sessions."""
        # Create sessions with different ages
        old_session_id = self.storage.create_session("old_func")
        new_session_id = self.storage.create_session("new_func")

        # Manually modify creation time for old session
        old_session = self.storage.load_session(old_session_id)
        old_time = (datetime.now(UTC) - timedelta(days=35)).isoformat()
        old_session.created_at = old_time
        old_session.status = "completed"  # only finished sessions are cleaned (#2830)
        self.storage._save_session(old_session)

        # Clean up sessions older than 30 days
        deleted_count = self.storage.cleanup_old_sessions(30)

        assert deleted_count == 1
        assert self.storage.load_session(old_session_id) is None
        assert self.storage.load_session(new_session_id) is not None

    def test_export_session_json(self):
        """Test exporting session to JSON file."""
        session_id = self.storage.create_session("export_test")
        self.storage.add_trial_result(session_id, {"x": 1}, 0.8)

        export_path = Path(self.temp_dir) / "exported_session.json"
        result = self.storage.export_session(session_id, str(export_path), "json")

        assert result is True
        assert export_path.exists()

        # Verify exported content
        with open(export_path) as f:
            exported_data = json.load(f)

        assert exported_data["session_id"] == session_id
        assert exported_data["function_name"] == "export_test"
        assert len(exported_data["trials"]) == 1

    def test_export_session_file_is_owner_only_under_permissive_umask(self):
        """The exported session can hold trial data: 0600 whatever the umask."""
        import os
        import stat

        session_id = self.storage.create_session("export_mode")
        self.storage.add_trial_result(session_id, {"x": 1}, 0.8)
        export_path = Path(self.temp_dir) / "exported_mode.json"

        old_umask = os.umask(0o022)
        try:
            result = self.storage.export_session(session_id, str(export_path), "json")
        finally:
            os.umask(old_umask)

        assert result is True
        assert stat.S_IMODE(export_path.stat().st_mode) == 0o600

    def test_export_session_unsupported_format(self):
        """Test exporting session with unsupported format."""
        session_id = self.storage.create_session("export_test")
        export_path = Path(self.temp_dir) / "exported.xml"

        result = self.storage.export_session(session_id, str(export_path), "xml")
        assert result is False

    def test_get_storage_info(self):
        """Test getting storage information."""
        # Create some test data
        session_id = self.storage.create_session("info_test")
        self.storage.add_trial_result(session_id, {"x": 1}, 0.8)

        info = self.storage.get_storage_info()

        assert "storage_path" in info
        assert "total_sessions" in info
        assert "total_trials" in info
        assert "storage_size_mb" in info

        assert info["total_sessions"] == 1
        assert info["total_trials"] == 1
        assert info["storage_size_mb"] > 0

    def test_file_io_error_handling(self):
        """Test handling of file I/O errors."""
        # A storage root nested under a regular file can never be created, for
        # any uid. (A chmod-read-only directory is not a failure for root, which
        # bypasses permission bits and made this test fail on root CI runners.)
        blocker = Path(self.temp_dir) / "not_a_directory"
        blocker.write_text("regular file", encoding="utf-8")

        # Should raise when trying to create directories
        with pytest.raises(
            TraigentStorageError, match="Failed to create storage directories"
        ):
            LocalStorageManager(str(blocker / "storage"))

    def test_concurrent_access_simulation(self):
        """Test handling of simulated concurrent access."""
        session_id = self.storage.create_session("concurrent_test")

        # Simulate multiple rapid trial additions
        for i in range(10):
            self.storage.add_trial_result(session_id, {"trial": i}, 0.5 + i * 0.05)

        session = self.storage.load_session(session_id)
        assert len(session.trials) == 10
        assert session.best_score == 0.95  # Last trial had highest score

    def test_acquire_lock_removes_stale_pid_lock(self):
        """Stale lock files should be cleaned up when owner pid is dead."""
        from traigent.utils.function_identity import sanitize_identifier

        lock_dir = self.storage_path / ".locks"
        lock_dir.mkdir(exist_ok=True, parents=True)
        lock_path = lock_dir / f"{sanitize_identifier('stale_lock')}.lock"
        lock_path.write_text("12345", encoding="utf-8")

        with patch.object(self.storage, "_is_process_alive", return_value=False):
            with self.storage.acquire_lock("stale_lock", timeout=0.2):
                assert lock_path.exists()

        assert not lock_path.exists()

    def test_acquire_lock_keeps_live_pid_lock(self):
        """Active lock owner pid should not be treated as stale."""
        from traigent.utils.function_identity import sanitize_identifier

        lock_dir = self.storage_path / ".locks"
        lock_dir.mkdir(exist_ok=True, parents=True)
        lock_path = lock_dir / f"{sanitize_identifier('live_lock')}.lock"
        lock_path.write_text("12345", encoding="utf-8")

        with patch.object(self.storage, "_is_process_alive", return_value=True):
            with pytest.raises(TimeoutError, match="Could not acquire lock"):
                with self.storage.acquire_lock("live_lock", timeout=0.1):
                    pass

    def test_is_process_alive_uses_psutil_pid_exists(self):
        """PID liveness checks should rely on psutil instead of signaling."""
        with patch(
            "traigent.storage.local_storage.psutil.pid_exists", return_value=True
        ) as pid_exists:
            assert self.storage._is_process_alive(12345) is True
        pid_exists.assert_called_once_with(12345)

    def test_is_process_alive_rejects_non_positive_pids(self):
        """Non-positive PIDs should be rejected before consulting psutil."""
        with patch("traigent.storage.local_storage.psutil.pid_exists") as pid_exists:
            assert self.storage._is_process_alive(0) is False
        pid_exists.assert_not_called()

    def test_edge_case_large_data(self):
        """Test handling of large configuration and metadata."""
        large_config = {f"param_{i}": f"value_{i}" for i in range(1000)}
        large_metadata = {f"meta_{i}": list(range(100)) for i in range(10)}

        session_id = self.storage.create_session(
            "large_data_test", optimization_config=large_config, metadata=large_metadata
        )

        # Should handle large data without issues
        session = self.storage.load_session(session_id)
        assert len(session.optimization_config) == 1000
        assert len(session.metadata) == 10

    def test_edge_case_special_characters(self):
        """Test handling of special characters in data."""
        special_config = {
            "unicode": "测试数据 🎯",
            "newlines": "line1\nline2\r\nline3",
            "quotes": "both \"double\" and 'single' quotes",
            "json_chars": '{"nested": "json", "array": [1,2,3]}',
        }

        session_id = self.storage.create_session(
            "special_chars_test", optimization_config=special_config
        )

        session = self.storage.load_session(session_id)
        assert session.optimization_config == special_config

    def test_edge_case_empty_values(self):
        """Test handling of empty and None values."""
        session_id = self.storage.create_session(
            "",
            optimization_config={},
            metadata={},  # Empty function name
        )

        # Add trial with empty config
        self.storage.add_trial_result(session_id, {}, 0.0)

        session = self.storage.load_session(session_id)
        assert session.function_name == ""
        assert session.optimization_config == {}
        assert len(session.trials) == 1

    def test_session_persistence_across_instances(self):
        """Test that sessions persist across storage manager instances."""
        # Create session with first instance
        session_id = self.storage.create_session("persistence_test")
        self.storage.add_trial_result(session_id, {"x": 1}, 0.8)

        # Create new storage manager instance
        new_storage = LocalStorageManager(str(self.storage_path))

        # Should be able to load session
        session = new_storage.load_session(session_id)
        assert session is not None
        assert session.function_name == "persistence_test"
        assert len(session.trials) == 1


class TestOptimizationSession:
    """Test OptimizationSession dataclass."""

    def test_session_creation(self):
        """Test creating OptimizationSession instance."""
        session = OptimizationSession(
            session_id="test_id",
            function_name="test_func",
            created_at=datetime.now(UTC).isoformat(),
            updated_at=datetime.now(UTC).isoformat(),
            status="pending",
            total_trials=0,
            completed_trials=0,
            optimization_config={"param": "value"},
            metadata={"key": "value"},
        )

        assert session.session_id == "test_id"
        assert session.function_name == "test_func"
        assert session.status == "pending"
        assert session.trials == []
        assert session.best_score is None
        assert session.best_config is None

    def test_session_serialization(self):
        """Test session to_dict and from_dict methods."""
        original_session = OptimizationSession(
            session_id="serialize_test",
            function_name="serialize_func",
            created_at=datetime.now(UTC).isoformat(),
            updated_at=datetime.now(UTC).isoformat(),
            status="pending",
            total_trials=0,
            completed_trials=0,
            optimization_config={"test": "config"},
            metadata={"meta": "data"},
        )

        # Convert to dict
        session_dict = original_session.to_dict()

        # Convert back to session
        restored_session = OptimizationSession.from_dict(session_dict)

        assert restored_session.session_id == original_session.session_id
        assert restored_session.function_name == original_session.function_name
        assert (
            restored_session.optimization_config == original_session.optimization_config
        )
        assert restored_session.metadata == original_session.metadata


class TestTrialResult:
    """Test TrialResult dataclass."""

    def test_trial_creation(self):
        """Test creating TrialResult instance."""
        trial = TrialResult(
            trial_id="trial_123",
            config={"param": "value"},
            score=0.85,
            timestamp=datetime.now(UTC).isoformat(),
            metadata={"duration": 1.5},
        )

        assert trial.trial_id == "trial_123"
        assert trial.config == {"param": "value"}
        assert trial.score == 0.85
        assert trial.error is None
        assert trial.metadata == {"duration": 1.5}

    def test_trial_with_error(self):
        """Test creating TrialResult with error."""
        trial = TrialResult(
            trial_id="error_trial",
            config={"param": "bad_value"},
            score=0.0,
            timestamp=datetime.now(UTC).isoformat(),
            error="Configuration validation failed",
        )

        assert trial.error == "Configuration validation failed"
        assert trial.score == 0.0

    def test_trial_serialization(self):
        """Test trial to_dict and from_dict methods."""
        original_trial = TrialResult(
            trial_id="serialize_trial",
            config={"test": "config"},
            score=0.75,
            timestamp=datetime.now(UTC).isoformat(),
            metadata={"test": "metadata"},
        )

        # Convert to dict
        trial_dict = original_trial.to_dict()

        # Convert back to trial
        restored_trial = TrialResult.from_dict(trial_dict)

        assert restored_trial.trial_id == original_trial.trial_id
        assert restored_trial.config == original_trial.config
        assert restored_trial.score == original_trial.score
        assert restored_trial.metadata == original_trial.metadata

    def test_trial_cost_serialization(self):
        """Test trial cost fields persist through serialization."""
        original_trial = TrialResult(
            trial_id="cost_trial",
            config={"test": "config"},
            score=0.75,
            timestamp=datetime.now(UTC).isoformat(),
            metadata={"provider": "mock"},
            cost=0.03,
            total_cost=0.03,
            input_cost=0.01,
            output_cost=0.02,
        )

        trial_dict = original_trial.to_dict()
        restored_trial = TrialResult.from_dict(trial_dict)

        assert restored_trial.cost == 0.03
        assert restored_trial.total_cost == 0.03
        assert restored_trial.input_cost == 0.01
        assert restored_trial.output_cost == 0.02


class TestTotalTrialsBookkeeping:
    """``total_trials`` means RECORDED trials — ``== len(trials)`` (#2032).

    It is not a planned budget. Copying ``max_trials`` in is not an option:
    ``backend_session_manager.py:1387`` substitutes a literal 10 when the user
    supplied no budget, so a connected run's metadata can carry a fabricated
    number that nothing downstream can distinguish from a real one.
    """

    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.storage_path = Path(self.temp_dir)
        self.storage = LocalStorageManager(str(self.storage_path))

    def teardown_method(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _session_file(self, session_id: str) -> Path:
        return self.storage_path / "sessions" / f"{session_id}.json"

    def _read_raw(self, session_id: str) -> dict:
        with open(self._session_file(session_id)) as handle:
            return json.load(handle)

    def _write_raw(self, session_id: str, data: dict) -> None:
        with open(self._session_file(session_id), "w") as handle:
            json.dump(data, handle, indent=2)

    def _make_legacy_record(self, function_name: str, trial_count: int) -> str:
        """Build a session then rewrite it the way a pre-#2032 SDK left it."""
        session_id = self.storage.create_session(function_name)
        for index in range(trial_count):
            self.storage.add_trial_result(
                session_id, {"param": index}, 0.5 + index * 0.1
            )
        self.storage.finalize_session(session_id, "completed")

        raw = self._read_raw(session_id)
        raw["total_trials"] = 0
        self._write_raw(session_id, raw)
        return session_id

    def test_add_trial_result_advances_total_trials(self):
        """A normal run persists a recorded-trial count, not a frozen 0."""
        session_id = self.storage.create_session("normal_run")

        assert self._read_raw(session_id)["total_trials"] == 0

        for index in range(3):
            self.storage.add_trial_result(session_id, {"param": index}, 0.5)
            assert self._read_raw(session_id)["total_trials"] == index + 1

        session = self.storage.load_session(session_id)
        assert session.total_trials == 3
        assert session.total_trials == len(session.trials)
        assert session.total_trials == session.completed_trials

    def test_early_stopped_run_records_actual_not_planned_trials(self):
        """Early stop: the count that persists is what ran, not the budget.

        This is the case that distinguishes the two candidate semantics. The
        session declares a 10-trial budget (exactly the value
        ``backend_session_manager.py:1387`` fabricates when the user gave
        none) but only 3 trials are recorded before the run stops.
        """
        session_id = self.storage.create_session(
            "early_stopped_run",
            optimization_config={"max_trials": 10},
            metadata={"max_trials": 10},
        )
        for index in range(3):
            self.storage.add_trial_result(session_id, {"param": index}, 0.9)

        session = self.storage.finalize_session(session_id, "completed")

        assert session.total_trials == 3, "planned budget must not be persisted"
        assert self._read_raw(session_id)["total_trials"] == 3
        assert self.storage.load_session(session_id).total_trials == 3

    def test_finalize_session_reasserts_recorded_count(self):
        """Finalizing repairs a drifted count on disk."""
        session_id = self.storage.create_session("finalize_repair")
        self.storage.add_trial_result(session_id, {"param": 1}, 0.5)
        self.storage.add_trial_result(session_id, {"param": 2}, 0.6)

        raw = self._read_raw(session_id)
        raw["total_trials"] = 99
        self._write_raw(session_id, raw)

        self.storage.finalize_session(session_id, "completed")

        assert self._read_raw(session_id)["total_trials"] == 2

    def test_legacy_zero_record_is_reconciled_on_load(self):
        """A pre-#2032 record reports its real trial count once loaded."""
        session_id = self._make_legacy_record("legacy_run", 2)

        assert self._read_raw(session_id)["total_trials"] == 0

        session = self.storage.load_session(session_id)

        assert session.total_trials == 2
        assert session.total_trials == len(session.trials)

    def test_legacy_reconciliation_does_not_write_on_the_read_path(self):
        """Reconciliation is in memory only — loading never rewrites the file."""
        session_id = self._make_legacy_record("legacy_readonly", 2)
        before = self._session_file(session_id).read_bytes()

        self.storage.load_session(session_id)

        assert self._session_file(session_id).read_bytes() == before
        assert self._read_raw(session_id)["total_trials"] == 0

    def test_legacy_record_self_heals_on_next_save(self):
        """The stale 0 is corrected the next time the session is written."""
        session_id = self._make_legacy_record("legacy_selfheal", 2)

        self.storage.finalize_session(session_id, "completed")

        assert self._read_raw(session_id)["total_trials"] == 2

    def test_list_sessions_reconciles_legacy_records(self):
        """``traigent local list`` reads through ``list_sessions``."""
        session_id = self._make_legacy_record("legacy_listed", 3)

        sessions = self.storage.list_sessions()
        listed = next(s for s in sessions if s.session_id == session_id)

        assert listed.total_trials == 3

    def test_session_summary_reports_recorded_total_trials(self):
        """The summary surface no longer emits the stale 0."""
        session_id = self._make_legacy_record("legacy_summary", 3)

        summary = self.storage.get_session_summary(session_id)

        assert summary["total_trials"] == 3
        assert summary["completed_trials"] == 3
        # The pair is now a usable ratio instead of a division by zero.
        assert summary["completed_trials"] / summary["total_trials"] == 1.0

    def test_session_summary_without_trials_reports_zero(self):
        """The empty-session branch of the summary keeps the invariant."""
        session_id = self.storage.create_session("no_trials")

        summary = self.storage.get_session_summary(session_id)

        assert summary["total_trials"] == 0
        assert summary["completed_trials"] == 0

    def test_storage_info_total_trials_matches_recorded_counts(self):
        """Storage-wide totals agree with the per-session recorded counts."""
        first = self._make_legacy_record("legacy_info_a", 2)
        second = self.storage.create_session("fresh_info_b")
        self.storage.add_trial_result(second, {"param": 1}, 0.4)

        info = self.storage.get_storage_info()
        recorded = sum(s.total_trials for s in self.storage.list_sessions())

        assert info["total_trials"] == 3
        assert recorded == 3
        assert first != second

    def test_from_dict_reconciles_the_same_legacy_record_as_load_session(self):
        """Both deserializers must agree — ``from_dict`` is the other one.

        ``OptimizationSession.from_dict`` is a public classmethod on the
        dataclass whose docstring declares ``total_trials == len(trials)`` an
        invariant. Reconciling only in ``LocalStorageManager.load_session``
        left it reporting 0 next to a three-trial list for exactly the records
        the other reader repairs, so the same file answered differently
        depending on which door it came through.
        """
        session_id = self._make_legacy_record("legacy_from_dict", 3)
        raw = self._read_raw(session_id)

        assert raw["total_trials"] == 0
        assert len(raw["trials"]) == 3

        from_dict = OptimizationSession.from_dict(raw)
        loaded = self.storage.load_session(session_id)

        assert from_dict.total_trials == 3
        assert from_dict.total_trials == len(from_dict.trials)
        assert from_dict.total_trials == loaded.total_trials

    def test_from_dict_leaves_an_already_consistent_record_alone(self):
        """Reconciliation is a repair, not an unconditional overwrite."""
        session_id = self.storage.create_session("consistent_from_dict")
        for index in range(2):
            self.storage.add_trial_result(session_id, {"param": index}, 0.5)

        raw = self._read_raw(session_id)
        session = OptimizationSession.from_dict(raw)

        assert session.total_trials == 2
        assert session.completed_trials == 2

    def test_from_dict_on_a_trial_less_record_reports_zero(self):
        """An empty session is consistent at 0 and stays there."""
        session_id = self.storage.create_session("empty_from_dict")

        session = OptimizationSession.from_dict(self._read_raw(session_id))

        assert session.total_trials == 0
        assert session.trials == []
