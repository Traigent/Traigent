"""A stored best config that masking changed is never served again."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import pytest

from traigent.core.best_config_runtime import function_ref_for
from traigent.core.config_state_manager import ConfigStateManager
from traigent.integrations.observability.mlflow import _mlflow_name
from traigent.utils.optimization_logger import (
    CONFIG_MASKED_FIELD,
    OptimizationLogger,
)


class _Mode(Enum):
    FAST = "fast"


@dataclass
class _Window:
    size: int


def _stored(tmp_path: Path, config: dict) -> Path:
    logger = OptimizationLogger(
        "exp", "session", base_path=tmp_path, execution_mode="local"
    )
    logger.log_results(
        {"best_config": config, "best_score": 1.0, "best_metrics": {}},
    )
    (path,) = tmp_path.rglob("best_config*.json")
    return path


@pytest.mark.parametrize(
    ("config", "masked"),
    [
        ({"model": "m", "stop": ("a", "b"), "api_retry_strategy": "x"}, False),
        ({"prompt": "Use sk-" + "aB3" * 10}, True),
        ({"password": "hunter2"}, True),  # pragma: allowlist secret
        (
            {
                "tags": {"x", "y"},
                "stop": ("a",),
                "mode": _Mode.FAST,
                "cache": Path("a/b"),
                "window": _Window(3),
            },
            False,
        ),
    ],
)
def test_the_artifact_records_masking_and_the_loader_refuses_it(
    tmp_path: Path, config: dict, masked: bool, caplog: pytest.LogCaptureFixture
) -> None:
    path = _stored(tmp_path, config)
    assert json.loads(path.read_text())[CONFIG_MASKED_FIELD] is masked

    with patch(
        "traigent.core.config_state_manager.validate_user_path",
        lambda p, **_: Path(p),
    ):
        payload = ConfigStateManager._read_legacy_payload(str(path))

    assert (payload is None) is masked
    assert ("masking changed it" in caplog.text) is masked


def _agent() -> None: ...


def _run_artifact(root: Path, run: str, age: int, **data: object) -> Path:
    run_dir = root / "optimization_logs" / "experiments" / "_agent" / "runs" / run
    (run_dir / "artifacts").mkdir(parents=True)
    path = run_dir / "artifacts" / "best_config.json"
    path.write_text(json.dumps({"function_ref": function_ref_for(_agent), **data}))
    os.utime(run_dir, (age, age))
    return path


@pytest.mark.parametrize("newest_masked", [True, False])
def test_a_masked_newest_artifact_ends_the_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    newest_masked: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    _run_artifact(tmp_path / "local", "old", 1_000, config={"a": 1})
    newest = _run_artifact(
        tmp_path / "local",
        "new",
        2_000,
        config={"a": 2},
        **{CONFIG_MASKED_FIELD: newest_masked},
    )
    manager = ConfigStateManager.__new__(ConfigStateManager)
    manager.func = _agent
    manager.config_id = None
    manager.best_config_environment = "default"
    manager.local_storage_path = str(tmp_path / "local")

    found = manager._find_latest_config_path()

    assert found == (None if newest_masked else str(newest))
    assert ("changed by credential masking" in caplog.text) is newest_masked


def test_mlflow_names_change_only_when_masking_rewrote_them() -> None:
    assert (
        _mlflow_name("trial_1_api_retry_strategy:x") == "trial_1_api_retry_strategy:x"
    )
    safe = _mlflow_name("trial_1_[REDACTED:api_key]_3")
    assert safe == "trial_1__REDACTED_api_key__3"
