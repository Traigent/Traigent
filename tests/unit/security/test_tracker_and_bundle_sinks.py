"""Credential canaries must not reach W&B, MLflow or the MCP evidence bundle.

Fake clients record every call (and the content of every file handed to
``wandb.save`` / ``mlflow.log_artifact``); no network is touched.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from traigent.api.types import (
    OptimizationResult,
    OptimizationStatus,
    TrialResult,
    TrialStatus,
)

C = "Zq9CANARYsecretVALUE77"  # pragma: allowlist secret
SPACE = {"model": ["a", "b"], "api_key": [C]}
CFG = {"model": "a", "api_key": C}


def _result() -> tuple[TrialResult, OptimizationResult]:
    trial = TrialResult(
        trial_id="t1",
        config=dict(CFG),
        metrics={"accuracy": 0.9},
        status=TrialStatus.COMPLETED,
        duration=1.0,
        timestamp=datetime.now(UTC),
    )
    result = OptimizationResult(
        trials=[trial],
        best_config=dict(CFG),
        best_score=0.9,
        optimization_id="o",
        duration=1.0,
        convergence_info={},
        status=OptimizationStatus.COMPLETED,
        objectives=["accuracy"],
        algorithm="grid",
        timestamp=datetime.now(UTC),
        metadata={},
    )
    return trial, result


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)
    monkeypatch.chdir(tmp_path)


def _leaking(calls: list[tuple[str, Any]]) -> list[str]:
    return [name for name, payload in calls if C in repr(payload)]


def test_wandb_sinks_never_receive_the_credential(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import traigent.integrations.observability.wandb as wm

    calls: list[tuple[str, Any]] = []

    class Run:
        id = "r"
        name = "r"
        dir = str(tmp_path)

    class FakeWandb:
        def init(self, **kwargs: Any) -> Run:
            calls.append(("init", kwargs))
            return Run()

        def log(self, data: Any, step: int | None = None) -> None:
            calls.append(("log", data))

        def save(self, path: str, **_kwargs: Any) -> None:
            calls.append(("save", Path(path).read_text()))

        def __getattr__(self, name: str) -> Any:
            return lambda *a, **k: calls.append((name, (a, k))) or MagicMock()

    monkeypatch.setattr(wm, "wandb", FakeWandb(), raising=False)
    monkeypatch.setattr(wm, "WANDB_AVAILABLE", True, raising=False)
    trial, result = _result()
    tracker = wm.TraigentWandBTracker()
    tracker.start_optimization_run(
        "fn", ["accuracy"], SPACE, config={"extra": {"api_key": C}}
    )
    tracker.log_trial(trial, 1)
    tracker.log_optimization_result(result)

    names = {name for name, _ in calls}
    assert {"init", "log", "save"} <= names, names  # the guard is not vacuous
    assert _leaking(calls) == []
    assert any("trial_1/config/model" in repr(p) for n, p in calls if n == "log")


def test_mlflow_sinks_never_receive_the_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import traigent.integrations.observability.mlflow as mm

    calls: list[tuple[str, Any]] = []

    class FakeMlflow:
        def log_artifact(self, path: str, *args: Any, **kwargs: Any) -> None:
            calls.append(("log_artifact", Path(path).read_text()))

        def __getattr__(self, name: str) -> Any:
            return lambda *a, **k: calls.append((name, (a, k))) or MagicMock()

    monkeypatch.setattr(mm, "mlflow", FakeMlflow(), raising=False)
    monkeypatch.setattr(mm, "MLFLOW_AVAILABLE", True, raising=False)
    trial, result = _result()
    tracker = mm.TraigentMLflowTracker()
    tracker.start_optimization_run("fn", ["accuracy"], SPACE)
    tracker.log_trial(trial, 1)
    tracker.log_optimization_result(result)

    names = {name for name, _ in calls}
    assert {"log_dict", "log_param", "log_artifact"} <= names, names
    assert _leaking(calls) == []


def test_mcp_evidence_bundle_masks_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from traigent.mcp import tools

    _, result = _result()

    class FakePersistence:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def list_results(self) -> list[dict[str, str]]:
            return [{"name": "r1"}]

        def load_result(self, name: str) -> Any:
            return result

    monkeypatch.setattr(tools, "PersistenceManager", FakePersistence)
    out = tools.export_evidence_tool(result_name="r1", output_dir="evidence")

    assert out["ok"] is True, out
    written = [
        Path(out["json_path"]).read_text(),
        Path(out["markdown_path"]).read_text(),
    ]
    assert all(C not in text for text in written)
    assert json.loads(written[0])["result"]["best_config"]["model"] == "a"
