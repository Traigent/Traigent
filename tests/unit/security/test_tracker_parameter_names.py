"""MLflow and W&B get ordinary parameter names as they are, and every entry."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from traigent.integrations.observability import mlflow as mlflow_integration
from traigent.integrations.observability import wandb as wandb_integration


def _trial() -> tuple[SimpleNamespace, str]:
    secret_name = "sk-" + "aB3" * 10  # built at run time  # pragma: allowlist secret
    trial = SimpleNamespace(
        trial_id="t1",
        config={
            "api_retry_strategy": "x",
            "api_response_latency": 1.0,
            secret_name: 2,
        },
        metrics={"accuracy": 1.0},
        duration=1.0,
        status=SimpleNamespace(value="completed"),
        timestamp=None,
        metadata={},
    )
    return trial, secret_name


def _assert_names(logged: dict, prefix: str, secret_name: str) -> None:
    names = [name for name in logged if name.startswith(prefix)]
    assert logged[prefix + "api_retry_strategy"] == "x"
    assert logged[prefix + "api_response_latency"] == 1.0
    assert len(names) == 3 and sorted(map(str, map(logged.get, names))) == [
        "1.0",
        "2",
        "x",
    ]
    leaked = any(secret_name in name for name in names)
    assert not leaked, "the masked name was logged"


def test_mlflow_parameter_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    client = MagicMock()
    monkeypatch.setattr(mlflow_integration, "mlflow", client, raising=False)
    trial, secret_name = _trial()
    tracker = mlflow_integration.TraigentMLflowTracker.__new__(
        mlflow_integration.TraigentMLflowTracker
    )

    tracker._log_trial_body(trial, 1, None)

    logged = dict(call.args for call in client.log_param.call_args_list)
    logged.pop("trial_1_status")
    _assert_names(logged, "trial_1_", secret_name)
    assert client.log_artifact.called


def test_wandb_parameter_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    client = MagicMock()
    monkeypatch.setattr(wandb_integration, "wandb", client, raising=False)
    monkeypatch.setattr(wandb_integration, "WANDB_AVAILABLE", True)
    # The client is a fake, so nothing is sent.
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    trial, secret_name = _trial()
    tracker = wandb_integration.TraigentWandBTracker.__new__(
        wandb_integration.TraigentWandBTracker
    )
    tracker.current_run = SimpleNamespace(dir=str(tmp_path))

    tracker.log_trial(trial, 1)

    logged = client.log.call_args.args[0]
    _assert_names(logged, "trial_1/config/", secret_name)
