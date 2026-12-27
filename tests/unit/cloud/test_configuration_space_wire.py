"""What the server is told about a space entry is the domain the SDK samples from."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from traigent.api.parameter_ranges import (
    Choices,
    IntRange,
    LogRange,
    Range,
    normalize_configuration_space,
)
from traigent.cloud.api_operations import (
    ApiOperations,
    _discrete_grid_size,
    _legacy_contract_blockers,
    _typed_configuration_space,
)
from traigent.cloud.client import SessionContractError
from traigent.cloud.models import SessionCreationRequest
from traigent.cloud.sync_manager import SyncManager
from traigent.config.types import TraigentConfig
from traigent.optimizers.grid import GridSearchOptimizer
from traigent.optimizers.random import RandomSearchOptimizer
from traigent.storage.local_storage import LocalStorageManager
from traigent.utils.exceptions import OptimizationError
from traigent.utils.validation import validate_config_space

_FORMS: dict[str, Any] = {
    "int tuple": (1, 8),
    "float tuple": (1.0, 8.0),
    "mixed tuple": (1, 8.0),
    "equal tuple": (3, 3),
    "bool tuple": (False, True),
    "bool and int tuple": (True, 8),
    "numpy float64 tuple": (np.float64(1), np.float64(8)),
    "numpy int64 tuple": (np.int64(1), np.int64(8)),
    "list": [1, 8],
    "scalar": 4,
    "Range": Range(1, 8),
    "IntRange": IntRange(1, 8),
    "LogRange": LogRange(0.5, 8.0),
    "Choices": Choices([1, 8]),
    "untyped dict with int bounds": {"low": 1, "high": 8},
    "int dict": {"type": "int", "low": 1, "high": 8},
    "integer dict": {"type": "integer", "low": 1, "high": 8},
    "int dict with float bounds": {"type": "int", "low": 1.0, "high": 8.0},
    "float dict with int bounds": {"type": "float", "low": 1, "high": 8},
    "categorical dict": {"type": "categorical", "choices": [1, 8]},
    "choice dict": {"type": "choice", "values": [1, 8]},
    "values dict": {"values": [1, 8]},
    "fixed dict": {"type": "fixed", "value": 3},
    "stepped int dict": {"type": "int", "low": 1, "high": 10, "step": 4},
    "stepped float dict": {"type": "float", "low": 0.0, "high": 1.0, "step": 0.3},
}


def _normalized(form: Any) -> Any:
    return normalize_configuration_space({"k": form})[0]["k"]


def _wire(entry: Any) -> Any:
    wire = _typed_configuration_space({"k": entry})["k"]
    return json.loads(json.dumps(wire))


def _declares(wire: dict[str, Any], value: Any) -> bool:
    """Whether ``value`` is inside the domain the wire entry declares."""
    if wire["type"] == "categorical":
        return value in wire["choices"]
    low, high, step = wire["low"], wire["high"], wire.get("step")
    kind = int if wire["type"] == "int" else float
    if not isinstance(value, kind) or not low <= value <= high:
        return False
    if step is None or value == high:  # the upper bound is always drawn too
        return True
    intervals = (value - low) / step
    return abs(intervals - round(intervals)) < 1e-9


@pytest.mark.parametrize("name", _FORMS)
def test_the_wire_entry_is_the_sampled_domain(name: str) -> None:
    entry = _normalized(_FORMS[name])
    wire = _wire(entry)
    sampler = RandomSearchOptimizer({"k": entry}, ["accuracy"], random_seed=1)
    drawn = [sampler._sample_parameter("k", entry) for _ in range(400)]
    try:
        drawn += list(GridSearchOptimizer._discrete_values_for("k", entry))
    except OptimizationError as exc:
        assert "cannot optimize continuous parameter" in str(exc)
        assert wire["type"] != "categorical" and "step" not in wire

    assert all(_declares(wire, value) for value in drawn)
    # The declared domain is not wider than what is drawn.
    if wire["type"] == "categorical":
        assert set(drawn) == set(wire["choices"])
        return
    low, high = wire["low"], wire["high"]
    if wire["type"] == "int":
        assert type(low) is int and type(high) is int
    if wire["type"] == "int" or "step" in wire:
        assert (min(drawn), max(drawn)) == (low, high)
    else:
        assert min(drawn) < low + 0.05 * (high - low)
        assert max(drawn) > high - 0.05 * (high - low)


@pytest.mark.parametrize("form", [(1, 2, 3), ("a", "b"), (1,)])
def test_a_tuple_that_is_no_range_is_not_described_as_choices(form: Any) -> None:
    assert _typed_configuration_space({"k": form}) == {"k": form}
    with pytest.raises(Exception, match="k"):
        validate_config_space({"k": form})


def test_a_reversed_range_is_left_for_the_server_to_refuse() -> None:
    assert _wire((8, 1)) == {"type": "int", "low": 8, "high": 1}


def _legacy_space(space: dict[str, Any]) -> dict[str, Any]:
    request = SessionCreationRequest(
        function_name="agent",
        configuration_space=space,
        objectives=["accuracy"],
        dataset_metadata={"size": 1},
    )
    operations = ApiOperations.__new__(ApiOperations)
    return operations._build_legacy_session_payload(request, 100)["search_space"]


def test_the_legacy_contract_is_sent_lists_of_grid_points() -> None:
    space = {
        "int": {"type": "int", "low": 1, "high": 4},
        "step": {"type": "float", "low": 0.0, "high": 1.0, "step": 0.5},
        "dict": {"type": "categorical", "choices": ["a", "b"]},
        "fixed": {"type": "fixed", "value": 3},
        "scalar": "gpt",
        "list": [1, 8],
    }
    assert _legacy_space(space) == {
        "int": [1, 2, 3, 4],
        "step": [0.0, 0.5, 1.0],
        "dict": ["a", "b"],
        "fixed": [3],
        "scalar": ["gpt"],
        "list": [1, 8],
    }


@pytest.mark.parametrize(
    "entry",
    [
        (1, 8),
        (0.0, 1.0),
        (1, 2, 3),
        {"type": "float", "low": 0.0, "high": 1.0},
        {"type": "int", "low": 1, "high": 10**12},
        {"type": "int", "min": 1, "max": 8},
    ],
)
def test_an_entry_with_no_grid_list_blocks_the_legacy_contract(entry: Any) -> None:
    written = _legacy_space({"temperature": entry})
    blockers = _legacy_contract_blockers({"search_space": written}, max_trials=100)
    assert [b for b in blockers if "lists of grid points" in b] == [
        "the legacy contract carries only lists of grid points, which cannot be "
        "written for: temperature"
    ]


@pytest.mark.parametrize("entry", [(1, 8), (0.0, 1.0)])
def test_a_range_is_never_counted_as_grid_points(entry: Any) -> None:
    assert _discrete_grid_size({"temperature": entry}) is None


def test_finite_domains_are_still_counted() -> None:
    space = {"model": ["a", "b"], "max_tokens": IntRange(1, 8).to_config_value()}
    assert _discrete_grid_size(space) == 16


def test_the_legacy_contract_setting_refuses_a_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRAIGENT_SESSION_CONTRACT", "legacy")
    request = SessionCreationRequest(
        function_name="agent",
        configuration_space={"temperature": (0.0, 1.0)},
        objectives=["accuracy"],
        dataset_metadata={"size": 1},
    )
    operations = ApiOperations.__new__(ApiOperations)
    with pytest.raises(SessionContractError, match="lists of grid points"):
        operations._build_session_payload(request, 4)


def test_a_range_stored_offline_still_syncs_as_a_range(tmp_path: Path) -> None:
    storage = LocalStorageManager(str(tmp_path))
    session_id = storage.create_session(
        "agent",
        optimization_config={"search_space": {"depth": (1, 8), "model": ["a"]}},
    )
    session = storage.load_session(session_id)

    payload = SyncManager(TraigentConfig()).convert_session_to_traigent_format(session)

    assert payload["session_create"]["configuration_space"] == {
        "depth": {"type": "int", "low": 1, "high": 8},
        "model": {"type": "categorical", "choices": ["a"]},
    }


def test_a_fractional_default_of_an_int_range_is_warned(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        validate_config_space({"depth": (1, 8)}, default_config={"depth": 2.5})
    assert "integer values" in caplog.text
