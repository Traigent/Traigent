"""End-to-end guard: a credential in a tuned configuration never reaches logs.

Runs a real offline ``@traigent.optimize`` grid (mock LLM) with credentials in
the configuration space and asserts that no log record at any level, and no
emitted warning, contains the canary.
"""

from __future__ import annotations

import asyncio
import json
import logging
import warnings
from pathlib import Path

import pytest

import traigent

CANARY = "Zq9CANARYsecretVALUE77"  # pragma: allowlist secret
NESTED_CANARY = "Nx4NESTEDcanaryVALUE55"  # pragma: allowlist secret


def _dataset(tmp_path: Path) -> str:
    path = tmp_path / "ds.jsonl"
    path.write_text(json.dumps({"input": {"text": "hi"}, "output": "ok"}) + "\n")
    return str(path)


def _everything(caplog: pytest.LogCaptureFixture, caught: list) -> str:
    records = [
        record.getMessage() + " " + repr(record.args) + " " + str(record.__dict__)
        for record in caplog.records
    ]
    warns = [str(w.message) for w in caught]
    return "\n".join(records + warns)


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TRAIGENT_MOCK_LLM", "true")
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "true")
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    monkeypatch.setenv("TRAIGENT_DATASET_ROOT", str(tmp_path))


def test_grid_run_never_logs_credential_in_configuration_space(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    @traigent.optimize(
        eval_dataset=_dataset(tmp_path),
        objectives=["accuracy"],
        configuration_space={
            "model": ["gpt-4o-mini", "gpt-4o"],
            "api_key": [CANARY],
            "provider": [{"name": "x", "api_key": NESTED_CANARY}],
        },
        offline=True,
        algorithm="grid",
        max_trials=2,
    )
    def agent(text: str) -> str:
        return "ok"

    root = logging.getLogger()
    previous = root.level
    root.setLevel(logging.DEBUG)
    try:
        with caplog.at_level(logging.DEBUG), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = asyncio.run(agent.optimize())
    finally:
        root.setLevel(previous)

    assert len(result.trials) == 2
    assert caplog.records, "run produced no log records; the guard is vacuous"
    blob = _everything(caplog, w)
    assert CANARY not in blob
    assert NESTED_CANARY not in blob


def test_single_value_space_warning_does_not_print_credentials(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        @traigent.optimize(
            eval_dataset=_dataset(tmp_path),
            objectives=["accuracy"],
            configuration_space={
                "model": ["gpt-4o-mini"],
                "api_key": [CANARY],
                "provider": [{"name": "x", "api_key": NESTED_CANARY}],
            },
            offline=True,
            algorithm="grid",
            max_trials=1,
        )
        def agent(text: str) -> str:
            return "ok"

    assert any("single value" in str(x.message) for x in w), "warning did not fire"
    blob = _everything(caplog, w)
    assert CANARY not in blob
    assert NESTED_CANARY not in blob


def test_grid_run_never_persists_credential_in_results_folder(
    tmp_path: Path,
) -> None:
    """No file under the results folder (any depth) may contain the canaries."""

    @traigent.optimize(
        eval_dataset=_dataset(tmp_path),
        objectives=["accuracy"],
        configuration_space={
            "model": ["gpt-4o-mini", "gpt-4o"],
            "api_key": [CANARY],
            "provider": [{"name": "x", "api_key": NESTED_CANARY}],
        },
        offline=True,
        algorithm="grid",
        max_trials=2,
    )
    def agent(text: str) -> str:
        return "ok"

    result = asyncio.run(agent.optimize())
    assert len(result.trials) == 2

    results_root = tmp_path / "results"
    # ``sessions/`` is the machine-read session store: it keeps tuned values
    # verbatim so dedup, cache lookups and export see the real config (see
    # tests/storage/test_local_storage_roundtrip_machine_state.py). Everything
    # else under the results folder is human-readable output and must be masked.
    files = [
        p
        for p in results_root.rglob("*")
        if p.is_file() and "sessions" not in p.relative_to(results_root).parts
    ]
    assert files, "run wrote no result files; the guard is vacuous"
    assert any(p.name == "trial_summary.txt" for p in files)
    leaks = []
    for path in files:
        data = path.read_bytes()
        if path.suffix == ".gz":
            import gzip

            try:
                data = gzip.decompress(data)
            except OSError:
                pass
        for canary in (CANARY, NESTED_CANARY):
            if canary.encode() in data:
                leaks.append(f"{path.relative_to(results_root)}: {canary}")
    assert not leaks, leaks


RECORD_SPACE = {
    "model": ["gpt-4o-mini", "gpt-4o"],
    "plain": [{"key": "password", "value": CANARY}],
    "upper": [[{"name": "API_KEY", "value": CANARY}]],
    "cased": [{"Name": "api_key", "Value": CANARY}],
}


def _run_record_space(tmp_path: Path) -> None:
    @traigent.optimize(
        eval_dataset=_dataset(tmp_path),
        objectives=["accuracy"],
        configuration_space=RECORD_SPACE,
        offline=True,
        algorithm="grid",
        max_trials=2,
    )
    def agent(text: str) -> str:
        return "ok"

    result = asyncio.run(agent.optimize())
    assert len(result.trials) == 2


def test_name_value_records_are_masked_in_logs_and_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``{"key": "password", "value": ...}`` style records in any case."""
    root = logging.getLogger()
    previous = root.level
    root.setLevel(logging.DEBUG)
    try:
        with caplog.at_level(logging.DEBUG), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _run_record_space(tmp_path)
    finally:
        root.setLevel(previous)

    assert caplog.records, "run produced no log records; the guard is vacuous"
    assert CANARY not in _everything(caplog, w)

    results_root = tmp_path / "results"
    files = [
        p
        for p in results_root.rglob("*")
        if p.is_file() and "sessions" not in p.relative_to(results_root).parts
    ]
    assert any(p.name.startswith("trials_") for p in files), "no trial files written"
    leaks = [
        str(p.relative_to(results_root))
        for p in files
        if CANARY.encode() in p.read_bytes()
    ]
    assert not leaks, leaks


def test_results_table_on_stdout_masks_credentials(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_record_space(tmp_path)
    out = capsys.readouterr().out
    assert "\u250c" in out and "\u2502" in out, "no results table on stdout"
    assert CANARY not in out
