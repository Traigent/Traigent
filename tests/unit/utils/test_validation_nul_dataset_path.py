"""A dataset path with an embedded NUL byte is a validation error, not a crash.

The error text is fixed and never echoes the supplied path, on every platform.
"""

from pathlib import Path

import pytest

from traigent.utils.validation import OptimizationValidator, Validators

PATH_MSG = "Dataset path contains a null byte"
BASE_MSG = "Dataset base directory contains a null byte"
CANARY = "CANARYPATH7"


def _assert_fixed(result, expected: str) -> None:
    assert not result.is_valid
    messages = [e.message for e in result.errors]
    assert messages == [expected]
    for e in result.errors:
        assert CANARY not in e.message
        assert CANARY not in str(e)
        assert "\x00" not in e.message


def _write_dataset(path: Path) -> None:
    path.write_text('{"input": {"q": "a"}, "output": "b"}\n')


@pytest.mark.parametrize(
    "path",
    [
        f"/tmp/{CANARY}\x00b.jsonl",
        f"{CANARY}\x00b.jsonl",
        Path(CANARY) / "y\x00z",
    ],
    ids=["absolute", "relative", "path_object"],
)
def test_validate_returns_fixed_error_for_nul_dataset_path(path) -> None:
    result = OptimizationValidator().validate(dataset=path)
    _assert_fixed(result, PATH_MSG)
    assert any("dataset" in e.field for e in result.errors)


def test_windows_style_normalizing_path_is_rejected(tmp_path: Path) -> None:
    """Windows would normalise this to tmp_path/data.jsonl; NUL must still fail."""
    _write_dataset(tmp_path / "data.jsonl")
    raw = f"{CANARY}\x00dir\\..\\data.jsonl"
    result = Validators.validate_dataset(raw, base_dir=tmp_path)
    _assert_fixed(result, PATH_MSG)


def test_windows_style_absolute_normalizing_path_is_rejected(tmp_path: Path) -> None:
    _write_dataset(tmp_path / "data.jsonl")
    raw = f"{tmp_path}/{CANARY}\x00dir/../data.jsonl"
    result = Validators.validate_dataset(raw)
    _assert_fixed(result, PATH_MSG)


def test_validate_dataset_list_with_nul_entry(tmp_path: Path) -> None:
    result = Validators.validate_dataset([f"{CANARY}\x00b"], base_dir=tmp_path)
    _assert_fixed(result, PATH_MSG)


@pytest.mark.parametrize("dataset", ["data.jsonl", ["data.jsonl"]])
def test_nul_base_dir_is_rejected(dataset) -> None:
    result = Validators.validate_dataset(dataset, base_dir=f"{CANARY}\x00dir")
    _assert_fixed(result, BASE_MSG)


def test_nul_base_dir_with_absolute_dataset_is_rejected(tmp_path: Path) -> None:
    _write_dataset(tmp_path / "data.jsonl")
    result = Validators.validate_dataset(
        str(tmp_path / "data.jsonl"), base_dir=f"{CANARY}\x00dir"
    )
    _assert_fixed(result, BASE_MSG)


def test_unresolvable_path_error_is_fixed_text(tmp_path: Path) -> None:
    import os

    a = tmp_path / f"{CANARY}_a"
    b = tmp_path / f"{CANARY}_b"
    os.symlink(b, a)
    os.symlink(a, b)
    result = Validators.validate_dataset(a.name, base_dir=tmp_path)
    _assert_fixed(result, "Dataset path cannot be resolved")


def test_missing_path_control_still_reports_not_found() -> None:
    result = OptimizationValidator().validate(dataset="/nonexistent/x.jsonl")
    assert not result.is_valid
