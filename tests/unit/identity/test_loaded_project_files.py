"""The cheap scan of loaded project files finds exactly what the plain one does.

Its names and contents feed the agent build digest, so they must not move.
"""

from __future__ import annotations

import os
import sys
import sysconfig
import types
from pathlib import Path
from typing import Any

import pytest

from traigent.identity import agent_build


def _plain_scan(project_root: Path) -> dict[str, Path]:
    """The scan as first written: resolve every module's whole path."""
    files: dict[str, Path] = {}
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str) or not filename.endswith(".py"):
            continue
        try:
            path = Path(filename).resolve()
            relative = path.relative_to(project_root)
        except (OSError, RuntimeError, ValueError):  # RuntimeError: a looping link
            continue
        if any(part in agent_build._EXCLUDED_PATH_PARTS for part in path.parts):
            continue
        try:
            path.relative_to(agent_build._SDK_ROOT)
            continue
        except ValueError:
            pass
        files[relative.as_posix()] = path
    return files


def _file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("VALUE = 1\n", encoding="utf-8")
    return path


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_it_matches_the_plain_scan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = tmp_path.resolve()
    root = base / "project"
    outside = base / "outside"
    _file(root / "plain.py")
    _file(root / "pkg" / "one.py")
    _file(root / "pkg" / "two.py")
    _file(outside / "far.py")
    _file(outside / "linked_target.py")
    _file(outside / "in_dir" / "deep.py")
    _file(root / "real" / "inner.py")
    _file(root / ".venv" / "lib" / "dependency.py")
    _file(base / "project-sibling" / "near.py")
    (root / "linked_file.py").symlink_to(root / "pkg" / "one.py")
    (root / "leaves.py").symlink_to(outside / "linked_target.py")
    (outside / "enters.py").symlink_to(root / "pkg" / "two.py")
    (root / "linked_dir").symlink_to(root / "real", target_is_directory=True)
    (root / "out_dir").symlink_to(outside / "in_dir", target_is_directory=True)
    (root / "loop.py").symlink_to(root / "loop.py")
    monkeypatch.chdir(root)
    loaded = [
        root / "plain.py",
        root / "pkg" / "two.py",
        root / "linked_file.py",
        root / "leaves.py",
        outside / "enters.py",
        root / "linked_dir" / "inner.py",
        root / "out_dir" / "deep.py",
        f"{root}/out_dir/../far.py",
        outside / "far.py",
        base / "project-sibling" / "near.py",
        root / ".venv" / "lib" / "dependency.py",
        root / "missing.py",
        root / "missing_dir" / "gone.py",
        root / "loop.py",
        "pkg/one.py",
        "./plain.py",
        "relative_missing.py",
        f"{root}//pkg/./one.py",
        f"{root}/nul\0.py",
        agent_build._SDK_ROOT / "identity" / "agent_build.py",
        root / "data.txt",
    ]
    modules: dict[str, Any] = {}
    for index, filename in enumerate(loaded):
        module = types.ModuleType(f"scan_case_{index}")
        module.__file__ = str(filename)
        modules[module.__name__] = module
    monkeypatch.setattr(sys, "modules", {**sys.modules, **modules})

    for project_root in (root, base, agent_build._SDK_ROOT.parent):
        expected = _plain_scan(project_root)
        found = agent_build._loaded_project_files(project_root)
        assert list(found.items()) == list(expected.items())
    found = agent_build._loaded_project_files(root)
    assert {"plain.py", "pkg/one.py", "real/inner.py", "missing.py"} <= set(found)
    assert not {"leaves.py", "out_dir/deep.py"} & set(found)


def test_one_capture_scans_each_root_once_and_the_next_scans_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[Path] = []

    def _scan(project_root: Path) -> dict[str, Path]:
        seen.append(project_root)
        return {}

    monkeypatch.setattr(agent_build, "_loaded_project_files", _scan)
    for _capture in range(2):
        scans: agent_build.ProjectScans = {}
        agent_build._scanned_project_files(tmp_path, scans)
        agent_build._scanned_project_files(tmp_path, scans)
    assert seen == [tmp_path, tmp_path]


def _load(monkeypatch: pytest.MonkeyPatch, *paths: Path) -> None:
    modules: dict[str, Any] = {}
    for index, path in enumerate(paths):
        module = types.ModuleType(f"folder_case_{index}")
        module.__file__ = str(path)
        modules[module.__name__] = module
    monkeypatch.setattr(sys, "modules", {**sys.modules, **modules})


@pytest.mark.parametrize("name", sorted(agent_build._EXCLUDED_PATH_PARTS))
def test_a_project_below_a_folder_of_an_excluded_name_is_scanned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    root = tmp_path.resolve() / name / "project"
    _load(
        monkeypatch,
        _file(root / "agent.py"),
        _file(root / "pkg" / "helper.py"),
        _file(root / name / "lib" / "dependency.py"),
        _file(root / "env" / "lib" / "site-packages" / "installed.py"),
    )
    assert set(agent_build._loaded_project_files(root)) == {
        "agent.py",
        "pkg/helper.py",
    }


def test_only_a_real_installed_location_hides_an_outside_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = tmp_path.resolve()
    prefix = base / "venv"
    monkeypatch.setattr(sys, "prefix", str(prefix))
    _load(
        monkeypatch,
        _file(prefix / "lib" / "site-packages" / "installed.py"),
        _file(prefix / "ext" / "below_prefix.py"),
        _file(base / "elsewhere" / "venv" / "plain_folder.py"),
        _file(base / "elsewhere" / "site-packages" / "other.py"),
        Path(pytest.__file__),
    )
    found = agent_build.loaded_outside_files(base / "project")
    names = {name for name in found if name.startswith("folder_case_")}
    assert names == {"folder_case_1", "folder_case_2", "folder_case_3"}


def test_a_standard_library_file_is_known_by_its_place_under_any_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = tmp_path.resolve()
    folder = base / "python" / "lib"
    paths = {**sysconfig.get_paths(), "stdlib": str(folder), "platstdlib": str(folder)}
    monkeypatch.setattr(sysconfig, "get_paths", lambda: paths)
    _load(
        monkeypatch,
        _file(folder / "zipfile" / "__init__.py"),  # as ``zipp`` loads it
        _file(folder / "lib-dynload" / "_json.py"),
        _file(folder / "stray.py"),
        _file(folder / "lib-dynload" / "stray.py"),
        _file(folder / "stray" / "zipfile.py"),
        _file(base / "elsewhere" / "zipfile.py"),
    )
    found = agent_build.loaded_outside_files(base / "project")
    names = {name for name in found if name.startswith("folder_case_")}
    assert names == {f"folder_case_{index}" for index in (2, 3, 4, 5)}
