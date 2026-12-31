"""Writes of tool-derived file names must never follow a planted symlink.

Covers the shared no-follow helper, ``export_evidence_tool`` (deterministic
``<name>.evidence.{json,md}`` names) and the ``apply_config`` ``.bak`` copy.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from traigent.mcp import tools
from traigent.utils import secure_path

needs_symlink = pytest.mark.skipif(
    not hasattr(os, "symlink"), reason="symlinks unavailable"
)


def _stub_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Persistence:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            self.base_dir = Path("unused")

        def list_results(self) -> list[dict[str, Any]]:
            return [{"name": "demo"}]

        def load_result(self, name: str) -> Any:
            return SimpleNamespace()

    monkeypatch.setattr(tools, "PersistenceManager", _Persistence)
    monkeypatch.setattr(
        tools,
        "_serialize_loaded_result",
        lambda _r: {"best_score": 1, "best_config": {}},
    )


@needs_symlink
@pytest.mark.parametrize("suffix", ["json", "md"])
@pytest.mark.parametrize("existing", [True, False])
def test_export_evidence_refuses_symlinked_output_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
    existing: bool,
) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    (ws / ".traigent" / "evidence").mkdir(parents=True)
    outside.mkdir()
    monkeypatch.chdir(ws)
    _stub_persistence(monkeypatch)
    target = outside / "victim.txt"
    if existing:
        target.write_text("keep", encoding="utf-8")
    link = (
        ws
        / ".traigent"
        / "evidence"
        / f"{tools.sanitize_identifier('demo')}.evidence.{suffix}"
    )
    link.symlink_to(target)

    result = tools.export_evidence_tool(result_name="demo")

    assert result["ok"] is False
    assert result["code"] == "path_rejected"
    if existing:
        assert target.read_text(encoding="utf-8") == "keep"
    else:
        assert not target.exists()


@needs_symlink
def test_export_evidence_refuses_symlinked_output_dir_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    monkeypatch.chdir(ws)
    _stub_persistence(monkeypatch)
    (ws / "ev").symlink_to(outside, target_is_directory=True)

    result = tools.export_evidence_tool(result_name="demo", output_dir="ev")

    assert result["ok"] is False
    assert list(outside.iterdir()) == []


@needs_symlink
def test_export_evidence_parent_swapped_after_validation_creates_nothing_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link planted after the path check never redirects directory creation."""
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    (ws / "ev").mkdir(parents=True)
    outside.mkdir()
    monkeypatch.chdir(ws)
    _stub_persistence(monkeypatch)
    real_validate = tools.validate_path

    def _validate_then_swap(path: Any, base: Any, must_exist: bool = False) -> Path:
        resolved = real_validate(path, base, must_exist=must_exist)
        (ws / "ev").rmdir()
        (ws / "ev").symlink_to(outside, target_is_directory=True)
        return resolved

    monkeypatch.setattr(tools, "validate_path", _validate_then_swap)

    result = tools.export_evidence_tool(result_name="demo", output_dir="ev/sub/deeper")

    assert result["ok"] is False
    assert list(outside.rglob("*")) == []


def test_export_evidence_regular_write_is_owner_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_persistence(monkeypatch)

    result = tools.export_evidence_tool(result_name="demo")

    assert result["ok"] is True
    for key in ("json_path", "markdown_path"):
        assert stat.S_IMODE(Path(result[key]).stat().st_mode) == 0o600
    # Re-export replaces the previous bundle.
    assert tools.export_evidence_tool(result_name="demo")["ok"] is True


@needs_symlink
def test_shared_helper_bytes_refuses_final_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    (tmp_path / "ws").mkdir()
    link = tmp_path / "ws" / "f"
    link.symlink_to(outside)

    with pytest.raises(OSError):
        secure_path.write_bytes_nofollow(
            link, b"x", root=tmp_path / "ws", overwrite=True
        )
    assert outside.read_text(encoding="utf-8") == "keep"


@needs_symlink
def test_apply_config_backup_does_not_follow_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import traigent.config_generator.apply as apply_mod
    from traigent.config_generator.types import (
        AutoConfigResult,
        ObjectiveSpec,
        TVarSpec,
    )

    monkeypatch.setattr(apply_mod, "_SAFE_BASE_DIR", str(tmp_path))
    ws = tmp_path / "ws"
    ws.mkdir()
    src = ws / "agent.py"
    src.write_text("def run():\n    return 1\n", encoding="utf-8")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    (ws / "agent.py.bak").symlink_to(victim)
    result = AutoConfigResult(
        tvars=(
            TVarSpec(
                name="temperature",
                range_type="Range",
                range_kwargs={"low": 0.0, "high": 1.0},
            ),
        ),
        objectives=(ObjectiveSpec(name="accuracy", orientation="maximize"),),
    )

    with pytest.raises(OSError):
        apply_mod.apply_config(src, result, "run")

    assert victim.read_text(encoding="utf-8") == "keep"
    assert src.read_text(encoding="utf-8") == "def run():\n    return 1\n"


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def test_helper_rejects_dotdot_component_that_escapes_lexically(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (tmp_path / "out").mkdir()
    with pytest.raises(OSError):
        secure_path.write_text_nofollow(
            ws / ".." / "out" / "x", "x", overwrite=True, root=ws
        )
    assert not (tmp_path / "out" / "x").exists()


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_helper_closes_fd_when_fchmod_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any, **_k: Any) -> None:
        raise PermissionError("fchmod refused")

    # A file that is already private is written despite a refused chmod, so the
    # failing case needs one that is not.
    (tmp_path / "f").write_text("", encoding="utf-8")
    (tmp_path / "f").chmod(0o644)
    monkeypatch.setattr(os, "fchmod", boom)
    before = _open_fd_count()
    with pytest.raises(PermissionError):
        secure_path.write_text_nofollow(
            tmp_path / "f", "x", overwrite=True, root=tmp_path
        )
    assert _open_fd_count() == before


@pytest.mark.parametrize("overwrite", [True, False])
def test_helper_refuses_hardlink_and_leaves_target_intact(
    tmp_path: Path, overwrite: bool
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    outside.chmod(0o644)
    os.link(outside, ws / "linked")

    with pytest.raises(OSError):
        secure_path.write_text_nofollow(
            ws / "linked", "pwn", overwrite=overwrite, root=ws
        )

    assert outside.read_text(encoding="utf-8") == "keep"
    assert stat.S_IMODE(outside.stat().st_mode) == 0o644


def test_export_evidence_other_oserror_is_write_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_persistence(monkeypatch)

    def eio(*_a: Any, **_k: Any) -> None:
        raise OSError(5, "I/O error")

    monkeypatch.setattr(tools, "replace_texts_nofollow", eio)
    result = tools.export_evidence_tool(result_name="demo")
    assert result["ok"] is False
    assert result["code"] == "write_failed"


@needs_symlink
def test_export_evidence_md_refusal_removes_json_written_by_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ev = ws / ".traigent" / "evidence"
    ev.mkdir(parents=True)
    monkeypatch.chdir(ws)
    _stub_persistence(monkeypatch)
    name = tools.sanitize_identifier("demo")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    (ev / f"{name}.evidence.md").symlink_to(victim)

    result = tools.export_evidence_tool(result_name="demo")

    assert result["code"] == "path_rejected"
    assert not (ev / f"{name}.evidence.json").exists()
    assert victim.read_text(encoding="utf-8") == "keep"


@needs_symlink
def test_generate_config_cli_apply_oserror_is_clickexception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import click

    import traigent.config_generator.apply as apply_mod
    from traigent.cli import generate_config_command as cmd

    def refuse(*_a: Any, **_k: Any) -> None:
        raise OSError("refusing to write through symlink")

    monkeypatch.setattr(apply_mod, "apply_config", refuse)
    monkeypatch.setattr(cmd, "_render_python", lambda _r: None)
    with pytest.raises(click.ClickException):
        cmd._apply_generated_config(tmp_path / "a.py", object(), "run", False)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
@pytest.mark.timeout(20)
def test_helper_does_not_hang_on_fifo_target(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    # No reader: a blocking open would hang forever.
    with pytest.raises(OSError):
        secure_path.write_text_nofollow(fifo, "x", overwrite=True, root=tmp_path)
    # With a reader: opens, then is refused as non-regular.
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with pytest.raises(secure_path.ConfinementError):
            secure_path.write_text_nofollow(fifo, "x", overwrite=True, root=tmp_path)
    finally:
        os.close(reader)


def test_export_evidence_cleanup_failure_does_not_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_persistence(monkeypatch)

    def refused(*_a: Any, **_k: Any) -> None:
        raise secure_path.ConfinementError("refused")

    def unlink_fails(*_a: Any, **_k: Any) -> None:
        raise PermissionError("nope")

    monkeypatch.setattr(secure_path, "_swap_in", refused)
    monkeypatch.setattr(secure_path, "unlink_nofollow", unlink_fails)

    result = tools.export_evidence_tool(result_name="demo")

    assert result["ok"] is False
    assert result["code"] == "path_rejected"


def _bundle(ws: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (ws / ".traigent" / "evidence").iterdir()}


@pytest.mark.parametrize("suffix", [".json", ".md"])
def test_refused_second_export_leaves_the_old_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_persistence(monkeypatch)
    first = tools.export_evidence_tool(result_name="demo")
    assert first["ok"]
    path = first["json_path" if suffix == ".json" else "markdown_path"]
    os.link(path, tmp_path / "second-link")
    before = _bundle(tmp_path)

    result = tools.export_evidence_tool(result_name="demo")

    assert result["code"] == "path_rejected"
    assert _bundle(tmp_path) == before


@pytest.mark.parametrize("failing_call", [1, 2])
def test_export_that_fails_while_swapping_restores_the_old_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_call: int
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_persistence(monkeypatch)
    assert tools.export_evidence_tool(result_name="demo")["ok"]
    before = _bundle(tmp_path)
    real = os.replace
    calls = []

    def fail_once(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        if len(calls) == failing_call:
            raise OSError(5, "I/O error")
        real(*args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_once)

    result = tools.export_evidence_tool(result_name="demo")

    assert result["code"] == "write_failed"
    assert _bundle(tmp_path) == before


def test_first_export_that_fails_leaves_no_half_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_persistence(monkeypatch)
    real = os.replace
    calls = []

    def fail_second(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise OSError(5, "I/O error")
        real(*args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_second)

    assert tools.export_evidence_tool(result_name="demo")["ok"] is False
    assert _bundle(tmp_path) == {}


def test_refused_scaffold_dataset_keeps_the_approved_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    created = tools.scaffold_eval_tool(output_path="eval.jsonl")
    assert created["ok"]
    manifest = Path(created["manifest_path"])
    approved = manifest.read_text().replace('"draft",', '"user_approved",')
    manifest.write_text(approved)
    dataset = Path(created["dataset_path"])
    os.link(dataset, tmp_path / "second-link")
    rows = dataset.read_bytes()

    result = tools.scaffold_eval_tool(output_path="eval.jsonl", overwrite=True)

    assert result["code"] == "path_rejected"
    assert manifest.read_text() == approved
    assert dataset.read_bytes() == rows


def _approved_eval(ws: Path) -> dict[Path, str]:
    """A scaffolded eval marked approved: ``{path: its text}``."""
    created = tools.scaffold_eval_tool(output_path="eval.jsonl")
    manifest = Path(created["manifest_path"])
    manifest.write_text(manifest.read_text().replace('"draft",', '"user_approved",'))
    dataset = Path(created["dataset_path"])
    return {path: path.read_text() for path in (manifest, dataset)}


@pytest.mark.parametrize("first_failing_call", [1, 2, 3])
def test_a_target_is_never_absent_or_partial_while_swapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_failing_call: int
) -> None:
    """The replace and every undo after it fail from ``first_failing_call`` on."""
    monkeypatch.chdir(tmp_path)
    old = _approved_eval(tmp_path)
    # What a run that succeeds writes, to tell "complete new" from anything else.
    new_rows = "".join(
        json.dumps(tools._draft_eval_row(i, "other"), sort_keys=True) + "\n"
        for i in range(1, 4)
    )
    manifest, dataset = old
    broken: list[str] = []

    def check() -> None:
        if not manifest.exists() or not dataset.exists():
            broken.append("absent")
            return
        if manifest.read_text() != old[manifest]:
            if json.loads(manifest.read_text())["approval_status"] != "draft":
                broken.append("manifest")
        if dataset.read_text() not in (old[dataset], new_rows):
            broken.append("dataset")

    real = os.replace
    calls: list[int] = []

    def watched(*args: Any, **kwargs: Any) -> None:
        check()
        calls.append(1)
        if len(calls) >= first_failing_call:
            raise OSError(5, "I/O error")
        real(*args, **kwargs)
        check()

    monkeypatch.setattr(os, "replace", watched)

    tools.scaffold_eval_tool(
        agent_type="other", output_path="eval.jsonl", overwrite=True
    )
    check()

    assert broken == []


def test_a_draft_is_still_seen_when_the_replace_and_the_undo_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    old = _approved_eval(tmp_path)
    assert tools._find_unapproved_eval_manifests(tmp_path) == []
    real = os.replace
    calls: list[int] = []

    def fail_after_first(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        if len(calls) >= 2:
            raise OSError(5, "I/O error")
        real(*args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_after_first)

    result = tools.scaffold_eval_tool(output_path="eval.jsonl", overwrite=True)

    assert result["ok"] is False
    found = tools._find_unapproved_eval_manifests(tmp_path)
    assert [entry["approval_status"] for entry in found] == ["draft"]
    manifest, dataset = old
    assert dataset.read_text() == old[dataset]


def _tvl_result() -> Any:
    from traigent.config_generator.types import (
        AutoConfigResult,
        ObjectiveSpec,
        TVarSpec,
    )

    return AutoConfigResult(
        tvars=(
            TVarSpec(
                name="temperature",
                range_type="Range",
                range_kwargs={"low": 0.0, "high": 1.0},
            ),
        ),
        objectives=(ObjectiveSpec(name="accuracy", orientation="maximize"),),
    )


@needs_symlink
@pytest.mark.parametrize("existing", [True, False])
def test_output_tvl_does_not_follow_planted_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: bool
) -> None:
    pytest.importorskip("yaml")
    import click

    from traigent.cli.generate_config_command import _output_tvl

    monkeypatch.setenv("TRAIGENT_CONFIG_BASE_DIR", str(tmp_path / "ws"))
    ws = tmp_path / "ws"
    ws.mkdir()
    src = ws / "agent.py"
    src.write_text("def run():\n    return 1\n", encoding="utf-8")
    victim = tmp_path / "victim.txt"
    if existing:
        victim.write_text("keep", encoding="utf-8")
    (ws / "agent.tvl.yml").symlink_to(victim)

    with pytest.raises(click.ClickException):
        _output_tvl(_tvl_result(), src)

    if existing:
        assert victim.read_text(encoding="utf-8") == "keep"
    else:
        assert not victim.exists()


@needs_symlink
def test_playbook_init_refuses_planted_symlink(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from traigent.cli.playbook_commands import init_playbook

    victim = tmp_path / "victim.yaml"
    link = tmp_path / "playbook.yaml"
    link.symlink_to(victim)

    result = CliRunner().invoke(init_playbook, ["--name", "x", "--path", str(link)])

    assert result.exit_code != 0
    assert not victim.exists()


@needs_symlink
def test_playbook_init_refuses_link_swapped_in_after_precheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The final no-follow open must refuse a link the is_symlink precheck missed."""
    from click.testing import CliRunner

    from traigent.cli.playbook_commands import init_playbook

    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.yaml"
    ws = tmp_path / "ws"
    ws.mkdir()
    link = ws / "playbook.yaml"
    link.symlink_to(victim)  # dangling
    monkeypatch.setattr(Path, "is_symlink", lambda self: False)

    result = CliRunner().invoke(init_playbook, ["--name", "x", "--path", str(link)])

    assert result.exit_code != 0
    assert not victim.exists()
    assert list(outside.iterdir()) == []


@needs_symlink
def test_unlink_nofollow_fallback_refuses_symlinked_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without dir_fd support the lstat walk must still refuse a linked directory."""
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "f"
    victim.write_text("keep", encoding="utf-8")
    root = tmp_path / "root"
    root.mkdir()
    (root / "d").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(os, "supports_dir_fd", set(os.supports_dir_fd) - {os.unlink})

    with pytest.raises(secure_path.ConfinementError):
        secure_path.unlink_nofollow(root / "d" / "f", root=root)

    assert victim.read_text(encoding="utf-8") == "keep"


@pytest.fixture
def umask_022() -> Any:
    old = os.umask(0o022)
    try:
        yield 0o022
    finally:
        os.umask(old)


def test_helper_mode_none_uses_umask_and_keeps_existing_mode(
    tmp_path: Path, umask_022: int
) -> None:
    new = tmp_path / "new.txt"
    secure_path.write_text_nofollow(new, "x", overwrite=False, root=tmp_path, mode=None)
    assert stat.S_IMODE(new.stat().st_mode) == 0o666 & ~umask_022

    old = tmp_path / "old.txt"
    old.write_text("a", encoding="utf-8")
    old.chmod(0o640)
    secure_path.write_text_nofollow(old, "x", overwrite=True, root=tmp_path, mode=None)
    assert stat.S_IMODE(old.stat().st_mode) == 0o640


def test_output_tvl_new_file_follows_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, umask_022: int
) -> None:
    pytest.importorskip("yaml")
    from traigent.cli.generate_config_command import _output_tvl

    monkeypatch.setenv("TRAIGENT_CONFIG_BASE_DIR", str(tmp_path))
    src = tmp_path / "agent.py"
    src.write_text("def run():\n    return 1\n", encoding="utf-8")

    _output_tvl(_tvl_result(), src)

    out = tmp_path / "agent.tvl.yml"
    assert stat.S_IMODE(out.stat().st_mode) == 0o666 & ~umask_022


def test_playbook_init_new_file_follows_umask(tmp_path: Path, umask_022: int) -> None:
    from click.testing import CliRunner

    from traigent.cli.playbook_commands import init_playbook

    target = tmp_path / "playbook.yaml"
    result = CliRunner().invoke(init_playbook, ["--name", "x", "--path", str(target)])

    assert result.exit_code == 0, result.output
    assert stat.S_IMODE(target.stat().st_mode) == 0o666 & ~umask_022


@needs_symlink
def test_export_evidence_cleanup_does_not_follow_swapped_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ev = ws / ".traigent" / "evidence"
    ev.mkdir(parents=True)
    outside.mkdir()
    monkeypatch.chdir(ws)
    _stub_persistence(monkeypatch)
    name = tools.sanitize_identifier("demo")
    victim = outside / f"{name}.evidence.json"
    victim.write_text("keep", encoding="utf-8")
    real = secure_path.write_text_nofollow

    def swap_after_staging(path: Path, text: str, **kw: Any) -> None:
        real(path, text, **kw)
        if path.name.endswith("-1.tmp"):
            ev.rename(ws / ".traigent" / "evidence.real")
            ev.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(secure_path, "write_text_nofollow", swap_after_staging)

    result = tools.export_evidence_tool(result_name="demo")

    assert result["ok"] is False
    assert victim.read_text(encoding="utf-8") == "keep"


def test_unlink_nofollow_removes_file_and_ignores_missing(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    f = tmp_path / "d" / "f"
    f.write_text("x", encoding="utf-8")
    secure_path.unlink_nofollow(f, root=tmp_path)
    assert not f.exists()
    secure_path.unlink_nofollow(f, root=tmp_path)
    with pytest.raises(OSError):
        secure_path.unlink_nofollow(tmp_path / ".." / "f", root=tmp_path)
