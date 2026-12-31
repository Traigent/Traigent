"""Identity digests read a bounded number of bytes, and never digest a prefix."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import py_compile
import sys
import zipfile
import zipimport
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from traigent.identity import agent_build, evaluator_version

_BIG = b"#" * 200_000 + b"\nX = 1\n"


def _sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _limit(monkeypatch: pytest.MonkeyPatch, per_file: int, total: int) -> None:
    monkeypatch.setattr(agent_build, "MAX_FILE_READ_BYTES", per_file)
    monkeypatch.setattr(agent_build, "MAX_BUILD_READ_BYTES", total)


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., ModuleType]]:
    """Import a module from a folder or an archive, and unload it afterwards."""
    loaded: list[str] = []

    def _load(entry: Path, name: str) -> ModuleType:
        monkeypatch.syspath_prepend(str(entry))
        importlib.invalidate_caches()
        loaded.append(name)
        return importlib.import_module(name)

    yield _load
    for name in loaded:
        sys.modules.pop(name, None)


def test_a_file_at_the_limit_keeps_its_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _limit(monkeypatch, len(_BIG), len(_BIG))
    (tmp_path / "uv.lock").write_bytes(_BIG)
    assert agent_build._dependency_lock_digest(tmp_path) == _sha(_BIG)


def test_a_file_over_the_limit_has_no_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _limit(monkeypatch, len(_BIG) - 1, 10 * len(_BIG))
    (tmp_path / "uv.lock").write_bytes(_BIG)
    assert agent_build._dependency_lock_digest(tmp_path) is None


def test_a_file_that_grows_while_read_has_no_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The size seen before reading is not trusted: no digest of a prefix."""
    path = tmp_path / "grown"
    path.write_bytes(_BIG)
    real = os.fstat

    def _small(descriptor: int) -> Any:
        return os.stat_result((*real(descriptor)[:6], 1, 0, 0, 0))

    monkeypatch.setattr(os, "fstat", _small)
    with pytest.raises(OSError):
        agent_build.file_digest(path, agent_build.ReadBudget(100_000, 10**9))


def test_helper_modules_past_a_limit_are_not_covered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load: Callable[..., ModuleType],
) -> None:
    sources = {
        "limit_a": b"A = 1\n" + b"#" * 100,
        "limit_b": _BIG,
        "limit_c": b"C = 1\n" + b"#" * 100,
        "limit_d": b"D = 1\n" + b"#" * 100,
    }
    for name, source in sources.items():
        (tmp_path / f"{name}.py").write_bytes(source)
        load(tmp_path, name)
    # "a" fits, "b" is too large for one file, "d" passes the total.
    _limit(monkeypatch, 1000, 250)

    digests, covered, gaps = agent_build._enumerate_helper_modules(tmp_path)

    assert digests == {
        f"{name}.py": _sha(sources[name]) for name in ("limit_a", "limit_c")
    }
    assert gaps == ["helper_module_unreadable"] * 2
    assert "limit_b.py" in covered  # still listed as a project file


def test_an_evaluator_helper_over_the_limit_leaves_no_digests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load: Callable[..., ModuleType],
) -> None:
    source = b"def score(x):\n    return x\n" + b"#" * 5000
    (tmp_path / "limit_scorer.py").write_bytes(source)
    code = {"scoring_function": load(tmp_path, "limit_scorer").score}
    assert evaluator_version._helper_digests(code) == {"limit_scorer.py": _sha(source)}
    _limit(monkeypatch, 1000, 10**6)
    assert evaluator_version._helper_digests(code) is None


def _archive(path: Path, name: str, source: bytes, compression: int) -> Path:
    with zipfile.ZipFile(path, "w", compression) as archive:
        archive.writestr(f"{name}.py", source)
    return path


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_a_zipped_module_keeps_the_digest_of_what_the_importer_reads(
    tmp_path: Path, load: Callable[..., ModuleType], compression: int
) -> None:
    name = f"limit_zipped_{compression}"
    archive = _archive(tmp_path / "code.zip", name, _BIG, compression)
    module = load(archive, name)
    assert isinstance(module.__loader__, zipimport.zipimporter)

    path = Path(module.__file__ or "")
    assert agent_build.loaded_module_digest(name, path) == _sha(_BIG)


def test_a_zip_member_is_limited_by_its_decompressed_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load: Callable[..., ModuleType],
) -> None:
    source = b"#" * 5_000_000 + b"\n"
    archive = _archive(
        tmp_path / "bomb.zip", "limit_bomb", source, zipfile.ZIP_DEFLATED
    )
    assert archive.stat().st_size < 20_000
    path = Path(load(archive, "limit_bomb").__file__ or "")
    _limit(monkeypatch, 100_000, 10**9)

    budget = agent_build.read_budget()
    assert agent_build.loaded_module_digest("limit_bomb", path, budget) is None
    # It stopped at the limit instead of decompressing the member.
    assert 10**9 - budget.left <= 100_000 + 65536


def test_a_false_declared_size_does_not_give_a_digest_of_a_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load: Callable[..., ModuleType],
) -> None:
    source = b"X = 1\n" + b"#" * 50_000 + b"\n"
    archive = _archive(tmp_path / "lie.zip", "limit_lie", source, zipfile.ZIP_DEFLATED)
    path = Path(load(archive, "limit_lie").__file__ or "")
    with zipfile.ZipFile(archive) as opened:
        real = opened.infolist()[0].file_size
    data = archive.read_bytes()
    size = real.to_bytes(4, "little")
    archive.write_bytes(data.replace(size, (6).to_bytes(4, "little")))

    assert agent_build.loaded_module_digest("limit_lie", path) == _sha(source)
    _limit(monkeypatch, 1000, 10**9)
    assert agent_build.loaded_module_digest("limit_lie", path) is None


def test_a_source_over_the_limit_counts_as_changed(tmp_path: Path) -> None:
    source = tmp_path / "hashed.py"
    source.write_bytes(_BIG)
    cached = py_compile.compile(
        str(source),
        cfile=str(tmp_path / "hashed.pyc"),
        invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
    )
    info = source.stat()

    def _matches(per_file: int) -> bool:
        budget = agent_build.ReadBudget(per_file, 10**9)
        return agent_build._bytecode_matches(cached, str(source), info, budget)

    assert _matches(len(_BIG)) is True
    assert _matches(len(_BIG) - 1) is False


@pytest.mark.parametrize("kind", ["absent", "good", "large", "folder", "link", "fifo"])
def test_a_lockfile_without_a_digest_leaves_coverage_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    lock = tmp_path / "uv.lock"
    if kind in ("good", "large"):
        lock.write_bytes(_BIG)
    elif kind == "folder":
        lock.mkdir()
    elif kind == "link":
        lock.symlink_to(tmp_path / "nowhere")
    elif kind == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("needs named pipes")
        os.mkfifo(lock)
    if kind == "large":
        _limit(monkeypatch, 10, 10)
    monkeypatch.setattr(
        agent_build, "_code_revision_of", lambda *_: (None, set(), tmp_path)
    )

    def agent() -> None:
        return None

    agent_build.declare_agent_assets(
        helper_modules={}, prompts={}, tool_definitions={}, coverage="complete"
    )(agent)

    base = agent_build.collect_agent_build_base(agent, agent_id="agent")

    assert base is not None
    complete = kind in ("absent", "good")
    assert base.coverage == ("complete" if complete else "partial")
    assert base.gaps == (() if complete else ("dependency_lock_unreadable",))
