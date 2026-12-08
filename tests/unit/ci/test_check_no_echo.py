"""Behaviour of scripts/ci/check_no_echo.py on temp git repos."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ci" / "check_no_echo.py"
CANARY = "CANARY_MESSAGE_TEXT"
ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, env=ENV, check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(repo: Path, files: dict[str, str], msg: str) -> str:
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def _run(repo: Path, base: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--base", base],
        cwd=repo,
        env=ENV,
        capture_output=True,
        text=True,
        check=False,
    )


def _scan(
    tmp_path: Path, base_src: str, new_src: str
) -> subprocess.CompletedProcess[str]:
    _git(tmp_path, "init", "-q")
    base = _commit(tmp_path, {"traigent/mod.py": base_src}, "base")
    _commit(tmp_path, {"traigent/mod.py": new_src}, "candidate")
    return _run(tmp_path, base)


HEAD = "import logging\nlogger = logging.getLogger(__name__)\nv = 1\n"


@pytest.mark.parametrize(
    "line",
    [
        f'raise ValueError(f"{CANARY} {{v}}")',
        f'raise ValueError("{CANARY} {{}}".format(v))',
        f'raise ValueError("{CANARY} %s" % v)',
        f'raise ValueError("{CANARY}" + str(v))',
        f'raise ValueError("".join(("{CANARY}", str(v))))',
        "raise ValueError(str(v))",
        "msg = 'x'\nraise ValueError(msg)",
        f'logger.debug("{CANARY} %s", v)',
        f'logger.info(f"{CANARY} {{v}}")',
        "logger.warning(v)",
        "logger.error(msg=str(v))",
        'audit.log(20, f"{v}")',
        'raise ValueError(message=f"{v}")',
        "raise X(message=str(d))",
        "raise X(msg=str(d))",
        'np = logging.getLogger("n")\nnp.log(20, str(d))',
        'self.logger.log(10, "x %s", v)',
        'raise ValueError(f"# no-echo-ok: reason {v}")',
        f'logger.log(10, "{CANARY} %s", v)',
    ],
)
def test_added_echo_fails_without_leaking_text(tmp_path: Path, line: str) -> None:
    result = _scan(tmp_path, HEAD, HEAD + line + "\n")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "traigent/mod.py:" in result.stdout
    assert CANARY not in result.stdout + result.stderr


@pytest.mark.parametrize(
    "line",
    [
        'logger.info("fixed")',
        'logger.log(10, "fixed")',
        'raise ValueError("fixed")',
        "raise ValueError",
        "raise ValueError()",
        "import math\nmath.log(v, 2)",
        "import numpy as np\nnp.log(v, 2)",
        'raise X(message="fixed")',
        'raise ValueError(f"{v}")  # no-echo-ok: v is an enum name',
    ],
)
def test_added_safe_site_passes(tmp_path: Path, line: str) -> None:
    result = _scan(tmp_path, HEAD, HEAD + line + "\n")
    assert result.returncode == 0, result.stdout + result.stderr


def test_committed_violation_fixed_only_in_working_tree_still_fails(
    tmp_path: Path,
) -> None:
    _git(tmp_path, "init", "-q")
    base = _commit(tmp_path, {"traigent/mod.py": HEAD}, "base")
    _commit(tmp_path, {"traigent/mod.py": HEAD + "raise ValueError(str(v))\n"}, "c")
    (tmp_path / "traigent" / "mod.py").write_text(HEAD, encoding="utf-8")
    assert _run(tmp_path, base).returncode == 1


def test_added_line_starting_with_plus_plus_is_not_a_file_header(
    tmp_path: Path,
) -> None:
    base = HEAD + "x = 1\ny = 2\n"
    new = HEAD + 'DOC = """\n++ doc\n"""\nx = 1\nraise ValueError(f"{v}")\ny = 2\n'
    result = _scan(tmp_path, base, new)
    assert result.returncode == 1, result.stdout + result.stderr


def test_marker_without_reason_fails(tmp_path: Path) -> None:
    result = _scan(
        tmp_path, HEAD, HEAD + "raise ValueError(str(v))  # no-echo-ok:   \n"
    )
    assert result.returncode == 1


def test_marker_on_another_line_of_multiline_site_passes(tmp_path: Path) -> None:
    new = HEAD + "raise ValueError(\n    str(v),  # no-echo-ok: closed enum\n)\n"
    assert _scan(tmp_path, HEAD, new).returncode == 0


def test_unchanged_existing_echo_passes(tmp_path: Path) -> None:
    old = HEAD + "logger.info(f'{v}')\n"
    new = old + "x = 2\n"
    assert _scan(tmp_path, old, new).returncode == 0


def test_moved_existing_echo_line_fails(tmp_path: Path) -> None:
    # Moving the line to another file makes it an added line there.
    _git(tmp_path, "init", "-q")
    echo = "logger.info(f'{v}')\n"
    base = _commit(
        tmp_path, {"traigent/a.py": HEAD + echo, "traigent/b.py": HEAD}, "base"
    )
    _commit(tmp_path, {"traigent/a.py": HEAD, "traigent/b.py": HEAD + echo}, "move")
    result = _run(tmp_path, base)
    assert result.returncode == 1
    assert "traigent/b.py:" in result.stdout


def test_files_outside_traigent_are_ignored(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    base = _commit(tmp_path, {"traigent/mod.py": HEAD}, "base")
    _commit(tmp_path, {"scripts/tool.py": "raise ValueError(str(1))\n"}, "c")
    assert _run(tmp_path, base).returncode == 0


def test_unresolved_base_exits_2(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    _commit(tmp_path, {"traigent/mod.py": HEAD}, "base")
    result = _run(tmp_path, "0" * 40)
    assert result.returncode == 2
    assert (
        result.stdout.strip()
        == "no-echo: cannot resolve --base or its diff against HEAD"
    )
