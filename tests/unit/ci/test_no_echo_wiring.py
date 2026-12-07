"""The no-new-echo check is wired into the required PR gate and the local gate."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github" / "workflows" / "pr-gate.yml"
ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}
CLEAN = "import logging\nlogger = logging.getLogger(__name__)\n"
BASE_EXPR = "github.event.pull_request.base.sha || github.event.merge_group.base_sha"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, env=ENV, check=True, capture_output=True, text=True
    ).stdout.strip()


def _make_repo(repo: Path, added: str) -> str:
    """Temp repo with the scripts copied in; returns the base sha."""
    (repo / "scripts" / "ci").mkdir(parents=True)
    for name in ("check_no_echo.py", "no_echo_step.sh"):
        shutil.copy(ROOT / "scripts" / "ci" / name, repo / "scripts" / "ci" / name)
    shutil.copy(ROOT / "scripts" / "local_gate.sh", repo / "scripts" / "local_gate.sh")
    _git(repo, "init", "-q", "-b", "feature/x")
    (repo / "traigent").mkdir()
    (repo / "traigent" / "mod.py").write_text(CLEAN, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/develop", base)
    (repo / "traigent" / "mod.py").write_text(CLEAN + added, encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "candidate")
    return base


def test_pr_gate_step_is_unconditional_in_required_job() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["required-pr-gate"]["steps"]
    matches = [s for s in steps if "no_echo_step.sh" in str(s.get("run", ""))]
    assert len(matches) == 1
    step = matches[0]
    assert "if" not in step
    assert "continue-on-error" not in step
    assert BASE_EXPR in "".join(str(v) for v in step.get("env", {}).values())


def test_step_script_fails_on_added_violation_and_passes_when_clean(
    tmp_path: Path,
) -> None:
    bad = tmp_path / "bad"
    bad.mkdir()
    base = _make_repo(bad, "def f(v):\n    raise ValueError(f'{v}')\n")
    run = subprocess.run(
        ["bash", "scripts/ci/no_echo_step.sh", base],
        cwd=bad,
        env=ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode != 0, run.stdout + run.stderr

    good = tmp_path / "good"
    good.mkdir()
    base = _make_repo(good, "def f(v):\n    raise ValueError('fixed')\n")
    run = subprocess.run(
        ["bash", "scripts/ci/no_echo_step.sh", base],
        cwd=good,
        env=ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr


def _gate(repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "scripts/local_gate.sh"],
        cwd=repo,
        env=ENV | {"LOCAL_GATE_ONLY": "no_echo"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_local_gate_section_fails_on_violation(tmp_path: Path) -> None:
    _make_repo(tmp_path, "def f(v):\n    raise ValueError(f'{v}')\n")
    run = _gate(tmp_path)
    assert run.returncode != 0, run.stdout + run.stderr
    assert any(line.startswith("no-echo:") for line in run.stdout.splitlines())


def test_local_gate_section_passes_on_clean_repo(tmp_path: Path) -> None:
    _make_repo(tmp_path, "def f(v):\n    raise ValueError('fixed')\n")
    run = _gate(tmp_path)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not any(line.startswith("no-echo:") for line in run.stdout.splitlines())
