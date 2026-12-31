"""The no-new-echo check is wired into the required PR gate and the local gate."""

from __future__ import annotations

import os
import re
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
    assert step.get("env") == {"BASE_SHA": "${{ " + BASE_EXPR + " }}"}
    assert re.search(r'no_echo_step\.sh "\$BASE_SHA"\s*$', step["run"].strip())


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


def _section_body() -> str:
    text = (ROOT / "scripts" / "local_gate.sh").read_text(encoding="utf-8")
    match = re.search(r"^no_echo_section\(\) \{\n.*?^\}\n", text, re.S | re.M)
    assert match, "no_echo_section function not found in local_gate.sh"
    return match.group(0)


def test_local_gate_calls_section_unconditionally_and_failure_sets_accumulator() -> (
    None
):
    text = (ROOT / "scripts" / "local_gate.sh").read_text(encoding="utf-8")
    assert "LOCAL_GATE_ONLY" not in text
    calls = [
        ln
        for ln in text.splitlines()
        if ln.strip().endswith("no_echo_section; fi") or ln.strip() == "no_echo_section"
    ]
    assert calls == ["if ! skip no-echo; then no_echo_section; fi"]
    body = _section_body()
    assert re.search(r'then\n\s*echo "no-echo:.*\n\s*FAIL=1', body)


def _run_section(repo: Path) -> subprocess.CompletedProcess[str]:
    """Run the real no_echo_section body from local_gate.sh against a temp repo."""
    script = (
        "set -uo pipefail\nFAIL=0\nbase_ref=origin/develop\n"
        'hr() { :; }\nsection() { echo "== $1"; }\n'
        + _section_body()
        + 'no_echo_section\necho "FAIL=$FAIL"\n'
    )
    return subprocess.run(
        ["bash", "-c", script],
        cwd=repo,
        env=ENV,
        capture_output=True,
        text=True,
        check=False,
    )


def test_local_gate_section_sets_failure_on_violation(tmp_path: Path) -> None:
    _make_repo(tmp_path, "def f(v):\n    raise ValueError(f'{v}')\n")
    run = _run_section(tmp_path)
    assert "FAIL=1" in run.stdout, run.stdout + run.stderr
    assert any(line.startswith("no-echo:") for line in run.stdout.splitlines())


def test_local_gate_section_passes_on_clean_repo(tmp_path: Path) -> None:
    _make_repo(tmp_path, "def f(v):\n    raise ValueError('fixed')\n")
    run = _run_section(tmp_path)
    assert "FAIL=0" in run.stdout, run.stdout + run.stderr
    assert not any(line.startswith("no-echo:") for line in run.stdout.splitlines())
