"""Every PyPI publish path must verify main ancestry before any upload step.

Regression for TraigentBackend#4402: the ancestry check was gated on
refs/tags/v*, so workflow_dispatch skipped it and could publish a commit that
is not on main.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from strict_workflow_yaml import load_workflow

_REPO_ROOT = Path(__file__).resolve().parents[3]
_WORKFLOW_PATH = _REPO_ROOT / ".github" / "workflows" / "publish.yml"
_SCRIPT = _REPO_ROOT / "scripts" / "ci" / "assert_sha_on_main.sh"
_UPLOAD_ACTION = "pypa/gh-action-pypi-publish"


def _steps() -> list[dict[str, Any]]:
    """Steps of the `build` job: every guard runs there, before any upload.

    The upload action lives in the separate `publish` job (see
    test_publish_job_isolation.py), which `needs` this one, so a guard failing
    here prevents the publish job from starting at all.
    """
    workflow = load_workflow(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    return workflow["jobs"]["build"]["steps"]


def _publish_steps() -> list[dict[str, Any]]:
    workflow = load_workflow(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    return workflow["jobs"]["publish"]["steps"]


def _is_upload(step: dict[str, Any]) -> bool:
    return _UPLOAD_ACTION in str(step.get("uses", ""))


def test_publish_job_has_upload_steps() -> None:
    assert sum(_is_upload(s) for s in _publish_steps()) >= 2


def test_publish_job_runs_only_after_the_guarded_build_job() -> None:
    workflow = load_workflow(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert "build" in workflow["jobs"]["publish"]["needs"]
    assert not any(_is_upload(s) for s in _steps())


def test_ancestry_check_is_unconditional_and_precedes_every_upload() -> None:
    steps = _steps()
    idxs = [
        i
        for i, s in enumerate(steps)
        if "assert_sha_on_main.sh" in str(s.get("run", ""))
    ]
    assert len(idxs) == 1, "exactly one ancestry step expected"
    check = steps[idxs[0]]
    # No `if:` means it runs on tag push AND workflow_dispatch.
    assert "if" not in check
    assert not check.get("continue-on-error")
    # The upload steps are in the downstream `publish` job (needs: build).
    assert not [s for s in steps if _is_upload(s)]
    assert "build" in _needs("publish")


def test_ancestry_check_uses_full_history_checkout_and_passes_sha() -> None:
    steps = _steps()
    checkout = next(s for s in steps if "actions/checkout" in str(s.get("uses", "")))
    assert checkout["with"]["fetch-depth"] == 0
    check = next(s for s in steps if "assert_sha_on_main.sh" in str(s.get("run", "")))
    assert check["env"]["GIT_SHA"] == "${{ github.sha }}"
    assert '"$GIT_SHA"' in check["run"]


def _needs(job: str) -> list[str]:
    workflow = load_workflow(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    needs = workflow["jobs"][job]["needs"]
    return [needs] if isinstance(needs, str) else list(needs)


def test_actions_stay_pinned_and_permissions_not_widened() -> None:
    workflow = load_workflow(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["jobs"]["publish"]["permissions"] == {"id-token": "write"}
    assert workflow["jobs"]["build"]["permissions"] == {"contents": "read"}
    for s in [*_steps(), *_publish_steps()]:
        uses = s.get("uses")
        if uses:
            assert len(uses.split("@")[1]) == 40, uses


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@e",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@e",
    }
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


def _run(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(_SCRIPT), *args],
        cwd=cwd,
        env={**os.environ, "SKIP_FETCH": "1"},
        capture_output=True,
        text=True,
    )


def _repo(tmp_path: Path) -> tuple[Path, str, str]:
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "a")
    on_main = _git(tmp_path, "rev-parse", "HEAD")
    # Emulate origin/main with a remote-tracking ref.
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", on_main)
    _git(tmp_path, "checkout", "-q", "-b", "feature")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "b")
    off_main = _git(tmp_path, "rev-parse", "HEAD")
    return tmp_path, on_main, off_main


def test_script_accepts_commit_on_main(tmp_path: Path) -> None:
    repo, on_main, _ = _repo(tmp_path)
    assert _run(repo, on_main).returncode == 0


def test_script_rejects_commit_off_main(tmp_path: Path) -> None:
    repo, _, off_main = _repo(tmp_path)
    result = _run(repo, off_main)
    assert result.returncode != 0
    assert "not reachable" in result.stdout


def test_script_rejects_tag_pointing_elsewhere(tmp_path: Path) -> None:
    repo, on_main, off_main = _repo(tmp_path)
    _git(repo, "tag", "v1.0.0", off_main)
    assert _run(repo, on_main, "v1.0.0").returncode != 0
    _git(repo, "tag", "v1.0.1", on_main)
    assert _run(repo, on_main, "v1.0.1").returncode == 0


_TAG_SCRIPT = _REPO_ROOT / "scripts" / "ci" / "assert_version_tag_matches_sha.sh"


def test_version_tag_check_precedes_every_upload_and_is_unconditional() -> None:
    steps = _steps()
    idxs = [
        i
        for i, s in enumerate(steps)
        if "assert_version_tag_matches_sha.sh" in str(s.get("run", ""))
    ]
    assert len(idxs) == 1
    check = steps[idxs[0]]
    assert "if" not in check
    assert not check.get("continue-on-error")
    assert check["env"]["GIT_SHA"] == "${{ github.sha }}"
    assert (
        check["env"]["VERSION_PYPROJECT"]
        == "${{ steps.package_version.outputs.package_version }}"
    )
    version_step = next(
        i for i, s in enumerate(steps) if s.get("id") == "package_version"
    )
    assert version_step < idxs[0]
    assert not any(_is_upload(s) for s in steps)
    assert "build" in _needs("publish")


def _run_tag(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(_TAG_SCRIPT), *args], cwd=cwd, capture_output=True, text=True
    )


def test_version_tag_absent_is_allowed(tmp_path: Path) -> None:
    repo, on_main, _ = _repo(tmp_path)
    assert _run_tag(repo, on_main, "9.9.9").returncode == 0


def test_version_tag_pointing_elsewhere_is_rejected(tmp_path: Path) -> None:
    repo, on_main, off_main = _repo(tmp_path)
    _git(repo, "tag", "v1.0.0", off_main)
    result = _run_tag(repo, on_main, "1.0.0")
    assert result.returncode != 0
    assert "points at" in result.stdout


def test_version_tag_matching_sha_is_allowed(tmp_path: Path) -> None:
    repo, on_main, _ = _repo(tmp_path)
    _git(repo, "tag", "v1.0.0", on_main)
    assert _run_tag(repo, on_main, "1.0.0").returncode == 0


def test_version_tag_lookup_error_fails_closed(tmp_path: Path) -> None:
    # Not a git repository: show-ref errors (exit 128), which must not read as "absent".
    result = _run_tag(tmp_path, "a" * 40, "1.0.0")
    assert result.returncode != 0
