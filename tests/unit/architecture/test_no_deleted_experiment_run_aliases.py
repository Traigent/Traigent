"""Static guard: SDK source must not reference a deleted experiment-run alias path.

Deleted: ``PUT .../experiment-runs/runs/{id}`` (no further segment), the
``.../runs/{id}/configurations`` list/create, and ``.../runs/{id}/configurations/{cfg}``
without ``/status``. The live status tails stay allowed.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = REPO_ROOT / "traigent"
TESTS_ROOT = REPO_ROOT / "tests"
# Test code, fixtures, mocks and recorded payloads are scanned too. The only exception is
# this guard's own file, which spells the deleted shapes on purpose.
_ALLOWLIST = {Path(__file__).resolve()}
_TEXT_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".txt", ".md", ".har"}

_RUN_PATH = re.compile(
    r"experiment-runs/runs/(?:\{[^}]+\}|\$\{[^}]+\}|[^/\s'\"`?\\{}]+)"
    r"((?:/[^'\"`?\s\\{}]*(?:\{[^}]+\}[^'\"`?\s\\{}/]*)*)*)"
)


def _classify(rest: str) -> str | None:
    if rest in ("", "/"):
        return "bare experiment-runs/runs/{id} (the deleted PUT alias)"
    if rest.startswith("/configurations"):
        if re.fullmatch(r"/configurations/[^/]+/status", rest):
            return None
        return "configurations list/create/detail alias"
    return None


def _violations(files: dict[str, str]) -> list[str]:
    found = []
    for name, text in files.items():
        for match in _RUN_PATH.finditer(text):
            why = _classify(match.group(1))
            if why:
                found.append(f"{name}: {why}: {match.group(0)}")
    return found


def test_source_has_no_deleted_experiment_run_alias() -> None:
    files = {
        str(path.relative_to(PACKAGE_ROOT)): path.read_text(encoding="utf-8")
        for path in PACKAGE_ROOT.rglob("*.py")
    }
    assert len(files) > 100
    assert _violations(files) == []


def test_tests_fixtures_and_mocks_have_no_deleted_experiment_run_alias() -> None:
    files = {
        str(path.relative_to(TESTS_ROOT)): path.read_text(
            encoding="utf-8", errors="ignore"
        )
        for path in TESTS_ROOT.rglob("*")
        if path.is_file()
        and path.suffix in _TEXT_SUFFIXES
        and path.resolve() not in _ALLOWLIST
    }
    assert len(files) > 100
    assert _violations(files) == []


def test_guard_flags_deleted_shapes_and_accepts_live_ones() -> None:
    bad = [
        'url = f"{api_base}/experiment-runs/runs/{experiment_run_id}"',
        'url = f"{base}/experiment-runs/runs/{run_id}/configurations"',
        'url = f"{base}/experiment-runs/runs/{run_id}/configurations/{cfg}"',
    ]
    for text in bad:
        assert _violations({"x.py": text}), text
    good = [
        'url = f"{api_base}/experiment-runs/runs/{experiment_run_id}/status"',
        'url = f"{b}/experiment-runs/runs/{r}/configurations/{c}/status"',
        '_route("PUT", r"/experiment-runs/runs/[^/]+/status", PHASE)',
    ]
    for text in good:
        assert _violations({"x.py": text}) == [], text
