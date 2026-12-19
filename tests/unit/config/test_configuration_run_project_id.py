"""An explicit project id is used exactly as given or rejected, never trimmed."""

from __future__ import annotations

import pytest

from traigent.config.project import (
    configuration_run_target,
    require_configuration_run_project,
)


@pytest.mark.parametrize("bad", [" proj_a", "proj_a ", "\tproj_a", "", "   "])
def test_padded_or_empty_explicit_project_id_is_rejected(
    bad: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from-env")
    with pytest.raises(ValueError):
        require_configuration_run_project(bad)
    headers: dict[str, str] = {}
    with pytest.raises(ValueError):
        configuration_run_target("https://x.test/api/v1", bad, "c1", headers)
    assert headers == {}


def test_clean_explicit_project_id_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from-env")
    assert require_configuration_run_project("proj_a") == "proj_a"
    headers: dict[str, str] = {}
    url = configuration_run_target("https://x.test/api/v1", "proj_a", "c1", headers)
    assert url.endswith("/projects/proj_a/configuration-runs/c1")
    assert headers == {"X-Project-Id": "proj_a"}


def test_absent_explicit_project_id_uses_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from-env")
    assert require_configuration_run_project(None) == "from-env"
