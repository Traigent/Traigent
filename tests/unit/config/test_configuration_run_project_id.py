"""An explicit project id is trimmed like the project header; blank is rejected."""

from __future__ import annotations

import pytest

from traigent.config.project import (
    configuration_run_target,
    require_configuration_run_project,
)


@pytest.mark.parametrize("bad", ["", "   ", "\t"])
def test_blank_explicit_project_id_is_rejected_even_with_env_set(
    bad: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from-env")
    with pytest.raises(ValueError):
        require_configuration_run_project(bad)
    headers: dict[str, str] = {}
    with pytest.raises(ValueError):
        configuration_run_target("https://x.test/api/v1", bad, "c1", headers)
    assert headers == {}


@pytest.mark.parametrize("padded", [" proj_a", "proj_a ", "\tproj_a"])
def test_padded_explicit_project_id_is_trimmed(
    padded: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from-env")
    assert require_configuration_run_project(padded) == "proj_a"
    headers: dict[str, str] = {}
    url = configuration_run_target("https://x.test/api/v1", padded, "c1", headers)
    assert url.endswith("/projects/proj_a/configuration-runs/c1")
    assert headers == {"X-Project-Id": "proj_a"}


def test_clean_explicit_project_id_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from-env")
    assert require_configuration_run_project("proj_a") == "proj_a"


def test_absent_explicit_project_id_uses_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from-env")
    assert require_configuration_run_project(None) == "from-env"
