"""The ONE shared project-id rule: fullmatch, never trimmed, blank env is unset."""

from __future__ import annotations

import pytest

from traigent.config.project import (
    PROJECT_ENV_VAR,
    PROJECT_ID_PATTERN,
    read_optional_project_env,
    require_project_id,
    scope_api_path,
    validate_project_id,
)

BAD_IDS = [
    " project-a ",
    "project-a ",
    "\tproject-a\t",
    "a.b",
    "a:b",
    "a b",
    "a/b",
    "a" * 129,
    "-a",
    "_a",
]


@pytest.mark.parametrize("project_id", BAD_IDS)
def test_bad_ids_refuse(project_id):
    with pytest.raises(ValueError):
        validate_project_id(project_id, operation="op")
    with pytest.raises(ValueError):
        require_project_id(project_id, operation="op")
    with pytest.raises(ValueError):
        scope_api_path("/api/v1beta/measures", project_id)


@pytest.mark.parametrize("project_id", [None, "", 5])
def test_missing_needs_a_project(project_id):
    with pytest.raises(ValueError, match="op needs a project: set TRAIGENT_PROJECT_ID"):
        validate_project_id(project_id, operation="op")


def test_padded_message_is_exact():
    with pytest.raises(
        ValueError, match="^project_id must not have surrounding whitespace$"
    ):
        validate_project_id(" a ", operation="op")


@pytest.mark.parametrize("project_id", ["proj_a-1", "a", "A" * 128])
def test_good_ids_pass_unchanged(project_id):
    assert PROJECT_ID_PATTERN.fullmatch(project_id)
    assert validate_project_id(project_id, operation="op") == project_id


def test_exact_scoped_path():
    assert (
        scope_api_path("/api/v1beta/measures", "proj_a-1")
        == "/api/v1beta/projects/proj_a-1/measures"
    )
    assert scope_api_path("/api/v1beta", None) == "/api/v1beta"


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_blank_env_is_unset(monkeypatch, value):
    monkeypatch.setenv(PROJECT_ENV_VAR, value)
    assert read_optional_project_env() is None


def test_padded_env_is_returned_untrimmed(monkeypatch):
    monkeypatch.setenv(PROJECT_ENV_VAR, " project-a ")
    assert read_optional_project_env() == " project-a "
