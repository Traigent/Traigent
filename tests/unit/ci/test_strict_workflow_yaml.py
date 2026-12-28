"""The strict workflow loader must reject ambiguous mappings and accept normal ones."""

from __future__ import annotations

import pytest
from strict_workflow_yaml import DuplicateWorkflowKeyError, load_workflow

_DUPLICATES = {
    "nested_mapping": "jobs:\n  a:\n    permissions: read-all\n    permissions: write-all\n",
    "flow_mapping": "jobs:\n  a:\n    permissions: {contents: read, contents: write}\n",
    "top_level_on": "on:\n  push:\nname: x\non:\n  release:\n",
    "top_level_on_vs_true": "on:\n  push:\ntrue:\n  release:\n",
    "str_tag_key": "a:\n  contents: read\n  !!str contents: write\n",
    "alias_key": "k: &k contents\na:\n  contents: read\n  *k : write\n",
    "duplicate_job_name": (
        "jobs:\n  test:\n    runs-on: x\n  publish:\n    runs-on: x\n  test:\n    runs-on: y\n"
    ),
    "case_only_key": "a:\n  permissions: read-all\n  Permissions: write-all\n",
    "case_only_top_level": "permissions:\n  contents: read\nPermissions: write-all\n",
    "case_only_flow": "a: {id-token: none, ID-Token: write}\n",
    "bare_on_vs_quoted_on": "on:\n  push:\n'on':\n  release:\n",
    "quoted_on_vs_bare_on": "'on':\n  push:\non:\n  release:\n",
    "bare_true_vs_quoted_true": "a:\n  true: x\n  'true': y\n",
    "bare_null_vs_quoted_null": "a:\n  null: x\n  'null': y\n",
    "bare_int_vs_quoted_int": "a:\n  1: x\n  '1': y\n",
    "quoted_int_vs_bare_int": "a:\n  '1': x\n  1: y\n",
    "bare_On_vs_quoted_ON": "On:\n  push:\n'ON':\n  release:\n",
}


@pytest.mark.parametrize("text", _DUPLICATES.values(), ids=_DUPLICATES.keys())
def test_duplicate_or_case_variant_keys_are_rejected(text: str) -> None:
    with pytest.raises(DuplicateWorkflowKeyError):
        load_workflow(text)


def test_normal_workflow_loads() -> None:
    doc = load_workflow(
        "name: x\non:\n  push:\n    tags: ['v*']\npermissions:\n  contents: read\n"
        "jobs:\n  a:\n    runs-on: ubuntu-latest\n    steps:\n    - run: echo hi\n"
        "  b:\n    runs-on: ubuntu-latest\n"
    )
    assert doc["jobs"]["a"]["steps"] == [{"run": "echo hi"}]
    assert doc["permissions"] == {"contents": "read"}


def test_merge_key_with_explicit_override_is_allowed() -> None:
    doc = load_workflow("a:\n  <<: {contents: write}\n  contents: read\n")
    assert doc["a"]["contents"] == "read"


def test_same_key_in_different_mappings_is_allowed() -> None:
    doc = load_workflow("a:\n  permissions: read-all\nb:\n  permissions: write-all\n")
    assert doc["a"]["permissions"] == "read-all"
