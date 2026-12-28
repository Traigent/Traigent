"""Whatever is stored can be restored: capture leaves out what a restore refuses."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from tests.unit.snapshot import helpers
from tests.unit.snapshot.helpers import WRITE
from traigent.snapshot import (
    EvaluatorInputs,
    build_execution_snapshot,
    publish_snapshot,
)
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.checkout import checkout_snapshot
from traigent.snapshot.completeness import snapshot_reasons


@pytest.mark.skipif(os.name == "nt", reason="these names cannot be made on Windows")
def test_a_project_with_names_no_restore_writes_is_still_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, agent = helpers.make_git_agent(tmp_path, "snapagent_names")
    (repo / "CON.py").write_text("V = 1\n", encoding="utf-8")
    (repo / "requirements:extra.txt").write_text("x\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("CON", repo / "CON.py")
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "CON", helper)
    spec.loader.exec_module(helper)

    def AUX(output: str, expected: str) -> float:  # noqa: N802 - a device name
        return 1.0

    try:
        snapshot = build_execution_snapshot(
            agent=agent, evaluator=EvaluatorInputs(metric_functions={"AUX": AUX})
        )
    finally:
        sys.modules.pop("snapagent_names", None)
    store = LocalDirStore(tmp_path / "store")
    ref = publish_snapshot(store, snapshot, **WRITE)

    restored = checkout_snapshot(ref.manifest_digest, store=store, to=tmp_path / "out")

    assert restored.status == "partial"
    names = [path.name for path in restored.path.rglob("*")]
    assert "snapagent_names.py" in names
    assert not {"CON.py", "requirements:extra.txt", "AUX.py"} & set(names)
    assert "name_AUX.py" in names
    assert "AGENT_SOURCE_UNAVAILABLE" in snapshot_reasons(
        snapshot.manifest, snapshot.parts
    )
