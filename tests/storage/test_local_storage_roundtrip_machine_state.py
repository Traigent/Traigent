"""The local session store is machine-read state: tuned values round-trip exactly.

A non-secret tuned value whose key merely looks credential-like (``stop_token``,
``auth_mode``) must survive a save/reload unchanged, or dedup and cache lookups
miss and the run is repeated (and paid for again).
"""

from __future__ import annotations

import json
import os

from click.testing import CliRunner

from traigent.cli.main import cli
from traigent.storage.local_storage import LocalStorageManager

CFG = {"model": "m1", "stop_token": "</s>", "auth_mode": "none", "max_tokens": 256}


def _seed(tmp_path):
    storage = LocalStorageManager(str(tmp_path))
    sid = storage.create_session("fn", metadata={"dataset_name": "ds"})
    storage.add_trial_result(sid, dict(CFG), 0.9)
    storage.finalize_session(sid, "completed", best_config=dict(CFG), best_score=0.9)
    return storage, sid


def test_reloaded_session_keeps_exact_config(tmp_path) -> None:
    _, sid = _seed(tmp_path)
    reloaded = LocalStorageManager(str(tmp_path)).load_session(sid)
    assert reloaded is not None
    assert reloaded.trials[0].config == CFG
    assert reloaded.best_config == CFG


def test_is_config_seen_hits_after_reload(tmp_path) -> None:
    _seed(tmp_path)
    fresh = LocalStorageManager(str(tmp_path))
    assert fresh.is_config_seen("fn", "ds", dict(CFG), list(CFG))


def test_find_cached_result_hits_after_reload(tmp_path) -> None:
    _, sid = _seed(tmp_path)
    fresh = LocalStorageManager(str(tmp_path))
    hit = fresh.find_cached_result(sid, dict(CFG))
    assert hit is not None and hit.score == 0.9
    across = fresh.find_cached_result_across_sessions("fn", "ds", dict(CFG), list(CFG))
    assert across is not None and across.config == CFG


def test_cli_export_writes_the_real_config(tmp_path) -> None:
    _, sid = _seed(tmp_path)
    out = os.path.join(str(tmp_path), "prod.json")
    result = CliRunner().invoke(
        cli, ["export", f"local:{sid}", "-o", out, "-d", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert json.load(open(out))["config"] == CFG
