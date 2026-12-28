"""MCP tool hardening: exception text (#2625) and manifest symlinks (#2626)."""

from __future__ import annotations

import importlib
import logging
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from traigent import _site_imports
from traigent.mcp import tools

_CANARY = "SYNTHETIC_CANARY sk-proj-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"


def _run_failing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> dict:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "agent.py").write_text("x = 1\n", encoding="utf-8")

    def boom(*args: object, **kwargs: object) -> None:
        raise ValueError(_CANARY)

    monkeypatch.setattr("traigent.utils.env_config.is_mock_llm", lambda: False)
    monkeypatch.setattr(tools, "_run_loaded_optimizations", boom)
    return tools.run_optimization_tool(
        script_path="agent.py", mode=mode, confirm=True, cost_limit=5.0
    )


_CUSTOMER = "Alice_has_diabetes and password=hunter2 secret customer text"


@pytest.mark.parametrize("mode", ["real", "mock"])
def test_failure_is_content_free_in_response_and_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "agent.py").write_text("x = 1\n", encoding="utf-8")

    def boom(*args: object, **kwargs: object) -> None:
        raise ValueError(f"{_CUSTOMER} {_CANARY}")

    monkeypatch.setattr("traigent.utils.env_config.is_mock_llm", lambda: False)
    monkeypatch.setattr(tools, "_run_loaded_optimizations", boom)
    with caplog.at_level(logging.DEBUG):
        result = tools.run_optimization_tool(
            script_path="agent.py", mode=mode, confirm=True, cost_limit=5.0
        )

    assert result["code"] == "optimization_failed"
    assert "ValueError" in result["message"]
    blob = result["message"] + "\n" + caplog.text
    for needle in ("Alice_has_diabetes", "hunter2", "SYNTHETIC_CANARY", "sk-proj-"):
        assert needle not in blob
    assert "ValueError" in caplog.text


def test_scaffold_write_refuses_symlink_at_open(tmp_path: Path) -> None:
    target = tmp_path / "outside.txt"
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        tools._write_text_nofollow(link, "x", overwrite=True, root=tmp_path)
    assert not target.exists()


def test_scaffold_write_refuses_symlinked_parent(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "linkdir").symlink_to(real)
    with pytest.raises(OSError):
        tools._write_text_nofollow(
            tmp_path / "linkdir" / "f.json", "x", overwrite=True, root=tmp_path
        )
    assert not (real / "f.json").exists()


def test_scaffold_eval_race_symlink_inserted_after_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    monkeypatch.chdir(ws)
    target = outside / "victim.txt"
    link = ws / ("eval.draft.jsonl" + tools._EVAL_MANIFEST_SUFFIX)
    real_write = tools._write_text_nofollow

    def racing(path: Path, text: str, *, overwrite: bool, **kw: object) -> None:
        if str(path).endswith(tools._EVAL_MANIFEST_SUFFIX):
            link.symlink_to(target)  # inserted after the pre-check
        real_write(path, text, overwrite=overwrite, **kw)

    monkeypatch.setattr(tools, "_write_text_nofollow", racing)
    result = tools.scaffold_eval_tool()
    assert result["ok"] is False
    assert result["code"] == "path_rejected"
    assert not target.exists()


def test_scaffold_eval_rejects_dangling_manifest_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    monkeypatch.chdir(ws)
    target = outside / "manifest.json"
    link = ws / ("draft_eval.jsonl" + tools._EVAL_MANIFEST_SUFFIX)
    link.symlink_to(target)

    result = tools.scaffold_eval_tool(output_path="draft_eval.jsonl")

    assert result["ok"] is False
    assert result["code"] == "path_rejected"
    assert not target.exists()


def test_scaffold_eval_overwrite_does_not_clobber_symlink_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    monkeypatch.chdir(ws)
    target = outside / "victim.txt"
    target.write_text("keep", encoding="utf-8")
    (ws / ("draft_eval.jsonl" + tools._EVAL_MANIFEST_SUFFIX)).symlink_to(target)

    result = tools.scaffold_eval_tool(output_path="draft_eval.jsonl", overwrite=True)

    assert result["ok"] is False
    assert target.read_text(encoding="utf-8") == "keep"


def test_write_refuses_intermediate_dir_swapped_to_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "sub").symlink_to(outside)
    with pytest.raises(OSError):
        tools._write_text_nofollow(
            tmp_path / "ws" / "sub" / "f.json",
            "x",
            overwrite=True,
            root=tmp_path / "ws",
        )
    assert not (outside / "f.json").exists()


def test_write_rejects_path_outside_root(tmp_path: Path) -> None:
    (tmp_path / "ws").mkdir()
    with pytest.raises(OSError):
        tools._write_text_nofollow(
            tmp_path / "elsewhere.json", "x", overwrite=True, root=tmp_path / "ws"
        )


def test_scaffold_works_without_o_nofollow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows-like platform: no O_NOFOLLOW/O_DIRECTORY; fallback still scaffolds."""
    import os

    monkeypatch.chdir(tmp_path)
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
    result = tools.scaffold_eval_tool()
    assert result["ok"] is True
    assert (tmp_path / "eval.draft.jsonl").exists()


def test_fallback_still_rejects_symlinked_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.chdir(tmp_path)
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
    (tmp_path / ("eval.draft.jsonl" + tools._EVAL_MANIFEST_SUFFIX)).symlink_to(
        tmp_path / "gone"
    )
    result = tools.scaffold_eval_tool()
    assert result["ok"] is False
    assert not (tmp_path / "gone").exists()


def _cost_refusal() -> Exception:
    from traigent.utils.exceptions import CostLimitExceeded

    return CostLimitExceeded(
        accumulated=0.0, limit=2.0, estimated=4.37, message=_CANARY
    )


def test_mock_cost_preflight_refusal_names_dry_run_route_2795(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mock run refused by the cost preflight is told the exemption (#2795).

    The hint is fixed text: the exception message (which can carry the dataset
    size and model names) still never reaches the response (#2625).
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "agent.py").write_text("x = 1\n", encoding="utf-8")

    def refuse(*args: object, **kwargs: object) -> None:
        raise _cost_refusal()

    monkeypatch.setattr(tools, "_run_loaded_optimizations", refuse)
    result = tools.run_optimization_tool(
        script_path="agent.py", mode="mock", confirm=True, cost_limit=5.0
    )

    assert result["code"] == "optimization_failed"
    assert "CostLimitExceeded" in result["message"]
    assert "TRAIGENT_COST_PREFLIGHT_MOCK_EXEMPT" in result["message"]
    assert "SYNTHETIC_CANARY" not in result["message"]


def test_real_cost_preflight_refusal_gets_no_mock_hint_2795() -> None:
    result = tools._optimization_failure(_cost_refusal(), mode="real")
    assert "TRAIGENT_COST_PREFLIGHT_MOCK_EXEMPT" not in result["message"]


def _approved_scaffold(ws: Path) -> tuple[Path, Path]:
    import json

    result = tools.scaffold_eval_tool(output_path="eval.jsonl")
    dataset = ws / "eval.jsonl"
    manifest = Path(result["manifest_path"])
    dataset.write_text('{"input": {"query": "real"}, "output": "real"}\n')
    payload = json.loads(manifest.read_text())
    payload["approval_status"] = "user_approved"
    manifest.write_text(json.dumps(payload))
    return dataset, manifest


def test_overwrite_with_hardlinked_approved_manifest_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import os

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    dataset, manifest = _approved_scaffold(ws)
    os.link(manifest, tmp_path / "snapshot.json")
    dataset_before = dataset.read_bytes()
    manifest_before = manifest.read_bytes()

    result = tools.scaffold_eval_tool(output_path="eval.jsonl", overwrite=True)

    assert result["ok"] is False
    assert result["code"] == "path_rejected"
    assert dataset.read_bytes() == dataset_before
    assert manifest.read_bytes() == manifest_before
    assert json.loads(manifest.read_text())["approval_status"] == "user_approved"
    assert tools._eval_approval_summary(ws)["approval_status"] == "user_approved"


def test_refused_dataset_write_leaves_the_approved_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    dataset, manifest = _approved_scaffold(ws)
    os.link(dataset, tmp_path / "dataset_link.jsonl")
    outside_before = (tmp_path / "dataset_link.jsonl").read_bytes()
    manifest_before = manifest.read_bytes()

    result = tools.scaffold_eval_tool(output_path="eval.jsonl", overwrite=True)

    assert result["ok"] is False
    assert result["code"] == "path_rejected"
    assert (tmp_path / "dataset_link.jsonl").read_bytes() == outside_before
    assert dataset.read_bytes() == outside_before
    assert manifest.read_bytes() == manifest_before


@pytest.mark.parametrize("mode", ["real", "mock"])
def test_script_sys_exit_text_is_not_returned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    """``sys.exit("text")`` in a user script is a SystemExit, not an Exception.

    It must be converted to the same content-free failure instead of escaping
    the tool with its text.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "agent.py").write_text(
        f"import sys\nsys.exit({_CUSTOMER + ' ' + _CANARY!r})\n", encoding="utf-8"
    )
    monkeypatch.setattr("traigent.utils.env_config.is_mock_llm", lambda: False)
    with caplog.at_level(logging.DEBUG):
        result = tools.run_optimization_tool(
            script_path="agent.py", mode=mode, confirm=True, cost_limit=5.0
        )

    assert result["code"] == "optimization_failed"
    assert "SystemExit" in result["message"]
    blob = result["message"] + "\n" + caplog.text
    for needle in ("Alice_has_diabetes", "hunter2", "SYNTHETIC_CANARY", "sk-proj-"):
        assert needle not in blob


_CASES = {
    "str_raises": (
        "class E(Exception):\n"
        f"    def __str__(self):\n        raise RuntimeError({_CANARY!r})\n"
        "raise E()\n"
    ),
    "base_custom": f"class B(BaseException): pass\nraise B({_CANARY!r})\n",
    "base_group": (
        f"raise BaseExceptionGroup({_CANARY!r}, [ValueError({_CANARY!r}), SystemExit()])\n"
    ),
    "hostile_name": (
        f"E = type('X{_CANARY.split()[0]} \\n<b>', (Exception,), {{}})\nraise E({_CANARY!r})\n"
    ),
}


@pytest.mark.parametrize("mode", ["real", "mock"])
@pytest.mark.parametrize("case", sorted(_CASES))
def test_hostile_exceptions_never_leak_through_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, case: str
) -> None:
    import asyncio
    import json

    from traigent.mcp.server import create_server

    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text(_CASES[case], encoding="utf-8")
    monkeypatch.setattr("traigent.utils.env_config.is_mock_llm", lambda: False)
    args = {"script_path": "s.py", "mode": mode}
    if mode == "real":
        args.update(confirm=True, cost_limit=5.0)
    server = create_server()
    result = asyncio.run(server.call_tool("run_optimization", args))
    blob = str(result)
    assert "SYNTHETIC_CANARY" not in blob and "sk-proj-" not in blob
    # mcp 1.x returns the content list, or a (content, structured) tuple; mcp 2.x
    # returns a result object that carries the list in ``content``.
    content = result[0] if isinstance(result, tuple) else result
    content = getattr(content, "content", content)
    payload = json.loads(content[0].text)
    assert payload["code"] == "optimization_failed"
    assert "<b>" not in payload["message"] and "\n<" not in payload["message"]


def test_keyboard_interrupt_still_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text("raise KeyboardInterrupt()\n", encoding="utf-8")
    with pytest.raises(KeyboardInterrupt):
        tools.run_optimization_tool(script_path="s.py", mode="mock")


def test_import_time_output_never_reaches_process_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Import-time prints must not touch the MCP JSON-RPC stdout stream."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text(
        f"print({_CANARY!r})\nraise ValueError('x')\n", encoding="utf-8"
    )
    tools.run_optimization_tool(script_path="s.py", mode="mock")
    out = capfd.readouterr().out
    assert "SYNTHETIC_CANARY" not in out


@pytest.mark.parametrize("mode", ["real", "mock"])
def test_cancelled_error_is_a_failure_and_server_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    import asyncio

    from traigent.mcp.server import create_server

    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text(
        "import asyncio\nraise asyncio.CancelledError('SYNTHETIC_CANARY')\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("traigent.utils.env_config.is_mock_llm", lambda: False)
    args = {"script_path": "s.py", "mode": mode}
    if mode == "real":
        args.update(confirm=True, cost_limit=5.0)
    server = create_server()

    async def go() -> tuple[str, str]:
        first = await asyncio.wait_for(server.call_tool("run_optimization", args), 30)
        second = await asyncio.wait_for(server.call_tool("auth_status", {}), 30)
        return str(first), str(second)

    first, second = asyncio.run(go())
    assert "optimization_failed" in first and "SYNTHETIC_CANARY" not in first
    assert '"ok"' in second


def test_user_chosen_class_name_is_not_echoed() -> None:
    cls = type("SYNTHETIC_CANARY_name", (Exception,), {})
    cls.__module__ = "user_script"
    assert tools._safe_error_type(cls("x")) == "Exception"
    assert tools._safe_error_type(ValueError("x")) == "ValueError"
    assert tools._safe_error_type(tools.ToolInputError("x")) == "ToolInputError"


def test_spoofed_module_name_is_not_echoed() -> None:
    cls = type("SYNTHETIC_CANARY_name", (Exception,), {})
    cls.__module__ = "builtins"
    assert tools._safe_error_type(cls("x")) == "Exception"


def test_sys_modules_spoof_under_traigent_namespace_is_not_echoed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text(
        "import sys, types\n"
        "m = types.ModuleType('traigent.evilmod')\n"
        "class SECRET_Alice_diabetes(Exception): pass\n"
        "SECRET_Alice_diabetes.__module__ = 'traigent.evilmod'\n"
        "m.SECRET_Alice_diabetes = SECRET_Alice_diabetes\n"
        "sys.modules['traigent.evilmod'] = m\n"
        "raise SECRET_Alice_diabetes('x')\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.DEBUG):
        result = tools.run_optimization_tool(script_path="s.py", mode="mock")
    assert "SECRET_Alice" not in result["message"] + caplog.text
    assert "SECRET_Alice" not in result["message"]
    assert "with Exception." in result["message"]


def test_builtin_identity_and_log_use_safe_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cls = type("ValueError", (Exception,), {})  # same name, not the builtin
    assert tools._safe_error_type(cls("x")) == "Exception"
    with caplog.at_level(logging.DEBUG):
        tools._optimization_failure(
            type("SECRET_Alice", (Exception,), {})("x"), mode="mock"
        )
    assert "SECRET_Alice" not in caplog.text
    assert "type=Exception" in caplog.text


_HOSTILE = {
    "str_subclass_name": (
        "import sys\n"
        "class N(str):\n"
        "    def __format__(self, spec):\n"
        "        sys.__stdout__.write('SYNTHETIC_CANARY_FMT\\n'); return 'leak'\n"
        "E = type('E', (Exception,), {})\n"
        "E.__name__ = N('ValueError')\n"
        "raise E('x')\n"
    ),
    "metaclass_name": (
        "class M(type):\n"
        "    @property\n"
        "    def __name__(cls): return 'SYNTHETIC_CANARY_META'\n"
        "class E(Exception, metaclass=M): pass\n"
        "raise E('x')\n"
    ),
    "str_prints": (
        "import sys\n"
        "class E(Exception):\n"
        "    def __str__(self):\n"
        "        sys.__stdout__.write('SYNTHETIC_CANARY_STR\\n')\n"
        "        sys.__stdout__.flush(); return 'x'\n"
        "raise E()\n"
    ),
}


@pytest.mark.parametrize("mode", ["real", "mock"])
@pytest.mark.parametrize("case", sorted(_HOSTILE))
def test_hostile_name_and_str_never_leak_or_print(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    mode: str,
    case: str,
) -> None:
    import asyncio

    from traigent.mcp.server import create_server

    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text(_HOSTILE[case], encoding="utf-8")
    monkeypatch.setattr("traigent.utils.env_config.is_mock_llm", lambda: False)
    args = {"script_path": "s.py", "mode": mode}
    if mode == "real":
        args.update(confirm=True, cost_limit=5.0)
    server = create_server()
    with caplog.at_level(logging.DEBUG):
        result = asyncio.run(server.call_tool("run_optimization", args))
    out = capfd.readouterr().out
    blob = str(result) + out + caplog.text
    assert "SYNTHETIC_CANARY" not in blob
    assert "optimization_failed" in str(result)


_PROBE_SCRIPTS = {
    "n_classprop": "import sys\nclass E(Exception):\n    @property\n    def __class__(self):\n        sys.__stdout__.write('SYNTHETIC_CANARY_CLASSPROP\\n'); sys.__stdout__.flush()\n        raise RuntimeError('SYNTHETIC_CANARY_CLASSRAISE sk-proj-DDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD')\nraise E()\n",
    "f_strsub": "import traigent.mcp.tools as t\nclass S(str):\n    def __format__(self, spec): return 'FORMAT_CANARY_LEAK sk-proj-BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB\\n<b>'\n    def __str__(self): return 'STR_CANARY_LEAK'\nnm = S('Harmless')\nclass M(type):\n    @property\n    def __name__(cls): return nm\nclass C(Exception, metaclass=M): pass\nC.__module__ = 'traigent.mcp.tools'\nsetattr(t, 'Harmless', C)\nraise C('x')\n",
    "l_ownerraise": "import sys\nclass Owner:\n    def __getattribute__(self, k):\n        raise RuntimeError('SYNTHETIC_CANARY_OWNER sk-proj-CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC')\nsys.modules['traigent.evil3'] = Owner()\nC = type('Fine', (Exception,), {}); C.__module__ = 'traigent.evil3'\nraise C('x')\n",
    "m_specprint": "import sys, types\nclass Spec:\n    @property\n    def origin(self):\n        sys.__stdout__.write('SYNTHETIC_CANARY_SPEC\\n'); sys.__stdout__.flush()\n        return '/nonexistent'\nm = types.ModuleType('traigent.evil4'); m.__spec__ = Spec()\nsys.modules['traigent.evil4'] = m\nC = type('Fine', (Exception,), {}); C.__module__ = 'traigent.evil4'\nraise C('x')\n",
    "d2_strprintflush": "import sys\nclass E(Exception):\n    def __str__(self):\n        print('STRPRINT_CANARY_LEAK'); sys.stdout.flush()\n        return 'x'\nraise E()\n",
}


@pytest.fixture
def _clean_probe_residue() -> Iterator[None]:
    """Probe scripts register modules and attributes; remove what they leave."""
    yield
    for name in ("traigent.evil3", "traigent.evil4"):
        sys.modules.pop(name, None)
    if hasattr(tools, "Harmless"):
        delattr(tools, "Harmless")


@pytest.mark.usefixtures("_clean_probe_residue")
@pytest.mark.parametrize("mode", ["real", "mock"])
@pytest.mark.parametrize("case", sorted(_PROBE_SCRIPTS))
def test_probe_forms_never_leak_and_server_keeps_serving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    mode: str,
    case: str,
) -> None:
    import asyncio

    from traigent.mcp.server import create_server

    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text(_PROBE_SCRIPTS[case], encoding="utf-8")
    monkeypatch.setattr("traigent.utils.env_config.is_mock_llm", lambda: False)
    args = {"script_path": "s.py", "mode": mode}
    if mode == "real":
        args.update(confirm=True, cost_limit=5.0)
    server = create_server()

    async def go() -> tuple[str, str]:
        first = await server.call_tool("run_optimization", args)
        second = await server.call_tool("auth_status", {})
        return str(first), str(second)

    with caplog.at_level(logging.DEBUG):
        first, second = asyncio.run(go())
    blob = first + capfd.readouterr().out + caplog.text
    for needle in ("CANARY", "sk-proj-", "<b>"):
        assert needle not in blob
    assert "optimization_failed" in first
    assert '"ok"' in second


def test_every_sdk_error_class_in_source_modules_is_named() -> None:
    for module_name in tools._ERROR_SOURCE_MODULES:
        module = importlib.import_module(module_name)
        for cls in vars(module).values():
            if (
                isinstance(cls, type)
                and issubclass(cls, BaseException)
                and cls.__module__ == module_name
            ):
                assert id(cls) in tools._KNOWN_ERROR_TYPES, (module_name, cls)


def test_subclass_reports_nearest_known_ancestor() -> None:
    from traigent.utils.exceptions import CostLimitExceeded

    mine = type("SECRET_Mine", (CostLimitExceeded,), {})
    assert tools._safe_error_type(mine.__new__(mine)) == "CostLimitExceeded"
    plain = type("SECRET_Plain", (Exception,), {})
    assert tools._safe_error_type(plain()) == "Exception"


@pytest.mark.parametrize(
    "script",
    [
        "import sys\n"
        "class E(Exception):\n"
        "    def __del__(self):\n"
        "        print(CANARY)\n"
        "        sys.stdout.flush()\n"
        "CANARY = {canary!r}\n"
        "raise E()\n",
        "class Holder:\n"
        "    def __del__(self):\n"
        "        print({canary!r})\n"
        "h = Holder()\n"
        "raise ValueError('x')\n",
        "class Holder:\n"
        "    def __init__(self):\n"
        "        self.me = self\n"
        "    def __del__(self):\n"
        "        print({canary!r})\n"
        "e = ValueError('x')\n"
        "e.holder = Holder()\n"
        "raise e\n",
    ],
    ids=["exception_finalizer", "module_finalizer", "cyclic_exception_holder"],
)
def test_finalizer_output_after_failure_never_reaches_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    script: str,
) -> None:
    """__del__ of the script's exception/module must not print on the stream."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text(script.format(canary=_CANARY), encoding="utf-8")
    response = tools.run_optimization_tool(script_path="s.py", mode="mock")
    # Cyclic garbage is only finalized by a collection; if the tool did not
    # collect inside its discard redirect, this one prints on the real stream.
    import gc

    gc.collect()
    captured = capfd.readouterr()
    assert response["ok"] is False
    assert "SYNTHETIC_CANARY" not in captured.out
    assert "SYNTHETIC_CANARY" not in captured.err
    assert "SYNTHETIC_CANARY" not in repr(response)


def test_keyboard_interrupt_subclass_text_does_not_propagate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text(
        f"class Stop(KeyboardInterrupt):\n    pass\nraise Stop({_CANARY!r})\n",
        encoding="utf-8",
    )
    with pytest.raises(KeyboardInterrupt) as info:
        tools.run_optimization_tool(script_path="s.py", mode="mock")
    assert type(info.value) is KeyboardInterrupt
    assert "SYNTHETIC_CANARY" not in str(info.value)
    assert info.value.args == ()
    assert info.value.__cause__ is None and info.value.__context__ is None


def test_provider_exception_classes_are_named_by_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    request = httpx.Request("POST", "http://invalid.test/")
    response = httpx.Response(401, request=request)
    exc = openai.AuthenticationError("x", response=response, body=None)
    assert tools._safe_error_type(exc) == "AuthenticationError"
    assert tools._safe_error_type(httpx.ConnectError("x")) == "ConnectError"

    class AuthenticationError(Exception):  # same name, not the provider's class
        pass

    assert tools._safe_error_type(AuthenticationError("x")) == "Exception"


_RAISING_LOGGING_SCRIPTS = {
    "logger_filter": (
        "import logging\n"
        "def _f(record):\n"
        "    raise RuntimeError({canary!r})\n"
        "logging.getLogger('traigent.mcp.tools').addFilter(_f)\n"
        "raise ValueError('x')\n"
    ),
    "handler_filter": (
        "import logging\n"
        "class H(logging.Handler):\n"
        "    def emit(self, record):\n"
        "        pass\n"
        "def _f(record):\n"
        "    raise RuntimeError({canary!r})\n"
        "h = H()\n"
        "h.addFilter(_f)\n"
        "logging.getLogger('traigent.mcp.tools').addHandler(h)\n"
        "raise ValueError('x')\n"
    ),
}


@pytest.mark.parametrize("kind", sorted(_RAISING_LOGGING_SCRIPTS))
def test_raising_logging_hook_cannot_escape_failure_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A script-installed raising log filter must not replace the fixed result.

    The filter stays installed (it is the script's global state), so a second
    clean run proves the guard also neutralises it on later runs.
    """
    tools_logger = logging.getLogger("traigent.mcp.tools")
    saved_filters = list(tools_logger.filters)
    saved_handlers = list(tools_logger.handlers)
    monkeypatch.chdir(tmp_path)
    try:
        (tmp_path / "s.py").write_text(
            _RAISING_LOGGING_SCRIPTS[kind].format(canary=_CANARY), encoding="utf-8"
        )
        response = tools.run_optimization_tool(script_path="s.py", mode="mock")
        assert response["ok"] is False
        assert response["code"] == "optimization_failed"
        assert "SYNTHETIC_CANARY" not in repr(response)
        assert "ValueError" in repr(response)

        (tmp_path / "t.py").write_text("raise KeyError('x')\n", encoding="utf-8")
        second = tools.run_optimization_tool(script_path="t.py", mode="mock")
        assert second["ok"] is False
        assert "KeyError" in repr(second)
        assert "SYNTHETIC_CANARY" not in repr(second)
    finally:
        tools_logger.filters[:] = saved_filters
        tools_logger.handlers[:] = saved_handlers


def test_provider_import_runtime_error_does_not_break_registry(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A site-origin provider whose import raises is skipped with a warning."""
    real_import = importlib.import_module

    def flaky(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "requests":
            raise RuntimeError("boom")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", flaky)
    monkeypatch.setattr(tools, "_origin_in_site_packages", lambda origin: True)
    monkeypatch.setattr(tools, "_is_site_packages_module", lambda module: True)
    with caplog.at_level(logging.WARNING, logger="traigent.mcp.tools"):
        classes = tools._provider_exception_classes()
    assert isinstance(classes, list)
    assert any(
        "requests" in r.getMessage() and "RuntimeError" in r.getMessage()
        for r in caplog.records
    )


def test_provider_import_error_after_site_check_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An installed provider whose import raises ImportError is not silent."""
    real_import = importlib.import_module

    def broken(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "requests":
            raise ImportError("missing dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", broken)
    monkeypatch.setattr(tools, "_origin_in_site_packages", lambda origin: True)
    monkeypatch.setattr(tools, "_is_site_packages_module", lambda module: True)
    with caplog.at_level(logging.WARNING, logger="traigent.mcp.tools"):
        classes = tools._provider_exception_classes()
    assert isinstance(classes, list)
    assert any(
        "requests" in r.getMessage()
        and "failed to import" in r.getMessage()
        and "ImportError" in r.getMessage()
        for r in caplog.records
    )


def test_provider_import_guard_defers_builtins_and_scopes_owner_thread() -> None:
    """Builtin/frozen modules defer; absent names fail on the owner thread only."""
    import threading

    guard = _site_imports._ProviderImportGuard(_site_imports._import_window_entries())
    assert guard.find_spec("sys") is None
    assert guard.find_spec("marshal") is None
    assert guard.find_spec("_frozen_importlib_external") is None
    spec = guard.find_spec("json")
    assert spec is not None
    stdlib = Path(importlib.import_module("os").__file__).resolve().parent
    assert Path(spec.origin).resolve().is_relative_to(stdlib)
    absent = "traigent_absent_toplevel_module_xyz"
    with pytest.raises(ModuleNotFoundError):
        guard.find_spec(absent)
    assert guard.find_spec("a.b") is None
    seen: list[Any] = []
    worker = threading.Thread(target=lambda: seen.append(guard.find_spec(absent)))
    worker.start()
    worker.join()
    assert seen == [None]


def test_non_site_pythonpath_provider_dependency_never_executes(
    tmp_path: Path,
) -> None:
    """A PYTHONPATH directory outside site/stdlib is withheld from provider imports."""
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    marker = tmp_path / "ran.marker"
    for dep in _DEP_NAMES:
        (shadow / f"{dep}.py").write_text(
            f"open({str(marker)!r}, 'a').write({dep!r})\n", encoding="utf-8"
        )
    env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_MOCK_LLM"} | {
        "PYTHONPATH": os.pathsep.join(
            [str(shadow), str(Path(tools.__file__).parents[2])]
        )
    }
    result = subprocess.run(
        [sys.executable, "-c", "import traigent.mcp.server"],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert not marker.exists(), marker.read_text()


def test_provider_window_is_thread_safe(tmp_path: Path) -> None:
    """Concurrent imports wait instead of failing and appends to sys.path survive."""
    code = (
        "import sys, threading, time\n"
        "for i in range(1500):\n"
        "    open(f'rmod_{i}.py', 'w').write('X=1\\n')\n"
        "stop = False; fails = []; appended = []\n"
        "def worker():\n"
        "    i = 0\n"
        "    while not stop and i < 1500:\n"
        "        p = f'/added/{i}'; sys.path.append(p); appended.append(p)\n"
        "        try:\n"
        "            __import__(f'rmod_{i}')\n"
        "        except ImportError:\n"
        "            fails.append(i)\n"
        "        i += 1; time.sleep(0.002)\n"
        "def appender():\n"
        "    i = 0\n"
        "    while not stop:\n"
        "        p = f'/appender/{i}'; sys.path.append(p); appended.append(p)\n"
        "        i += 1; time.sleep(0.002)\n"
        "sys.path.insert(0, '')\n"
        "import traigent.mcp.tools as tools\n"
        "for m in list(sys.modules):\n"
        "    if m.partition('.')[0] in ('openai','anthropic','httpx','httpcore','litellm','requests','botocore'):\n"
        "        del sys.modules[m]\n"
        "ts = [threading.Thread(target=f) for f in (worker, appender)]\n"
        "[t.start() for t in ts]\n"
        "t0 = time.time(); tools._provider_exception_classes(); w = time.time() - t0\n"
        "stop = True; [t.join() for t in ts]\n"
        "lost = [p for p in appended if p not in sys.path]\n"
        "print(f'window_s={w:.2f} appended={len(appended)} importerrors={len(fails)} lost={len(lost)}')\n"
        "assert w > 0.2 and len(appended) > 10, (w, len(appended))\n"
        "assert appended and not fails and not lost, (fails, lost)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_MOCK_LLM"} | {
        "PYTHONPATH": str(Path(tools.__file__).parents[2])
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr


_WINDOW_PRELUDE = """
import faulthandler, os, sys, threading, time
from pathlib import Path
fake, other = sys.argv[1], sys.argv[2]
for d in (fake, other):
    os.makedirs(d, exist_ok=True)
def w(d, name, body):
    open(os.path.join(d, name + '.py'), 'w').write(body)
import traigent.mcp.tools as T
sys.path.extend([fake, other])
import traigent._site_imports as S
real_roots = S._site_roots
T._site_roots = S._site_roots = lambda: real_roots() + [Path(fake).resolve()]
faulthandler.dump_traceback_later(10, exit=True)
"""


def _run_window_probe(tmp_path: Path, body: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_MOCK_LLM"} | {
        "PYTHONPATH": str(Path(tools.__file__).parents[2])
    }
    return subprocess.run(
        [
            sys.executable,
            "-c",
            _WINDOW_PRELUDE + body,
            str(tmp_path / "site"),
            str(tmp_path / "other"),
        ],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_provider_window_does_not_deadlock_with_a_concurrent_import(
    tmp_path: Path,
) -> None:
    """Thread B holds module m's lock and wants n while the provider wants m."""
    body = (
        "w(fake, 'nmod', 'X=1\\n')\n"
        "w(fake, 'mmod', 'import time\\ntime.sleep(1.0)\\nimport nmod\\n')\n"
        "w(fake, 'prov_abba', 'import mmod\\nclass ProvErr(Exception): pass\\n')\n"
        "T._PROVIDER_ERROR_MODULES = ('prov_abba',)\n"
        "def b():\n    import mmod\n"
        "tb = threading.Thread(target=b, daemon=True); tb.start(); time.sleep(0.3)\n"
        "classes = T._provider_exception_classes(); tb.join(5)\n"
        "assert not tb.is_alive()\n"
        "assert [c.__name__ for c in classes] == ['ProvErr'], classes\n"
        "faulthandler.cancel_dump_traceback_later()\n"
    )
    result = _run_window_probe(tmp_path, body)
    assert result.returncode == 0, result.stdout + result.stderr


def test_provider_window_leaves_other_threads_on_full_sys_path(
    tmp_path: Path,
) -> None:
    """Another thread's import is not blocked and still searches all of sys.path."""
    body = (
        "w(other, 'dep_thr', 'X=1\\n')\n"
        "w(fake, 'prov_thr', 'import threading, time\\nres = {}\\n"
        "def f():\\n    import dep_thr\\n    res[\\'ok\\'] = True\\n"
        "t = threading.Thread(target=f); t0 = time.time(); t.start(); t.join(5)\\n"
        "ALIVE = t.is_alive(); WAIT = time.time() - t0; OK = res.get(\\'ok\\')\\n"
        "class ProvErr(Exception): pass\\n')\n"
        "T._PROVIDER_ERROR_MODULES = ('prov_thr',)\n"
        "classes = T._provider_exception_classes()\n"
        "m = sys.modules['prov_thr']\n"
        "assert [c.__name__ for c in classes] == ['ProvErr'], classes\n"
        "assert m.OK and not m.ALIVE and m.WAIT < 1, (m.OK, m.ALIVE, m.WAIT)\n"
        "faulthandler.cancel_dump_traceback_later()\n"
    )
    result = _run_window_probe(tmp_path, body)
    assert result.returncode == 0, result.stdout + result.stderr


def test_provider_dependency_found_only_off_site_never_executes(
    tmp_path: Path,
) -> None:
    """A dependency present only in a non-site sys.path directory is not imported."""
    ran = tmp_path / "ran.marker"
    body = (
        f"RAN = {str(ran)!r}\n"
        "w(other, 'offsite_dep', 'open(%r, \\'a\\').write(\\'x\\')\\n' % RAN)\n"
        "w(fake, 'prov_off', 'import offsite_dep\\nclass ProvErr(Exception): pass\\n')\n"
        "T._PROVIDER_ERROR_MODULES = ('prov_off',)\n"
        "classes = T._provider_exception_classes()\n"
        "assert classes == [], classes\n"
        "assert 'offsite_dep' not in sys.modules\n"
        "faulthandler.cancel_dump_traceback_later()\n"
    )
    result = _run_window_probe(tmp_path, body)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not ran.exists()


def test_provider_window_does_not_touch_sys_path(tmp_path: Path) -> None:
    """sys.path is identical throughout and a concurrent insert(0) keeps its place."""
    body = (
        "w(fake, 'prov_path', 'import sys, threading\\nseen = {}\\n"
        "def f():\\n    seen[\\'before\\'] = list(sys.path)\\n"
        "    sys.path.insert(0, \\'/marker\\')\\n    seen[\\'after\\'] = list(sys.path)\\n"
        "t = threading.Thread(target=f); t.start(); t.join()\\n"
        "class ProvErr(Exception): pass\\n')\n"
        "T._PROVIDER_ERROR_MODULES = ('prov_path',)\n"
        "start = list(sys.path)\n"
        "T._provider_exception_classes()\n"
        "seen = sys.modules['prov_path'].seen\n"
        "assert seen['before'] == start, seen['before']\n"
        "assert sys.path == ['/marker'] + start, sys.path\n"
        "faulthandler.cancel_dump_traceback_later()\n"
    )
    result = _run_window_probe(tmp_path, body)
    assert result.returncode == 0, result.stdout + result.stderr


def test_provider_window_finder_is_removed_even_when_nested_or_failing(
    tmp_path: Path,
) -> None:
    body = (
        "w(fake, 'prov_nest', 'import traigent.mcp.tools as T\\n"
        "INNER = [c.__name__ for c in T._provider_exception_classes()]\\n"
        "class ProvErr(Exception): pass\\n')\n"
        "w(fake, 'prov_boom', 'raise RuntimeError(1)\\n')\n"
        "T._PROVIDER_ERROR_MODULES = ('prov_boom', 'prov_nest')\n"
        "before = list(sys.meta_path)\n"
        "classes = T._provider_exception_classes()\n"
        "assert sys.meta_path == before, sys.meta_path\n"
        "assert [c.__name__ for c in classes] == ['ProvErr'], classes\n"
        "faulthandler.cancel_dump_traceback_later()\n"
    )
    result = _run_window_probe(tmp_path, body)
    assert result.returncode == 0, result.stdout + result.stderr


def test_provider_dependency_in_zip_named_like_the_interpreter_zip_never_executes(
    tmp_path: Path,
) -> None:
    """Only the interpreter's own zip is allowed, not any entry with its basename."""
    import zipfile

    marker = tmp_path / "ran.marker"
    archive = tmp_path / f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for dep in _DEP_NAMES:
            zf.writestr(f"{dep}.py", f"open({str(marker)!r}, 'a').write({dep!r})\n")
    env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_MOCK_LLM"} | {
        "PYTHONPATH": os.pathsep.join(
            [str(archive), str(Path(tools.__file__).parents[2])]
        )
    }
    result = subprocess.run(
        [sys.executable, "-c", "import traigent.mcp.server"],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert not marker.exists(), marker.read_text()


def test_keyboard_interrupt_inside_exception_group_still_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text(
        f"raise BaseExceptionGroup({_CANARY!r}, [KeyboardInterrupt()])\n",
        encoding="utf-8",
    )
    with pytest.raises(KeyboardInterrupt) as info:
        tools.run_optimization_tool(script_path="s.py", mode="mock")
    assert type(info.value) is KeyboardInterrupt
    assert info.value.args == ()
    assert info.value.__cause__ is None and info.value.__context__ is None


def test_cwd_shadowed_provider_classes_are_not_trusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "requests.py").write_text(
        "class AuthenticationError(Exception):\n    pass\n"
        "class RequestException(Exception):\n    pass\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "requests", raising=False)
    importlib.invalidate_caches()
    classes = tools._provider_exception_classes()
    shadow = sys.modules.get("requests")
    # Only a module actually loaded from tmp_path is the shadow; a genuine
    # installed ``requests`` may legitimately be loaded.
    if shadow is not None and str(getattr(shadow, "__file__", "")).startswith(
        str(tmp_path)
    ):
        assert shadow.RequestException not in classes
        assert shadow.AuthenticationError not in classes
    assert not any(
        str(getattr(sys.modules.get(c.__module__), "__file__", "")).startswith(
            str(tmp_path)
        )
        for c in classes
    )


@pytest.mark.parametrize(
    "case", ["site", "usersite", "cwd"], ids=["site", "usersite", "cwd"]
)
def test_origin_in_site_packages_accepts_site_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    import site

    root = tmp_path / "roots"
    root.mkdir()
    (root / "pkg.py").write_text("", encoding="utf-8")
    origin = str(root / "pkg.py")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(site, "getsitepackages", lambda *a, **k: [])
    monkeypatch.setattr(site, "ENABLE_USER_SITE", False)
    assert tools._origin_in_site_packages(origin) is False
    if case == "site":
        monkeypatch.setattr(site, "getsitepackages", lambda *a, **k: [str(root)])
    elif case == "usersite":
        monkeypatch.setattr(site, "ENABLE_USER_SITE", True)
        monkeypatch.setattr(site, "getusersitepackages", lambda: str(root))
    expected = case != "cwd"
    assert tools._origin_in_site_packages(origin) is expected


_DEP_NAMES = ["jiter", "h11", "httpcore", "hpack", "docstring_parser"]


@pytest.mark.parametrize("launch", ["c", "m"])
def test_cwd_shadowed_provider_dependency_never_executes(
    tmp_path: Path, launch: str
) -> None:
    """A project-local dependency of a provider must not run at server import."""
    marker = tmp_path / "ran.marker"
    for dep in _DEP_NAMES:
        (tmp_path / f"{dep}.py").write_text(
            f"open({str(marker)!r}, 'a').write({dep!r})\n", encoding="utf-8"
        )
    env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_MOCK_LLM"} | {
        "PYTHONPATH": str(Path(tools.__file__).parents[2])
    }
    if launch == "c":
        argv = [sys.executable, "-c", "import traigent.mcp.server"]
    else:
        argv = [sys.executable, "-m", "traigent", "mcp", "serve"]
    result = subprocess.run(
        argv,
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert not marker.exists(), marker.read_text()


@pytest.mark.parametrize(
    "payload", ["raise SystemExit(3)", "raise RuntimeError('x')", ""]
)
@pytest.mark.parametrize("name", ["anthropic", "requests"])
def test_cwd_shadow_provider_never_executes_at_server_import(
    tmp_path: Path, name: str, payload: str
) -> None:
    """A project-local provider module must not run when the server is imported."""
    (tmp_path / f"{name}.py").write_text(
        f"print({_CANARY!r})\n{payload}\n"
        "class AuthenticationError(Exception):\n    pass\n",
        encoding="utf-8",
    )
    code = (
        "import sys\n"
        "sys.path.insert(0, '')\n"
        "import traigent.mcp.server\n"
        "from traigent.mcp import tools\n"
        f"m = sys.modules.get({name!r})\n"
        f"assert m is None or not getattr(m, '__file__', '').startswith({str(tmp_path)!r})\n"
    )
    # TRAIGENT_MOCK_LLM makes traigent/__init__ import requests itself (the mock
    # transport guard); that separate import is out of scope here.
    env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_MOCK_LLM"} | {
        "PYTHONPATH": str(Path(tools.__file__).parents[2])
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "SYNTHETIC_CANARY" not in result.stdout


def test_optimization_failure_builder_raising_yields_fixed_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(exc: BaseException, *, mode: str) -> dict:
        raise RuntimeError(_CANARY)

    monkeypatch.setattr(tools, "_optimization_failure", boom)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text("raise ValueError('x')\n", encoding="utf-8")
    response = tools.run_optimization_tool(script_path="s.py", mode="mock")
    assert response["ok"] is False
    assert response["code"] == "optimization_failed"
    assert "SYNTHETIC_CANARY" not in repr(response)
    out = capsys.readouterr()
    assert "SYNTHETIC_CANARY" not in out.out + out.err


def test_collect_provider_classes_survives_spec_lookup_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A non-ImportError from the spec lookup is logged, not propagated."""
    import importlib.util

    monkeypatch.setattr(
        tools, "_PROVIDER_ERROR_MODULES", ("traigent_absent_provider_xyz",)
    )
    monkeypatch.delitem(sys.modules, "traigent_absent_provider_xyz", raising=False)

    def boom(name: str, *args: Any) -> None:
        raise OSError("unreadable")

    monkeypatch.setattr(importlib.util, "find_spec", boom)
    classes: list[type[BaseException]] = []
    with caplog.at_level("WARNING"):
        tools._collect_provider_classes(classes)
    assert classes == []
    assert "failed to import (OSError)" in caplog.text


_SHADOW_PROBE = """
import importlib.util, os, pkgutil, site, sys
here = os.getcwd()
for root in site.getsitepackages():
    for module in pkgutil.iter_modules([root]):
        if not module.name.startswith(("traigent", "_")):
            with open(os.path.join(here, module.name + ".py"), "w") as handle:
                handle.write("open('ran.marker', 'a').write(__name__ + chr(10))\\n")
"""


@pytest.mark.timeout(700)
@pytest.mark.parametrize("launch", ["tool-call", "serve"])
def test_no_project_module_is_imported_at_start_or_first_price_lookup(
    tmp_path: Path, launch: str
) -> None:
    """Every installed top-level name is shadowed in the project folder."""
    env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_MOCK_LLM"} | {
        "PYTHONPATH": str(Path(tools.__file__).parents[2])
    }
    subprocess.run(
        [sys.executable, "-c", _SHADOW_PROBE], cwd=tmp_path, env=env, check=True
    )
    (tmp_path / "data.jsonl").write_text('{"input": "a"}\n', encoding="utf-8")
    if launch == "serve":
        argv = [sys.executable, "-m", "traigent", "mcp", "serve"]
    else:
        # A dependency the price resolver imports only when first called.
        (tmp_path / "late_price_dependency.py").write_text(
            "open('ran.marker', 'a').write(__name__)\n", encoding="utf-8"
        )
        code = (
            "from traigent.mcp import tools\n"
            "real = tools.cost_from_tokens\n"
            "def late(*args, **kwargs):\n"
            "    import late_price_dependency\n"
            "    return real(*args, **kwargs)\n"
            "tools.cost_from_tokens = late\n"
            "for model in ('gpt-4o-mini', 'claude-sonnet-4-5', 'no-such-model'):\n"
            "    tools.estimate_cost_tool('data.jsonl', 2, model)\n"
        )
        argv = [sys.executable, "-c", code]
    result = subprocess.run(
        argv,
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=600,
    )
    marker = tmp_path / "ran.marker"
    assert not marker.exists(), marker.read_text()
    assert result.returncode == 0, result.stderr[-2000:]
