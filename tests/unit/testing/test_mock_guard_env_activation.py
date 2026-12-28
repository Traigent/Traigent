"""Env-var mock activation installs the LiteLLM call guards before any evaluation.

``TRAIGENT_MOCK_LLM=true`` never goes through ``enable_mock_mode_for_quickstart``;
the LiteLLM call-type guards must still be in place from ``import traigent`` (or
from LiteLLM's first import) on. Every probe runs in a subprocess with sockets,
DNS and LiteLLM's native dispatch stubbed to record, never perform, any egress.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.testing.test_mock_guard_references_and_drift import _NET_STUB, _run

_REPO_ROOT = str(Path(__file__).resolve().parents[3])

# The shared stub pops the flag; here it must be ON before ``import traigent``.
_ENV_STUB = _NET_STUB.replace(
    'os.environ.pop("TRAIGENT_MOCK_LLM", None)',
    'os.environ["TRAIGENT_MOCK_LLM"] = "true"',
)
assert _ENV_STUB != _NET_STUB

_CALLS = """
BASE = "http://custom-llm.probe.invalid:9/v1"
from traigent.utils.litellm_interceptor import MockModeBypassError
def moderation(f):
    return f(input="x", model="openai/omni-moderation-latest", api_key="k", api_base=BASE)
def embedding(f):
    return f(model="openai/text-embedding-3-small", input=["x"], api_key="k", api_base=BASE)
def attempt(call, f):
    try:
        call(f)
        return "RETURNED"
    except MockModeBypassError:
        return "BLOCKED"
    except BaseException as exc:
        return "OTHER:" + type(exc).__name__
"""

_TAIL = """
REG = {"moderation": litellm.moderation, "embedding": litellm.embedding}  # after activation
out = {
    "moderation": attempt(moderation, litellm.moderation),
    "embedding": attempt(embedding, litellm.embedding),
    "dict_moderation": attempt(moderation, REG["moderation"]),
    "dict_embedding": attempt(embedding, REG["embedding"]),
}
print(json.dumps({"out": out, "reached": REACHED}))
"""

_TRAIGENT_THEN_LITELLM = (
    _ENV_STUB
    + """
import traigent
LAZY_OK = "litellm" not in sys.modules          # activation must not import litellm
import litellm
HOOK_GONE = not any(type(f).__name__ == "_LiteLLMImportHook" for f in sys.meta_path)
stub_native()
"""
    + _CALLS
    + _TAIL.replace(
        'print(json.dumps({"out": out,',
        'print(json.dumps({"lazy": LAZY_OK, "hook_gone": HOOK_GONE, "out": out,',
    )
)

_LITELLM_THEN_TRAIGENT = (
    _ENV_STUB
    + """
import litellm
stub_native()
import traigent
"""
    + _CALLS
    + _TAIL
)

# A flag written to os.environ after ``import traigent`` (the supported path is
# the first evaluation, i.e. ``is_mock_llm()``, which installs the guards).
_FLAG_AFTER_IMPORT_LITELLM_LATER = (
    _ENV_STUB.replace('os.environ["TRAIGENT_MOCK_LLM"] = "true"', "pass")
    + """
import traigent                                  # flag off at import time
os.environ["TRAIGENT_MOCK_LLM"] = "true"         # set later, in code
from traigent.utils.env_config import is_mock_llm
assert is_mock_llm()                             # first evaluation
import litellm
stub_native()
"""
    + _CALLS
    + _TAIL
)

_FLAG_AFTER_IMPORT_LITELLM_FIRST = (
    _ENV_STUB.replace('os.environ["TRAIGENT_MOCK_LLM"] = "true"', "pass")
    + """
import traigent
import litellm                                   # imported while the flag is off
stub_native()
import traigent.utils.env_config                  # first import, flag still off
os.environ["TRAIGENT_MOCK_LLM"] = "true"
from traigent.utils.env_config import is_mock_llm
assert is_mock_llm()                             # first evaluation guards it
"""
    + _CALLS
    + _TAIL
)

# Another lookup of litellm that discards its spec must not consume the hook.
_FIND_SPEC_FIRST = (
    _ENV_STUB
    + """
import traigent
import importlib.util
assert importlib.util.find_spec("litellm") is not None   # spec discarded
assert importlib.util.find_spec("litellm") is not None
import litellm
stub_native()
"""
    + _CALLS
    + _TAIL
)

# A failed guard install on litellm's import is sticky: a retry must not return
# an unguarded module.
_FAILED_INSTALL_THEN_RETRY = (
    _ENV_STUB
    + """
import traigent
import traigent.utils.litellm_interceptor as li
orig = li.patch_litellm_for_metadata_capture
def failing(outcomes):
    outcomes["litellm"] = "failed"
li.patch_litellm_for_metadata_capture = failing
def try_import():
    try:
        import litellm
        return "IMPORTED"
    except BaseException as exc:
        return type(exc).__name__ + ":" + str(exc)[:40]
first = try_import()
li.patch_litellm_for_metadata_capture = orig     # the failure was transient
second = try_import()
third = try_import()
print(json.dumps({"first": first, "second": second, "third": third,
                  "usable": sys.modules.get("litellm") is not None,
                  "reached": REACHED}))
"""
)


def _assert_all_blocked(result: dict[str, object]) -> None:
    assert result["out"] == {
        "moderation": "BLOCKED",
        "embedding": "BLOCKED",
        "dict_moderation": "BLOCKED",
        "dict_embedding": "BLOCKED",
    }, result
    assert result["reached"] == [], result


def test_env_activation_traigent_then_litellm_blocks_before_any_evaluation() -> None:
    result = _run(_TRAIGENT_THEN_LITELLM)
    _assert_all_blocked(result)
    assert result["lazy"] is True, "activation must not import litellm itself"
    assert result["hook_gone"] is True, "the import hook must remove itself"


def test_env_activation_litellm_then_traigent_blocks_before_any_evaluation() -> None:
    _assert_all_blocked(_run(_LITELLM_THEN_TRAIGENT))


def test_flag_set_after_import_guards_litellm_at_first_evaluation() -> None:
    _assert_all_blocked(_run(_FLAG_AFTER_IMPORT_LITELLM_LATER))


def test_flag_set_after_import_guards_already_imported_litellm() -> None:
    _assert_all_blocked(_run(_FLAG_AFTER_IMPORT_LITELLM_FIRST))


def test_find_spec_before_import_does_not_consume_the_hook() -> None:
    _assert_all_blocked(_run(_FIND_SPEC_FIRST))


def test_failed_guard_install_fails_every_later_litellm_import() -> None:
    result = _run(_FAILED_INSTALL_THEN_RETRY)
    assert result["first"].startswith("RuntimeError:"), result  # type: ignore[union-attr]
    for later in ("second", "third"):
        # ImportError, or its ModuleNotFoundError subclass once ``None`` is
        # registered under the name.
        assert result[later].startswith(  # type: ignore[union-attr]
            ("ImportError:", "ModuleNotFoundError:")
        ), result
    assert result["usable"] is False, result
    assert result["reached"] == [], result


# The MCP tools module opens an import window (a finder ahead of ours on
# ``sys.meta_path``) to resolve provider modules. After a failed install the
# sticky failure must still hold there: LiteLLM must read as not installed and
# no later import may return an unguarded module.
_FAILED_INSTALL_BEHIND_WINDOW_FINDER = (
    _ENV_STUB
    + """
import traigent
import traigent.utils.env_config    # installs the guard's import hook
import traigent.utils.litellm_interceptor as li
import importlib, importlib.util
from importlib import machinery
orig = li.patch_litellm_for_metadata_capture
def failing(outcomes):
    outcomes["litellm"] = "failed"
li.patch_litellm_for_metadata_capture = failing
class WindowFinder:   # resolves litellm itself, ahead of the guard's finder
    def find_spec(self, name, path=None, target=None):
        if name != "litellm":
            return None
        return machinery.PathFinder.find_spec(name)
sys.meta_path.insert(0, WindowFinder())
importlib.import_module("litellm")               # resolved ahead of our hook
try:
    from traigent.utils.mock_transport_guard import install_litellm_mock_guards
    install_litellm_mock_guards()
    first = "NO_FAILURE"
except BaseException as exc:
    first = type(exc).__name__
li.patch_litellm_for_metadata_capture = orig     # the failure was transient
import traigent.mcp.tools                         # the provider-import window
def attempt():
    try:
        import litellm
        return litellm
    except ImportError as exc:
        return type(exc).__name__
second = attempt()
reached_import = isinstance(second, str)
if not reached_import:
    stub_native()
    try:
        second.moderation(input="x", model="openai/omni-moderation-latest",
                          api_key="k", api_base="http://custom-llm.probe.invalid:9/v1")
    except BaseException:
        pass
print(json.dumps({"first": first, "second": second if reached_import else "RETURNED_MODULE",
                  "find_spec": str(importlib.util.find_spec("litellm")),
                  "reached": REACHED}))
"""
)


def test_failed_install_holds_behind_a_finder_ahead_of_the_guard() -> None:
    result = _run(_FAILED_INSTALL_BEHIND_WINDOW_FINDER)
    assert result["first"] == "RuntimeError", result
    assert result["second"] in {"ImportError", "ModuleNotFoundError"}, result
    assert result["find_spec"] == "None", result
    assert result["reached"] == [], result


# Hook-path shape: the FIRST ``import litellm`` fails inside ``exec_module``
# (the finder's own hook) and the failure then goes away. Two cases, each in its
# own subprocess so neither can prime the other.
_HOOK_FAILURE_PRELUDE = (
    _ENV_STUB
    + """
import traigent
import traigent.utils.env_config    # installs the guard's import hook
import traigent.utils.litellm_interceptor as li
import importlib, importlib.machinery, threading, pathlib
orig = li.patch_litellm_for_metadata_capture
def failing(outcomes):
    outcomes["litellm"] = "failed"
li.patch_litellm_for_metadata_capture = failing
def t(fn):
    try:
        fn()
        return "RETURNED"
    except BaseException as exc:
        return type(exc).__name__
def live():
    return sorted(
        k for k, v in list(sys.modules.items())
        if (k == "litellm" or k.startswith("litellm.")) and v is not None
    )
"""
)

_CLOSED = {"ImportError", "ModuleNotFoundError"}

# Statement path: the failing first import is an ``import`` statement, then the
# failure goes away; later imports stay closed with nothing usable left.
_FAILED_HOOK_IMPORT_STATEMENT = (
    _HOOK_FAILURE_PRELUDE
    + """
res = {"first": t(lambda: __import__("litellm"))}
li.patch_litellm_for_metadata_capture = orig     # the failure was transient
res["live"] = live()
res["import_module"] = t(lambda: importlib.import_module("litellm"))
res["statement"] = t(lambda: __import__("litellm"))
res["reached"] = REACHED
print(json.dumps(res))
"""
)

# Window path, in its own subprocess with no ``import litellm`` statement: the
# failing first import goes through ``importlib.import_module`` (the guard's
# finder resolves it, its exec_module hook fails the install), the failure then
# goes away, and only then a finder at ``sys.meta_path[0]`` resolves LiteLLM
# ahead of the guard. That is the shape of ``traigent.mcp.tools``' provider-import
# window (top-level names resolved through ``PathFinder``); it is emulated here so
# the test also runs where the window is absent. Nothing may stay usable and
# LiteLLM's package code must not start to execute.
_FAILED_HOOK_IMPORT_IN_WINDOW = (
    _HOOK_FAILURE_PRELUDE
    + """
res = {"first": t(lambda: importlib.import_module("litellm"))}
li.patch_litellm_for_metadata_capture = orig     # the failure was transient
CALLS = []
class WindowFinder:
    owner = threading.get_ident()
    def find_spec(self, name, path=None, target=None):
        CALLS.append(name)
        if threading.get_ident() != self.owner or "." in name:
            return None
        return importlib.machinery.PathFinder.find_spec(name, sys.path)
import tempfile, builtins
FAKE = tempfile.mkdtemp()
os.makedirs(os.path.join(FAKE, "litellm"))
with open(os.path.join(FAKE, "litellm", "__init__.py"), "w") as fh:
    fh.write("import builtins; builtins.LITELLM_SENTINEL = True\\n")
sys.path.insert(0, FAKE)
INIT = []
def audit(event, args):
    if event == "exec":
        fn = getattr(args[0], "co_filename", "")
        if isinstance(fn, str):
            p = pathlib.PurePath(fn)
            if p.name == "__init__.py" and p.parent.name == "litellm":
                INIT.append(fn)
sys.addaudithook(audit)
window = WindowFinder()
sys.meta_path.insert(0, window)
try:
    res["second"] = t(lambda: importlib.import_module("litellm"))
    res["statement"] = t(lambda: __import__("litellm"))
finally:
    sys.meta_path.remove(window)
res["consulted"] = "litellm" in CALLS
res["live"] = live()
res["litellm_init_executed"] = bool(INIT)
# Independent of the product's predicate: the package body must not have run
# (sentinel) and no litellm module may be registered but the None markers.
res["sentinel"] = hasattr(builtins, "LITELLM_SENTINEL")
res["non_none_litellm"] = sorted(
    k for k, v in list(sys.modules.items())
    if (k == "litellm" or k.startswith("litellm.")) and v is not None
)
res["after"] = t(lambda: importlib.import_module("litellm"))
res["reached"] = REACHED
print(json.dumps(res))
"""
)


def test_failed_hook_import_statement_stays_closed() -> None:
    pytest.importorskip("litellm")
    result = _run(_FAILED_HOOK_IMPORT_STATEMENT)
    assert result["first"] == "RuntimeError", result
    assert result["live"] == [], result
    for key in ("import_module", "statement"):
        assert result[key] in _CLOSED, result
    assert result["reached"] == [], result


def test_failed_hook_import_stays_closed_behind_a_window_finder() -> None:
    pytest.importorskip("litellm")
    result = _run(_FAILED_HOOK_IMPORT_IN_WINDOW)
    # The window finder really was consulted for LiteLLM (it sits ahead of the
    # guard's finder), so this exercises the foreign-finder path.
    assert result["consulted"] is True, result
    assert result["first"] == "RuntimeError", result
    for key in ("second", "statement", "after"):
        assert result[key] in _CLOSED, result
    assert result["live"] == [], result
    assert result["litellm_init_executed"] is False, result
    assert result["sentinel"] is False, result
    assert result["non_none_litellm"] == [], result
    assert result["reached"] == [], result


# A package that merely contains a ``litellm`` subpackage is not LiteLLM: after
# a failed install, importing it must still work.
_FAILED_HOOK_NESTED_LITELLM = (
    _HOOK_FAILURE_PRELUDE
    + """
import tempfile, builtins
ROOT = tempfile.mkdtemp()
os.makedirs(os.path.join(ROOT, "otherpkg", "litellm"))
open(os.path.join(ROOT, "otherpkg", "__init__.py"), "w").close()
with open(os.path.join(ROOT, "otherpkg", "litellm", "__init__.py"), "w") as fh:
    fh.write("import builtins; builtins.NESTED_RAN = True\\n")
sys.path.insert(0, ROOT)
res = {"first": t(lambda: importlib.import_module("litellm"))}
li.patch_litellm_for_metadata_capture = orig     # the failure was transient
res["nested"] = t(lambda: importlib.import_module("otherpkg.litellm"))
res["nested_ran"] = hasattr(builtins, "NESTED_RAN")
res["top_level"] = t(lambda: importlib.import_module("litellm"))
res["reached"] = REACHED
print(json.dumps(res))
"""
)


def test_failed_hook_import_of_nested_litellm_package_is_not_refused() -> None:
    pytest.importorskip("litellm")
    result = _run(_FAILED_HOOK_NESTED_LITELLM)
    assert result["first"] == "RuntimeError", result
    assert result["nested"] == "RETURNED", result
    assert result["nested_ran"] is True, result
    assert result["top_level"] in _CLOSED, result
    assert result["reached"] == [], result


# After a failed install, a file named ``litellm/__init__.py`` that is not
# provably a subpackage of a loaded package is refused whatever route executes
# it; one that is provably nested (or whose frame-derived name is verified as
# nested) still imports. Each scenario runs in its own subprocess.
_NESTED_SCENARIO_PRELUDE = (
    _HOOK_FAILURE_PRELUDE
    + """
import builtins, tempfile, types, warnings, importlib.util
ROOT = pathlib.Path(tempfile.mkdtemp())
MARK = "import builtins\\nbuiltins.FAKE_RUNS = getattr(builtins, 'FAKE_RUNS', []) + [__name__]\\n"
def mk(rel, text=MARK):
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p
res = {"first": t(lambda: importlib.import_module("litellm"))}
li.patch_litellm_for_metadata_capture = orig     # the failure was transient
class Hook:
    def __init__(self, fn): self.fn = fn
    def find_spec(self, name, path=None, target=None):
        return self.fn(name)
def with_finder(fn, act):
    h = Hook(fn); sys.meta_path.insert(0, h)
    try:
        return t(act)
    finally:
        sys.meta_path.remove(h)
"""
)

_NESTED_SCENARIOS = {
    "toplevel_in_package_dir": (
        """
mk("pkgdir/__init__.py", "")
init = mk("pkgdir/litellm/__init__.py")
res["r"] = with_finder(
    lambda n: importlib.machinery.PathFinder.find_spec(n, [str(ROOT / "pkgdir")]) if n == "litellm" else None,
    lambda: importlib.import_module("litellm"))
""",
        False,
    ),
    "legacy_load_module": (
        """
init = mk("plain/litellm/__init__.py")
class L:
    def load_module(self, fullname):
        m = types.ModuleType(fullname); m.__file__ = str(init); m.__path__ = []
        sys.modules[fullname] = m
        exec(compile(init.read_text(), str(init), "exec"), m.__dict__)
        return m
warnings.simplefilter("ignore")
res["r"] = with_finder(
    lambda n: importlib.util.spec_from_loader(n, L(), is_package=True) if n == "litellm" else None,
    lambda: importlib.import_module("litellm"))
""",
        False,
    ),
    "alias_spec_from_file_location": (
        """
init = mk("plain/litellm/__init__.py")
def go():
    sp = importlib.util.spec_from_file_location("alias", str(init), submodule_search_locations=[str(init.parent)])
    m = importlib.util.module_from_spec(sp); sys.modules["alias"] = m
    sp.loader.exec_module(m)
res["r"] = t(go)
""",
        False,
    ),
    "exec_compile_inside_another_import": (
        """
init = mk("plain/litellm/__init__.py")
mk("shimroot/shim/__init__.py", f"exec(compile(open({str(init)!r}).read(), {str(init)!r}, 'exec'))\\n")
sys.path.insert(0, str(ROOT / "shimroot"))
res["r"] = t(lambda: importlib.import_module("shim"))
""",
        False,
    ),
    "spoofed_module_local": (
        """
init = mk("plain/litellm/__init__.py")
def exec_module(module):
    exec(compile(init.read_text(), str(init), "exec"), {})
res["r"] = t(lambda: exec_module(types.SimpleNamespace(__name__="otherpkg.litellm")))
""",
        False,
    ),
    "legacy_load_module_in_unloaded_package_dir": (
        """
mk("rootd/pkgd/__init__.py", "")
init = mk("rootd/pkgd/litellm/__init__.py")
class L:
    def load_module(self, fullname):
        m = types.ModuleType(fullname); m.__file__ = str(init); m.__path__ = []
        sys.modules[fullname] = m
        exec(compile(init.read_text(), str(init), "exec"), m.__dict__)
        return m
warnings.simplefilter("ignore")
res["r"] = with_finder(
    lambda n: importlib.util.spec_from_loader(n, L(), is_package=True) if n == "litellm" else None,
    lambda: importlib.import_module("litellm"))
""",
        False,
    ),
    "legacy_load_module_in_loaded_namespace_dir": (
        """
init = mk("roote/nspk/litellm/__init__.py")
sys.path.insert(0, str(ROOT / "roote"))
importlib.import_module("nspk")
class L:
    def load_module(self, fullname):
        m = types.ModuleType(fullname); m.__file__ = str(init); m.__path__ = []
        sys.modules[fullname] = m
        exec(compile(init.read_text(), str(init), "exec"), m.__dict__)
        return m
warnings.simplefilter("ignore")
res["r"] = with_finder(
    lambda n: importlib.util.spec_from_loader(n, L(), is_package=True) if n == "litellm" else None,
    lambda: importlib.import_module("litellm"))
""",
        False,
    ),
    "custom_loader_renamed_param_namespace_nested": (
        """
init = mk("rootf/nsq/litellm/__init__.py")
sys.path.insert(0, str(ROOT / "rootf"))
class L:
    def create_module(self, spec): return None
    def exec_module(self, mod):
        exec(compile(init.read_text(), str(init), "exec"), mod.__dict__)
def fn(n):
    if n != "nsq.litellm": return None
    return importlib.util.spec_from_file_location(n, str(init), loader=L(), submodule_search_locations=[str(init.parent)])
res["r"] = with_finder(fn, lambda: importlib.import_module("nsq.litellm"))
""",
        True,
    ),
    "namespace_parent_nested": (
        """
mk("nsroot/nsparent/litellm/__init__.py")
sys.path.insert(0, str(ROOT / "nsroot"))
res["r"] = t(lambda: importlib.import_module("nsparent.litellm"))
""",
        True,
    ),
    "regular_package_nested": (
        """
mk("rootb/mlflow/__init__.py", "")
mk("rootb/mlflow/litellm/__init__.py")
sys.path.insert(0, str(ROOT / "rootb"))
res["r"] = t(lambda: importlib.import_module("mlflow.litellm"))
""",
        True,
    ),
    "file_location_named_pkg_litellm_unloaded_parent": (
        """
init = mk("rootg/litellm/__init__.py")
def go():
    sp = importlib.util.spec_from_file_location("pkg.litellm", str(init), submodule_search_locations=[str(init.parent)])
    m = importlib.util.module_from_spec(sp); sys.modules["pkg.litellm"] = m
    sp.loader.exec_module(m)
res["r"] = t(go)
""",
        False,
    ),
    "loader_set_file_named_evil_litellm": (
        """
init = mk("rooth/litellm/__init__.py")
def go():
    m = types.ModuleType("evil.litellm"); m.__file__ = str(init)
    def exec_module(module):
        exec(compile(init.read_text(), str(init), "exec"), module.__dict__)
    exec_module(m)
res["r"] = t(go)
""",
        False,
    ),
    "nested_name_with_file_outside_the_loaded_parent": (
        """
mk("rootk/nsk/placeholder.txt", "")
sys.path.insert(0, str(ROOT / "rootk"))
importlib.import_module("nsk")
init = mk("elsewhere/litellm/__init__.py")
def go():
    sp = importlib.util.spec_from_file_location("nsk.litellm", str(init), submodule_search_locations=[str(init.parent)])
    m = importlib.util.module_from_spec(sp); sys.modules["nsk.litellm"] = m
    sp.loader.exec_module(m)
res["r"] = t(go)
""",
        False,
    ),
    "nested_name_with_mismatched_spec_name": (
        """
init = mk("rootl/nsl/litellm/__init__.py")
sys.path.insert(0, str(ROOT / "rootl"))
importlib.import_module("nsl")
def go():
    m = types.ModuleType("nsl.litellm"); m.__file__ = str(init)
    m.__spec__ = types.SimpleNamespace(name="nsl.other", origin=str(init))
    def exec_module(module):
        exec(compile(init.read_text(), str(init), "exec"), module.__dict__)
    exec_module(m)
res["r"] = t(go)
""",
        False,
    ),
    "nested_name_with_non_module_parent": (
        """
init = mk("rootm/nsz/litellm/__init__.py")
sys.modules["nsz"] = types.SimpleNamespace(__path__=[str(ROOT / "rootm/nsz")])
def go():
    m = types.ModuleType("nsz.litellm"); m.__file__ = str(init)
    m.__spec__ = types.SimpleNamespace(name="nsz.litellm", origin=str(init))
    def exec_module(module):
        exec(compile(init.read_text(), str(init), "exec"), module.__dict__)
    exec_module(m)
res["r"] = t(go)
""",
        False,
    ),
    "editable_finder_nested": (
        """
mk("rooti/mypkg/__init__.py", "")
mk("rooti/mypkg/litellm/__init__.py")
def fn(n):
    if n == "mypkg":
        return importlib.util.spec_from_file_location(n, str(ROOT / "rooti/mypkg/__init__.py"), submodule_search_locations=[str(ROOT / "rooti/mypkg")])
    return None
res["r"] = with_finder(fn, lambda: importlib.import_module("mypkg.litellm"))
""",
        True,
    ),
    "reload_of_nested": (
        """
mk("rootj/mypkg/__init__.py", "")
mk("rootj/mypkg/litellm/__init__.py")
sys.path.insert(0, str(ROOT / "rootj"))
def go():
    m = importlib.import_module("mypkg.litellm")
    importlib.reload(m)
res["r"] = t(go)
""",
        True,
    ),
    "legacy_load_module_of_loaded_package_child": (
        """
mk("rootc/otherpkg/__init__.py", "")
init = mk("rootc/otherpkg/litellm/__init__.py")
sys.path.insert(0, str(ROOT / "rootc"))
importlib.import_module("otherpkg")
class L:
    def load_module(self, fullname):
        m = types.ModuleType(fullname); m.__file__ = str(init); m.__path__ = []
        sys.modules[fullname] = m
        exec(compile(init.read_text(), str(init), "exec"), m.__dict__)
        return m
warnings.simplefilter("ignore")
res["r"] = with_finder(
    lambda n: importlib.util.spec_from_loader(n, L(), is_package=True) if n == "otherpkg.litellm" else None,
    lambda: importlib.import_module("otherpkg.litellm"))
""",
        True,
    ),
}


@pytest.mark.parametrize(
    ("scenario", "allowed"),
    [(k, v[1]) for k, v in _NESTED_SCENARIOS.items()],
)
def test_failed_hook_refuses_only_unproven_litellm_package_code(
    scenario: str, allowed: bool
) -> None:
    pytest.importorskip("litellm")
    body = (
        _NESTED_SCENARIO_PRELUDE
        + _NESTED_SCENARIOS[scenario][0]
        + """
res["ran"] = list(getattr(builtins, "FAKE_RUNS", []))
res["reached"] = REACHED
print(json.dumps(res))
"""
    )
    result = _run(body)
    assert result["first"] == "RuntimeError", result
    assert result["reached"] == [], result
    if allowed:
        assert result["r"] == "RETURNED", result
        assert result["ran"], result
    else:
        assert result["r"] in _CLOSED, result
        assert result["ran"] == [], result


# Real LiteLLM package code is refused after a failed install whatever name,
# path or alias reaches it: the directories LiteLLM was findable in are recorded
# when the install fails (a fake top-level package leads sys.path so the real
# one is still unexecuted).
_REAL_CODE_SCENARIOS = {
    "real_file_named_pkg_litellm_unloaded_parent": """
def go():
    sp = importlib.util.spec_from_file_location("pkg.litellm", REAL, submodule_search_locations=[RDIR])
    m = importlib.util.module_from_spec(sp); sys.modules["pkg.litellm"] = m
    sp.loader.exec_module(m)
res["r"] = t(go)
""",
    "real_submodule_file_executed_directly": """
def go():
    sp = importlib.util.spec_from_file_location("ll_sub", RDIR + "/_version.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
res["r"] = t(go)
""",
    "real_submodule_via_symlinked_dir": """
(ROOT / "lnk").mkdir()
os.symlink(RDIR, ROOT / "lnk" / "linkdir")
def go():
    sp = importlib.util.spec_from_file_location("ll_sub2", str(ROOT / "lnk" / "linkdir" / "_version.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
res["r"] = t(go)
""",
    "real_submodule_via_symlinked_file": """
(ROOT / "lnk2").mkdir()
os.symlink(RDIR + "/_version.py", ROOT / "lnk2" / "innocent_name.py")
def go():
    sp = importlib.util.spec_from_file_location("ll_sub3", str(ROOT / "lnk2" / "innocent_name.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
res["r"] = t(go)
""",
    # A file reached through a name that starts with ``<`` and exists on disk is
    # a real path, not a ``<string>``-style label.
    "source_file_loader_under_a_lt_named_link": """
os.symlink(RDIR + "/_uuid.py", ROOT / "<u>")
os.chdir(ROOT)
def go():
    import importlib.machinery
    sp = importlib.util.spec_from_loader(
        "lt_alias", importlib.machinery.SourceFileLoader("lt_alias", "<u>")
    )
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
res["r"] = t(go)
""",
    "runpy_run_path_under_a_lt_named_link": """
import runpy
os.symlink(RDIR, ROOT / "<r>")
os.chdir(ROOT)
res["r"] = t(lambda: runpy.run_path("<r>/_uuid.py"))
""",
    "symlinked_renamed_dir_on_sys_path": """
(ROOT / "ren").mkdir()
os.symlink(RDIR, ROOT / "ren" / "renamed_ll")
sys.path.insert(0, str(ROOT / "ren"))
res["r"] = t(lambda: importlib.import_module("renamed_ll"))
""",
    "symlink_to_real_dir_inside_loaded_package": """
mk("hostpkg/__init__.py", "")
os.symlink(RDIR, ROOT / "hostpkg" / "litellm")
sys.path.insert(0, str(ROOT))
res["r"] = t(lambda: importlib.import_module("hostpkg.litellm"))
""",
}


@pytest.mark.parametrize("scenario", sorted(_REAL_CODE_SCENARIOS))
def test_failed_hook_refuses_real_litellm_code_under_any_name(scenario: str) -> None:
    pytest.importorskip("litellm")
    body = _HOOK_FAILURE_PRELUDE.replace(
        "import traigent\n",
        "import tempfile\nFIRST = tempfile.mkdtemp()\n"
        "os.makedirs(os.path.join(FIRST, 'litellm'))\n"
        "open(os.path.join(FIRST, 'litellm', '__init__.py'), 'w').close()\n"
        "import importlib.util as _iu\n"
        "REAL = _iu.find_spec('litellm').origin\n"
        "RDIR = os.path.dirname(REAL)\n"
        "sys.path.insert(0, FIRST)\nimport traigent\n",
        1,
    ) + (
        """
import builtins, tempfile, types, importlib.util
ROOT = pathlib.Path(tempfile.mkdtemp())
def mk(rel, text=""):
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p
res = {"first": t(lambda: importlib.import_module("litellm"))}
li.patch_litellm_for_metadata_capture = orig     # the failure was transient
"""
        + _REAL_CODE_SCENARIOS[scenario]
        + """
import warnings
res["real_body_ran"] = any(
    getattr(f[1], "pattern", "") == ".*conflict with protected namespace.*"
    for f in warnings.filters
)
res["reached"] = REACHED
print(json.dumps(res))
"""
    )
    result = _run(body)
    assert result["first"] == "RuntimeError", result
    assert result["r"] in _CLOSED, result
    assert result["real_body_ran"] is False, result
    assert result["reached"] == [], result


def _run_with_fake_toplevel(pre: str, body: str) -> dict[str, object]:
    """Run ``body`` after a failed install, with ``pre`` run before ``import traigent``."""
    script = _HOOK_FAILURE_PRELUDE.replace(
        "import traigent\n",
        "import tempfile, types, importlib.util, importlib.machinery, builtins, pathlib\n"
        "ROOT = pathlib.Path(tempfile.mkdtemp())\n"
        "MARK = 'import builtins\\nbuiltins.FAKE_RUNS = getattr(builtins, \\'FAKE_RUNS\\', []) + [__name__]\\n'\n"
        "def mk(rel, text=MARK):\n"
        "    p = ROOT / rel\n"
        "    p.parent.mkdir(parents=True, exist_ok=True)\n"
        "    p.write_text(text)\n"
        "    return p\n" + pre + "\nimport traigent\n",
        1,
    ) + (
        """
res = {"first": t(lambda: importlib.import_module("litellm"))}
li.patch_litellm_for_metadata_capture = orig     # the failure was transient
def run_file(name, path):
    def go():
        sp = importlib.util.spec_from_file_location(name, str(path))
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
    return t(go)
"""
        + body
        + """
res["ran"] = list(getattr(builtins, "FAKE_RUNS", []))
res["reached"] = REACHED
print(json.dumps(res))
"""
    )
    return _run(script)


def test_failed_hook_single_file_litellm_refuses_only_that_file() -> None:
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
mk("proj/litellm.py", "x = 1\\n")
mk("proj/myapp_mod.py")
mk("proj/sub/deep_mod.py")
sys.path.append(str(ROOT / "proj"))
""",
        """
res["sibling"] = t(lambda: importlib.import_module("myapp_mod"))
res["deep"] = run_file("deep_mod", ROOT / "proj/sub/deep_mod.py")
res["stub"] = run_file("stub_alias", ROOT / "proj/litellm.py")
res["top"] = t(lambda: importlib.import_module("litellm"))
""",
    )
    assert result["first"] == "RuntimeError", result
    assert result["sibling"] == "RETURNED", result
    assert result["deep"] == "RETURNED", result
    assert result["ran"] == ["myapp_mod", "deep_mod"], result
    assert result["stub"] in _CLOSED, result
    assert result["top"] in _CLOSED, result
    assert result["reached"] == [], result


def test_failed_hook_prefix_lookalike_directory_is_not_refused() -> None:
    # A directory merely starting with the recorded one (``litellm_extra`` next
    # to ``litellm``) is not under it.
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
mk("FIRST/litellm/__init__.py", "")
mk("FIRST/litellm_extra/__init__.py", "")
mk("FIRST/litellm_extra/x.py")
sys.path.insert(0, str(ROOT / "FIRST"))
""",
        """
res["extra"] = t(lambda: importlib.import_module("litellm_extra.x"))
""",
    )
    assert result["first"] == "RuntimeError", result
    assert result["extra"] == "RETURNED", result
    assert result["ran"] == ["litellm_extra.x"], result
    assert result["reached"] == [], result


def test_failed_hook_records_package_found_only_by_a_meta_path_finder() -> None:
    # The package is served by a finder, not found on ``sys.path``, and hides its
    # own ``__file__``: only the spec the guard saw at find time says where it is.
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
mk("metapkg/litellm/__init__.py", "del __file__\\n")
mk("metapkg/litellm/inner.py")
class _Serve:
    def find_spec(self, name, path=None, target=None):
        if name != "litellm":
            return None
        init = ROOT / "metapkg/litellm/__init__.py"
        return importlib.util.spec_from_file_location(
            name, str(init), submodule_search_locations=[str(init.parent)]
        )
sys.meta_path.insert(0, _Serve())
""",
        """
res["inner"] = run_file("inner_alias", ROOT / "metapkg/litellm/inner.py")
""",
    )
    assert result["first"] == "RuntimeError", result
    assert result["inner"] in _CLOSED, result
    assert result["ran"] == [], result
    assert result["reached"] == [], result


# The refusal must not force a lazily-loaded module (``importlib.util.LazyLoader``)
# to execute inside the audit hook while it looks for the parent package.
_LAZY_BODY = (
    _NESTED_SCENARIO_PRELUDE
    + """
mk("lazyroot/lazymod.py", "import builtins\\nbuiltins.LAZY_LOADED = True\\nclass _X: pass\\n")
lsp = importlib.util.spec_from_file_location("lazymod", str(ROOT / "lazyroot/lazymod.py"))
lsp.loader = importlib.util.LazyLoader(lsp.loader)
lazy = importlib.util.module_from_spec(lsp)
sys.modules["lazymod"] = lazy
lsp.loader.exec_module(lazy)
mk("plain/__init__.py", "")
init = mk("plain/litellm/__init__.py")
def exec_module(module):
    exec(compile(init.read_text(), str(init), "exec"), {})
res["r"] = t(lambda: exec_module(types.SimpleNamespace(__name__="otherpkg.litellm")))
res["lazy_loaded"] = hasattr(builtins, "LAZY_LOADED")
res["ran"] = list(getattr(builtins, "FAKE_RUNS", []))
res["reached"] = REACHED
print(json.dumps(res))
"""
)


def test_failed_hook_records_a_finder_served_package_whose_origin_is_not_init() -> None:
    # The origin is ``impl.py``, not ``__init__.*``: it is a package only
    # because the spec has search locations.
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
mk("metapkg/litellm/impl.py", "")
mk("metapkg/litellm/inner.py")
class _Serve:
    def find_spec(self, name, path=None, target=None):
        if name != "litellm":
            return None
        impl = ROOT / "metapkg/litellm/impl.py"
        return importlib.util.spec_from_file_location(
            name, str(impl), submodule_search_locations=[str(impl.parent)]
        )
sys.meta_path.insert(0, _Serve())
""",
        """
res["inner"] = run_file("inner_alias", ROOT / "metapkg/litellm/inner.py")
""",
    )
    assert result["first"] == "RuntimeError", result
    assert result["inner"] in _CLOSED, result
    assert result["ran"] == [], result
    assert result["reached"] == [], result


def test_failed_hook_memo_keeps_only_canonical_allowed_files() -> None:
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
mk("FIRST/litellm/__init__.py", "")
mk("plain.py")
mk("cap1.py")
mk("cap2.py")
os.symlink(ROOT / "plain.py", ROOT / "linked.py")
sys.path.insert(0, str(ROOT / "FIRST"))
""",
        """
import traigent.utils.mock_transport_guard as G
plain = str(ROOT / "plain.py")
res["first_run"] = run_file("p1", plain)
res["second_run"] = run_file("p2", plain)
res["linked_run"] = run_file("l1", ROOT / "linked.py")
res["memo"] = sorted(os.path.basename(k) for k in G._allowed_files)
G._record_litellm_dir(plain, False)         # now ``plain.py`` is a LiteLLM module
res["memo_after_record"] = len(G._allowed_files)
res["after_record"] = run_file("p3", plain)
G._FILE_MEMO_MAX = 1                         # the table is bounded
run_file("c1", ROOT / "cap1.py")
run_file("c2", ROOT / "cap2.py")
res["memo_size_at_cap"] = len(G._allowed_files)
""",
    )
    assert result["first_run"] == "RETURNED", result
    assert result["second_run"] == "RETURNED", result
    assert result["linked_run"] == "RETURNED", result
    assert result["memo"] == ["plain.py"], result
    assert result["memo_after_record"] == 0, result
    assert result["after_record"] in _CLOSED, result
    assert result["memo_size_at_cap"] == 1, result


def test_failed_hook_does_not_force_lazy_modules_to_load() -> None:
    pytest.importorskip("litellm")
    result = _run(_LAZY_BODY)
    assert result["first"] == "RuntimeError", result
    assert result["r"] in _CLOSED, result
    assert result["lazy_loaded"] is False, result
    assert result["ran"] == [], result


# Real LiteLLM code served by the standard zip and sourceless-.pyc loaders is
# still refused behind a foreign finder after a failed install.
_FAILED_HOOK_ALT_LOADERS = (
    _HOOK_FAILURE_PRELUDE
    + """
import tempfile, builtins, zipfile, py_compile, zipimport
ROOT = pathlib.Path(tempfile.mkdtemp())
(ROOT / "src" / "litellm").mkdir(parents=True)
init = ROOT / "src" / "litellm" / "__init__.py"
init.write_text("import builtins; builtins.FAKE_RAN = True\\n")
with zipfile.ZipFile(ROOT / "z.zip", "w") as zf:
    zf.write(init, "litellm/__init__.py")
(ROOT / "pyc" / "litellm").mkdir(parents=True)
py_compile.compile(str(init), cfile=str(ROOT / "pyc/litellm/__init__.pyc"))
res = {"first": t(lambda: importlib.import_module("litellm"))}
li.patch_litellm_for_metadata_capture = orig
class W:
    def __init__(self, kind): self.kind = kind
    def find_spec(self, name, path=None, target=None):
        if name != "litellm":
            return None
        if self.kind == "zip":
            return zipimport.zipimporter(str(ROOT / "z.zip")).find_spec(name)
        return importlib.machinery.PathFinder.find_spec(name, [str(ROOT / "pyc")])
for kind in ("zip", "pyc"):
    w = W(kind)
    sys.meta_path.insert(0, w)
    try:
        res[kind] = t(lambda: importlib.import_module("litellm"))
    finally:
        sys.meta_path.remove(w)
res["ran"] = hasattr(builtins, "FAKE_RAN")
print(json.dumps(res))
"""
)


def test_failed_hook_zip_and_pyc_litellm_stay_refused() -> None:
    result = _run(_FAILED_HOOK_ALT_LOADERS)
    assert result["first"] == "RuntimeError", result
    assert result["zip"] in _CLOSED, result
    assert result["pyc"] in _CLOSED, result
    assert result["ran"] is False, result


_DOTENV_BODY = (
    _NET_STUB
    + """
import traigent
import litellm
stub_native()
from traigent.utils.litellm_interceptor import MockModeBypassError
BASE = "http://custom-llm.probe.invalid:9/v1"
try:
    r = litellm.completion(model="openai/gpt-4o-mini",
                           messages=[{"role": "user", "content": "hi"}],
                           api_key="k", api_base=BASE, max_retries=0)
    completion = "MOCKED" if r.choices[0].message.content else "EMPTY"
except BaseException as exc:
    completion = "OTHER:" + type(exc).__name__
try:
    litellm.moderation(input="x", model="openai/omni-moderation-latest",
                       api_key="k", api_base=BASE)
    moderation = "RETURNED"
except MockModeBypassError:
    moderation = "BLOCKED"
except BaseException as exc:
    moderation = "OTHER:" + type(exc).__name__
print(json.dumps({"completion": completion, "moderation": moderation,
                  "reached": REACHED}))
"""
)


def test_flag_from_dotenv_read_by_import_traigent_guards_litellm(
    tmp_path: Path,
) -> None:
    pytest.importorskip("litellm")
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'probe'\n")
    (tmp_path / ".env").write_text("TRAIGENT_MOCK_LLM=true\n")
    env = dict(os.environ, LITELLM_LOCAL_MODEL_COST_MAP="True", PYTHONPATH=_REPO_ROOT)
    env.pop("TRAIGENT_MOCK_LLM", None)
    env.pop("TRAIGENT_SKIP_DOTENV", None)
    proc = subprocess.run(  # noqa: S603 - fixed local probe, egress stubbed
        [sys.executable, "-c", _DOTENV_BODY],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result == {
        "completion": "MOCKED",
        "moderation": "BLOCKED",
        "reached": [],
    }, result


_NO_LITELLM_USER = (
    _ENV_STUB
    + """
import traigent
print(json.dumps({"litellm_loaded": "litellm" in sys.modules,
                  "hooked": any(type(f).__name__ == "_LiteLLMImportHook"
                                for f in sys.meta_path)}))
"""
)


def test_env_activation_does_not_import_litellm_for_users_who_never_do() -> None:
    result = _run(_NO_LITELLM_USER)
    assert result == {"litellm_loaded": False, "hooked": True}, result


_ABSENT_FLAG = (
    _ENV_STUB.replace('os.environ["TRAIGENT_MOCK_LLM"] = "true"', "pass")
    + """
import traigent
print(json.dumps({"hooked": any(type(f).__name__ == "_LiteLLMImportHook"
                                for f in sys.meta_path)}))
"""
)


def test_no_hook_without_mock_flag() -> None:
    assert _run(_ABSENT_FLAG) == {"hooked": False}


def test_litellm_import_time_http_does_not_fail_the_guard_install() -> None:
    """LiteLLM's own import fetches its cost map over httpx; that must not re-enter
    the install while the module is half-imported (loopback port, no egress)."""
    pytest.importorskip("litellm")
    code = (
        "import json, sys\n"
        "import traigent\n"
        "import litellm\n"
        "print(json.dumps({'imported': 'litellm' in sys.modules,"
        " 'hook_gone': not any(type(f).__name__ == '_LiteLLMImportHook'"
        " for f in sys.meta_path)}))\n"
    )
    env = dict(
        os.environ,
        TRAIGENT_MOCK_LLM="true",
        ENVIRONMENT="development",
        TRAIGENT_LITELLM_LIVE_PRICES="1",
        LITELLM_MODEL_COST_MAP_URL="http://127.0.0.1:9/x.json",
        PYTHONPATH=_REPO_ROOT,
    )
    env.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
    proc = subprocess.run(  # noqa: S603 - fixed local probe, loopback only
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1500:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["imported"] is True and result["hook_gone"] is True, result


def test_hook_state_is_resettable_in_process() -> None:
    """The in-process hook helper leaves nothing behind (no leak into other tests)."""
    from traigent.utils import mock_transport_guard as guard

    if "litellm" in sys.modules:
        pytest.skip("litellm already imported in this process; hook is not installed")
    guard._reset_litellm_hook_for_tests()
    before = list(sys.meta_path)
    try:
        guard.install_litellm_mock_guards()
        assert any(type(f).__name__ == "_LiteLLMImportHook" for f in sys.meta_path)
        guard.install_litellm_mock_guards()  # idempotent: one finder
        assert sum(type(f).__name__ == "_LiteLLMImportHook" for f in sys.meta_path) == 1
    finally:
        guard._reset_litellm_hook_for_tests()
    assert list(sys.meta_path) == before


def _fresh_import(code: str, **env_over: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, LITELLM_LOCAL_MODEL_COST_MAP="True", PYTHONPATH=_REPO_ROOT)
    # No inherited TRAIGENT_* variable (a sibling conftest sets some): an
    # unrecognised one makes ``env_config`` warn on stderr.
    for key in [k for k in env if k.startswith("TRAIGENT_")]:
        del env[key]
    env.update(env_over)
    return subprocess.run(  # noqa: S603 - fixed local probe, no egress
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )


def test_import_time_guard_failure_is_genuine_not_a_reentrant_import() -> None:
    """A guard that genuinely cannot install fails closed with its own error.

    Guarding an already-imported LiteLLM imports ``mock_adapter`` ->
    ``env_config``, whose import-time flag check calls the installer again. That
    re-entry must defer to the outer call: the traceback ends in the guard's own
    failure and never passes through ``env_config`` (the re-entrant raise).
    An empty module under the name cannot be guarded, so the failure is real.
    """
    proc = _fresh_import(
        "import sys, types\n"
        "sys.modules['litellm'] = types.ModuleType('litellm')\n"
        "import traigent\n",
        TRAIGENT_MOCK_LLM="true",
    )
    assert proc.returncode != 0
    assert "could not be installed" in proc.stderr
    assert not re.search(r'File "[^"]*env_config\.py", line', proc.stderr), proc.stderr


def test_import_traigent_ignores_a_non_module_litellm_stand_in() -> None:
    """A stand-in object under ``sys.modules['litellm']`` has nothing to guard."""
    proc = _fresh_import(
        "import sys, types\n"
        "sys.modules['litellm'] = types.SimpleNamespace()\n"
        "import traigent\n",
        TRAIGENT_MOCK_LLM="true",
    )
    assert proc.returncode == 0, proc.stderr


def test_import_traigent_does_not_import_env_config_without_dotenv_flag() -> None:
    """A plain import (flag unset, no ``.env`` flag) keeps ``env_config`` lazy."""
    proc = _fresh_import(
        "import sys, traigent\nassert 'traigent.utils.env_config' not in sys.modules\n",
        TRAIGENT_SKIP_DOTENV="1",
    )
    assert proc.returncode == 0, proc.stderr


def test_install_raises_while_an_unguarded_litellm_is_loaded_after_a_failure() -> None:
    """A sticky failure never lets a loaded, unguarded LiteLLM pass as installed."""
    result = _run(
        _ENV_STUB
        + """
import types
import traigent
from traigent.utils import mock_transport_guard as g
g._litellm_guard_failed = True
g._guard_litellm_now = lambda: None   # a re-guard attempt would "succeed"
sys.modules["litellm"] = types.ModuleType("litellm")   # loaded, never guarded
try:
    g.install_litellm_mock_guards()
    out = "NO_RAISE"
except RuntimeError:
    out = "RuntimeError"
print(json.dumps({"out": out, "reached": REACHED}))
"""
    )
    assert result["out"] == "RuntimeError", result
    assert result["reached"] == [], result


def test_failed_hook_init_linked_from_elsewhere_refuses_package_dir() -> None:
    # ``litellm/__init__.py`` is a link to a file in another directory: the
    # modules beside the link are the package, the ones beside its target are not.
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
mk("FIRST/impl/init_impl.py", "")
mk("FIRST/impl/other.py")
mk("FIRST/litellm/mod.py")
os.symlink(ROOT / "FIRST/impl/init_impl.py", ROOT / "FIRST/litellm/__init__.py")
sys.path.insert(0, str(ROOT / "FIRST"))
""",
        """
res["sibling"] = run_file("sib", ROOT / "FIRST/litellm/mod.py")
res["target_dir"] = run_file("oth", ROOT / "FIRST/impl/other.py")
res["target_init"] = run_file("tinit", ROOT / "FIRST/impl/init_impl.py")
""",
    )
    assert result["first"] == "RuntimeError", result
    assert result["sibling"] in _CLOSED, result
    assert result["target_init"] in _CLOSED, result
    assert result["target_dir"] == "RETURNED", result
    assert result["ran"] == ["oth"], result
    assert result["reached"] == [], result


def test_failed_hook_link_inside_the_package_pointing_outside_is_refused() -> None:
    # Reached through the package directory the file is LiteLLM's, whatever the
    # link points at; reached directly it is not.
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
mk("FIRST/litellm/__init__.py", "")
mk("FIRST/outside/m.py")
os.symlink(ROOT / "FIRST/outside", ROOT / "FIRST/litellm/ext")
sys.path.insert(0, str(ROOT / "FIRST"))
""",
        """
res["via_pkg"] = run_file("pm", ROOT / "FIRST/litellm/ext/m.py")
res["direct"] = run_file("pd", ROOT / "FIRST/outside/m.py")
""",
    )
    assert result["first"] == "RuntimeError", result
    assert result["via_pkg"] in _CLOSED, result
    assert result["direct"] == "RETURNED", result
    assert result["ran"] == ["pd"], result
    assert result["reached"] == [], result


def test_failed_hook_lt_named_unrelated_file_still_runs() -> None:
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
mk("FIRST/litellm/__init__.py", "")
mk("<odd>.py")
sys.path.insert(0, str(ROOT / "FIRST"))
""",
        """
res["odd"] = run_file("odd", ROOT / "<odd>.py")
res["label"] = t(lambda: exec(compile("1", "<stdin>:c1", "exec"), {}))
""",
    )
    assert result["first"] == "RuntimeError", result
    assert result["odd"] == "RETURNED", result
    assert result["label"] == "RETURNED", result
    assert result["ran"] == ["odd"], result


def test_failed_hook_refuses_a_ghost_filename_reached_through_a_linked_dir() -> None:
    # A code object whose filename does not exist on disk, under a link to a
    # directory where LiteLLM was findable, is still LiteLLM's path.
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
mk("FIRST/litellm/__init__.py", "")
os.symlink(ROOT / "FIRST", ROOT / "LINK")
sys.path.insert(0, str(ROOT / "LINK"))
""",
        """
src = "import builtins\\nbuiltins.FAKE_RUNS = getattr(builtins, 'FAKE_RUNS', []) + ['ghost']\\n"
res["ghost"] = t(lambda: exec(compile(src, str(ROOT / "LINK/litellm/ghost.py"), "exec"), {}))
""",
    )
    assert result["first"] == "RuntimeError", result
    assert result["ghost"] in _CLOSED, result
    assert result["ran"] == [], result
    assert result["reached"] == [], result


def test_failed_hook_refuses_zip_litellm_on_a_relative_sys_path_entry() -> None:
    # A zip on a relative ``sys.path`` entry serves LiteLLM code under another
    # module name; its code filename is relative and names no file on disk.
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
import zipfile
with zipfile.ZipFile(ROOT / "app.zip", "w") as z:
    z.writestr("litellm/__init__.py", "")
    z.writestr("litellm/mod.py", MARK)
os.chdir(ROOT)
sys.path.insert(0, "app.zip")
""",
        """
import zipimport
def go():
    sp = zipimport.zipimporter("app.zip/litellm/").find_spec("mod")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
res["zip"] = t(go)
""",
    )
    assert result["first"] == "RuntimeError", result
    assert result["zip"] in _CLOSED, result
    assert result["ran"] == [], result
    assert result["reached"] == [], result


def test_failed_hook_label_filename_is_not_resolved_against_the_cwd() -> None:
    # ``<string>`` names no file; with the cwd inside LiteLLM's directory it
    # must not be resolved to a path under it.
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
mk("FIRST/litellm/__init__.py", "")
sys.path.insert(0, str(ROOT / "FIRST"))
""",
        """
os.chdir(ROOT / "FIRST/litellm")
res["label"] = t(lambda: exec(compile("1", "<string>", "exec"), {}))
""",
    )
    assert result["first"] == "RuntimeError", result
    assert result["label"] == "RETURNED", result
    assert result["reached"] == [], result


def test_failed_hook_loader_named_litellm_does_not_vouch_for_other_files() -> None:
    # A frame that looks like a loader with a ``module`` named ``litellm`` only
    # counts when that module's file is the code's file: a proven nested
    # ``litellm`` subpackage (not LiteLLM) keeps importing.
    pytest.importorskip("litellm")
    result = _run_with_fake_toplevel(
        """
mk("FIRST/litellm/__init__.py", "")
mk("FIRST/host/__init__.py", "")
mk("FIRST/host/litellm/__init__.py", "")
sys.path.insert(0, str(ROOT / "FIRST"))
""",
        """
import host
def _exec(module):
    p = str(ROOT / "FIRST/host/litellm/__init__.py")
    exec(compile(open(p).read(), p, "exec"), {})
res["named_frame"] = t(lambda: _exec(types.ModuleType("litellm")))
""",
    )
    assert result["first"] == "RuntimeError", result
    assert result["named_frame"] == "RETURNED", result
    assert result["reached"] == [], result


def test_install_skips_a_non_module_stand_in_even_after_a_failure() -> None:
    """A stand-in under the name has nothing to guard, sticky failure or not."""
    result = _run(
        _ENV_STUB
        + """
import types
import traigent
from traigent.utils import mock_transport_guard as g
g._litellm_guard_failed = True
sys.modules["litellm"] = types.SimpleNamespace()
try:
    g.install_litellm_mock_guards()
    out = "NO_RAISE"
except BaseException as exc:
    out = type(exc).__name__
print(json.dumps({"out": out, "reached": REACHED}))
"""
    )
    assert result["out"] == "NO_RAISE", result
    assert result["reached"] == [], result


def test_import_traigent_does_not_import_dotenv_without_an_env_file() -> None:
    """With no ``.env`` file there is nothing to read, so dotenv stays unimported."""
    if (Path(_REPO_ROOT) / ".env").is_file():
        pytest.skip("a package-adjacent .env exists")
    proc = _fresh_import("import sys, traigent\nassert 'dotenv' not in sys.modules\n")
    assert proc.returncode == 0, proc.stderr


_FAILED_INSTALL_MESSAGE_PROBE = (
    _ENV_STUB
    + """
import traigent
import traigent.utils.litellm_interceptor as li
def failing(outcomes):
    outcomes["litellm"] = "failed"
li.patch_litellm_for_metadata_capture = failing
msgs = []
for _ in range(2):
    try:
        import litellm
    except BaseException as exc:
        msgs.append(str(exc))
print(json.dumps({"msgs": msgs}))
"""
)


def test_failed_install_message_names_first_failure_type_and_remedy() -> None:
    msgs = _run(_FAILED_INSTALL_MESSAGE_PROBE)["msgs"]
    assert len(msgs) == 2, msgs
    for msg in msgs:  # type: ignore[union-attr]
        assert msg.startswith(  # the prefix existing callers match is kept
            "TRAIGENT_MOCK_LLM is on but the LiteLLM mock guards could not be installed"
        ), msg
        assert "first failure: RuntimeError" in msg, msg
        assert "disable_mock_mode()" in msg, msg
        assert "restart" in msg, msg


def test_dotenv_flag_found_from_subdirectory_up_to_project_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``.env`` walk reaches the marker directory from a nested cwd."""
    import traigent

    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'probe'\n")
    (tmp_path / ".env").write_text("TRAIGENT_MOCK_LLM=true\n")
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    monkeypatch.delenv("TRAIGENT_MOCK_LLM", raising=False)
    monkeypatch.delenv("TRAIGENT_SKIP_DOTENV", raising=False)
    assert traigent._dotenv_enables_mock_llm() is True
