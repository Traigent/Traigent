"""Imports limited to the standard library and site-packages.

The MCP server runs inside the user's project folder, which is on ``sys.path``
for ``python -c`` and ``python -m``. A project-local ``requests.py`` or
``httpcore.py`` must not run because the server, or a price lookup, imports a
library of that name.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_OWN_PACKAGES = frozenset({"traigent", "traigent_validation"})


class _ProviderImportGuard:
    """``sys.meta_path`` finder active for one thread while provider modules import.

    For the thread that opened the window, a top-level module is found only in
    ``entries`` (standard library and site roots); other threads and submodule
    imports (which resolve through their parent's ``__path__``) are untouched.
    """

    def __init__(self, entries: list[str]) -> None:
        import threading

        self._owner = threading.get_ident()
        self._entries = entries

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        import threading
        from importlib import machinery

        if threading.get_ident() != self._owner or "." in name:
            return None
        if (
            machinery.BuiltinImporter.find_spec(name) is not None
            or machinery.FrozenImporter.find_spec(name) is not None
        ):
            return None  # not on sys.path; the normal finders resolve it
        # Packages shipped beside ``traigent`` come from where it was loaded,
        # which in a source checkout is not a site root.
        entries = (
            [str(Path(__file__).resolve().parents[1])]
            if name in _OWN_PACKAGES
            else self._entries
        )
        spec = machinery.PathFinder.find_spec(name, entries)
        if spec is None:
            # Returning None would let PathFinder search the full sys.path.
            raise ModuleNotFoundError(
                f"No module named {name!r}", name=name
            )  # no-echo-ok: module name only
        return spec


@contextmanager
def site_only_imports() -> Iterator[None]:
    """Resolve this thread's top-level imports from the stdlib and site roots only.

    ``sys.path`` is not modified; other threads import as usual. Do not run user
    code inside the window.
    """
    guard = _ProviderImportGuard(_import_window_entries())
    sys.meta_path.insert(0, guard)
    try:
        yield
    finally:
        for index, finder in enumerate(sys.meta_path):
            if finder is guard:
                del sys.meta_path[index]
                break


def _import_window_entries() -> list[str]:
    """Exact directories provider imports may resolve from: the standard
    library (with ``lib-dynload``, the interpreter zip and, on Windows,
    ``DLLs``) and the site roots."""
    import sysconfig

    paths = sysconfig.get_paths()
    entries: list[Path] = []
    for key in ("stdlib", "platstdlib"):
        value = paths.get(key)
        if value:
            entries += [Path(value), Path(value) / "lib-dynload"]
    zip_name = f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    if os.name == "nt":
        base = Path(sys.base_prefix)
        entries += [base / zip_name, base / "DLLs"]
    elif paths.get("stdlib"):
        entries.append(Path(paths["stdlib"]).parent / zip_name)
    entries += _site_roots()
    return list(dict.fromkeys(str(entry.resolve()) for entry in entries))


def _site_roots() -> list[Path]:
    """Resolved directories of installed packages, in ``sys.path`` order.

    The interpreter's site roots (purelib/platlib, system and user site), plus
    install directories that only ``sys.path`` names (``PYTHONPATH``,
    ``pip install --target``, ``uv run --with``).
    """
    import site
    import sysconfig

    names = [sysconfig.get_paths()[key] for key in ("purelib", "platlib")]
    names.extend(site.getsitepackages())
    if site.ENABLE_USER_SITE:
        names.append(site.getusersitepackages())
    roots = list(dict.fromkeys(Path(name).resolve() for name in names))
    on_path = [Path(name).resolve() for name in sys.path if name]
    ordered = [p for p in on_path if p in roots or _is_outside_install_dir(p)]
    return list(dict.fromkeys(ordered + roots))


def _is_outside_install_dir(path: Path) -> bool:
    """An installed-package directory that is not in the project folder.

    Either named like one, or holding the ``*.dist-info`` metadata an installer
    writes (``pip install --target``). The project folder, and anything under
    it, never qualifies this way.
    """
    try:
        if path.is_relative_to(Path.cwd().resolve()):
            return False
        return path.is_dir() and (
            path.name in ("site-packages", "dist-packages")
            or next(path.glob("*.dist-info"), None) is not None
        )
    except OSError:
        return False
