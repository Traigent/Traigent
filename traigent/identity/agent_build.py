"""The agent build manifest (``AgentBuildManifestV1``) and its ``build_digest``.

Spec: TraigentSchema ``docs/identity/content-identity-v1.md`` section 8 and
``schemas/agents/agent_version_manifest_v1_schema.json``. The agent VERSION is
the digest of a manifest committing to the whole behaviour-affecting surface:

``runtime``
    Always: ``{"language": "python", "language_version", "sdk_version"}``.
``code_revision`` / ``source_digest``
    The git commit (plus ``dirty``) of the repository holding the agent's
    source, and the fp2 ``afp2`` digest of the callable plus bound state.
    **A dirty tree needs a source digest**: when the working tree differs from
    the commit and ``afp2`` cannot be computed (unreadable source, bound state
    that is not canonically serializable), NO manifest is produced -- two
    different uncommitted trees on one commit would otherwise share a digest.
``asset_digests``
    ``helper_modules`` -- the SDK ENUMERATES these itself: every module loaded
    in this process whose source file lives inside the agent's project
    (third-party packages under site-/dist-packages and virtualenvs, and the
    Traigent SDK itself, are excluded; ``dependency_lock_digest`` and
    ``runtime`` cover those). ``prompts`` and ``tool_definitions`` cannot be
    discovered in general, so they come only from an explicit declaration
    (:func:`declare_agent_assets`).
``applied_config_digest``
    fp2 digest of the trial's configuration (``{}`` for none).
``coverage``
    ``complete`` ONLY when the SDK actually covered every category: the code is
    pinned (clean commit, or a source digest), helper enumeration found every
    project file and could name and read it, no dirty file lies outside the
    enumerated helpers, and prompts AND tool definitions were declared
    (``{}`` is a valid declaration of "none"). Anything else is ``partial``,
    with the content-free reasons kept locally in :attr:`AgentBuildBase.gaps`.
    ``complete`` remains a producer declaration (spec section 15.11): it says
    the SDK looked everywhere it knows to look, not that nothing else exists.

Every manifest field is a digest, a revision, a version string or a
project-relative file name -- never file contents, prompts or configuration
values.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import importlib.machinery
import importlib.util
import inspect
import os
import platform
import re
import site
import subprocess  # nosec B404 - fixed argv, no shell, see _git
import sys
import sysconfig
import textwrap
import threading
import types
import zipfile
import zipimport
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from traigent._import_time import IMPORTED_AT
from traigent.identity.content_identity import (
    ContentIdentityError,
    compute_agent_build_digest,
)
from traigent.utils import fp2
from traigent.utils.bounded_read import ReadBudget
from traigent.utils.logging import get_logger
from traigent.utils.static_read import is_class, is_routine, static_attr, static_target

_SHA256_PREFIX = "sha256:"

logger = get_logger(__name__)

__all__ = [
    "callable_layers",
    "AgentBuildBase",
    "AgentSourceSurvey",
    "GitOutputTooLarge",
    "ProjectScans",
    "agent_bound_state",
    "git_output",
    "git_output_bounded",
    "survey_agent_sources",
    "afp2_source_digest",
    "candidate_agent_version",
    "changed_since_import",
    "collect_agent_build_base",
    "declare_agent_assets",
    "declared_asset_content",
    "declared_helper_digests",
    "dependency_lock_file",
    "installed_package_modules",
    "is_bytecode_cache",
    "innermost_callable",
    "loaded_module_digest",
    "read_budget",
    "file_digest",
    "loaded_outside_files",
]

_AGENT_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")
_ASSET_NAME_RE = re.compile(r"[A-Za-z0-9_.:/-]{1,128}")
_SHA256_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_MAX_ASSETS_PER_CATEGORY = 256
#: The most read from one file, to digest it. It is the snapshot's part limit: a
#: larger file could not be stored either.
MAX_FILE_READ_BYTES = 256 * 1024 * 1024
#: The most read from the files of one digest. Every digest has a budget of its
#: own, and source read through ``inspect`` is not counted. It is the default
#: total limit of a checkout.
MAX_BUILD_READ_BYTES = 512 * 1024 * 1024
_DECLARED_ASSETS_ATTR = "__traigent_agent_assets__"
_DECLARED_CONTENT_ATTR = "__traigent_agent_asset_content__"
_CONTENT_CATEGORIES = ("prompts", "tool_definitions")
_LOCK_FILES = ("uv.lock", "poetry.lock", "Pipfile.lock", "pdm.lock")
_EXCLUDED_PATH_PARTS = frozenset(
    {"site-packages", "dist-packages", ".venv", "venv", ".tox", "node_modules"}
)
_GIT_TIMEOUT_SECONDS = 10.0
_SDK_ROOT = Path(__file__).resolve().parents[1]  # the installed ``traigent`` package


# --------------------------------------------------------------------------
# Declared assets
# --------------------------------------------------------------------------


class _DeclaredContent:
    """Declared asset content, held in memory for local snapshot capture only.

    ``repr`` shows nothing, and no wire payload or log reads this holder.
    """

    __slots__ = ("categories",)

    def __init__(self, categories: dict[str, dict[str, Any]]) -> None:
        self.categories = categories

    def __repr__(self) -> str:
        return "<declared agent asset content>"


def _asset_digest(value: Any) -> str:
    """Digest one declared asset, locally."""
    if isinstance(value, str) and _SHA256_DIGEST_RE.fullmatch(value):
        return value
    if isinstance(value, str):
        return _SHA256_PREFIX + hashlib.sha256(value.encode("utf-8")).hexdigest()
    if isinstance(value, (bytes, bytearray)):
        return _SHA256_PREFIX + hashlib.sha256(bytes(value)).hexdigest()
    try:
        # Structured tool / retriever specifications: the fp2 digest of the
        # JSON value, so key order never changes the version.
        return str(fp2.digest(value))
    except fp2.Fp2UnsupportedValue as error:
        raise ContentIdentityError(
            "declared asset must be text, bytes, a sha256:<hex> digest or a "
            "JSON-serializable specification"
        ) from error


def _declared_category(assets: Mapping[str, Any] | None) -> dict[str, str] | None:
    if assets is None:
        return None
    if not isinstance(assets, Mapping):
        raise ContentIdentityError("declared assets must be a mapping of name -> asset")
    if len(assets) > _MAX_ASSETS_PER_CATEGORY:
        raise ContentIdentityError(
            f"at most {_MAX_ASSETS_PER_CATEGORY} assets per category may be declared"
        )
    digests: dict[str, str] = {}
    for name, value in assets.items():
        if not isinstance(name, str) or not _ASSET_NAME_RE.fullmatch(name):
            raise ContentIdentityError(
                "asset names must fully match [A-Za-z0-9_.:/-]{1,128}"
            )
        digests[name] = _asset_digest(value)
    return digests


def declare_agent_assets(
    func: Callable[..., Any] | None = None,
    *,
    prompts: Mapping[str, Any] | None = None,
    tool_definitions: Mapping[str, Any] | None = None,
    helper_modules: Mapping[str, Any] | None = None,
    coverage: str | None = None,
) -> Any:
    """Declare the assets an agent's behaviour depends on, and claim coverage.

    Usable as a decorator (``@declare_agent_assets(prompts=..., ...)``) or as a
    call (``declare_agent_assets(fn, prompts=...)``). Each value is the asset's
    text or bytes, a JSON-serializable specification (tool / function-calling /
    retriever schemas), or an already computed ``sha256:<hex>`` digest. Only
    digests are ever sent. The declared ``prompts`` and ``tool_definitions``
    content is also referenced in memory on the function, so that an execution
    snapshot (``ExecutionOptions.snapshot_store``) can store it in your own
    storage; it never reaches Traigent, a log or a ``repr``. A value declared as
    a digest only cannot be stored in a snapshot.

    Pass ``{}`` to declare that a category is empty. A category left
    undeclared keeps the agent's manifest at ``coverage: "partial"`` -- the SDK
    cannot discover prompts or tools on its own, and never assumes "none".
    ``helper_modules`` (project source files the agent imports, keyed by a
    stable name such as the project-relative path) overrides the SDK's own
    enumeration of loaded project modules, which can never prove it saw every
    helper (a module may load later, live outside the project, or not be a
    ``.py`` file).

    ``coverage="complete"`` is the caller's claim that the declaration covers
    every behaviour-affecting input. It is honoured only when all three
    categories are declared and the code is pinned; otherwise the manifest is
    ``partial`` (same rule as the JS SDK).
    """
    if coverage not in (None, "complete", "partial"):
        raise ContentIdentityError("coverage must be 'complete' or 'partial'")
    declared: dict[str, Any] = {
        "prompts": _declared_category(prompts),
        "tool_definitions": _declared_category(tool_definitions),
        "helper_modules": _declared_category(helper_modules),
        "coverage": coverage,
    }

    content = {
        category: dict(assets)
        for category, assets in zip(
            _CONTENT_CATEGORIES, (prompts, tool_definitions), strict=True
        )
        if assets is not None
    }

    def apply(target: Callable[..., Any]) -> Callable[..., Any]:
        existing = getattr(target, _DECLARED_ASSETS_ATTR, None) or {}
        merged = dict(existing)
        merged.update({k: v for k, v in declared.items() if v is not None})
        setattr(target, _DECLARED_ASSETS_ATTR, merged)
        held = getattr(target, _DECLARED_CONTENT_ATTR, None)
        previous = held.categories if isinstance(held, _DeclaredContent) else {}
        setattr(
            target, _DECLARED_CONTENT_ATTR, _DeclaredContent({**previous, **content})
        )
        return target

    if func is None:
        return apply
    return apply(func)


def _merge_layer(found: dict[str, Any], declared: dict[Any, Any]) -> None:
    """Add one layer's declarations to ``found``; categories already found win."""
    for category, digests in declared.items():
        if category in found:
            continue
        if isinstance(digests, dict):
            found[category] = dict(digests)
        elif category == "coverage" and isinstance(digests, str):
            found[category] = digests


def _declared_assets_of(func: Any) -> dict[str, dict[str, str]]:
    """Merge declarations found on ``func`` and every layer it wraps."""
    found: dict[str, dict[str, str]] = {}
    for layer in _unwrap_chain(func):
        declared = static_attr(layer, _DECLARED_ASSETS_ATTR)
        if isinstance(declared, dict):
            _merge_layer(found, declared)
    return found


def declared_helper_digests(func: Any) -> dict[str, str]:
    """Declared ``helper_modules``, name -> digest (only digests are held)."""
    return dict(_declared_assets_of(func).get("helper_modules", {}))


def _as_text(value: Any) -> Any:
    """UTF-8 bytes as text (same digest); anything else unchanged."""
    if isinstance(value, (bytes, bytearray)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return value
    return value


def declared_asset_content(func: Any) -> dict[str, dict[str, Any]]:
    """Declared ``prompts`` / ``tool_definitions`` content, for local capture only."""
    found: dict[str, dict[str, Any]] = {}
    for layer in _unwrap_chain(func):
        held = static_attr(layer, _DECLARED_CONTENT_ATTR)
        if type(held) is _DeclaredContent:
            for category, assets in held.categories.items():
                found.setdefault(
                    category, {name: _as_text(v) for name, v in assets.items()}
                )
    return found


# --------------------------------------------------------------------------
# afp2 (fp2 agent fingerprint)
# --------------------------------------------------------------------------


def _unwrap_chain(func: Any) -> list[Any]:
    chain: list[Any] = []
    seen: set[int] = set()
    current = func
    while current is not None and id(current) not in seen and len(chain) < 32:
        seen.add(id(current))
        chain.append(current)
        nxt = static_attr(current, "__wrapped__")
        if nxt is None:
            # OptimizedFunction keeps the user callable on ``.func``.
            candidate = static_attr(current, "func")
            if callable(candidate) and not issubclass(type(current), functools.partial):
                nxt = candidate
        current = nxt
    return chain


def callable_layers(func: Any) -> list[Any]:
    """``func`` and what it wraps, outermost first; no user code is run."""
    return _unwrap_chain(func)


def _innermost(func: Any) -> Any:
    return _unwrap_chain(func)[-1]


def innermost_callable(func: Any) -> Any:
    """The user-authored callable under any decorator / OptimizedFunction layers."""
    return _innermost(func)


def normalize_source(
    source: str, *, first_line: tuple[str, ...] = ("def ", "async def ")
) -> str | None:
    """fp2 source normalization: drop decorator lines, ``\\n`` endings, dedent, rstrip."""
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for index, line in enumerate(lines):
        if line.lstrip().startswith(first_line):
            return textwrap.dedent("\n".join(lines[index:])).rstrip()
    return None  # a lambda or other def-less source: not digestible


def _source_without_decorators(target: Any) -> str | None:
    try:
        source = inspect.getsource(static_target(target))
    except (OSError, TypeError):
        return None
    return normalize_source(source)


def _plain_function(target: Any) -> Any:
    """A bound method's function (its ``__func__``); anything else unchanged."""
    return static_attr(target, "__func__", target)


def _source_file(target: Any) -> str | None:
    """The file of a function or class; ``inspect`` would run another object's code."""
    function = _plain_function(target)
    if not (is_routine(function) or is_class(function)):
        return None
    try:
        return inspect.getsourcefile(function)
    except TypeError:
        return None


def _closure_cells(function: Any, closure: Any) -> dict[str, Any] | None:
    """``name -> value`` for ``function``'s closure; ``None`` if unobservable."""
    code = static_attr(function, "__code__")
    if code is None:
        return None
    cells: dict[str, Any] = {}
    for name, cell in zip(code.co_freevars, closure, strict=False):
        try:
            cells[name] = cell.cell_contents
        except ValueError:  # an empty cell: state we cannot observe
            return None
    return cells


def _instance_attributes(target: Any) -> Any:
    """A bound method's raw instance ``__dict__`` (``{}`` if none); ``None`` if unobservable."""
    instance = static_attr(target, "__self__")
    if instance is None or issubclass(type(instance), types.ModuleType):
        return {}
    attributes = static_attr(instance, "__dict__")
    # A ``__dict__`` written in Python would have to be run to be read.
    if attributes is not None and type(attributes) not in (
        dict,
        types.MappingProxyType,
    ):
        return None
    if attributes is not None and _DECLARED_CONTENT_ATTR in attributes:
        attributes = dict(attributes)
        del attributes[_DECLARED_CONTENT_ATTR]
    return attributes


def _bound_state(
    partial: functools.partial[Any] | None, target: Any
) -> dict[str, Any] | None:
    """fp2 ``bound``; ``None`` when bound state exists but cannot be observed.

    ``partial`` contributes its arguments, ``target``'s function its closure
    cells, and a bound method's ``__self__`` its instance attributes.
    """
    bound: dict[str, Any] = {}
    if partial is not None:
        args = static_attr(partial, "args")
        keywords = static_attr(partial, "keywords")
        if args:
            bound["partial_args"] = list(args)
        if keywords:
            bound["partial_kwargs"] = dict(keywords)
    function = _plain_function(target)
    closure = static_attr(function, "__closure__")
    if closure:
        cells = _closure_cells(function, closure)
        if cells is None:
            return None
        bound["closure"] = cells
    attributes = _instance_attributes(target)
    if attributes is None:
        return None
    if attributes:
        bound["instance"] = dict(attributes)
    return bound


def afp2_source_digest(func: Callable[..., Any]) -> str | None:
    """The fp2 ``afp2`` digest of ``func``'s callable plus bound state.

    ``None`` means *unknown* (source unreadable, not a ``def``, or bound state
    that cannot be observed or canonically serialized) -- never a digest that
    silently skipped something.
    """
    partial: Any = func if issubclass(type(func), functools.partial) else None
    target = _innermost(static_attr(partial, "func") if partial is not None else func)
    source = _source_without_decorators(_plain_function(target))
    if source is None:
        return None
    bound = _bound_state(partial, target)
    if bound is None:
        return None
    manifest: dict[str, Any] = {"kind": "afp2", "runtime": "python", "source": source}
    if bound:
        manifest["bound"] = bound
    try:
        return str(fp2.digest(manifest))
    except fp2.Fp2UnsupportedValue:
        return None


# --------------------------------------------------------------------------
# Code revision and helper enumeration
# --------------------------------------------------------------------------


def _git(cwd: Path, *args: str, binary: bool = False) -> Any:
    """Run one fixed-argv git command; ``None`` on any failure.

    Text (``str``) by default; ``binary=True`` returns the raw ``bytes`` (used
    for patches, which need not be valid text).
    """
    try:
        completed = subprocess.run(  # nosec B603 B607 - fixed argv, no shell
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=not binary,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def git_output(cwd: Path, *args: str, binary: bool = False) -> Any:
    """Public wrapper over the module's single fixed-argv git runner."""
    return _git(cwd, *args, binary=binary)


class GitOutputTooLarge(Exception):
    """A git command produced more than the allowed number of output bytes."""


def git_output_bounded(cwd: Path, *args: str, max_bytes: int) -> bytes | None:
    """Raw git stdout, read as a stream and never past ``max_bytes``.

    Raises :class:`GitOutputTooLarge` as soon as more than ``max_bytes`` have
    been read: git is killed there, so memory stays bounded by the cap even
    when the output is enormous. ``None`` on any other failure.
    """
    try:
        process = subprocess.Popen(
            ["git", "-C", str(cwd), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    timer = threading.Timer(_GIT_TIMEOUT_SECONDS, process.kill)
    timer.start()
    chunks: list[bytes] = []
    total = 0
    overflow = False
    try:
        stream = process.stdout
        while stream is not None:
            chunk = stream.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                overflow = True
                break
            chunks.append(chunk)
    finally:
        timer.cancel()
        if overflow or process.poll() is None:
            process.kill()
        if process.stdout is not None:
            process.stdout.close()
        process.wait()
    if overflow:
        raise GitOutputTooLarge
    if process.returncode != 0:
        return None
    return b"".join(chunks)


def _git_state(start: Path) -> tuple[Path, str, set[str]] | None:
    """``(toplevel, commit, dirty relative paths)`` or ``None`` outside git."""
    toplevel = _git(start, "rev-parse", "--show-toplevel")
    commit = _git(start, "rev-parse", "HEAD")
    status = _git(start, "status", "--porcelain=v1", "-z", "--untracked-files=normal")
    if toplevel is None or commit is None or status is None:
        return None
    commit = commit.strip()
    if not _COMMIT_RE.fullmatch(commit):
        return None
    dirty: set[str] = set()
    entries = status.split("\0")
    index = 0
    while index < len(entries):
        entry = entries[index]
        index += 1
        if len(entry) < 4:
            continue
        code, path = entry[:2], entry[3:]
        paths = [path]
        if code[0] in "RC":  # rename/copy: the next field is the source path
            if index < len(entries) and entries[index]:
                paths.append(entries[index])
            index += 1
        dirty.update(p for p in paths if not is_bytecode_cache(p))
    return Path(toplevel.strip()).resolve(), commit, dirty


def is_bytecode_cache(relative_path: str) -> bool:
    """Interpreter bytecode caches are derived from sources, never behaviour inputs.

    Importing the agent writes ``__pycache__/`` next to its modules; in a
    repository that does not ignore it, counting it as a change would mark
    every clean checkout dirty the moment the agent runs.
    """
    path = relative_path.rstrip("/")
    return "__pycache__" in path.split("/") or path.endswith((".pyc", ".pyo"))


def _relative_text(path: str, root: str) -> str | None:
    """``path`` below ``root`` (both resolved), else ``None``; raises nothing."""
    prefix = root if root.endswith(os.sep) else root + os.sep
    # normcase: Windows compares paths without regard to case, as pathlib does.
    if not os.path.normcase(path).startswith(os.path.normcase(prefix)):
        return None
    return path[len(prefix) :]


def _with_real_paths(paths: set[str]) -> tuple[str, ...]:
    return tuple(paths | {os.path.realpath(path) for path in paths})


def _install_locations() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(installed-package folders, interpreter prefixes)`` of this process."""
    paths = sysconfig.get_paths()
    folders = [paths.get("purelib"), paths.get("platlib")]
    folders += getattr(site, "getsitepackages", list)()
    folders.append(getattr(site, "getusersitepackages", str)())
    # On Windows ``getsitepackages`` also names the prefix itself.
    sites = {
        folder
        for folder in folders
        if folder and os.path.basename(folder) in ("site-packages", "dist-packages")
    }
    prefixes = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    return _with_real_paths(sites), _with_real_paths(prefixes)


def _has_excluded_part(relative: str) -> bool:
    return not _EXCLUDED_PATH_PARTS.isdisjoint(relative.split(os.sep))


def _is_below(path: str, folders: tuple[str, ...]) -> bool:
    return any(_relative_text(path, folder) is not None for folder in folders)


def _is_installed(path: str, locations: tuple[tuple[str, ...], ...]) -> bool:
    """Whether ``path`` lies in a real installed-package location.

    A folder that merely has such a name somewhere else does not count.
    """
    sites, prefixes = locations
    if _is_below(path, sites):
        return True
    return any(
        relative is not None and _has_excluded_part(relative)
        for relative in (_relative_text(path, prefix) for prefix in prefixes)
    )


def _is_sdk(path: str) -> bool:
    sdk = str(_SDK_ROOT)
    return path == sdk or _relative_text(path, sdk) is not None


def _is_excluded_text(path: str) -> bool:
    """:func:`_is_excluded` of a resolved path's text."""
    return _has_excluded_part(path) or _is_sdk(path)


def _is_excluded(path: Path) -> bool:
    return _is_excluded_text(str(path))


def _resolved_file(filename: str, directories: dict[str, str]) -> str:
    """``str(Path(filename).resolve())``, resolving each directory only once.

    ``directories`` lives for one scan: files and links change during a run.
    """
    directory, name = os.path.split(filename)
    # Windows also corrects the case of the file name, so resolve all of it; and a
    # name with a NUL byte must be refused, as ``resolve`` does.
    if os.name != "nt" and "\0" not in name:
        resolved = directories.get(directory)
        if resolved is None:
            resolved = directories[directory] = os.path.realpath(directory)
        path = os.path.join(resolved, name)
        if not os.path.islink(path):
            return path
    return str(Path(filename).resolve())


def _loaded_project_files(project_root: Path) -> dict[str, Path]:
    """``project-relative name -> path`` of every loaded project ``.py`` module."""
    files: dict[str, Path] = {}
    directories: dict[str, str] = {}
    root = str(project_root)
    sites = _install_locations()[0]
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str) or not filename.endswith(".py"):
            continue
        try:
            resolved = _resolved_file(filename, directories)
        # RuntimeError: Python before 3.13 raises it for a link that loops.
        except (OSError, RuntimeError, ValueError):
            continue
        relative = _relative_text(resolved, root)
        # Folder names count below the project root only: a project may live
        # inside a folder that happens to be called ``venv``.
        if (
            relative is None
            or _has_excluded_part(relative)
            or _is_sdk(resolved)
            or _is_below(resolved, sites)
        ):
            continue
        files[relative.replace(os.sep, "/")] = Path(resolved)
    return files


def loaded_outside_files(project_root: Path) -> dict[str, Path]:
    """``module name -> path`` of loaded code that the project scan cannot see.

    Every loaded module with a file (source, bytecode or compiled extension)
    that is not the standard library, in a real installed-package location (the
    interpreter's prefixes and site folders) or the SDK, and is not a source
    file below ``project_root``: editable installs, extra ``sys.path`` entries
    and modules imported from an archive, also one inside the project. The path
    of the latter is inside the archive, so it is not a file. A file in the
    standard-library folder counts as standard library only if the module or the
    file has a standard name.
    Modules with no file (namespace, notebook cells) are not listed.
    """
    paths = sysconfig.get_paths()
    stdlib = {paths[key] for key in ("stdlib", "platstdlib")}
    if os.name == "nt":  # the standard library's extension modules
        stdlib.add(os.path.join(sys.base_exec_prefix, "DLLs"))
    stdlib_folders = _with_real_paths(stdlib)
    # The SDK distribution's other top-level package.
    sdk_other = str(_SDK_ROOT.parent / "traigent_validation")
    suffixes = tuple(importlib.machinery.all_suffixes())
    sources = tuple(importlib.machinery.SOURCE_SUFFIXES)
    directories: dict[str, str] = {}
    root = str(project_root)
    locations = _install_locations()
    found: dict[str, Path] = {}
    for name, module in sys.modules.copy().items():
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str) or not filename.endswith(suffixes):
            continue
        try:
            resolved = _resolved_file(filename, directories)
            # Both names: a distribution may link a stdlib file elsewhere.
            names = (os.path.abspath(filename), resolved)
            archive = None
            if not os.path.isfile(resolved):
                archive = _containing_file(resolved)
                if archive is None:  # a made-up file name, or a file since removed
                    continue
        except (OSError, RuntimeError, ValueError):
            continue
        if any(
            _is_sdk(path)
            or _is_installed(path, locations)
            or _relative_text(path, sdk_other) is not None
            for path in names
        ):
            continue
        folders = stdlib_folders
        if archive is not None and _is_standard_zip(archive):
            folders = (archive,)
        if any(
            _is_standard_file(path, folders)
            or (_is_below(path, folders) and _is_standard_name(name, module))
            for path in names
        ):
            continue
        # The project scan stores the source files below the root.
        if (
            archive is None
            and resolved.endswith(sources)
            and _relative_text(resolved, root) is not None
        ):
            continue
        found[name] = Path(resolved)
    return dict(sorted(found.items()))


def _containing_file(path: str) -> str | None:
    """The file that ``path`` lies inside, as for a module imported from a zip."""
    parent = os.path.dirname(path)
    while parent != os.path.dirname(parent):
        if os.path.isfile(parent):
            return parent
        if os.path.isdir(parent):
            return None
        parent = os.path.dirname(parent)
    return None


def _is_standard_name(name: str, module: Any) -> bool:
    """Whether a module is the standard library's, or the interpreter's own."""
    if name == "__main__":  # ``python -m``: the module's real name
        name = getattr(getattr(module, "__spec__", None), "name", None) or name
    top = name.partition(".")[0]
    return (
        top in sys.stdlib_module_names
        or top.startswith("_sysconfigdata")  # generated when Python was built
        or top == "sitecustomize"  # run at start-up by the distribution
    )


def _is_standard_file(path: str, folders: tuple[str, ...]) -> bool:
    """Whether ``path`` is a standard-library module's file, by its place.

    A package may load one under a name of its own (``zipp`` does).
    """
    for folder in folders:
        relative = _relative_text(path, folder)
        if relative is None:
            continue
        parts = relative.split(os.sep)
        if parts[0] == "lib-dynload":  # the compiled modules
            parts = parts[1:]
        if parts and parts[0].partition(".")[0] in sys.stdlib_module_names:
            return True
    return False


def _is_standard_zip(archive: str) -> bool:
    """Whether ``archive`` is the interpreter's zipped standard library."""
    version = f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    prefixes = _with_real_paths({sys.base_prefix, sys.base_exec_prefix})
    return os.path.basename(archive) == version and _is_below(archive, prefixes)


def read_budget() -> ReadBudget:
    """The read limits for the files of one digest."""
    return ReadBudget(MAX_FILE_READ_BYTES, MAX_BUILD_READ_BYTES)


def loaded_module_digest(
    name: str, path: Path, budget: ReadBudget | None = None
) -> str | None:
    """The digest of a module :func:`loaded_outside_files` listed.

    A module inside a zip file is read with the interpreter's own zip importer.
    No other loader is called, as it is the user's code: ``None`` then. Also
    ``None`` for a module larger than ``budget`` allows.
    """
    budget = budget or read_budget()
    try:
        return file_digest(path, budget)
    except OSError:
        pass
    module = sys.modules.get(name)
    # Stored attributes only: no module ``__getattr__`` or property runs.
    loader = static_attr(module, "__loader__")
    filename = static_attr(module, "__file__")
    if (
        type(loader) is not zipimport.zipimporter
        or type(filename) is not str
        or not filename.endswith(tuple(importlib.machinery.SOURCE_SUFFIXES))
    ):
        return None
    try:
        archive = loader.archive
        member = filename.removeprefix(archive + os.sep).replace(os.sep, "/")
        return _zip_member_digest(archive, member, budget)
    except Exception:  # a damaged archive fails in several ways
        return None


def _zip_member_digest(archive: str, member: str, budget: ReadBudget) -> str | None:
    """The digest of a zip member's decompressed bytes, read in pieces."""
    with zipfile.ZipFile(archive) as opened:
        info = copy.copy(opened.getinfo(member))
        # The only two kinds the interpreter imports from.
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            return None
        # The size the archive declares may be false, and the interpreter does
        # not go by it: read what is really there, up to the limit.
        info.file_size = budget.per_file + 1
        digest = hashlib.sha256()
        with opened.open(info) as handle:
            for chunk in budget.chunks(handle):
                digest.update(chunk)
    return _SHA256_PREFIX + digest.hexdigest()


def installed_package_modules(function: Any) -> dict[str, Path]:
    """``module name -> path`` of the loaded modules of an installed function.

    When ``function`` (a function or class) comes from an installed package,
    that package is the user's code, which neither the project scan nor
    :func:`loaded_outside_files` sees. Empty for any other function. Other
    installed packages are dependencies and are not listed.
    """
    filename = _source_file(function)
    if not filename:
        return {}
    try:
        entry = str(Path(filename).resolve())
    except (OSError, RuntimeError, ValueError):
        return {}
    parts = entry.split(os.sep)
    installed = "site-packages" in parts or "dist-packages" in parts
    if _is_sdk(entry) or not (installed or _is_below(entry, _install_locations()[0])):
        return {}
    folder = Path(entry).parent
    # A module installed on its own is its own package.
    single = folder.name in ("site-packages", "dist-packages")
    nested = (folder / "__init__.py").is_file()
    while nested and (folder.parent / "__init__.py").is_file():
        folder = folder.parent
    directories: dict[str, str] = {}
    found: dict[str, Path] = {}
    for name, module in sys.modules.copy().items():
        loaded = getattr(module, "__file__", None)
        if not isinstance(loaded, str) or not loaded.endswith(".py"):
            continue
        try:
            path = _resolved_file(loaded, directories)
        except (OSError, RuntimeError, ValueError):
            continue
        if single:
            belongs = path == entry
        elif nested:
            belongs = _relative_text(path, str(folder)) is not None
        else:  # a namespace folder: several packages may share what is below it
            belongs = os.path.dirname(path) == str(folder)
        if belongs:
            found[name] = Path(path)
    return dict(sorted(found.items()))


def _bytecode_matches(
    cached: Any, source: str, info: os.stat_result, budget: ReadBudget
) -> bool:
    """Whether the module's bytecode file was made from the source as it is now."""
    if not isinstance(cached, str):
        return False
    try:
        with open(cached, "rb") as handle:
            header = handle.read(16)
        if len(header) != 16 or header[:4] != importlib.util.MAGIC_NUMBER:
            return False
        if int.from_bytes(header[4:8], "little") & 1:  # made from a source hash
            with open(source, "rb") as handle:
                data = b"".join(budget.chunks(handle, info.st_size))
            return header[8:] == importlib.util.source_hash(data)
    except (OSError, ValueError):
        return False
    mtime = int.from_bytes(header[8:12], "little")
    size = int.from_bytes(header[12:], "little")
    return (mtime, size) == (
        int(info.st_mtime) & 0xFFFFFFFF,
        info.st_size & 0xFFFFFFFF,
    )


def changed_since_import(files: set[Path]) -> set[Path]:
    """Those of the loaded ``files`` that may no longer be the code that runs.

    A file counts when it was modified after ``traigent`` was imported and the
    module's bytecode file does not match it. ``files`` are resolved paths.
    """
    directories: dict[str, str] = {}
    changed: set[Path] = set()
    budget = read_budget()
    for module in sys.modules.copy().values():
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str) or not filename.endswith(".py"):
            continue
        try:
            resolved = _resolved_file(filename, directories)
            path = Path(resolved)
            if path not in files:
                continue
            info = os.stat(resolved)
        except (OSError, RuntimeError, ValueError):
            continue
        if info.st_mtime > IMPORTED_AT and not _bytecode_matches(
            getattr(module, "__cached__", None), resolved, info, budget
        ):
            changed.add(path)
    return changed


#: The scans of one capture, by project root, so that it scans each root once.
#: Never kept beyond that capture: modules, files and links change during a run.
ProjectScans = dict[Path, dict[str, Path]]


def _scanned_project_files(
    project_root: Path, scans: ProjectScans | None
) -> dict[str, Path]:
    if scans is None:
        return _loaded_project_files(project_root)
    files = scans.get(project_root)
    if files is None:
        files = scans[project_root] = _loaded_project_files(project_root)
    return files


def file_digest(path: Path, budget: ReadBudget) -> str:
    """The digest of a whole file, read in blocks.

    Raises ``OSError`` for a file that cannot be read or is over ``budget``.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in budget.chunks(handle, os.fstat(handle.fileno()).st_size):
            digest.update(chunk)
    return _SHA256_PREFIX + digest.hexdigest()


def _enumerate_helper_modules(
    project_root: Path,
    scans: ProjectScans | None = None,
    budget: ReadBudget | None = None,
) -> tuple[dict[str, str], set[str], list[str]]:
    """``(name -> digest, enumerated relative paths, gaps)`` for project modules."""
    budget = budget or read_budget()
    files = _scanned_project_files(project_root, scans)
    gaps: list[str] = []
    digests: dict[str, str] = {}
    for name in sorted(files):
        if len(digests) >= _MAX_ASSETS_PER_CATEGORY:
            gaps.append("helper_modules_over_limit")
            break
        if not _ASSET_NAME_RE.fullmatch(name):
            gaps.append("helper_module_name_not_representable")
            continue
        try:
            digests[name] = file_digest(files[name], budget)
        except OSError:
            gaps.append("helper_module_unreadable")
    return digests, set(files), gaps


def dependency_lock_file(project_root: Path) -> Path | None:
    """The project's lockfile, the one the build manifest digests."""
    for name in _LOCK_FILES:
        candidate = project_root / name
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            return None
    return None


def _has_lockfile(project_root: Path) -> bool:
    """Whether anything is under a lockfile's name, readable or not."""
    for name in _LOCK_FILES:
        try:
            os.lstat(project_root / name)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:  # silent-ok: there may be one; the digest says it is not
            return True
        return True
    return False


def _dependency_lock_digest(
    project_root: Path,
    budget: ReadBudget | None = None,
    gaps: list[str] | None = None,
) -> str | None:
    """The digest of the lockfile; a gap when there is one and it has none."""
    candidate = dependency_lock_file(project_root)
    if candidate is not None:
        try:
            return file_digest(candidate, budget or read_budget())
        except OSError:  # silent-ok: said as a gap below
            pass
    if gaps is not None and _has_lockfile(project_root):
        gaps.append("dependency_lock_unreadable")
    return None


def project_relative_name(path: Path) -> str | None:
    """A representable asset name for a project file: relative to its git top level
    (else its directory), ``None`` when the name cannot be represented."""
    state = _git(path.parent, "rev-parse", "--show-toplevel")
    root = Path(state.strip()).resolve() if state else path.parent
    try:
        name = path.relative_to(root).as_posix()
    except ValueError:
        return None
    return name if _ASSET_NAME_RE.fullmatch(name) else None


def sdk_version() -> str:
    """The running Traigent SDK version (``"unknown"`` if unreadable)."""
    return _sdk_version()


def _sdk_version() -> str:
    try:
        from traigent._version import get_version

        return str(get_version())[:64] or "unknown"
    except Exception:  # noqa: BLE001 - the version string must never break a run
        return "unknown"


# --------------------------------------------------------------------------
# The manifest
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentBuildBase:
    """Every manifest field except ``applied_config_digest`` (which is per trial).

    ``gaps`` lists content-free reasons for ``coverage == "partial"``. It is
    kept locally and is not part of the manifest or its digest.
    """

    agent_id: str
    runtime: dict[str, str]
    asset_digests: dict[str, dict[str, str]]
    coverage: str
    code_revision: dict[str, Any] | None = None
    source_digest: str | None = None
    dependency_lock_digest: str | None = None
    gaps: tuple[str, ...] = field(default=())

    def manifest(self, applied_config_digest: str) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "manifest_version": 1,
            "agent_id": self.agent_id,
            "runtime": dict(self.runtime),
            "asset_digests": {k: dict(v) for k, v in self.asset_digests.items()},
            "applied_config_digest": applied_config_digest,
            "coverage": self.coverage,
        }
        if self.code_revision is not None:
            manifest["code_revision"] = dict(self.code_revision)
        if self.source_digest is not None:
            manifest["source_digest"] = self.source_digest
        if self.dependency_lock_digest is not None:
            manifest["dependency_lock_digest"] = self.dependency_lock_digest
        return manifest


def _code_revision_of(
    source_file: str | None, gaps: list[str]
) -> tuple[dict[str, Any] | None, set[str], Path | None]:
    """``(code_revision, dirty paths, project root)`` for the entry source file."""
    if not source_file:
        gaps.append("entry_source_file_unknown")
        return None, set(), None
    entry = Path(source_file).resolve()
    state = _git_state(entry.parent)
    if state is None:
        gaps.append("no_code_revision")
        return None, set(), entry.parent
    project_root, commit, dirty_paths = state
    code_revision = {"vcs": "git", "commit": commit, "dirty": bool(dirty_paths)}
    return code_revision, dirty_paths, project_root


def _helper_modules_of(
    declared: Mapping[str, Any],
    project_root: Path | None,
    gaps: list[str],
    scans: ProjectScans | None,
    budget: ReadBudget,
) -> tuple[dict[str, str], set[str]]:
    """``(helper modules, names they cover)``, declared or SDK-enumerated."""
    if "helper_modules" in declared:
        helper_modules = dict(declared["helper_modules"])
        return helper_modules, set(helper_modules)
    if project_root is None:
        gaps.append("helper_modules_not_declared")
        return {}, set()
    # The SDK's own enumeration sees only modules already loaded from
    # inside the project, as .py files; it cannot prove it saw every
    # helper, so it never supports a complete claim (M2 review).
    helper_modules, covered, helper_gaps = _enumerate_helper_modules(
        project_root, scans, budget
    )
    gaps.extend(helper_gaps)
    gaps.append("helper_modules_not_declared")
    return helper_modules, covered


def collect_agent_build_base(
    func: Callable[..., Any],
    *,
    agent_id: str | None,
    scans: ProjectScans | None = None,
) -> AgentBuildBase | None:
    """Collect the run-constant part of ``func``'s build manifest.

    Returns ``None`` -- no build version is claimed -- when there is no
    representable ``agent_id`` (the declared ``agent_key``; the Backend's
    project-owned agent id replaces it in milestone M3), or when neither a
    commit nor a source digest pins the code, or when the tree is dirty and no
    source digest exists.
    """
    if not isinstance(agent_id, str) or not _AGENT_ID_RE.fullmatch(agent_id):
        logger.debug("Agent build manifest skipped: no representable agent_id")
        return None
    gaps: list[str] = []
    runtime = {
        "language": "python",
        "language_version": platform.python_version()[:64],
        "sdk_version": _sdk_version(),
    }
    target = _innermost(func)
    source_file = _source_file(target)
    source_digest = afp2_source_digest(func)
    if source_digest is None:
        gaps.append("source_digest_unknown")

    code_revision, dirty_paths, project_root = _code_revision_of(source_file, gaps)

    if code_revision is None and source_digest is None:
        logger.debug(
            "Agent build manifest skipped: code is neither committed nor digestible"
        )
        return None
    if code_revision is not None and code_revision["dirty"] and source_digest is None:
        logger.warning(
            "Agent build version withheld: the working tree has uncommitted "
            "changes and the agent's source digest could not be computed, so "
            "the commit alone does not identify what ran."
        )
        return None

    declared = _declared_assets_of(func)
    budget = read_budget()
    helper_modules, covered = _helper_modules_of(
        declared, project_root, gaps, scans, budget
    )
    if dirty_paths - covered:
        gaps.append("dirty_files_outside_manifest")

    for category in ("prompts", "tool_definitions"):
        if category not in declared:
            gaps.append(f"{category}_not_declared")
    if declared.get("coverage") != "complete":
        gaps.append("coverage_not_declared_complete")

    dependency_lock = (
        _dependency_lock_digest(project_root, budget, gaps)
        if project_root is not None
        else None
    )
    return AgentBuildBase(
        agent_id=agent_id,
        runtime=runtime,
        asset_digests={
            "helper_modules": helper_modules,
            "prompts": declared.get("prompts", {}),
            "tool_definitions": declared.get("tool_definitions", {}),
        },
        coverage="partial" if gaps else "complete",
        code_revision=code_revision,
        source_digest=source_digest,
        dependency_lock_digest=dependency_lock,
        gaps=tuple(sorted(set(gaps))),
    )


@dataclass(frozen=True)
class AgentSourceSurvey:
    """Where an agent's source lives, for raw capture (no digests, no content).

    ``helper_files`` maps a project-relative name to the file the SDK's own
    enumeration found (loaded project ``.py`` modules, same rules as the build
    manifest). ``gaps`` are content-free reasons the survey may be incomplete.
    """

    entry_file: Path | None
    project_root: Path | None
    commit: str | None
    dirty: bool
    dirty_paths: frozenset[str]
    helper_files: Mapping[str, Path]
    gaps: tuple[str, ...]


def _select_helper_files(loaded: dict[str, Path], gaps: list[str]) -> dict[str, Path]:
    """Representable project files in name order, up to the per-category limit."""
    helper_files: dict[str, Path] = {}
    for name, path in sorted(loaded.items()):
        if len(helper_files) >= _MAX_ASSETS_PER_CATEGORY:
            gaps.append("helper_modules_over_limit")
            break
        if not _ASSET_NAME_RE.fullmatch(name):
            gaps.append("helper_module_name_not_representable")
            continue
        helper_files[name] = path
    return helper_files


def survey_agent_sources(
    func: Callable[..., Any], *, scans: ProjectScans | None = None
) -> AgentSourceSurvey:
    """Enumerate the agent's project files the way the build manifest does."""
    gaps: list[str] = []
    partial = issubclass(type(func), functools.partial)
    target = _innermost(static_attr(func, "func") if partial else func)
    source_file = _source_file(target)
    code_revision, dirty_paths, project_root = _code_revision_of(source_file, gaps)
    helper_files: dict[str, Path] = {}
    if project_root is not None:
        helper_files = _select_helper_files(
            _scanned_project_files(project_root, scans), gaps
        )
        covered = set(helper_files)
        if dirty_paths - covered:
            gaps.append("dirty_files_outside_manifest")
    return AgentSourceSurvey(
        entry_file=Path(source_file).resolve() if source_file else None,
        project_root=project_root,
        commit=code_revision["commit"] if code_revision else None,
        dirty=bool(code_revision and code_revision["dirty"]),
        dirty_paths=frozenset(dirty_paths),
        helper_files=helper_files,
        gaps=tuple(sorted(set(gaps))),
    )


def agent_bound_state(func: Callable[..., Any]) -> dict[str, Any] | None:
    """The agent's bound state (partial args, closure cells, instance attributes).

    ``None`` when bound state exists but cannot be observed (same rule as the
    ``afp2`` source digest).
    """
    partial: Any = func if issubclass(type(func), functools.partial) else None
    target = _innermost(static_attr(partial, "func") if partial is not None else func)
    return _bound_state(partial, target)


def candidate_agent_version(
    base: AgentBuildBase | None, config: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """``AgentVersionV1`` (``{agent_id, build_digest, manifest}``) for one configuration.

    ``None`` when there is no base or the configuration is not canonically
    serializable (its digest would otherwise have to skip something).
    """
    if base is None:
        return None
    try:
        applied = str(fp2.digest(dict(config or {})))
        manifest = base.manifest(applied)
        build_digest = compute_agent_build_digest(manifest)
    except (TypeError, ValueError):
        return None
    return {
        "agent_id": base.agent_id,
        "build_digest": build_digest,
        "manifest": manifest,
    }
