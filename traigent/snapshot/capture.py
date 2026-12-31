"""Capture an execution snapshot: raw bytes of what an optimization used.

Everything here is local. The snapshot holds the dataset rows, configuration,
agent source, evaluator source and (opt in) the uncommitted git diff, so a
customer can store them in a bucket they own. Nothing in this module talks to a
Traigent endpoint. A part holding a well-known credential format is never kept,
and a part whose name holds one is declared under a neutral name instead.
"""

from __future__ import annotations

import email
import functools
import hashlib
import inspect
import json
import math
import platform
import re
import secrets
import sys
import types
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from traigent.identity.agent_build import (
    GitOutputTooLarge,
    ProjectScans,
    callable_layers,
    candidate_agent_version,
    changed_since_import,
    collect_agent_build_base,
    declared_asset_content,
    declared_helper_digests,
    dependency_lock_file,
    git_output,
    git_output_bounded,
    innermost_callable,
    installed_package_modules,
    is_bytecode_cache,
    loaded_module_digest,
    loaded_outside_files,
    read_budget,
    sdk_version,
    survey_agent_sources,
)
from traigent.security.redaction import (
    contains_well_known_secret,
    holds_named_credential,
)
from traigent.snapshot.manifest import (
    FORMAT,
    MANDATORY_PARTS,
    ExecutionSnapshot,
    PartMediaType,
    UnavailableReason,
    canonical_manifest_bytes,
    digest_of,
    is_valid_digest,
    unsafe_path_reason,
    validate_part_path,
)
from traigent.snapshot.state import callable_state, source_object
from traigent.snapshot.values import decode_value, encode_value
from traigent.utils.artifact_fingerprints import (
    compute_agent_fingerprint,
    compute_config_space_fingerprint,
    compute_dataset_fingerprint,
    compute_evaluator_fingerprint,
    effective_evaluator_code_identity,
    example_input_and_expected,
    materialized_examples,
)
from traigent.utils.bounded_read import loads_stored_json
from traigent.utils.example_id import (
    LOCAL_MARKER_KEY,
    TRIAL_ROW_INDICES_ATTR,
    rows_from_indices,
)
from traigent.utils.static_read import static_attr, static_target

__all__ = ["EvaluatorInputs", "build_execution_snapshot", "serialize_example"]

MAX_DIRTY_DIFF_BYTES = 10 * 1024 * 1024
#: The most committed files that are not stored whose names are recorded.
MAX_LISTED_COMMITTED_FILES = 1000
#: What ``traigent checkout`` leaves for a rerun to commit; no input of a run.
_CHECKOUT_MARKER = "traigent-checkout.json"
#: The member of ``agent/git.json`` that records them.
COMMITTED_NOT_STORED = "committed_files_not_stored"
#: The most one part may hold; a larger one is recorded as ``TOO_LARGE``.
MAX_PART_BYTES = 256 * 1024 * 1024
_ECD_ALGORITHM = "ecd1"
_DECLARED_KINDS = ("prompts", "tool_definitions")
_NAME_CLEAN_RE = re.compile(r"[^A-Za-z0-9_-]")
_MAX_NAME = 64

DATASET_PATH = "dataset/examples.jsonl"
CONFIG_PATH = "config/config.json"
CONFIG_SPACE_PATH = "config/config_space.json"
CALLABLE_PATH = "agent/callable.py"
BOUND_STATE_PATH = "agent/bound_state.json"
GIT_PATH = "agent/git.json"
#: Digests of the declared ``helper_modules``, and of loaded modules outside the
#: project whose bytes are not stored.
UNSTORED_CODE_PATH = "agent/unstored_code.json"
GIT_DIFF_PATH = "agent/git_diff.patch"
EVALUATOR_UNAVAILABLE_PATH = "evaluator/source"
EVALUATOR_SOURCE_PREFIX = "evaluator/source/"
_AGENT_SOURCE_PREFIX = "agent/source/"
_ENVIRONMENT_PREFIX = "environment/"
#: Declared unavailable when the evaluator's helper files could not all be listed.
EVALUATOR_SOURCE_GAP_PATH = "evaluator/source/.incomplete"
RUNTIME_PATH = "environment/runtime.json"
PACKAGES_PATH = "environment/packages.json"
LOCK_PATH = "environment/lock"
#: The project's install metadata, under its project-relative name.
PROJECT_PREFIX = "environment/project/"
#: Declared unavailable, under these neutral names, for each project file left
#: out because uncommitted files are not stored.
OMITTED_UNTRACKED = "omitted-untracked-"
OMITTED_UNCOMMITTED = "omitted-uncommitted-"
_PROJECT_FILES = ("pyproject.toml", "setup.cfg", "setup.py")
_PROJECT_GLOBS = (
    "requirements*.txt",
    "requirements*.in",
    "requirements/*.txt",
    "requirements/*.in",
)
SETTINGS_PATH = "run/settings.json"
TRIALS_PATH = "trials/trials.jsonl"
#: Survey gaps that mean source files are missing from a capture.
SOURCE_GAPS = frozenset(
    {
        "agent_not_provided",
        "callable_source_unavailable",
        "code_changed_since_import",
        "code_outside_snapshot",
        "entry_source_file_unknown",
        "helper_module_name_not_representable",
        "helper_module_unreadable",
        "helper_modules_over_limit",
    }
)


def _asset_path(kind: str) -> str:
    return f"agent/assets/{kind}.json"


@dataclass(frozen=True)
class EvaluatorInputs:
    """The inputs ``effective_evaluator_code_identity`` and fp1 take."""

    custom_evaluator: Callable[..., Any] | None = None
    scoring_function: Callable[..., Any] | None = None
    metric_functions: Mapping[str, Callable[..., Any]] | None = None
    objectives: Iterable[str] | None = None
    external: Any = None


def _json_bytes(value: Any) -> bytes:
    """Strict JSON in the order given: a non-JSON value raises (no ``default=str``)."""
    return json.dumps(
        value,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _surely_over(value: Any, limit: int) -> bool:
    """Whether ``value`` encoded would certainly be over ``limit`` bytes.

    Adds up the lengths of its text and bytes, which no encoding makes shorter,
    and stops at the limit. It looks into plain containers only, so it runs no
    user code.
    """
    total = 0
    seen: set[int] = set()
    pending = [value]
    while pending:
        item = pending.pop()
        kind = type(item)
        if kind is str or kind is bytes:
            total += len(item)
            if total > limit:
                return True
        elif (kind is dict or kind is list or kind is tuple) and id(item) not in seen:
            seen.add(id(item))
            if kind is dict:
                pending.extend(item.keys())
                pending.extend(item.values())
            else:
                pending.extend(item)
    return False


class _TooLarge(OSError):
    """A file larger than :data:`MAX_PART_BYTES`; it is not read."""


def _read_file(path: Path) -> bytes:
    """The bytes of ``path``, refused by size before they are read."""
    if path.stat().st_size > MAX_PART_BYTES:
        raise _TooLarge
    with path.open("rb") as handle:
        data = handle.read(MAX_PART_BYTES + 1)
    if len(data) > MAX_PART_BYTES:  # it grew meanwhile
        raise _TooLarge
    return data


def serialize_example(example: Any) -> dict[str, Any]:
    """One dataset row as a JSON-able dict (``input``, ``expected``, ``id``, ``metadata``).

    ``input`` and ``expected`` are exactly what the dataset fp1 hashes, so
    ``compute_dataset_fingerprint`` of the decoded rows equals the original's.
    """
    input_data, expected = example_input_and_expected(example)
    row: dict[str, Any] = {"input": input_data, "expected": expected}
    if isinstance(example, Mapping):
        identifier = example.get("id")
        metadata = example.get("metadata")
    else:
        identifier = getattr(example, "id", None)
        metadata = getattr(example, "metadata", None)
    if identifier is not None:
        row["id"] = identifier
    if metadata is not None:  # present means kept, even {} / False / 0
        row["metadata"] = metadata
    return row


#: Part paths built from customer names (files, metrics, evaluator functions).
_NAMED_PREFIXES = (
    _AGENT_SOURCE_PREFIX,
    EVALUATOR_SOURCE_PREFIX,
    "evaluator/custom_evaluator/",
    "evaluator/scoring_function/",
    "evaluator/metric/",
    f"{LOCK_PATH}/",
    PROJECT_PREFIX,
)


def _holds_secret(name: str) -> bool:
    return contains_well_known_secret(name.encode("utf-8", "surrogatepass"))


def _part_limit(max_part_bytes: int | None) -> int:
    """The smaller of :data:`MAX_PART_BYTES` and the store's limit, if it has one."""
    if max_part_bytes is None:
        return MAX_PART_BYTES
    return min(MAX_PART_BYTES, max_part_bytes)


class _Parts:
    """Accumulates present and unavailable parts."""

    def __init__(
        self, *, committed_only: bool = False, max_part_bytes: int | None = None
    ) -> None:
        self.committed_only = committed_only
        #: The most one part may hold here.
        self.limit = _part_limit(max_part_bytes)
        #: The loaded-module scans of this capture, one per project root.
        self.scans: ProjectScans = {}
        #: Part path -> the project file stored there whole.
        self.files: dict[str, Path] = {}
        #: Further files whose bytes are stored once, under the same name.
        self.duplicates: set[Path] = set()
        self._omitted: set[tuple[str, Path]] = set()
        self.present: dict[str, tuple[bytes, PartMediaType]] = {}
        self.unavailable: dict[str, UnavailableReason] = {}
        self._redacted = 0
        self._unnamed = 0

    def redact(self, prefix: str) -> None:
        """Declare a part whose name must not be stored, under a neutral name."""
        self._redacted += 1
        path = f"{prefix}redacted-{self._redacted}.py"
        self.unavailable[path] = UnavailableReason.SECRET_DETECTED

    def _replaced_name(self, path: str) -> bool:
        """Whether ``path`` may not name a part; a neutral entry records it then."""
        prefix = next((p for p in _NAMED_PREFIXES if path.startswith(p)), "")
        if _holds_secret(path):
            self.redact(prefix)
        elif unsafe_path_reason(path) is not None:
            # A restore would refuse the whole snapshot for this name.
            self._unnamed += 1
            member = f"{prefix}unrestorable-name-{self._unnamed}"
            self.unavailable[member] = UnavailableReason.SOURCE_UNAVAILABLE
        else:
            validate_part_path(path)
            return False
        return True

    def add(self, path: str, data: bytes, media: PartMediaType) -> None:
        if self._replaced_name(path):
            return
        if len(data) > self.limit:
            self.unavailable[path] = UnavailableReason.TOO_LARGE
            return
        if contains_well_known_secret(data):
            # Never stored, and neither the value nor its position is reported.
            self.unavailable[path] = UnavailableReason.SECRET_DETECTED
            return
        self.present[path] = (bytes(data), media)

    def skip(self, path: str, reason: UnavailableReason) -> None:
        if self._replaced_name(path):
            return
        self.unavailable[path] = reason

    def add_json(self, path: str, value: Any) -> None:
        if _surely_over(value, self.limit):  # before an encoded copy is built
            self.skip(path, UnavailableReason.TOO_LARGE)
            return
        try:
            self.add(path, _json_bytes(value), PartMediaType.JSON)
        except (TypeError, ValueError, RecursionError):
            self.skip(path, UnavailableReason.NOT_SERIALIZABLE)

    def allows(self, prefix: str, source: Path, data: bytes) -> bool:
        """Whether ``data``, read from ``source``, may be stored; else record why."""
        if not self.committed_only:
            return True
        kind = _uncommitted_kind(source, data)
        if kind is None:
            return True
        self.omit(prefix, source, kind)
        return False

    def omit(self, prefix: str, source: Path, kind: str) -> None:
        if (prefix, source) not in self._omitted:
            self._omitted.add((prefix, source))
            path = f"{prefix}{kind}{len(self._omitted)}"
            self.unavailable[path] = UnavailableReason.NOT_REQUESTED

    def add_file(
        self,
        prefix: str,
        member: str,
        source: Path,
        data: bytes,
        media: PartMediaType,
    ) -> bool:
        """Store one whole project file, unless it is left out."""
        if not self.allows(prefix, source, data):
            return False
        self.files[member] = source
        self.add(member, data, media)
        return True

    def unreadable(self, prefix: str, member: str, source: Path) -> None:
        """A file that cannot be read cannot be shown to be committed either."""
        if self.committed_only:
            self.omit(prefix, source, OMITTED_UNCOMMITTED)
        else:
            self.skip(member, UnavailableReason.SOURCE_UNAVAILABLE)

    def add_value(self, path: str, value: Any) -> None:
        """Store ``value`` typed and ordered (see ``traigent.snapshot.values``)."""
        try:
            encoded = encode_value(value)
        except (TypeError, ValueError, RecursionError):
            self.skip(path, UnavailableReason.NOT_SERIALIZABLE)
        else:
            self.add_json(path, encoded)

    def declared(self, path: str) -> bool:
        return path in self.present or path in self.unavailable


def _uncommitted_kind(source: Path, data: bytes) -> str | None:
    """``None`` when ``data`` is what the commit holds, else how it is not.

    Compared byte for byte with no filter. A file git cannot be asked about
    counts as uncommitted.
    """
    top = git_output(source.parent, "rev-parse", "--show-toplevel")
    if not top:
        return OMITTED_UNCOMMITTED
    root = Path(top.strip()).resolve()
    try:
        name = source.resolve().relative_to(root).as_posix()
    except (OSError, ValueError):
        return OMITTED_UNCOMMITTED
    committed = git_output(root, "cat-file", "blob", f"HEAD:{name}", binary=True)
    if committed == data:
        return None
    tracked = git_output(root, "ls-files", "--error-unmatch", f":(literal){name}")
    return OMITTED_UNTRACKED if tracked is None else OMITTED_UNCOMMITTED


def _function_source(parts: _Parts, prefix: str, function: Any) -> tuple[str, bool]:
    """``(source, allowed)``; raises ``OSError``/``TypeError`` without source.

    When only committed code is stored, the text must come from a file that is
    as committed and be found in it.
    """
    source = inspect.getsource(static_target(function))
    if not parts.committed_only:
        return source, True
    target = innermost_callable(function)
    if type(target) is types.MethodType:
        target = static_attr(target, "__func__")
    try:
        path = Path(str(inspect.getsourcefile(target))).resolve()
        data = _read_file(path)
    except (OSError, TypeError):
        parts.omit(prefix, Path("<unknown>"), OMITTED_UNCOMMITTED)
        return "", False
    if not parts.allows(prefix, path, data):
        return "", False
    if source not in data.decode("utf-8", "replace").replace("\r\n", "\n"):
        parts.omit(prefix, path, OMITTED_UNCOMMITTED)
        return "", False
    return source, True


def _faithful(value: Any) -> bool:
    """Whether ``value`` holds only plain data, so reading it runs no user code."""
    try:
        encode_value(value)
    except (TypeError, ValueError, RecursionError):
        return False
    return True


def _capture_dataset(parts: _Parts, dataset: Any) -> tuple[str | None, int | None]:
    """The dataset's fp1 and row count."""
    if dataset is None:
        parts.skip(DATASET_PATH, UnavailableReason.NOT_PROVIDED)
        return None, None
    examples = materialized_examples(dataset)
    if examples is None:
        parts.skip(DATASET_PATH, UnavailableReason.DATASET_NOT_MATERIALIZED)
        return None, None
    original_fp: str | None = None
    try:
        lines: list[bytes] = []
        size = 0
        for example in examples:
            row = serialize_example(example)
            line = b""
            if not (over := _surely_over(row, parts.limit - size)):
                line = _json_bytes(encode_value(row)) + b"\n"
                size += len(line)
            if over or size > parts.limit:
                parts.skip(DATASET_PATH, UnavailableReason.TOO_LARGE)
                return None, len(examples)
            lines.append(line)
        # Only now: fingerprinting other values could run their own code.
        original_fp = compute_dataset_fingerprint(dataset)
        decoded = [decode_value(loads_stored_json(line)) for line in lines]
        if compute_dataset_fingerprint(decoded) != original_fp:
            raise ValueError("dataset does not round-trip")
    except (TypeError, ValueError, AttributeError, RecursionError):
        parts.skip(DATASET_PATH, UnavailableReason.NOT_SERIALIZABLE)
        return original_fp, len(examples)
    parts.add(DATASET_PATH, b"".join(lines), PartMediaType.JSONL)
    return original_fp, len(examples)


def _capture_config(parts: _Parts, config: Any, config_space: Any) -> None:
    for path, value in ((CONFIG_PATH, config), (CONFIG_SPACE_PATH, config_space)):
        if value is None:
            parts.skip(path, UnavailableReason.NOT_PROVIDED)
        elif holds_named_credential(value):
            parts.skip(path, UnavailableReason.SECRET_DETECTED)
        else:
            parts.add_value(path, value)


def _left_out(root: Path, stored: set[Path], *args: str) -> int | None:
    """How many of the files git lists are not stored; ``None`` if git fails."""
    listed = git_output(root, *args, "-z")
    if not isinstance(listed, str):
        return None
    return len(
        [
            name
            for name in listed.split("\0")
            if name and not is_bytecode_cache(name) and root / name not in stored
        ]
    )


def _committed_not_stored(root: Path, stored: set[Path]) -> dict[str, Any] | None:
    """The files of the commit that are not stored; ``None`` if git fails.

    ``count`` is all of them; ``files`` holds ``[path, blob ID]`` of each, up to
    a limit. A name that holds a secret or is not UTF-8 is counted only.
    """
    listed = git_output(root, "ls-tree", "-r", "-z", "--full-tree", "HEAD", binary=True)
    if not isinstance(listed, bytes):
        return None
    count = 0
    files: list[list[str]] = []
    for record in listed.split(b"\0"):
        entry, tab, raw = record.partition(b"\t")
        if not tab:
            continue
        name = raw.decode("utf-8", "surrogateescape")
        if root / name in stored or name == _CHECKOUT_MARKER:
            continue
        count += 1
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(files) < MAX_LISTED_COMMITTED_FILES and not _holds_secret(name):
            files.append([name, entry.split()[2].decode("ascii")])
    return {"count": count, "files": files}


def _capture_git(
    parts: _Parts,
    survey: Any,
    *,
    capture_git_metadata: bool,
    capture_dirty_diff: bool,
) -> None:
    root = survey.project_root
    if not capture_git_metadata:
        parts.skip(GIT_PATH, UnavailableReason.NOT_REQUESTED)
    elif survey.commit is None or root is None:
        parts.skip(GIT_PATH, UnavailableReason.GIT_UNAVAILABLE)
    else:
        stored = {
            path.resolve()
            for member, path in parts.files.items()
            if member in parts.present
        }
        stored |= {path.resolve() for path in parts.duplicates}
        entry = None
        if survey.entry_file is not None and (
            not parts.committed_only or survey.entry_file.resolve() in stored
        ):
            try:
                entry = survey.entry_file.relative_to(root).as_posix()
            except ValueError:
                entry = None
        parts.add_json(
            GIT_PATH,
            {
                "commit": survey.commit,
                "dirty": survey.dirty,
                "entry_path": entry,
                # Changed or untracked files of the project that are not stored.
                "uncommitted_files_excluded": _left_out(
                    root, stored, "diff", "--name-only", "--no-renames", "HEAD"
                ),
                "untracked_files_excluded": _left_out(
                    root, stored, "ls-files", "--others", "--exclude-standard"
                ),
                # Unchanged ones are pinned by the commit and not a gap.
                COMMITTED_NOT_STORED: _committed_not_stored(root, stored),
            },
        )
    if not survey.dirty or root is None:
        return
    if not capture_dirty_diff:
        parts.skip(GIT_DIFF_PATH, UnavailableReason.NOT_REQUESTED)
        return
    try:
        diff = git_output_bounded(
            root,
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--binary",
            "HEAD",
            "--",
            ".",
            max_bytes=MAX_DIRTY_DIFF_BYTES,
        )
    except GitOutputTooLarge:
        parts.skip(GIT_DIFF_PATH, UnavailableReason.TOO_LARGE)
        return
    _store_git_diff(parts, diff)


def _store_git_diff(parts: _Parts, diff: Any) -> None:
    if not isinstance(diff, bytes):
        parts.skip(GIT_DIFF_PATH, UnavailableReason.GIT_UNAVAILABLE)
    else:
        parts.add(GIT_DIFF_PATH, diff, PartMediaType.PATCH)


def _add_helper_files(parts: _Parts, survey: Any) -> list[str]:
    """Store the helper modules the agent uses; the gaps of those left out."""
    gaps: list[str] = []
    for name, helper in survey.helper_files.items():
        member = f"agent/source/{name}"
        try:
            data = _read_file(helper)
        except _TooLarge:
            parts.skip(member, UnavailableReason.TOO_LARGE)
        except OSError:
            parts.unreadable(_AGENT_SOURCE_PREFIX, member, helper)
            gaps.append("helper_module_unreadable")
        else:
            parts.add_file(
                _AGENT_SOURCE_PREFIX, member, helper, data, PartMediaType.PYTHON
            )
    return gaps


def _capture_agent(
    parts: _Parts,
    agent: Callable[..., Any] | None,
    declared_assets: Mapping[str, Any] | None,
) -> tuple[str, tuple[str, ...], Any]:
    """Capture the agent: ``(snapshot coverage, content-free gaps, source survey)``."""
    declared = dict(declared_assets or {})
    if agent is None:
        _capture_missing_agent(parts)
        return "partial", ("agent_not_provided",), None
    for kind, content in declared_asset_content(agent).items():
        declared.setdefault(kind, content)

    gaps: list[str] = []
    _capture_callable(parts, agent, gaps)

    survey = survey_agent_sources(agent, scans=parts.scans)
    gaps.extend(survey.gaps)
    gaps.extend(_add_helper_files(parts, survey))

    _capture_agent_assets(parts, declared, gaps)

    bound = callable_state(agent)
    # Defaults and closure values of code that is left out are its content too.
    left_out = bool(bound) and CALLABLE_PATH not in parts.present
    if bound is None or (parts.committed_only and left_out):
        parts.skip(
            BOUND_STATE_PATH,
            UnavailableReason.BOUND_STATE_UNAVAILABLE
            if bound is None
            else UnavailableReason.NOT_REQUESTED,
        )
        gaps.append("bound_state_unavailable")
    else:
        parts.add_json(BOUND_STATE_PATH, bound)

    stored_all = not [
        path
        for path in parts.unavailable
        if path.startswith("agent/") and path not in (GIT_PATH, GIT_DIFF_PATH)
    ]
    coverage = "complete" if stored_all and not gaps else "partial"
    return coverage, tuple(sorted(set(gaps))), survey


def _file_digest(path: Path) -> str:
    """The digest of ``path``, read in pieces."""
    with path.open("rb") as handle:
        return f"sha256:{hashlib.file_digest(handle, 'sha256').hexdigest()}"


def _agent_function(agent: Callable[..., Any]) -> Any:
    """The function or class that holds the agent's source."""
    partial = issubclass(type(agent), functools.partial)
    target = static_attr(agent, "func") if partial else agent
    return source_object(innermost_callable(target))


def _stored_sources(parts: _Parts, prefixes: tuple[str, ...]) -> set[Path]:
    """The resolved paths of the source files stored under ``prefixes``."""
    stored = {
        path.resolve()
        for member, path in parts.files.items()
        if member in parts.present and member.startswith(prefixes)
    }
    if EVALUATOR_SOURCE_PREFIX in prefixes:
        stored |= {path.resolve() for path in parts.duplicates}
    return stored


def _declared_is_stored(
    name: str,
    digest: str,
    project_root: Path | None,
    stored_digests: set[str],
    stored_paths: set[Path],
) -> bool:
    """Whether a declared helper is stored.

    Only its digest is known, unless its name is a file of the project: then
    that file has to be stored, not merely one with the same bytes.
    """
    if digest not in stored_digests:
        return False
    if project_root is None:
        return True
    try:
        named = project_root / name
        return not named.is_file() or named.resolve() in stored_paths
    except (OSError, ValueError):
        return True


def _defines_interactive_code(captured: Iterable[Any]) -> bool:
    """Whether a ``__main__`` with no file defines code beside ``captured``.

    A notebook, an interactive session or ``python -c``: nothing stores what
    such code defines. Only types and ``__module__`` are looked at, so no user
    code runs.
    """
    main = sys.modules.get("__main__")
    if main is None or isinstance(getattr(main, "__file__", None), str):
        return False
    own: set[int] = set()
    for function in captured:
        for target in (function, _agent_function(function), source_object(function)):
            own.update(map(id, callable_layers(target)))
    for value in list(vars(main).values()):
        for layer in callable_layers(value):
            kind = type(layer)
            if kind is types.FunctionType:
                module = layer.__module__
            elif issubclass(kind, type):
                module = type.__dict__["__module__"].__get__(layer)
            else:
                continue
            if type(module) is str and module == "__main__" and id(layer) not in own:
                return True
    return False


def _capture_unstored_code(
    parts: _Parts,
    agent: Callable[..., Any],
    project_root: Path | None,
    evaluator: EvaluatorInputs | None,
) -> bool:
    """Record code the agent uses that is in no stored file; whether there is any.

    Only digests are kept. Every declared ``helper_modules`` digest is listed,
    stored or not, so that the list changes only when the declaration does; a
    loaded module outside the project is listed only when its file is not
    stored.
    """
    prefixes = (_AGENT_SOURCE_PREFIX, EVALUATOR_SOURCE_PREFIX)
    stored = {
        digest_of(data)
        for path, (data, _) in parts.present.items()
        if path.startswith(prefixes)
    }
    stored_paths = _stored_sources(parts, prefixes)
    declared = dict(sorted(declared_helper_digests(agent).items()))
    unseen = installed_package_modules(_agent_function(agent))
    if project_root is not None:
        unseen.update(loaded_outside_files(project_root))
    modules: dict[str, str | None] = {}
    budget = read_budget()
    for name, path in sorted(unseen.items()):
        if path.resolve() in stored_paths:
            continue
        modules[name] = loaded_module_digest(name, path, budget)
    scorers: list[Any] = []
    if evaluator is not None:
        scorers = [evaluator.custom_evaluator, evaluator.scoring_function]
        scorers += (evaluator.metric_functions or {}).values()
    if _defines_interactive_code([agent, *(f for f in scorers if f is not None)]):
        modules["__main__"] = None
    if not declared and not modules:
        return False
    parts.add_json(UNSTORED_CODE_PATH, {"declared": declared, "modules": modules})
    return bool(modules) or not all(
        _declared_is_stored(name, digest, project_root, stored, stored_paths)
        for name, digest in declared.items()
    )


def _capture_edited_sources(parts: _Parts) -> bool:
    """Mark stored source files that changed after import; whether the agent's did.

    The new text is stored, but the old code may be what ran.
    """
    agent = _stored_sources(parts, (_AGENT_SOURCE_PREFIX,))
    evaluator = _stored_sources(parts, (EVALUATOR_SOURCE_PREFIX,))
    changed = changed_since_import(agent | evaluator)
    if changed & evaluator:
        parts.skip(EVALUATOR_SOURCE_GAP_PATH, UnavailableReason.SOURCE_UNAVAILABLE)
    return bool(changed & agent)


def _capture_missing_agent(parts: _Parts) -> None:
    for path in (CALLABLE_PATH, BOUND_STATE_PATH, GIT_PATH):
        parts.skip(path, UnavailableReason.NOT_PROVIDED)
    for kind in _DECLARED_KINDS:
        parts.skip(_asset_path(kind), UnavailableReason.NOT_PROVIDED)


def _capture_callable(
    parts: _Parts, agent: Callable[..., Any], gaps: list[str]
) -> None:
    partial = issubclass(type(agent), functools.partial)
    target = static_attr(agent, "func") if partial else agent
    try:
        source, allowed = _function_source(
            parts, _AGENT_SOURCE_PREFIX, innermost_callable(target)
        )
    except (OSError, TypeError):
        source, allowed = None, True
    if not allowed:
        parts.skip(CALLABLE_PATH, UnavailableReason.NOT_REQUESTED)
        gaps.append("callable_source_unavailable")
    elif source is None:
        parts.skip(CALLABLE_PATH, UnavailableReason.SOURCE_UNAVAILABLE)
        gaps.append("callable_source_unavailable")
    else:
        parts.add(CALLABLE_PATH, source.encode("utf-8"), PartMediaType.PYTHON)


def _capture_agent_assets(
    parts: _Parts, declared: dict[str, Any], gaps: list[str]
) -> None:
    for kind in _DECLARED_KINDS:
        if kind not in declared:
            parts.skip(_asset_path(kind), UnavailableReason.NOT_PROVIDED)
            gaps.append(f"{kind}_not_provided")
        elif _has_digest_only_asset(declared[kind]):
            parts.skip(_asset_path(kind), UnavailableReason.DIGEST_ONLY)
            gaps.append(f"{kind}_digest_only")
        else:
            parts.add_json(_asset_path(kind), declared[kind])


def _has_digest_only_asset(assets: Any) -> bool:
    return isinstance(assets, Mapping) and any(
        isinstance(value, str) and is_valid_digest(value) for value in assets.values()
    )


def _capture_evaluator_sources(
    parts: _Parts, functions: Iterable[Callable[..., Any]]
) -> None:
    """The project helper files of the evaluator callables."""
    helpers: dict[str, list[Path]] = {}
    incomplete = False
    for function in functions:
        survey = survey_agent_sources(source_object(function), scans=parts.scans)
        for name, helper in survey.helper_files.items():
            found = helpers.setdefault(name, [])
            if helper not in found:
                found.append(helper)
        incomplete = incomplete or bool(SOURCE_GAPS.intersection(survey.gaps))
    for name, paths in sorted(helpers.items()):
        _capture_helper(parts, name, paths)
    if incomplete:
        parts.skip(EVALUATOR_SOURCE_GAP_PATH, UnavailableReason.SOURCE_UNAVAILABLE)


def _capture_helper(parts: _Parts, name: str, paths: list[Path]) -> None:
    """Every content found under one stored name, none overwriting another.

    Evaluators from different projects can hold the same relative file name.
    A further content is stored under ``@root<n>/``, which no file name can be.
    """
    contents: list[bytes] = []
    for helper in paths:
        root = f"@root{len(contents) + 1}/" if contents else ""
        member = f"{EVALUATOR_SOURCE_PREFIX}{root}{name}"
        try:
            data = _read_file(helper)
        except _TooLarge:
            parts.skip(member, UnavailableReason.TOO_LARGE)
            continue
        except OSError:
            parts.unreadable(EVALUATOR_SOURCE_PREFIX, member, helper)
            continue
        if data in contents:
            parts.duplicates.add(helper)
        elif parts.add_file(
            EVALUATOR_SOURCE_PREFIX, member, helper, data, PartMediaType.PYTHON
        ):
            contents.append(data)


def _installed_packages() -> dict[str, str]:
    """Installed distribution name to version; the first on ``sys.path`` wins."""
    found: dict[str, str] = {}
    for distribution in metadata.distributions():
        # Name and version are headers. ``distribution.metadata`` would parse the
        # whole file, long description included, on every read.
        text = (
            distribution.read_text("METADATA")
            or distribution.read_text("PKG-INFO")
            or distribution.read_text("")
            or ""
        )
        if text:
            headers = email.message_from_string(text.partition("\n\n")[0])
            name, version = headers["Name"], headers["Version"]
        else:  # a custom provider with no metadata file
            fields = distribution.metadata
            name = fields["Name"] if fields else None
            version = distribution.version if name else None
        if name:
            found.setdefault(str(name), str(version))
    return dict(sorted(found.items()))


def _project_member(path: Path, project_root: Path, index: int) -> str:
    """The part name of a project file; a number when its own cannot be one."""
    member = PROJECT_PREFIX + path.relative_to(project_root).as_posix()
    try:
        validate_part_path(member)
    except ValueError:
        return f"{PROJECT_PREFIX}unnamed-{index}"
    return member


def _capture_project_metadata(parts: _Parts, project_root: Path) -> None:
    """``pyproject.toml``, ``setup.cfg``, ``setup.py`` and requirements files."""
    found = [project_root / name for name in _PROJECT_FILES]
    for pattern in _PROJECT_GLOBS:
        found.extend(sorted(project_root.glob(pattern)))
    for index, path in enumerate(found):
        data, oversized = None, False
        try:
            if not path.is_file():
                continue
            # A link must not bring a file from outside the project into it.
            if not path.resolve().is_relative_to(project_root.resolve()):
                raise OSError("outside the project")
            data = _read_file(path)
        except _TooLarge:
            oversized = True
        except OSError:
            pass
        member = _project_member(path, project_root, index)
        if oversized:
            parts.skip(member, UnavailableReason.TOO_LARGE)
        elif data is None:
            parts.unreadable(_ENVIRONMENT_PREFIX, member, path)
        else:
            parts.add_file(_ENVIRONMENT_PREFIX, member, path, data, PartMediaType.TEXT)


def _platform_text() -> str:
    """System, release, machine and C library, without starting a program.

    ``platform.platform()`` runs ``uname -p`` on Unix for a value it then drops.
    """
    known = (platform.system(), platform.release(), platform.machine())
    text = "-".join(part for part in known if part)
    libc = "".join(platform.libc_ver())
    return f"{text}-with-{libc}" if libc else text


def _capture_environment(parts: _Parts, project_root: Path | None) -> None:
    parts.add_json(
        RUNTIME_PATH,
        {
            "python_version": platform.python_version(),
            "python_implementation": sys.implementation.name,
            "platform": _platform_text(),
            "sdk_version": sdk_version(),
        },
    )
    parts.add_json(PACKAGES_PATH, _installed_packages())
    if project_root is not None:
        _capture_project_metadata(parts, project_root)
    lock = None if project_root is None else dependency_lock_file(project_root)
    if lock is None:
        parts.skip(LOCK_PATH, UnavailableReason.NO_LOCKFILE)
        return
    try:
        data = _read_file(lock)
    except _TooLarge:
        parts.skip(f"{LOCK_PATH}/{lock.name}", UnavailableReason.TOO_LARGE)
    except OSError:
        parts.skip(LOCK_PATH, UnavailableReason.SOURCE_UNAVAILABLE)
    else:
        member = f"{LOCK_PATH}/{lock.name}"
        if not parts.add_file(
            _ENVIRONMENT_PREFIX, member, lock, data, PartMediaType.TEXT
        ):
            parts.skip(LOCK_PATH, UnavailableReason.NOT_REQUESTED)


def _capture_settings(parts: _Parts, settings: Mapping[str, Any] | None) -> None:
    if settings is None:
        parts.skip(SETTINGS_PATH, UnavailableReason.NOT_PROVIDED)
    else:
        stored = dict(settings)  # check what is stored, whatever Mapping came in
        if holds_named_credential(stored):
            parts.skip(SETTINGS_PATH, UnavailableReason.SECRET_DETECTED)
        else:
            parts.add_json(SETTINGS_PATH, stored)


def _trial_examples(trial: Any, size: int | None) -> list[int] | None:
    """The dataset rows (positions) the trial evaluated; ``None`` when unknown."""
    metadata = getattr(trial, "metadata", None) or {}
    local = metadata.get(LOCAL_MARKER_KEY)
    subset = local.get("subset_indices") if isinstance(local, dict) else None
    results = metadata.get("example_results")
    if isinstance(results, list) and results:
        rows = rows_from_indices(
            getattr(trial, TRIAL_ROW_INDICES_ATTR, None), len(results), subset
        )
        if rows == "full":
            return list(range(len(results)))
        if rows != "unordered":
            return list(rows)
    # Without row provenance, only a trial that attempted every row is known.
    whole = subset
    if whole is None and size is not None:
        whole = range(size)
    attempted = (getattr(trial, "metrics", None) or {}).get("examples_attempted")
    if (
        whole is not None
        and type(attempted) in (int, float)
        and attempted == len(whole)
    ):
        return list(whole)
    return None


def _trial_metrics(trial: Any, neutral: dict[str, str]) -> dict[str, Any]:
    """The trial's scores by name, sorted.

    Only finite ``int``, ``float`` and ``bool`` values are stored; any other
    keeps its name with ``None``, which makes the snapshot partial. ``neutral``
    holds the stand-ins for names that must not be stored.
    """
    metrics = getattr(trial, "metrics", None) or {}
    row: dict[str, Any] = {}
    for name, value in sorted(metrics.items()):
        if _holds_secret(name):
            name = neutral.setdefault(name, f"redacted-{len(neutral) + 1}")
        finite = type(value) in (bool, int) or (
            isinstance(value, float) and math.isfinite(value)
        )
        row[name] = value if finite else None
    return row


def _capture_trials(
    parts: _Parts,
    trials: Iterable[Any] | None,
    *,
    pending: bool,
    selected_trial_id: str | None,
    winner_expected: bool,
    dataset_size: int | None,
) -> None:
    if trials is None:
        # ``NOT_REQUESTED``: the capture before the first trial.
        parts.skip(
            TRIALS_PATH,
            UnavailableReason.NOT_REQUESTED
            if pending
            else UnavailableReason.NOT_PROVIDED,
        )
        return
    neutral: dict[str, str] = {}
    try:
        finished = list(trials)
        known = any(trial.trial_id == selected_trial_id for trial in finished)
        lines: list[bytes] = []
        size = 0
        for trial in finished:
            config = trial.config
            if holds_named_credential(config):
                parts.skip(TRIALS_PATH, UnavailableReason.SECRET_DETECTED)
                return
            row = {
                "trial_id": trial.trial_id,
                "configuration": encode_value(config),
                "status": str(trial.status),
                "metrics": _trial_metrics(trial, neutral),
                "examples": _trial_examples(trial, dataset_size),
                # ``None``: the run has a winner but not which trial it is.
                "selected": None
                if winner_expected and not known
                else trial.trial_id == selected_trial_id,
            }
            line = b""
            if not (over := _surely_over(row, parts.limit - size)):
                line = _json_bytes(row)
                size += len(line) + 1
            if over or size > parts.limit:
                parts.skip(TRIALS_PATH, UnavailableReason.TOO_LARGE)
                return
            lines.append(line + b"\n")
    except (TypeError, ValueError, AttributeError, RecursionError):
        parts.skip(TRIALS_PATH, UnavailableReason.NOT_SERIALIZABLE)
    else:
        parts.add(TRIALS_PATH, b"".join(lines), PartMediaType.JSONL)
        if neutral:
            parts.redact("trials/")


def _safe_name(name: str, taken: set[str]) -> str:
    base = _NAME_CLEAN_RE.sub("_", str(name))[:_MAX_NAME].strip("_") or "unnamed"
    if unsafe_path_reason(f"{base}.py") is not None:  # a reserved device name
        base = f"name_{base}"
    candidate, index = base, 1
    while candidate in taken:
        index += 1
        candidate = f"{base}-{index}"
    taken.add(candidate)
    return candidate


def _own_name(function: Any, fallback: str) -> str:
    name = static_attr(function, "__name__")
    return name if type(name) is str else fallback


def _evaluator_members(
    evaluator: EvaluatorInputs, metric_functions: Mapping[str, Callable[..., Any]]
) -> list[tuple[str, str, Callable[..., Any]]]:
    """``(role, name, function)`` of everything that scores a run."""
    members: list[tuple[str, str, Callable[..., Any]]] = []
    if evaluator.custom_evaluator is not None:
        members.append(
            (
                "custom_evaluator",
                _own_name(evaluator.custom_evaluator, "evaluator"),
                evaluator.custom_evaluator,
            )
        )
    if evaluator.scoring_function is not None:
        members.append(
            (
                "scoring_function",
                _own_name(evaluator.scoring_function, "scorer"),
                evaluator.scoring_function,
            )
        )
    members.extend(
        ("metric", name, fn) for name, fn in sorted(metric_functions.items())
    )
    return members


def _capture_evaluator_state(
    parts: _Parts, path: str, function: Callable[..., Any], allowed: bool
) -> None:
    """Store what a scorer holds beside its code, or why it is missing."""
    state = callable_state(function)
    if state and not allowed:
        parts.skip(path, UnavailableReason.NOT_REQUESTED)
    elif state is None:
        parts.skip(path, UnavailableReason.BOUND_STATE_UNAVAILABLE)
    elif state:
        parts.add_json(path, state)


def _capture_evaluator_member(
    parts: _Parts,
    position: int,
    member: tuple[str, str, Callable[..., Any]],
    taken: dict[str, set[str]],
) -> None:
    """Store the source and the state of one scorer under its role."""
    role, name, function = member
    # The raw name: cleaning and truncation below could hide the format.
    if _holds_secret(str(name)):
        parts.redact(f"evaluator/{role}/")
        return
    source, allowed, failed = "", True, False
    try:
        source, allowed = _function_source(
            parts, EVALUATOR_SOURCE_PREFIX, source_object(function)
        )
    except (OSError, TypeError):
        failed = True
    # A metric's name is the run option's key. The other two are read from
    # the code, so they are stored only with code that may be stored.
    if parts.committed_only and role != "metric" and (failed or not allowed):
        name = f"evaluator_{position}"
    label = _safe_name(name, taken.setdefault(role, set()))
    path = f"evaluator/{role}/{label}.py"
    if failed:
        parts.skip(path, UnavailableReason.SOURCE_UNAVAILABLE)
    elif allowed:
        parts.add(path, source.encode("utf-8"), PartMediaType.PYTHON)
    else:
        parts.skip(path, UnavailableReason.NOT_REQUESTED)
    _capture_evaluator_state(
        parts, f"evaluator/{role}/{label}.state.json", function, allowed
    )


def _capture_evaluator(
    parts: _Parts, evaluator: EvaluatorInputs | None
) -> tuple[str | None, dict[str, Any]]:
    if evaluator is None:
        parts.skip(EVALUATOR_UNAVAILABLE_PATH, UnavailableReason.NOT_PROVIDED)
        return None, {"origin": "not_provided", "digest": None, "algorithm": None}

    objectives = list(evaluator.objectives or ())
    metric_functions = dict(evaluator.metric_functions or {})
    fp1 = compute_evaluator_fingerprint(
        evaluator.custom_evaluator,
        evaluator.scoring_function,
        metric_functions or None,
        evaluator.external,
    )
    identity = effective_evaluator_code_identity(
        custom_evaluator=evaluator.custom_evaluator,
        scoring_function=evaluator.scoring_function,
        metric_functions=metric_functions or None,
        objectives=objectives,
        external=evaluator.external,
    )
    code_identity = {
        "origin": identity.get("origin"),
        "digest": identity.get("digest"),
        "algorithm": _ECD_ALGORITHM if identity.get("digest") else None,
    }

    members = _evaluator_members(evaluator, metric_functions)
    if not members:
        reason = {
            "external": UnavailableReason.EXTERNAL_EVALUATOR,
            "builtin": UnavailableReason.BUILTIN_EVALUATOR,
        }.get(str(identity.get("origin")), UnavailableReason.SOURCE_UNAVAILABLE)
        parts.skip(EVALUATOR_UNAVAILABLE_PATH, reason)
        return fp1, code_identity
    taken: dict[str, set[str]] = {}
    for position, member in enumerate(members, start=1):
        _capture_evaluator_member(parts, position, member, taken)
    functions = [function for _, _, function in members]
    _capture_evaluator_sources(parts, functions)
    if any(installed_package_modules(source_object(f)) for f in functions):
        # Only the functions' own text is stored, not their package.
        parts.skip(EVALUATOR_SOURCE_GAP_PATH, UnavailableReason.SOURCE_UNAVAILABLE)
    return fp1, code_identity


def _agent_build(
    agent: Callable[..., Any] | None,
    agent_id: str | None,
    config: Any,
    scans: ProjectScans,
) -> dict[str, Any]:
    if agent is None or agent_id is None:
        return {
            "agent_build_digest": None,
            "agent_build_coverage": None,
            "agent_build_unavailable": UnavailableReason.NOT_PROVIDED.value,
        }
    base = collect_agent_build_base(agent, agent_id=agent_id, scans=scans)
    version = candidate_agent_version(
        base, config if isinstance(config, Mapping) else None
    )
    if base is None or version is None:
        return {
            "agent_build_digest": None,
            "agent_build_coverage": None,
            "agent_build_unavailable": UnavailableReason.SOURCE_UNAVAILABLE.value,
        }
    return {
        "agent_build_digest": version["build_digest"],
        "agent_build_coverage": base.coverage,
        "agent_build_unavailable": None,
    }


def with_settings(
    snapshot: ExecutionSnapshot,
    extra: Mapping[str, Any],
    *,
    max_part_bytes: int | None = None,
) -> ExecutionSnapshot:
    """``snapshot`` with ``extra`` added to its stored settings, if it has them.

    Settings that no longer fit are recorded as ``TOO_LARGE``.
    """
    if SETTINGS_PATH not in snapshot.parts:
        return snapshot
    data = _json_bytes({**loads_stored_json(snapshot.parts[SETTINGS_PATH]), **extra})
    manifest = dict(snapshot.manifest)
    parts = {**snapshot.parts, SETTINGS_PATH: data}
    if len(data) > _part_limit(max_part_bytes):
        del parts[SETTINGS_PATH]
        manifest["parts"][SETTINGS_PATH] = {
            "status": "unavailable",
            "reason": UnavailableReason.TOO_LARGE.value,
        }
    else:
        manifest["parts"][SETTINGS_PATH].update(sha256=digest_of(data), size=len(data))
    return ExecutionSnapshot(canonical_manifest_bytes(manifest), parts)


def _now() -> datetime:
    return datetime.now(UTC)


def _check_declared_assets(declared_assets: Any) -> None:
    if declared_assets is None:
        return
    if not isinstance(declared_assets, Mapping):
        raise TypeError("declared_assets must be a mapping")
    if set(declared_assets) - set(_DECLARED_KINDS):
        raise ValueError("declared_assets keys must be 'prompts' or 'tool_definitions'")


def build_execution_snapshot(
    *,
    dataset: Any = None,
    config: Mapping[str, Any] | None = None,
    config_space: Any = None,
    agent: Callable[..., Any] | None = None,
    evaluator: EvaluatorInputs | None = None,
    agent_id: str | None = None,
    capture_git_metadata: bool = True,
    capture_dirty_diff: bool = False,
    capture_uncommitted_files: bool = True,
    declared_assets: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
    trials: Iterable[Any] | None = None,
    trials_pending: bool = False,
    selected_trial_id: str | None = None,
    winner_expected: bool = False,
    clock: Callable[[], datetime] = _now,
    max_part_bytes: int | None = None,
    lineage: Mapping[str, str | None] | None = None,
) -> ExecutionSnapshot:
    """Capture a snapshot of the given inputs, entirely locally.

    Nothing is fetched or sent. A part that cannot be captured is recorded as
    unavailable with a closed reason code instead of being guessed. The result
    is an *unbound client declaration*: it says these bytes were captured, not
    that they are what ran.

    Prompts and tool definitions come from ``declared_assets`` or, per category
    not given there, from ``declare_agent_assets`` on ``agent``. ``settings`` is
    a JSON mapping of run settings and ``trials`` the finished trial results
    (``trials_pending``: they do not exist yet), ``selected_trial_id`` the one
    that won. ``config``, ``config_space``, dataset rows and trial
    configurations are stored typed and ordered; read them back with
    ``traigent.snapshot.decode_value``.

    The project files the run loaded are stored as they are, committed or
    not. With ``capture_uncommitted_files=False`` a file git does not track, or
    that differs from the commit, is left out and the snapshot is partial.

    ``capture_dirty_diff`` is opt in: the diff of uncommitted changes can
    contain anything changed in the working tree. It cannot be combined with
    ``capture_uncommitted_files=False``.

    ``lineage`` says what the run was restored from
    (``parent_snapshot_id`` and ``parent_run_ref``, both ``None`` for nothing);
    without it the snapshot records nothing about a parent.

    ``max_part_bytes`` is the largest object your store accepts
    (``store.max_object_bytes``): a larger part is recorded as ``TOO_LARGE``
    instead of making the whole snapshot unstorable.
    """
    if capture_dirty_diff and not capture_uncommitted_files:
        raise ValueError(
            "capture_dirty_diff stores uncommitted changes; it cannot be combined "
            "with capture_uncommitted_files=False"
        )
    _check_declared_assets(declared_assets)
    if agent_id is not None and not isinstance(agent_id, str):
        raise TypeError("agent_id must be a string")

    parts = _Parts(
        committed_only=not capture_uncommitted_files, max_part_bytes=max_part_bytes
    )
    dataset_fp, dataset_size = _capture_dataset(parts, dataset)
    _capture_config(parts, config, config_space)
    coverage, gaps, survey = _capture_agent(parts, agent, declared_assets)
    evaluator_fp1, code_identity = _capture_evaluator(parts, evaluator)
    # After the evaluator: its stored files count as stored.
    if agent is not None and _capture_unstored_code(
        parts, agent, None if survey is None else survey.project_root, evaluator
    ):
        coverage, gaps = "partial", tuple(sorted({*gaps, "code_outside_snapshot"}))
    if _capture_edited_sources(parts):
        coverage = "partial"
        gaps = tuple(sorted({*gaps, "code_changed_since_import"}))
    _capture_environment(parts, None if survey is None else survey.project_root)
    # Last: it counts the project files that nothing above stored.
    if survey is not None:
        _capture_git(
            parts,
            survey,
            capture_git_metadata=capture_git_metadata,
            capture_dirty_diff=capture_dirty_diff,
        )
    _capture_settings(parts, settings)
    _capture_trials(
        parts,
        trials,
        pending=trials_pending,
        selected_trial_id=selected_trial_id,
        winner_expected=winner_expected,
        dataset_size=dataset_size,
    )

    fixed = list(MANDATORY_PARTS)
    evaluator_paths = sorted(
        path
        for path in (*parts.present, *parts.unavailable)
        if path.startswith(("evaluator/", LOCK_PATH))
    )
    manifest_parts: dict[str, dict[str, Any]] = {}
    for path, (data, media) in parts.present.items():
        manifest_parts[path] = {
            "sha256": digest_of(data),
            "size": len(data),
            "media_type": media.value,
        }
    for path, reason in parts.unavailable.items():
        manifest_parts[path] = {"status": "unavailable", "reason": reason.value}
    when = clock().astimezone(UTC).replace(microsecond=0)
    manifest = {
        "format": FORMAT,
        "sdk_version": sdk_version(),
        "created_at": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nonce": secrets.token_hex(32),
        "binding": {"kind": "unbound"},
        "parts": manifest_parts,
        "required_parts": sorted(
            {p for p in fixed if parts.declared(p)} | set(evaluator_paths)
        ),
        "fingerprints": {
            "dataset_fp1": dataset_fp,
            "config_space_fp1": compute_config_space_fingerprint(
                config_space if _faithful(config_space) else None
            ),
            "agent_fp1": compute_agent_fingerprint(agent),
            "evaluator_fp1": evaluator_fp1,
            "evaluator_code_identity": code_identity,
            **_agent_build(
                agent, agent_id, config if _faithful(config) else None, parts.scans
            ),
        },
        "snapshot_coverage": {"agent": coverage, "agent_gaps": list(gaps)},
    }
    if lineage is not None:
        manifest["lineage"] = dict(lineage)
    return ExecutionSnapshot(
        canonical_manifest_bytes(manifest),
        {path: data for path, (data, _) in parts.present.items()},
    )
