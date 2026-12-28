"""Write a verified snapshot into an empty folder.

Everything here treats a snapshot as hostile data: a matching digest says the
bytes are the ones named, not that they are safe. Part paths are checked before
anything is written, files are built in a temporary sibling of the target and
renamed into place, and nothing restored is ever imported, evaluated or run.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from traigent.snapshot import capture
from traigent.snapshot.completeness import INPUT_CHANGED
from traigent.snapshot.manifest import ExecutionSnapshot, UnavailableReason
from traigent.utils.bounded_read import loads_stored_json

__all__ = [
    "CHECKOUT_FILE",
    "CHECKOUT_FORMAT",
    "MANIFEST_FILE",
    "PROMISE",
    "README_FILE",
    "RECORDS_FILE",
    "RECORDS_FORMAT",
    "REASON_TEXT",
    "CheckoutError",
    "CommittedFiles",
    "REACHABLE",
    "check_part_paths",
    "committed_not_stored",
    "check_target",
    "escape_text",
    "filesystem_merges",
    "render_readme",
    "unsafe_path_reason",
    "write_folder",
]

README_FILE = "README.md"
CHECKOUT_FILE = "traigent-checkout.json"
CHECKOUT_FORMAT = "tco1"
#: The snapshot's manifest as stored: the digests of the files as restored.
MANIFEST_FILE = "traigent-manifest.json"
#: Every reason code checkout knew about, the run's records included.
RECORDS_FILE = "traigent-reasons.json"
RECORDS_FORMAT = "tcr1"
PROMISE = "Same inputs, not identical outputs."
REACHABLE = (
    "The commit must still be reachable: a squashed or never-pushed commit can "
    "disappear."
)

_MAX_PATH = 512
_MAX_SEGMENT_BYTES = 255
_DRIVE_RE = re.compile(r"[A-Za-z]:")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{device}{n}" for device in ("COM", "LPT") for n in "0123456789¹²³"}
)
#: A restored ``.git`` would be read (and its hooks run) by a later git command.
_GIT_DIRECTORY_NAMES = frozenset({".git", "git~1"})

#: Plain-language text for every code a snapshot or its link may carry.
REASON_TEXT: dict[str, str] = {
    "AGENT_SOURCE_UNAVAILABLE": "some of the agent's source code was not captured",
    "AGENT_STATE_UNAVAILABLE": "the values bound to the agent were not captured",
    "PROMPTS_NOT_CAPTURED": "the prompts were not declared, so they were not captured",
    "TOOLS_NOT_CAPTURED": "the tool definitions were not declared, so they were not captured",
    "DATASET_NOT_CAPTURED": "the dataset was not captured",
    "EVALUATOR_NOT_CAPTURED": "some of the evaluator code was not captured",
    "CONFIG_SPACE_NOT_CAPTURED": "the configuration or its search space was not captured",
    "TRIALS_NOT_CAPTURED": "the trials are not in this snapshot "
    "(a snapshot taken before the first trial holds none)",
    "SETTINGS_NOT_CAPTURED": "some run settings were not captured",
    "NO_LOCKFILE": "no dependency lockfile was found",
    "NO_SEED": "the run had no random seed",
    "GIT_UNAVAILABLE": "git information was not available",
    "UNCOMMITTED_CODE_NOT_CAPTURED": "there were uncommitted changes that were not captured",
    "UNTRACKED_FILES_NOT_CAPTURED": "there were files git does not track; they were not captured",
    "SECRET_DETECTED": "a part looked like it held a secret and was not stored",  # pragma: allowlist secret
    INPUT_CHANGED: "an input changed while the run was going",
}


class CheckoutError(Exception):
    """A checkout failed. The message is fixed text plus closed codes only."""


def escape_text(value: object, limit: int = 300) -> str:
    """``value`` on one line, with control and invisible characters spelled out."""
    out = "".join(
        char if char.isprintable() else char.encode("unicode_escape").decode("ascii")
        for char in str(value)
    )
    return out if len(out) <= limit else out[:limit] + "..."


def _code(value: object) -> str:
    """A Markdown code span that ``value`` cannot close."""
    return f"`{escape_text(value).replace('`', chr(39))}`"


# -- hostile paths -----------------------------------------------------------


def unsafe_path_reason(path: str) -> str | None:
    """Why ``path`` must not be written below the target, or ``None``."""
    if not path:
        return "empty"
    if "\0" in path:
        return "NUL byte"
    if "\\" in path:
        return "backslash"
    if path.startswith("/"):
        return "absolute path"
    if _DRIVE_RE.match(path):
        return "drive letter"
    if ":" in path:
        return "colon"
    if len(path) > _MAX_PATH:
        return "name too long"
    for segment in path.split("/"):
        reason = _unsafe_segment_reason(segment)
        if reason is not None:
            return reason
    return None


def _unsafe_segment_reason(segment: str) -> str | None:
    if segment in ("", ".", ".."):
        return "relative segment"
    if len(segment.encode("utf-8", "surrogatepass")) > _MAX_SEGMENT_BYTES:
        return "name too long"
    if not segment.isprintable():
        return "control character"
    if segment.endswith((".", " ")):
        return "trailing dot or space"
    if segment.split(".")[0].rstrip(" ").upper() in _RESERVED_NAMES:
        return "reserved name"
    if segment.casefold() in _GIT_DIRECTORY_NAMES:
        return "git directory"
    return None


def _collision_key(path: str) -> str:
    folded = unicodedata.normalize("NFD", path).casefold()
    return unicodedata.normalize("NFC", folded)


def filesystem_merges(folder: Path) -> Callable[[str, str], bool]:
    """Whether the filesystem of ``folder`` treats two relative names as one.

    Asked by trying, in a temporary folder there. A probe that fails counts as
    merging.
    """

    def merges(first: str, second: str) -> bool:
        try:
            with tempfile.TemporaryDirectory(
                prefix=".traigent-probe-", dir=folder
            ) as probe:
                Path(probe, *first.split("/")).mkdir(parents=True)
                return os.path.lexists(Path(probe, *second.split("/")))
        except OSError:
            return True

    return merges


def _always(_first: str, _second: str) -> bool:
    return True


def check_part_paths(
    paths: Iterable[str], merges: Callable[[str, str], bool] = _always
) -> None:
    """Refuse the whole set when one path is hostile or two names collide.

    Names collide when they are the same, including a file that is also used as
    a folder and the files this module adds itself. Names that differ only by
    case or Unicode normalisation collide when ``merges`` says the destination
    treats them as one; by default they always do.
    """
    reserved = (README_FILE, CHECKOUT_FILE, MANIFEST_FILE, RECORDS_FILE)
    # By exact parent folder: names in folders kept apart cannot meet.
    seen = {("", _collision_key(name)): {name} for name in reserved}
    files = set(reserved)
    asked = cache(merges)
    for path in paths:
        reason = unsafe_path_reason(path)
        if reason is not None:
            raise CheckoutError(  # no-echo-ok: reason is one of the fixed strings above
                f"the snapshot holds an unsafe file name ({reason}); nothing was written"
            )
        segments = path.split("/")
        for length, name in enumerate(segments, 1):
            parent = "/".join(segments[: length - 1])
            prefix = "/".join(segments[:length])
            is_file = length == len(segments)
            spellings = seen.setdefault((parent, _collision_key(name)), set())
            if name in spellings:
                collides = is_file or prefix in files
            else:
                collides = any(asked(other, name) for other in spellings)
                spellings.add(name)
            if collides:
                raise CheckoutError(
                    "the snapshot holds colliding file names; nothing was written"
                )
            if is_file:
                files.add(prefix)


# -- the target folder -------------------------------------------------------


def check_target(to: str | os.PathLike[str]) -> Path:
    """The target, which must be a new or empty folder and not a link itself.

    The parent folder is resolved here, once; every later step uses the result.
    """
    raw = os.fspath(to)
    if not raw or "\0" in raw or ".." in Path(raw).parts:
        raise CheckoutError("the target folder name is not allowed (no '..')")
    try:
        named = Path.cwd() / raw
        if named.is_symlink() or named.is_junction():
            raise CheckoutError("the target is a symbolic link; name a real folder")
        if not named.parent.is_dir():
            raise CheckoutError("the parent of the target folder does not exist")
        target = named.parent.resolve(strict=True) / named.name
        if target == Path.cwd().resolve() or named == named.parent:
            raise CheckoutError("the target cannot be the current folder")
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            raise CheckoutError("the target exists and is not an empty folder")
    except OSError:
        raise CheckoutError("the target folder could not be checked") from None
    return target


def _write_file(root: Path, relative: str, data: bytes) -> None:
    *folders, name = relative.split("/")
    directory = root
    for folder in folders:
        directory = directory / folder
        if not directory.is_dir():
            directory.mkdir(mode=0o700)
            directory.chmod(0o700)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    descriptor = os.open(directory / name, flags, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        os.chmod(directory / name, 0o600)
        handle.write(data)


def write_folder(target: Path, files: Mapping[str, bytes]) -> None:
    """Build ``files`` beside ``target`` and rename into place, or leave nothing."""
    try:
        staging = Path(
            tempfile.mkdtemp(prefix=".traigent-checkout-", dir=target.parent)
        )
    except OSError:
        raise CheckoutError("the target folder could not be written") from None
    try:
        for relative, data in files.items():
            _write_file(staging, relative, data)
        # The rename itself refuses a file or a non-empty folder made meanwhile.
        if os.name == "nt" and target.exists():
            target.rmdir()
        os.replace(staging, target)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise CheckoutError("the target folder could not be written") from None
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


# -- committed files that are not stored -------------------------------------


@dataclass(frozen=True)
class CommittedFiles:
    """Files of the run's commit that its snapshot does not hold."""

    commit: str
    count: int
    #: ``(project path, git blob ID)``; fewer than ``count`` when the list is cut.
    files: tuple[tuple[str, str], ...]

    @property
    def cut(self) -> bool:
        return len(self.files) < self.count


def committed_not_stored(snapshot: ExecutionSnapshot) -> CommittedFiles | None:
    """What ``snapshot`` records of them; ``None`` when it records nothing."""
    try:
        git = loads_stored_json(snapshot.parts[capture.GIT_PATH])
        held = git[capture.COMMITTED_NOT_STORED]
        commit, count = git["commit"], held["count"]
        files = tuple((path, blob) for path, blob in held["files"])
        if (
            type(count) is not int
            or count < len(files)
            or not _COMMIT_RE.fullmatch(commit)
            or not all(
                isinstance(path, str) and _COMMIT_RE.fullmatch(blob)
                for path, blob in files
            )
        ):
            return None
    except (KeyError, ValueError, TypeError, RecursionError):
        return None
    return CommittedFiles(commit, count, files)


def _committed_lines(found: CommittedFiles) -> list[str]:
    lines = [
        "",
        "## Committed files not in this snapshot",
        "",
        f"{found.count} committed file(s) are not in this snapshot. Take them "
        f"from commit {_code(found.commit)}. {REACHABLE}",
        "",
    ]
    lines += [
        f"- `{escape_text(path, limit=4096).replace('`', chr(39))}`"
        for path, _ in found.files
    ]
    if found.cut:
        lines.append(
            f"- ... and {found.count - len(found.files)} more: the list is cut."
        )
    return lines


# -- the generated README ----------------------------------------------------


def _json_part(snapshot: ExecutionSnapshot, path: str) -> dict[str, Any]:
    data = snapshot.parts.get(path)
    if data is None:
        return {}
    value = loads_stored_json(data)
    return value if isinstance(value, dict) else {}


def _known(value: object) -> str:
    return "not captured" if value is None else _code(value)


def _fact_lines(snapshot: ExecutionSnapshot) -> list[str]:
    git = _json_part(snapshot, capture.GIT_PATH)
    runtime = _json_part(snapshot, capture.RUNTIME_PATH)
    settings = _json_part(snapshot, capture.SETTINGS_PATH)
    dirty = "not captured"
    if isinstance(git.get("dirty"), bool):
        dirty = "yes" if git["dirty"] else "no"
    return [
        f"- Git commit: {_known(git.get('commit'))}",
        f"- Uncommitted changes at capture time: {dirty}",
        f"- Python version: {_known(runtime.get('python_version'))}",
        f"- Platform: {_known(runtime.get('platform'))}",
        f"- Random seed: {_known(settings.get('random_seed'))}",
        f"- Algorithm asked for: {_known(settings.get('algorithm'))}",
        f"- Algorithm that ran: {_known(settings.get('algorithm_ran'))}",
    ]


_SOURCE_FOLDERS = ("agent/source", "evaluator/source")
#: Inputs a rerun needs: part path -> what it is.
_RUN_INPUTS = (
    (capture.DATASET_PATH, "the dataset"),
    (capture.CONFIG_SPACE_PATH, "the configuration space"),
    (capture.SETTINGS_PATH, "the run settings"),
    ("agent/assets/prompts.json", "the prompts"),
    ("agent/assets/tool_definitions.json", "the tool definitions"),
    (capture.BOUND_STATE_PATH, "the values bound to the agent"),
)


def _code_steps(snapshot: ExecutionSnapshot) -> list[str]:
    git = _json_part(snapshot, capture.GIT_PATH)
    commit = git.get("commit")
    if isinstance(commit, str) and _COMMIT_RE.fullmatch(commit):
        steps = [
            f"In your own copy of the project, check out the commit: `git checkout {commit}`"
        ]
    else:
        steps = ["Get the project code yourself: the commit is not in this snapshot."]
    found = committed_not_stored(snapshot)
    if found is not None and found.count:
        steps.append(
            f"{found.count} committed file(s) are not in this snapshot: take them "
            f"from commit {_code(found.commit)} (listed above). {REACHABLE}"
        )
    if capture.GIT_DIFF_PATH in snapshot.parts:
        steps.append(
            f"Review `{capture.GIT_DIFF_PATH}` (the uncommitted changes), then apply it."
        )
    elif git.get("dirty") is True:
        steps.append(
            "There were uncommitted changes and they are not in this snapshot as a "
            "patch; changes outside the captured source files are lost."
        )
    folders = [
        folder
        for folder in _SOURCE_FOLDERS
        if any(path.startswith(f"{folder}/") for path in snapshot.parts)
    ]
    if folders:
        named = " and ".join(f"`{folder}/`" for folder in folders)
        steps.append(
            f"Compare the files under {named} with your copy and use the captured "
            "versions. They are the project's loaded source files as they were when "
            "this snapshot was captured, committed or not. A file `"
            f"{folders[0]}/pkg/mod.py` belongs at `pkg/mod.py` below the top folder "
            "of the repository (without git: below the folder that holds the agent's "
            "file, or the evaluator's). A folder named `@root2` (and so on) under "
            "`evaluator/source/` holds another file of the same name from another "
            "project folder."
        )
    else:
        steps.append(
            "No project source files are in this snapshot; supply the code yourself "
            "and check that it is the code that ran."
        )
    return steps


def _environment_step(snapshot: ExecutionSnapshot) -> str:
    locks = sorted(p for p in snapshot.parts if p.startswith(f"{capture.LOCK_PATH}/"))
    if locks:
        return f"Install the dependencies from the lockfile {_code(locks[0])}."
    if capture.PACKAGES_PATH in snapshot.parts:
        return (
            "Install the dependencies; no lockfile is in this snapshot, "
            f"`{capture.PACKAGES_PATH}` lists the installed versions."
        )
    return (
        "Supply the dependencies yourself: neither a lockfile nor the list of "
        "installed packages is in this snapshot."
    )


def _metadata_step(snapshot: ExecutionSnapshot) -> list[str]:
    if not any(path.startswith(capture.PROJECT_PREFIX) for path in snapshot.parts):
        return []
    return [
        f"Compare your install metadata with the files under "
        f"`{capture.PROJECT_PREFIX}` (such as `pyproject.toml` and requirements "
        "files), as they were when this snapshot was captured."
    ]


def _input_steps(snapshot: ExecutionSnapshot) -> list[str]:
    parts = snapshot.parts
    present = [f"{what} (`{path}`)" for path, what in _RUN_INPUTS if path in parts]
    missing = [what for path, what in _RUN_INPUTS if path not in parts]
    unavailable = dict(snapshot.unavailable())
    evaluator = sorted(p for p in parts if p.startswith("evaluator/"))
    builtin = UnavailableReason.BUILTIN_EVALUATOR in unavailable.values()
    if evaluator:
        present.append(
            "the evaluator code (under `evaluator/`; a `.state.json` file holds "
            "the values a scorer carried besides its source)"
        )
    if any(
        path.startswith("evaluator/") and why != UnavailableReason.BUILTIN_EVALUATOR
        for path, why in unavailable.items()
    ):
        missing.append("the evaluator code that was not captured")
    steps = []
    if present:
        steps.append(f"Use from this folder: {', '.join(present)}.")
    if builtin:
        steps.append(
            "The evaluator is built into Traigent; install the same Traigent version."
        )
    if missing:
        steps.append(
            f"Supply yourself, because this snapshot does not hold them: "
            f"{', '.join(missing)}."
        )
    settings = _json_part(snapshot, capture.SETTINGS_PATH)
    if settings.get("omitted_options"):
        steps.append("Some run options were not stored; set them yourself.")
    steps.append("Load the inputs and run your optimization, as below.")
    return steps


#: Restored folder -> copied in this order, so the agent's copy of a file wins.
_COPIED_FOLDERS = (
    "evaluator/source",
    "agent/source",
    capture.PROJECT_PREFIX.rstrip("/"),
    capture.LOCK_PATH,
)


def _no_repository_step(snapshot: ExecutionSnapshot) -> list[str]:
    """Commands that make a git project of the captured files, for a rerun."""
    if not any(
        path.startswith(f"{folder}/")
        for folder in _SOURCE_FOLDERS
        for path in snapshot.parts
    ):
        return []
    # One ``&&`` chain: a folder that exists, or any failed step, stops it all,
    # so nothing is copied over files of yours. It never leaves your folder.
    commands = [
        "mkdir ../rerun",
        # It names the run restored from, for the rerun's link.
        f"cp {CHECKOUT_FILE} ../rerun/",
        *(
            f"cp -R {folder}/. ../rerun/"
            for folder in _COPIED_FOLDERS
            if any(path.startswith(f"{folder}/") for path in snapshot.parts)
        ),
        "git -C ../rerun init",
        "git -C ../rerun add -A",
        'git -C ../rerun commit -m "restored from a snapshot"',
    ]
    if capture.DATASET_PATH in snapshot.parts:
        # Ignored by git: it is data of the run, not code of the project.
        commands[-3:-3] = ["mkdir ../rerun/restored-dataset"]
        commands += [
            f"cp {capture.DATASET_PATH} ../rerun/restored-dataset/",
        ]
        commands.insert(
            commands.index("git -C ../rerun init") + 1,
            "echo /restored-dataset/ >> ../rerun/.git/info/exclude",
        )
    chain = " &&\n".join(commands).split("\n")
    block = "\n".join(f"    {line}" for line in ("```sh", *chain, "```"))
    found = committed_not_stored(snapshot)
    missing = (
        f"The {found.count} committed file(s) that are not in this snapshot must "
        "be copied there from the commit too.\n\n"
        if found is not None and found.count
        else ""
    )
    return [
        f"{missing}Without the original repository, make one new folder of the captured "
        "files and commit them there before you rerun: without git the SDK "
        "records only the agent's own folder, so the rerun would look different. "
        f"From this folder:\n\n{block}\n"
        + (
            "\nThe dataset is then in `../rerun/restored-dataset/`, which git "
            "ignores: point your script at it, or load it from this folder with "
            "`load_inputs`.\n"
            if capture.DATASET_PATH in snapshot.parts
            else ""
        )
    ]


def _rerun_steps(snapshot: ExecutionSnapshot) -> list[str]:
    steps = [
        "Review the code before you run it.",
        *_code_steps(snapshot),
        *_no_repository_step(snapshot),
        _environment_step(snapshot),
        *_metadata_step(snapshot),
        *_input_steps(snapshot),
    ]
    return [f"{number}. {step}" for number, step in enumerate(steps, 1)]


_LOAD_EXAMPLE = """\
Values are stored typed (a tuple in a configuration space is a range, a list a
set of choices), so read them with this function instead of by hand. It runs
nothing from this folder. In this folder, after reviewing the code:

```python
import traigent
from traigent.identity.agent_build import declare_agent_assets
from traigent.snapshot.inputs import load_inputs

inputs = load_inputs(".")
print(inputs.missing)  # what you have to supply yourself
print(inputs.gaps)  # not empty: the two calls below refuse (accept_gaps=True)
print(inputs.edited)  # files changed since the restore

from your_project import agent, scorer  # your own code

if inputs.declared_assets:  # the prompts and tools the snapshot holds
    declare_agent_assets(agent, **inputs.declared_assets)
optimized = traigent.optimize(scoring_function=scorer, **inputs.decorator_kwargs())(agent)
result = optimized.optimize_sync(**inputs.optimize_kwargs())
```"""


#: What no snapshot holds.
_OUTSIDE = (
    "A snapshot never contains these, so match them yourself: the model's own "
    "version and behaviour, the external services and data the code calls, and "
    "environment variables and keys."
)


def render_readme(
    snapshot: ExecutionSnapshot,
    *,
    status: str,
    reasons: Iterable[str],
    own_reasons: Iterable[str],
    link: Mapping[str, Any] | None,
    link_disagrees: bool,
    notes: Iterable[str] = (),
) -> str:
    """The plain-language description written next to the restored parts."""
    lines = [
        "# Restored execution snapshot",
        "",
        f"**{PROMISE}** This folder holds the inputs that were captured. Running "
        "them again can give different results.",
        "",
        "**Review the code before you run it.** Nothing here has been run.",
        "",
        f"- Snapshot ID: {_code(snapshot.manifest_digest)}",
        f"- Completeness: {status}",
        *_fact_lines(snapshot),
    ]
    reasons, own = list(reasons), set(own_reasons)
    linked = set() if link is None else set(link["reasons"])
    notes = list(notes)
    if notes:
        lines += ["", "## Where the snapshot ID came from", ""]
        lines += [f"- {note}" for note in notes]
    if reasons:
        lines += ["", "## What is missing", ""]
        for code in reasons:
            source = ""
            if code not in own:
                who = "the server's link" if code in linked else "the run's records"
                source = f" (reported by {who})"
            lines.append(f"- `{code}`: {REASON_TEXT[code]}{source}.")
    found = committed_not_stored(snapshot)
    if found is not None and found.count:
        lines += _committed_lines(found)
    unavailable = snapshot.unavailable()
    if unavailable:
        lines += ["", "## Parts not in the snapshot", ""]
        lines += [f"- {_code(path)}: {_code(why)}" for path, why in unavailable]
    if link is not None:
        lines += ["", "## The server's link for this run", ""]
        lines.append(f"- Status: {link['status']}")
        lines += [f"- `{code}`: {REASON_TEXT[code]}." for code in link["reasons"]]
        if link_disagrees:
            lines.append(
                "- The server's link disagrees with the snapshot. The snapshot is "
                "what was verified."
            )
    lines += ["", "## How to rerun", "", *_rerun_steps(snapshot), ""]
    lines += [_LOAD_EXAMPLE, "", _OUTSIDE, ""]
    return "\n".join(lines)
