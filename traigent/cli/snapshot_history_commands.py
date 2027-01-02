"""CLI commands: ``traigent snapshot-log`` and ``traigent snapshot-copy``.

``snapshot-log`` exit codes: 0 shown, 1 the ``--store`` folder does not exist,
2 wrong usage, 3 cannot tell (something could not be read). ``snapshot-copy``: 0 copied, 3 partly copied, 1 nothing
copied, 2 wrong usage.
"""

from __future__ import annotations

from typing import NoReturn

import click

from traigent.snapshot.errors import SnapshotStoreError
from traigent.snapshot.history import (
    RunListing,
    RunSummary,
    SnapshotHistory,
    list_runs,
    local_folder,
    snapshot_history,
)
from traigent.snapshot.locator import SnapshotLocatorError
from traigent.snapshot.restore import escape_text
from traigent.snapshot.transfer import copy_snapshots

__all__ = ["snapshot_copy", "snapshot_log"]

EXIT_CANNOT_TELL = 3
_LISTED = 20
_DEPTH = 100
_DAMAGED_SHOWN = 10


def _size(count: int) -> str:
    value = float(count)
    for unit in ("B", "kB", "MB", "GB"):
        if value < 1000:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} TB"


def _cannot_tell(text: str) -> NoReturn:
    click.echo(f"Cannot tell: {text}", err=True)  # no-echo-ok: fixed text and codes
    raise click.exceptions.Exit(EXIT_CANNOT_TELL)  # no-echo-ok: a constant


def _run_line(run: RunSummary) -> str:
    if run.server_run_id is not None:
        who = run.server_run_id  # checked by form when the record was read
    else:
        who = "local run" if run.indexed else "no run record"
    return (
        f"{run.created_at}  {run.status}  {run.phase}  {who}  "
        f"{run.snapshot_id}  {_size(run.size)}"
    )


def _show_listing(found: RunListing) -> None:
    for run in found.runs:
        click.echo(_run_line(run))
    click.echo("")
    click.echo(
        f"Showing {len(found.runs)} of {found.total} run(s). "
        f"The folder holds {_size(found.disk_bytes)}; storing shared content once "
        f"saves {_size(found.shared_bytes)}."
    )
    if any(run.server_run_id is None for run in found.runs):
        click.echo(
            "The IDs of local runs cannot be shown: only their hash is stored. "
            "Use the snapshot ID."
        )
    if found.conflicting:
        click.echo(
            f"{found.conflicting} entries have run records that disagree; they "
            "are listed apart, not merged."
        )
    if found.damaged:
        click.echo(f"{len(found.damaged)} damaged entries (not listed as runs):")
        for label in found.damaged[:_DAMAGED_SHOWN]:
            click.echo(f"  {escape_text(label)}")


_ENDINGS = {
    "no_parent": "started without a parent",
    "not_recorded": (
        "this snapshot does not record a parent (made by an older version or "
        "outside a run, or `traigent-checkout.json` could not be used)"
    ),
    "missing": "parent {parent} is not in this store",
    "unreadable": "parent {parent} could not be read",
    "loop": "the parents repeat from {parent}",
    "limit": "more parents are not shown, from {parent}; raise --limit",
}


def _show_history(found: SnapshotHistory) -> None:
    for entry in found.entries:
        line = (
            f"{entry.snapshot_id}  {entry.created_at}  {entry.phase}  "
            f"{entry.completeness}"
        )
        if entry.server_run_id is not None:
            line += f"  {entry.server_run_id}"
        click.echo(line)
    click.echo(_ENDINGS[found.ending].format(parent=found.parent_id))
    for note in found.notes:
        click.echo(f"Note: {note}.")
    for what in found.unread:
        click.echo(f"Could not be read: {what}.", err=True)


@click.command("snapshot-log")
@click.argument("target", required=False)
@click.option(
    "--store",
    help="Locator of your snapshot storage (default: the local snapshot folder).",
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    help=f"Most runs ({_LISTED}) or parents ({_DEPTH}) to show.",
)
def snapshot_log(target: str | None, store: str | None, limit: int | None) -> None:
    """Show recent runs, or a snapshot and the snapshots it was started from.

    Without TARGET, the recent runs of a local snapshot folder are listed. TARGET
    is a snapshot ID (sha256:...) or a run ID found in your storage; its parents
    are listed below it, newest first. Traigent is not asked and nothing is
    changed. Only the parts that tell completeness are read, up to a size limit
    (above it: unknown, with a note); checkout checks all stored content.

    \b
    Exit codes: 0 shown, 1 the --store folder does not exist, 2 usage,
    3 cannot tell (something could not be read).
    """
    try:
        folder = local_folder(store)
        missing = folder is not None and not folder.is_dir()
        if missing and store is not None:
            click.echo(
                f"The folder {escape_text(folder, limit=4096)} does not exist.",
                err=True,
            )
            raise click.exceptions.Exit(1)  # no-echo-ok: a constant
        if target is None:
            listing = None if missing else list_runs(store, limit=limit or _LISTED)
            if listing is None or not (listing.total or listing.damaged):
                where = escape_text(folder, limit=4096)
                click.echo(f"No snapshots in {where} yet.")
                return
            _show_listing(listing)
            incomplete = bool(listing.damaged or listing.conflicting)
        else:
            history = snapshot_history(target, store=store, limit=limit or _DEPTH)
            _show_history(history)
            incomplete = bool(history.unread) or history.ending in (
                "missing",
                "unreadable",
                "loop",
            )
    except click.exceptions.Exit:
        raise  # no-echo-ok: a constant exit code
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None  # no-echo-ok: fixed messages
    except (SnapshotStoreError, SnapshotLocatorError) as exc:
        _cannot_tell(f"{exc}")  # closed codes only
    except Exception:  # noqa: BLE001 - never the error text
        _cannot_tell("the snapshot storage could not be read.")
    if incomplete:
        raise click.exceptions.Exit(EXIT_CANNOT_TELL)  # no-echo-ok: a constant


@click.command("snapshot-copy")
@click.argument("targets", nargs=-1)
@click.option(
    "--store",
    help="Storage to copy from (default: the local snapshot folder).",
)
@click.option("--to", "to", required=True, help="Folder or locator to copy into.")
@click.option("--with-parents", is_flag=True, help="Copy the parent snapshots too.")
@click.option(
    "--all",
    "all_runs",
    is_flag=True,
    help="Copy every readable run of a local folder, and the snapshots no run "
    "record names.",
)
def snapshot_copy(
    targets: tuple[str, ...],
    store: str | None,
    to: str,
    with_parents: bool,
    all_runs: bool,
) -> None:
    """Copy whole runs into another snapshot storage.

    TARGETS are run IDs or snapshot IDs (sha256:...). Every part is checked
    while it is copied, and read back from the new storage afterwards. The old
    storage is never changed or deleted, and the command can be run again after
    an interruption.

    Give the run ID for a storage that cannot be listed (a bucket or a
    repository): a snapshot ID copies only that snapshot there.

    \b
    Exit code 0 means everything asked for was copied and read back from the
    new storage. 3: only part of it. 1: nothing. 2: wrong usage.
    From a local folder, 3 can also mean only that part of a run may be left
    behind: what was copied has no run records for both of its snapshots, and
    the old folder holds something that could be the other one.
    """
    try:
        result = copy_snapshots(
            targets,
            to=to,
            store=store,
            with_parents=with_parents,
            all_runs=all_runs,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None  # no-echo-ok: fixed messages
    except (SnapshotStoreError, SnapshotLocatorError) as exc:
        raise click.ClickException(
            f"{exc}; nothing was copied"
        ) from None  # no-echo-ok: closed codes
    except Exception:  # noqa: BLE001 - never the error text
        raise click.ClickException("the copy could not be made") from None
    click.echo(
        f"Copied and checked: {len(result.snapshot_ids)} snapshot(s) and "
        f"{result.records} run record(s)."
    )
    for snapshot_id in result.snapshot_ids:
        click.echo(f"  {snapshot_id}")
    for note in result.notes:
        click.echo(note)
    if result.complete:
        return
    click.echo("Not everything was copied:", err=True)
    for problem in result.problems:
        click.echo(f"  {escape_text(problem, limit=2000)}", err=True)
    code = EXIT_CANNOT_TELL if result.snapshot_ids else 1
    raise click.exceptions.Exit(code)  # no-echo-ok: a constant exit code
