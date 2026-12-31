"""CLI command: ``traigent checkout``.

Restores a run's execution snapshot from your own storage into an empty folder.
Exit codes: 0 complete, 3 partial (restored, but not everything was captured),
1 failed (nothing was written), 2 wrong usage.
"""

from __future__ import annotations

import click

from traigent.snapshot.checkout import (
    DEFAULT_MAX_PARTS,
    DEFAULT_MAX_TOTAL_BYTES,
    CheckoutError,
    checkout_snapshot,
)
from traigent.snapshot.restore import (
    PROMISE,
    REACHABLE,
    REASON_TEXT,
    escape_text,
)

__all__ = ["EXIT_PARTIAL", "checkout"]

EXIT_PARTIAL = 3
_MAX_PRINTED_FILES = 20


@click.command("checkout")
@click.argument("target")
@click.option(
    "--store",
    help="Locator of your snapshot storage (default: the local snapshot folder).",
)
@click.option("--to", "to", required=True, help="A new or empty folder.")
@click.option(
    "--phase",
    type=click.Choice(["start", "end"]),
    help="Which snapshot of a run (default: end).",
)
@click.option("--project-id", help="Project of the run (env: TRAIGENT_PROJECT_ID).")
@click.option(
    "--max-parts",
    type=click.IntRange(min=1),
    default=DEFAULT_MAX_PARTS,
    show_default=True,
)
@click.option(
    "--max-total-bytes",
    type=click.IntRange(min=1),
    default=DEFAULT_MAX_TOTAL_BYTES,
    show_default=True,
)
def checkout(
    target: str,
    store: str | None,
    to: str,
    phase: str | None,
    project_id: str | None,
    max_parts: int,
    max_total_bytes: int,
) -> None:
    """Restore a run's execution snapshot into an empty folder.

    TARGET is a snapshot ID (sha256:..., no call to Traigent; your storage may
    itself use the network) or a run reference or run id. A run is found in the
    run index of your storage, and also asked of Traigent when it is configured.
    Same inputs, not identical outputs.
    Nothing restored is run.

    \b
    Exit codes: 0 complete, 3 partial, 1 failed (nothing written).
    """
    try:
        result = checkout_snapshot(
            target,
            store=store,
            to=to,
            phase=phase,
            project_id=project_id,
            max_parts=max_parts,
            max_total_bytes=max_total_bytes,
        )
    except CheckoutError as exc:
        raise click.ClickException(
            str(exc)
        ) from None  # no-echo-ok: CheckoutError holds fixed text and closed codes
    click.echo(f"Restored snapshot {result.snapshot_id}")
    click.echo(f"Into: {escape_text(result.path, limit=4096)}")
    click.echo(f"Completeness: {result.status}")
    for code in result.reasons:
        click.echo(f"  {code}: {REASON_TEXT[code]}")
    found = result.committed
    if found is not None and found.count:
        click.echo(
            f"{found.count} committed file(s) are not in this snapshot; take them "
            f"from commit {found.commit}. {REACHABLE}"
        )
        shown = found.files[:_MAX_PRINTED_FILES]
        for path, _ in shown:
            click.echo(f"  {escape_text(path, limit=4096)}")
        if found.count > len(shown):
            where = "the list is cut" if found.cut else "README.md lists them all"
            click.echo(f"  ... and {found.count - len(shown)} more; {where}.")
    for note in result.notes:
        click.echo(note)
    if result.link_disagrees:
        click.echo(
            "Warning: the server's link for this run disagrees with the snapshot."
        )
    click.echo(f"{PROMISE} Review the code before you run it; see README.md.")
    if result.status != "complete":
        raise click.exceptions.Exit(EXIT_PARTIAL)  # no-echo-ok: a constant exit code
