"""CLI command: ``traigent snapshot-diff``.

Says which inputs of two snapshots or runs differ. Exit codes: 0 no difference,
1 differences, 2 wrong usage, 3 cannot tell (something was not captured, or a
snapshot could not be read).
"""

from __future__ import annotations

import click

from traigent.snapshot.checkout import (
    CheckoutError,
    read_snapshot,
    resolved_reasons,
)
from traigent.snapshot.diff import (
    compare_scores,
    compare_snapshots,
    describe_git,
    ran_outside_git,
)
from traigent.snapshot.restore import escape_text

__all__ = ["EXIT_CANNOT_TELL", "snapshot_diff"]

EXIT_CANNOT_TELL = 3


@click.command("snapshot-diff")
@click.argument("first")
@click.argument("second")
@click.option(
    "--store",
    help="Locator of your snapshot storage (default: the local snapshot folder).",
)
@click.option(
    "--phase",
    type=click.Choice(["start", "end"]),
    help="Which snapshot of a run (default: end).",
)
@click.option("--project-id", help="Project of the runs (env: TRAIGENT_PROJECT_ID).")
@click.option(
    "--all-metrics",
    is_flag=True,
    help="Score every metric, not only the objectives.",
)
def snapshot_diff(
    first: str,
    second: str,
    store: str | None,
    phase: str | None,
    project_id: str | None,
    all_metrics: bool,
) -> None:
    """Show which inputs of two snapshots or runs differ.

    FIRST and SECOND are snapshot IDs (sha256:...) or run IDs found in your
    storage. Only names, counts, positions and scores are shown, never content.
    When both snapshots were taken after a run, scores of trials with the same
    configuration are listed apart; they never change the exit code.

    \b
    Git is shown as context and does not change the exit code.

    \b
    Exit codes: 0 no difference, 1 differences, 2 usage, 3 cannot tell.
    """
    try:
        found = [
            read_snapshot(
                target,
                store=store,
                phase=None if target.startswith("sha256:") else phase,
                project_id=project_id,
            )
            for target in (first, second)
        ]
        groups = compare_snapshots(
            found[0].snapshot,
            found[1].snapshot,
            reasons=(resolved_reasons(found[0])[1], resolved_reasons(found[1])[1]),
            unread_companions=any(side.companion_unread for side in found),
        )
        scores = compare_scores(
            found[0].snapshot, found[1].snapshot, all_metrics=all_metrics
        )
    except CheckoutError as exc:
        click.echo(f"Cannot tell: {exc}", err=True)  # no-echo-ok: fixed text
        raise click.exceptions.Exit(EXIT_CANNOT_TELL) from None  # no-echo-ok: constant
    except Exception:  # noqa: BLE001 - never the error text
        click.echo("Cannot tell: the snapshots could not be compared.", err=True)
        raise click.exceptions.Exit(EXIT_CANNOT_TELL) from None  # no-echo-ok: constant
    for side, resolved in zip(("First", "Second"), found, strict=True):
        click.echo(f"{side}: {resolved.snapshot.manifest_digest}")
        for note in resolved.notes:
            click.echo(f"  {note}")
        if resolved.parent_run_ref is not None:
            click.echo(f"  Restored from run: {resolved.parent_run_ref}")
    for group in groups:
        click.echo(f"{group.group}: {group.status}")
        for detail in group.details:
            click.echo(f"  {escape_text(detail)}")
    outside = [ran_outside_git(resolved.snapshot) for resolved in found]
    if outside[0] != outside[1] and any(g.status == "differs" for g in groups):
        click.echo(
            f"The {'first' if outside[0] else 'second'} run was outside a git "
            "project, so files above the agent's folder were not recorded."
        )
    click.echo("")
    click.echo("Git (context, not an input; it does not change the exit code):")
    for side, resolved in zip(("first", "second"), found, strict=True):
        click.echo(f"  {side}: {describe_git(resolved.snapshot)}")
    if scores is not None:
        click.echo("")
        click.echo("Scores (results, not inputs; they do not change the exit code):")
        for line in scores:
            click.echo(f"  {escape_text(line, limit=600)}")
    if any(group.status == "differs" for group in groups):
        raise click.exceptions.Exit(1)  # no-echo-ok: a constant exit code
    if any(group.status == "cannot tell" for group in groups):
        raise click.exceptions.Exit(EXIT_CANNOT_TELL)  # no-echo-ok: a constant
