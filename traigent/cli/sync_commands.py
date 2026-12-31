"""Top-level ``traigent sync`` command.

First-class, idempotent sync of locally-logged optimization runs to the
Traigent portal, following the ``wandb sync`` convention: running it with no
arguments prints a status summary (what is synced vs. still pending) and uploads
nothing; an already-synced, unchanged run is skipped so re-running never creates
duplicate portal experiments.

    traigent sync                 # status only — no upload
    traigent sync <session_id>    # sync one run (idempotent)
    traigent sync --all           # sync every run still pending
    traigent sync --dry-run ...   # validate + preview, upload nothing
    traigent sync --clean ...     # delete local only after a verified sync
"""

from __future__ import annotations

import json as json_module
import sys
from typing import Any

import click

from traigent.cloud.sync_manager import SyncManager
from traigent.config.types import TraigentConfig

_PENDING_STATES = {"unsynced", "partial", "failed"}


def _emit_session_warnings(result: dict[str, Any]) -> None:
    warnings = list(result.get("warnings") or [])
    if (
        not warnings
        and result.get("finalization_status") == "skipped_terminal_not_owned"
    ):
        current_status = result.get("finalization_current_status")
        status_detail = f" is {current_status}" if current_status else ""
        warnings.append(
            "Experiment finalization skipped: cloud experiment"
            f"{status_detail}; offline sync did not advance it to COMPLETED"
        )
    if result.get("finalization_status") == "status_unknown":
        warnings.append(
            "Experiment status unknown: the finalize reply did not state it; "
            "check the portal before treating this run as COMPLETED"
        )
    for warning in warnings:
        click.echo(f"   ⚠️  {warning}")


def _synced_session_id(result: dict[str, Any]) -> str:
    """Return the LOCAL session id SyncManager synced, or raise if it reported none.

    This must be the id of the row in **local** storage — both consumers key off
    local state: ``storage.load_session`` for ``--clean`` verification and
    ``cleanup_after_sync`` for deletion. It is deliberately *not* the cloud-side
    identity, which the same result carries separately as ``cloud_session_id``.
    Returning a canonical/cloud id here would make both local lookups miss.

    Downstream lookups (``--clean`` verification and cleanup) must key off the id
    the sync actually wrote, never the raw CLI argument. Substituting a default
    would silently reintroduce issue #2030: the sync_state lookup misses, nothing
    is verified, ``--clean`` deletes nothing and still exits 0. A result that
    claims success without a usable ``session_id`` is a contract violation, so it
    fails loudly here instead.

    The accepted contract is exact: a ``str`` that is non-empty and equal to its own
    ``strip()``. Anything else — absent, ``None``, non-``str``, empty, whitespace-only,
    or surrounded by whitespace — is rejected. Session ids are machine-generated
    (``local_storage.py``: ``f"{timestamp}_{safe_function}_{uuid4().hex[:8]}"``) and can
    never legitimately carry leading or trailing whitespace, so a padded id is always a
    contract violation. It is rejected rather than stripped, in either direction:
    ``load_session(" resolved-1 ")`` misses the real ``resolved-1`` row (``--clean``
    then deletes nothing and still exits 0), while silently stripping it would return an
    id the sync never actually wrote.
    """
    sid = result.get("session_id")
    if not isinstance(sid, str) or not sid.strip() or sid != sid.strip():
        raise ValueError(
            "Sync result reported status "
            f"{result.get('status')!r} but no usable 'session_id' (got {sid!r}); "
            "a session id must be a non-empty string with no surrounding whitespace. "
            "Refusing to verify or clean a run whose synced id is unknown."
        )
    return sid


def _resolve_api_key(api_key: str | None) -> str | None:
    if api_key:
        return api_key
    from traigent.config.backend_config import BackendConfig

    return BackendConfig.get_api_key()


def _print_status(sync_manager: SyncManager, *, as_json: bool) -> dict[str, Any]:
    status = sync_manager.get_sync_status()
    if as_json:
        click.echo(json_module.dumps(status, indent=2, default=str))
        return status

    click.echo("\n📊 Traigent sync status")
    click.echo("=" * 32)
    click.echo(f"Completed runs : {status['completed_sessions']}")
    click.echo(f"  ✅ synced    : {status.get('synced', 0)}")
    click.echo(f"  ⬆️  unsynced  : {status.get('unsynced', 0)}")
    click.echo(f"  ◐ partial    : {status.get('partial', 0)}")
    click.echo(f"  ❌ failed     : {status.get('failed', 0)}")
    pending = status.get("sync_eligible", 0)
    if pending:
        click.echo(f"\n💡 {pending} run(s) pending. Run `traigent sync --all` to push.")
    else:
        click.echo("\n✨ All completed runs are synced.")
    return status


def _emit_session_result(result: dict[str, Any], *, dry_run: bool) -> None:
    status = result.get("status")
    sid = result.get("session_id")
    if status == "success":
        if dry_run:
            click.echo(
                f"🔍 Ready to sync {sid} ({result.get('trials_converted', 0)} trials)"
            )
        else:
            click.echo(f"✅ Synced {sid}")
            if result.get("cloud_url"):
                click.echo(f"   Portal URL: {result['cloud_url']}")
    elif status == "already_synced":
        click.echo(f"⏭️  Skipped {sid} (already synced — use --force to re-upload)")
    else:
        click.echo(f"❌ {sid}: {status}")
        for error in result.get("errors", []):
            click.echo(f"   • {error}")
    _emit_session_warnings(result)


def _sync_one_session(
    sync_manager: SyncManager,
    session_id: str,
    *,
    dry_run: bool,
    force: bool,
    as_json: bool,
) -> tuple[list[str], bool]:
    """Sync one session; return ``(synced_ids, had_errors)``."""
    result = sync_manager.sync_session_to_cloud(
        session_id, dry_run=dry_run, force=force
    )
    if as_json:
        click.echo(json_module.dumps(result, indent=2, default=str))
    else:
        _emit_session_result(result, dry_run=dry_run)
    if result.get("status") in {"success", "already_synced"}:
        # Record the id SyncManager actually synced, not the raw argument:
        # downstream lookups (--clean verification) must use the resolved id.
        return [_synced_session_id(result)], False
    # A real sync that did not succeed is a failure — exit non-zero
    # so callers (CI, scripts) do not assume the session was uploaded.
    return [], not dry_run


def _sync_all_sessions(
    sync_manager: SyncManager, *, dry_run: bool, force: bool, as_json: bool
) -> tuple[list[str], bool]:
    """Sync every pending session; return ``(synced_ids, had_errors)``."""
    result = sync_manager.sync_all_sessions(dry_run, force=force)
    if as_json:
        click.echo(json_module.dumps(result, indent=2, default=str))
    else:
        click.echo(
            f"\n📈 Synced {result['synced_successfully']}, "
            f"skipped {result.get('skipped', 0)}, "
            f"errors {result['sync_errors']} "
            f"(of {result['eligible_sessions']} eligible)"
        )
        for session_result in result["session_results"]:
            _emit_session_result(session_result, dry_run=dry_run)
    synced_ids = [
        _synced_session_id(r)
        for r in result["session_results"]
        if r.get("status") in {"success", "already_synced"}
    ]
    return synced_ids, not dry_run and result.get("sync_errors", 0) > 0


def _clean_verified(sync_manager: SyncManager, synced_ids: list[str]) -> None:
    verified = _verified_synced(sync_manager, synced_ids)
    if verified:
        cleanup = sync_manager.cleanup_after_sync(verified, keep_backup=True)
        click.echo(
            f"🧹 Cleaned {cleanup['sessions_deleted']} synced run(s) (backed up first)."
        )


@click.command(name="sync")
@click.argument("session_id", required=False)
@click.option("--all", "sync_all", is_flag=True, help="Sync every pending run")
@click.option("--dry-run", is_flag=True, help="Preview without uploading")
@click.option(
    "--force", is_flag=True, help="Re-upload even if already synced and unchanged"
)
@click.option(
    "--clean",
    is_flag=True,
    help="Delete local copies of runs after a verified sync (backup kept)",
)
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output")
@click.option("--api-key", help="API key (else TRAIGENT_API_KEY / stored credentials)")
def sync_command(
    session_id: str | None,
    sync_all: bool,
    dry_run: bool,
    force: bool,
    clean: bool,
    as_json: bool,
    api_key: str | None,
) -> None:
    """Sync locally-logged optimization runs to the Traigent portal."""
    try:
        config = TraigentConfig.from_environment()
        api_key = _resolve_api_key(api_key)
        sync_manager = SyncManager(config, api_key)

        # No target → status only (wandb `sync` with no args). Needs no key.
        if not session_id and not sync_all:
            _print_status(sync_manager, as_json=as_json)
            return

        # Only real uploads require a key; status and --dry-run do not.
        if not api_key and not dry_run:
            click.echo(
                "❌ API key required for portal sync. Use --api-key or set "
                "TRAIGENT_API_KEY.",
                err=True,
            )
            click.echo("💡 Configure a key with `traigent auth login`.")
            sys.exit(1)

        if session_id:
            synced_ids, had_errors = _sync_one_session(
                sync_manager, session_id, dry_run=dry_run, force=force, as_json=as_json
            )
        else:
            synced_ids, had_errors = _sync_all_sessions(
                sync_manager, dry_run=dry_run, force=force, as_json=as_json
            )

        # --clean: delete local copies only for runs verified synced, with backup.
        if clean and not dry_run and synced_ids:
            _clean_verified(sync_manager, synced_ids)

        if had_errors:
            sys.exit(1)

    except Exception as e:  # noqa: BLE001 - CLI boundary surfaces a clean message
        click.echo(f"Error syncing to portal: {e}", err=True)
        sys.exit(1)


def _verified_synced(sync_manager: SyncManager, session_ids: list[str]) -> list[str]:
    """Keep only sessions whose persisted sync_state confirms a full sync."""
    verified: list[str] = []
    for sid in session_ids:
        session = sync_manager.storage.load_session(sid)
        if session and (session.sync_state or {}).get("status") == "synced":
            verified.append(sid)
    return verified


def register_sync_command(cli: click.Group) -> None:
    """Register the top-level ``traigent sync`` command on the CLI group."""
    cli.add_command(sync_command)
