"""Enhanced CLI interface for Traigent SDK."""

# Traceability: CONC-Layer-API CONC-Quality-Usability CONC-Quality-Maintainability FUNC-API-ENTRY REQ-API-001 SYNC-OptimizationFlow

from __future__ import annotations

import json
import math
import numbers
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn, cast

import click
from rich.console import Console
from rich.markup import escape
from rich.syntax import Syntax
from rich.table import Table

from traigent import get_version_info
from traigent.api.types import PresetSelection
from traigent.cli.auth_commands import auth
from traigent.cli.certify_commands import certify
from traigent.cli.checkout_command import checkout
from traigent.cli.egress_commands import register_egress_commands
from traigent.cli.hooks_commands import hooks
from traigent.cli.local_commands import register_local_commands
from traigent.cli.regression_commands import register_regression_commands
from traigent.cli.snapshot_diff_command import snapshot_diff
from traigent.cli.snapshot_history_commands import snapshot_copy, snapshot_log
from traigent.cli.sync_commands import register_sync_command
from traigent.cli.validation_types import ValidationResult
from traigent.config.types import accepted_algorithm_values
from traigent.security.redaction import (
    redact_mapping_for_log,
    redact_sensitive_text,
)
from traigent.storage.local_storage import LocalStorageManager, OptimizationSession
from traigent.utils.console import configure_stdout_encoding
from traigent.utils.logging import setup_logging
from traigent.utils.persistence import PersistenceManager, result_created_at
from traigent.utils.removed_params import (
    REMOVED_MOCK_PARAMETERS,
    removed_mock_parameter_message,
)
from traigent.utils.secure_path import (
    PathTraversalError,
    safe_open,
    safe_write_text,
    validate_user_path,
)
from traigent.utils.validation import OptimizationValidator
from traigent.visualization.plots import create_quick_plot

_OUTPUT_FILE_LABEL = "Output file"

console = Console()
# Failure output goes here so stdout stays data-only (Traigent#3266).
err_console = Console(stderr=True)

# Style constant for table headers
_TABLE_HEADER_STYLE = "bold magenta"

# Message constants to avoid duplication (SonarQube S1192)
_MSG_RESULTS_LIST_HINT = "Use 'traigent results list' to see available results"
_MSG_BEST_SCORE = "Best Score"
_MSG_TOTAL_TRIALS = "Total Trials"
_MSG_SUCCESS_RATE = "Success Rate"
_STYLE_HIGHLIGHT = "[yellow]"

# Disclaimer shown alongside a persisted result's advisory preset_selection
# field (display-only; no live preset-selection logic ships in the SDK).
_ADVISORY_SELECTION_NOTICE = (
    "advisory selection — no statistical certificate; results are task-local"
)


def _resolve_user_cli_path(
    path: Path,
    description: str,
    *,
    must_exist: bool = False,
    for_write: bool = False,
) -> Path:
    """Resolve a user-supplied CLI path relative to the caller's CWD."""
    try:
        resolved = validate_user_path(path.expanduser(), for_write=for_write)
        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"Path does not exist: {resolved}")
        return resolved
    except FileNotFoundError as exc:
        raise click.ClickException(f"{description} does not exist: {exc}") from exc
    except (PathTraversalError, ValueError) as exc:
        raise click.ClickException(f"{description} is not allowed: {exc}") from exc


def _print_optimization_header(
    file_path: str,
    algorithm: str,
    max_trials: int,
    timeout: float,
    max_total_examples: int | None,
    samples_include_pruned: bool,
) -> None:
    """Print the optimization header with configuration details."""
    console.print(f"\n[bold yellow]Running optimization on {file_path}[/bold yellow]")
    console.print(f"Algorithm: {algorithm}")
    console.print(f"Max trials: {max_trials}")
    if timeout:
        console.print(f"Timeout: {timeout}s")
    if max_total_examples is not None:
        status = "including" if samples_include_pruned else "excluding"
        console.print(
            f"Sample budget: {max_total_examples} examples ({status} pruned trials)"
        )
    elif not samples_include_pruned:
        console.print("Pruned trials will be excluded from the sample budget.")


def _find_optimizable_functions(
    module: Any, function_filter: str | None
) -> list[tuple[str, Any]]:
    """Find functions with @traigent.optimize decorator in a module."""
    from traigent.utils.module_loading import find_optimized_functions

    return find_optimized_functions(
        module, None if function_filter is None else [function_filter]
    )


def _build_optimize_kwargs(
    algorithm: str,
    max_trials: int,
    timeout: float,
    verbose: bool,
    samples_include_pruned: bool,
    max_total_examples: int | None,
    tvl_spec: str | None,
) -> dict[str, Any]:
    """Build keyword arguments for the optimize call."""
    optimize_kwargs: dict[str, Any] = {
        "algorithm": algorithm,
        "max_trials": max_trials,
        "timeout": timeout,
        "samples_include_pruned": samples_include_pruned,
    }
    if max_total_examples is not None:
        optimize_kwargs["max_total_examples"] = max_total_examples
    if tvl_spec:
        optimize_kwargs["tvl_spec"] = tvl_spec
    return optimize_kwargs


def _display_optimization_result(
    func_name: str,
    result: Any,
    persistence: PersistenceManager,
    algorithm: str,
    max_trials: int,
) -> None:
    """Display and save the optimization result for a single function."""
    best_score_str = (
        f"{result.best_score:.3f}" if result.best_score is not None else "N/A"
    )
    if getattr(result, "stop_reason", None) == "user_cancelled":
        console.print(
            "🛑 [yellow]Cancelled by user; results are partial.[/yellow] "
            f"Best score so far: [green]{best_score_str}[/green]"
        )
    else:
        console.print(f"✅ Best score: [green]{best_score_str}[/green]")
    console.print(f"   Best config: {redact_mapping_for_log(result.best_config)}")
    console.print(f"   Total trials: {len(result.trials)}")
    console.print(f"   Successful trials: {len(result.successful_trials)}")

    # Save result
    _save_result_announcing_replace(
        persistence, result, f"{func_name}_{algorithm}_{max_trials}"
    )


def _failed_run_reason(result: Any) -> str | None:
    """Why a function's run counts as failed, or None when it does not (#2823).

    A run is failed when its status is FAILED, or when it executed trials and
    none succeeded. A user-cancelled run keeps its partial-results handling.
    """
    if getattr(result, "stop_reason", None) == "user_cancelled":
        return None
    status = str(getattr(result, "status", "")).lower()
    if status.endswith("cancelled"):
        return None
    trials = getattr(result, "trials", None)
    successful = getattr(result, "successful_trials", None)
    # Only a run that recorded a trial failure counts: all-pruned or stopped
    # runs with nothing successful keep their previous handling.
    any_failure = any(
        getattr(t, "error_message", None)
        or str(getattr(t, "status", "")).lower().endswith("failed")
        for t in trials or ()
    )
    no_success = (
        bool(trials) and any_failure and successful is not None and len(successful) == 0
    )
    if status.endswith("failed") or no_success:
        first_error = next(
            (
                getattr(t, "error_message", None)
                for t in trials or ()
                if getattr(t, "error_message", None)
            ),
            None,
        )
        detail = (
            f"; first trial error: {redact_sensitive_text(str(first_error))}"
            if first_error
            else ""
        )
        count = len(trials or ())
        summary = (
            f"all {count} trials failed" if count else "the run failed (no trials ran)"
        )
        return f"{summary}{detail}"
    return None


def _save_result_announcing_replace(
    persistence: PersistenceManager, result: Any, result_name: str
) -> None:
    """Save ``result``; say so when it replaces an earlier result of that name."""
    if persistence.result_exists(result_name):
        console.print(
            f"   [yellow]Replacing the earlier saved result '{result_name}' "
            "(results are keyed by function name, algorithm and trial count)."
            "[/yellow]"
        )
    persistence.save_result(result, result_name)
    console.print(f"   Results saved as: {result_name}")


_MAX_ERROR_CHARS = 500
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def _safe_error_text(error: object, limit: int | None = _MAX_ERROR_CHARS) -> str:
    """Redacted, control-stripped, length-capped, markup-escaped error text."""
    text = _CONTROL_CHARS.sub("", redact_sensitive_text(str(error)))
    if limit is not None and len(text) > limit:
        text = text[:limit] + "... (truncated)"
    return str(escape(text))


def _display_failed_optimization_result(
    func_name: str,
    result: Any,
    reason: str,
    persistence: PersistenceManager,
    algorithm: str,
    max_trials: int,
) -> None:
    """Report a run whose trials all failed, without the success tick."""
    err_console.print(
        f"❌ [red]Error optimizing {escape(func_name)}: {_safe_error_text(reason)}[/red]"
    )
    for warning in getattr(result, "warnings", None) or []:
        err_console.print(
            f"   [yellow]{_safe_error_text(warning, limit=None)}[/yellow]"
        )
    _save_result_announcing_replace(
        persistence, result, f"{func_name}_{algorithm}_{max_trials}"
    )


def _display_optimization_summary(
    results: list[tuple[str, Any]], output_dir_resolved: Path
) -> None:
    """Display the final optimization summary table."""
    cancelled = [
        name
        for name, res in results
        if getattr(res, "stop_reason", None) == "user_cancelled"
    ]
    if cancelled:
        console.print(
            "\n[bold yellow]Optimization CANCELLED BY USER; results are "
            f"partial for {len(cancelled)} of {len(results)} function(s).[/bold yellow]"
        )
    else:
        console.print("\n[bold green]Optimization Complete![/bold green]")
    console.print(f"Total functions optimized: {len(results)}")
    console.print(f"Results saved to: {output_dir_resolved}")

    if not results:
        return

    table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    table.add_column("Function", style="cyan")
    table.add_column(_MSG_BEST_SCORE, justify="right")
    table.add_column("Best Config", style="green")
    table.add_column("Trials", justify="right")

    for func_name, result in results:
        # Truncate config if too long
        config_str = str(redact_mapping_for_log(result.best_config))
        if len(config_str) > 50:
            config_str = config_str[:47] + "..."

        table.add_row(
            func_name,
            (f"{result.best_score:.3f}" if result.best_score is not None else "N/A"),
            config_str,
            str(len(result.trials)),
        )

    console.print("\n[bold]Summary:[/bold]")
    console.print(table)


def _handle_no_optimizable_functions(function_filter: str | None) -> None:
    """Print error message when no optimizable functions are found."""
    if function_filter:
        err_console.print(
            f"[red]No optimizable function named '{function_filter}' found[/red]"
        )
    else:
        err_console.print(
            "[red]No functions with @traigent.optimize decorator found[/red]"
        )
    err_console.print(
        "\nMake sure your functions are decorated with @traigent.optimize"
    )


def _load_user_module(file_path_obj: Path) -> Any | None:
    """Load a Python file as a module. Returns the module or None on failure."""
    from traigent.utils.module_loading import ModuleSpecError, load_user_module

    try:
        return load_user_module(file_path_obj)
    except ModuleSpecError:
        err_console.print("[red]Error: Failed to load Python file[/red]")
        return None


def _resolve_output_dir(output_dir: str) -> Path:
    """Resolve and validate the output directory path."""
    resolved = _resolve_user_cli_path(
        Path(output_dir),
        "Output directory",
        for_write=True,
    )
    if resolved.exists() and not resolved.is_dir():
        raise click.ClickException(f"Output directory is not a directory: {resolved}")
    return resolved


def _require_finite_threshold(
    _ctx: click.Context, _param: click.Parameter, value: float
) -> float:
    """Reject NaN/inf, which ``FloatRange`` lets through."""
    if not math.isfinite(value):
        raise click.BadParameter(f"{value!r} is not a finite number")
    return value


def _parse_comma_separated_list(value: str | None) -> list[str] | None:
    """Parse a comma-separated string into a list of trimmed values."""
    if value is None:
        return None
    items = [item.strip() for item in value.split(",")]
    # A trailing or doubled comma is not a name; "f," means just "f".
    names = [item for item in items if item]
    if not names:
        # An explicit but empty filter must not silently widen to "everything".
        raise click.UsageError(f"expected at least one name in {value!r}")
    return names


def _filter_functions_by_objectives(
    discovered_functions: list[Any], objectives_filter: list[str]
) -> list[Any]:
    """Keep functions declaring a requested objective, comparing only those objectives."""
    import dataclasses

    selected = []
    for func_info in discovered_functions:
        requested = [obj for obj in func_info.objectives if obj in objectives_filter]
        if requested:
            selected.append(dataclasses.replace(func_info, objectives=requested))
    return selected


def _print_check_summary(
    discovered_functions: list[Any],
    passed_count: int,
    failed_count: int,
    results: list[Any],
) -> None:
    """Print the final validation summary for the check command."""
    console.print("\n[bold blue]📊 Validation Summary[/bold blue]")
    console.print(f"Total functions: {len(discovered_functions)}")
    console.print(f"[green]✅ Passed: {passed_count}[/green]")
    console.print(f"[red]❌ Failed: {failed_count}[/red]")

    # Show detailed results for failed functions
    failed_results = [r for r in results if r.should_block]
    if failed_results:
        console.print("\n[bold red]🚨 Failed Validations:[/bold red]")
        for result in failed_results:
            console.print(f"\n{result.get_detailed_report()}")


def _handle_check_exit(results: list[Any]) -> None:
    """Print the closing verdict for ``check`` and exit.

    Errors (nothing was compared) and genuine no-improvement results get
    different verdicts, and no verdict suggests skipping git hooks.
    """
    failed = [r for r in results if r.should_block]
    if not failed:
        console.print("\n[green]✅ All optimizations validated successfully![/green]")
        console.print("Optimized configurations are superior to default parameters")
        exit(0)

    errored = [r for r in failed if r.has_errors]
    regressed = [r for r in failed if not r.has_errors]
    err_console.print(
        f"\n[red]❌ Optimization validation failed for {len(failed)} function(s)[/red]"
    )
    if errored:
        names = ", ".join(r.function_name for r in errored)
        err_console.print(
            f"Validation could not complete for {len(errored)} function(s) "
            f"({names}); see the blocking issues above."
        )
        err_console.print(
            "Fix the issue above, or rerun with --dry-run to check decorator "
            "wiring only."
        )
    if regressed:
        names = ", ".join(r.function_name for r in regressed)
        err_console.print(
            f"Optimization does not improve over default parameters for "
            f"{len(regressed)} function(s): {names}"
        )
    exit(1)


def _print_check_header(module_path: str, threshold: float, dry_run: bool) -> None:
    """Print the header for the check command."""
    console.print("\n[bold blue]🔍 Traigent Optimization Validation[/bold blue]")
    console.print(f"Module: [cyan]{module_path}[/cyan]")
    console.print(f"Threshold: [yellow]{threshold:g}%[/yellow]")
    if dry_run:
        console.print(
            "[dim]Running in dry-run mode (no optimization will be executed)[/dim]"
        )


def _print_filter_info(
    function_filter: list[str] | None, objectives_filter: list[str] | None
) -> None:
    """Print filter information for the check command."""
    if function_filter:
        console.print(f"Functions: [green]{', '.join(function_filter)}[/green]")
    if objectives_filter:
        console.print(f"Objectives: [magenta]{', '.join(objectives_filter)}[/magenta]")


def _run_single_optimization(
    func_name: str,
    func: Any,
    optimize_kwargs: dict[str, Any],
    persistence: PersistenceManager,
    algorithm: str,
    max_trials: int,
    verbose: bool,
) -> tuple[str, Any] | None:
    """Run optimization for a single function. Returns (name, result) or None on error."""
    import traceback

    console.print(f"\n[bold blue]Optimizing: {func_name}[/bold blue]")
    try:
        import asyncio

        result = asyncio.run(func.optimize(**optimize_kwargs))
        failure = _failed_run_reason(result)
        if failure is not None:
            _display_failed_optimization_result(
                func_name, result, failure, persistence, algorithm, max_trials
            )
            return None
        _display_optimization_result(
            func_name, result, persistence, algorithm, max_trials
        )
        return (func_name, result)
    except Exception as e:
        console.print(
            f"❌ [red]Error optimizing {escape(func_name)}: {_safe_error_text(e)}[/red]"
        )
        if verbose:
            console.print(_safe_error_text(traceback.format_exc(), limit=None))
        return None


@click.group()
@click.version_option(
    version=get_version_info()["version"],
    prog_name="Traigent",
    message="%(prog)s %(version)s",
)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
@click.option("--debug", is_flag=True, help="Enable debug logging")
@click.option("--quiet", "-q", is_flag=True, help="Suppress all logging (errors only)")
def cli(verbose: bool, debug: bool, quiet: bool) -> None:
    """Traigent SDK - Open-source LLM optimization toolkit.

    Traigent makes it effortless to optimize your LLM applications with
    a simple decorator.

    \b
    Examples:
        traigent info              # Show version information
        traigent algorithms        # List available algorithms
        traigent --verbose info    # Verbose output
        traigent --quiet info      # Suppress logs
    """
    # Wrap stdout with UTF-8 encoding on Windows consoles that default to
    # narrow encodings (e.g. cp1252) to prevent UnicodeEncodeError from
    # unicode progress/status characters (issue #1321).
    configure_stdout_encoding()
    if quiet:
        setup_logging("ERROR")
    elif debug:
        setup_logging("DEBUG")
    elif verbose:
        setup_logging("INFO")
    else:
        setup_logging("WARNING")


@cli.command()
def quickstart() -> None:
    """Run the bundled mock-mode demo. No API keys, no LLM provider calls.

    Equivalent to ``python -m traigent.examples.quickstart`` — this is
    the canonical "first run" surface advertised on the website. LiteLLM
    may still attempt an import-time model-cost-map fetch from
    raw.githubusercontent.com (it falls back to bundled pricing data
    when offline); the guarantee is no provider spend, not zero
    outbound packets.
    """
    from traigent.examples.quickstart.__main__ import main as run_quickstart

    run_quickstart()


@cli.group("mcp")
def mcp_commands() -> None:
    """Run Traigent local MCP integrations."""


@mcp_commands.command("serve")
def mcp_serve() -> None:
    """Run the local stdio MCP server for coding agents.

    Requires the optional MCP dependency:
        pip install 'traigent[mcp]'
    """
    try:
        from traigent.mcp.server import run_stdio_server
    except ImportError as exc:
        raise click.ClickException(
            "The optional MCP dependency is not installed. "
            "Install it with: pip install 'traigent[mcp]'"
        ) from exc

    try:
        run_stdio_server()
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc


#: Features the local SDK always reports False because they run in the cloud.
_CLOUD_ONLY_FEATURES = frozenset({"tpe_optimization", "bayesian_optimization"})


def _has_traigent_credentials() -> bool:
    """True when the SDK would resolve a Traigent API key (env, login, dev key)."""
    from traigent.cloud.credential_manager import CredentialManager

    return CredentialManager.get_api_key_with_source()[0] is not None


@cli.command()
def info() -> None:
    """Show Traigent SDK version and system information."""
    version_info = get_version_info()

    console.print("\n[bold blue]Traigent SDK[/bold blue]")
    console.print(f"Version: [green]{version_info['version']}[/green]")
    console.print(f"Python: {version_info['python_version'].split()[0]}")
    console.print(f"Platform: {version_info['platform']}")

    # Features table
    console.print("\n[bold]Features:[/bold]")
    features_table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    features_table.add_column("Feature")
    features_table.add_column("Status")

    for feature, enabled in version_info["features"].items():
        if feature in _CLOUD_ONLY_FEATURES and not enabled:
            # Same message as `traigent algorithms`: these run in the Traigent
            # cloud, so "Disabled" contradicts that table (#2835).
            status = "[yellow]☁ Cloud only (requires login)[/yellow]"
        else:
            status = "[green]✓ Enabled[/green]" if enabled else "[red]✗ Disabled[/red]"
        features_table.add_row(feature.replace("_", " ").title(), status)

    console.print(features_table)

    # Integrations table
    console.print("\n[bold]Integrations:[/bold]")
    integrations_table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    integrations_table.add_column("Framework")
    integrations_table.add_column("Status")

    for framework, enabled in version_info["integrations"].items():
        status = (
            "[green]✓ Available[/green]"
            if enabled
            else "[yellow]○ Not installed (pip install traigent\\[integrations])[/yellow]"
        )
        integrations_table.add_row(framework.title(), status)

    console.print(integrations_table)
    console.print()


@cli.command()
def algorithms() -> None:
    """List public optimization algorithms accepted by SDK validation."""

    console.print("\n[bold blue]Available Optimization Algorithms[/bold blue]\n")

    table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    table.add_column("Algorithm", style="cyan")
    table.add_column("Availability")
    table.add_column("Notes")

    for name in accepted_algorithm_values():
        if name == "auto":
            availability = "[green]connected[/green]"
            notes = "Default cloud smart optimizer/TPE path when authenticated."
        elif name in {"grid", "random"}:
            availability = "[green]local[/green]"
            notes = "Runs in-process; can sync results when authenticated."
        elif _has_traigent_credentials():
            availability = "[yellow]connected[/yellow]"
            notes = "Accepted public smart name; routed through Traigent cloud."
        else:
            availability = "[yellow]requires login[/yellow]"
            notes = (
                "Accepted public smart name; routed through Traigent cloud. "
                "Run `traigent auth login` first."
            )

        table.add_row(name, availability, notes)

    console.print(table)
    console.print(
        "\n[dim]Runtime-only registry names are intentionally omitted here because "
        "they are not accepted by public SDK validation.[/dim]"
    )


def _list_bedrock_foundation_models(region: str | None) -> list[str]:
    """List Bedrock foundation model IDs without invoking any model."""
    try:
        import boto3
    except ImportError as exc:
        raise click.ClickException(
            "Bedrock model preflight requires the optional boto3 dependency. "
            "Install Traigent with the AWS extra or run with --provider anthropic "
            "for Anthropic API model-name validation."
        ) from exc

    client_kwargs = {"region_name": region} if region else {}
    try:
        client = boto3.client("bedrock", **client_kwargs)
        response = client.list_foundation_models()
    except Exception as exc:
        region_hint = f" in region '{region}'" if region else ""
        raise click.ClickException(
            f"Unable to list Bedrock foundation models{region_hint}: {exc}"
        ) from exc

    summaries = response.get("modelSummaries", [])
    model_ids = {
        str(summary["modelId"])
        for summary in summaries
        if isinstance(summary, dict) and summary.get("modelId")
    }
    return sorted(model_ids)


def _discover_model_ids(provider: str, refresh: bool, region: str | None) -> list[str]:
    """Return known model IDs for a provider."""
    normalized_provider = provider.lower()
    if normalized_provider == "bedrock":
        return _list_bedrock_foundation_models(region)

    from traigent.integrations.model_discovery import get_model_discovery
    from traigent.integrations.model_discovery.registry import list_registered_providers

    discovery = get_model_discovery(normalized_provider)
    if discovery is None:
        providers = sorted(["bedrock", *list_registered_providers()])
        raise click.ClickException(
            f"Unknown provider '{provider}'. Valid providers: {', '.join(providers)}"
        )
    return discovery.list_models(force_refresh=refresh)


def _is_known_model_id(
    provider: str,
    model_id: str,
    known_model_ids: list[str],
) -> bool:
    """Validate a model ID against the known provider surface."""
    normalized_provider = provider.lower()
    if normalized_provider == "bedrock":
        return model_id in known_model_ids

    from traigent.integrations.model_discovery import get_model_discovery

    discovery = get_model_discovery(normalized_provider)
    return bool(discovery and discovery.is_valid_model(model_id))


_LIVE_NOTE = (
    "Snapshot/shape check only: this does not confirm the model ID is live "
    "with the provider (no provider key, or no live catalog available)."
)


def _model_verdict(provider: str, model_id: str, valid: bool, live_ids) -> str:
    """Classify a --check result: live / not-live / snapshot-only / unknown-shape.

    The live catalog, when available, is authoritative: an id it lists is live
    even if the bundled snapshot/shape rules have not heard of it yet (#1813).
    Snapshot/shape rules decide only when no live list is available.
    """
    if provider == "bedrock":
        return "live" if valid else "unknown-shape"
    if live_ids:
        if model_id in live_ids or f"models/{model_id}" in live_ids:
            return "live"
        if not valid:
            return "unknown-shape"
        # Aliases and per-account fine-tunes are not listed by catalog endpoints.
        if model_id.endswith("-latest") or model_id.startswith("ft:"):
            return "snapshot-only"
        return "not-live"
    return "snapshot-only" if valid else "unknown-shape"


def _live_ids_for(provider: str):
    if provider == "bedrock":
        return None
    from traigent.integrations.model_discovery import get_model_discovery

    discovery = get_model_discovery(provider)
    live = getattr(discovery, "live_model_ids", None)
    return live() if callable(live) else None


def _print_model_ids(provider: str, region: str | None, model_ids: list[str]) -> None:
    """Print discovered model IDs in a compact table."""
    title = f"Known {provider} models"
    if region:
        title = f"{title} ({region})"
    console.print(f"\n[bold blue]{title}[/bold blue]")
    if not model_ids:
        console.print("[yellow]No models were discovered for this provider.[/yellow]")
        return

    table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    table.add_column("Model ID", style="cyan")
    for model_id in model_ids:
        table.add_row(model_id)
    console.print(table)


def _models_json_payload(
    provider: str,
    region: str | None,
    model_id: str | None,
    is_valid: bool | None,
    verdict: str | None,
    model_ids: list[str],
) -> dict[str, Any]:
    note: str | None
    if provider == "bedrock":
        note = (
            "Bedrock validation lists regional foundation models only; it does "
            "not invoke a model or prove account entitlement."
        )
    else:
        note = _LIVE_NOTE if verdict == "snapshot-only" else None
    return {
        "provider": provider,
        "region": region if provider == "bedrock" else None,
        "model": model_id,
        "valid": is_valid,
        "verdict": verdict,
        "models": model_ids,
        "note": note,
    }


def _print_model_check_result(
    provider: str, model_id: str, is_valid: bool | None, verdict: str | None
) -> None:
    if verdict == "not-live":
        console.print(
            f"\n[red]Model preflight failed:[/red] {model_id} is not in the "
            f"live {provider} catalog (retired or unavailable "
            "for this key)."
        )
    elif is_valid:
        label = "live" if verdict == "live" else "snapshot-only"
        console.print(f"\n[green]Model preflight passed ({label}):[/green] {model_id}")
        if verdict == "snapshot-only":
            console.print(f"[yellow]{_LIVE_NOTE}[/yellow]")
    else:
        console.print(
            f"\n[red]Model preflight failed:[/red] {model_id} is not in "
            f"the known {provider} model surface."
        )
        console.print(
            "[yellow]Pick a model from the table above or update your "
            "provider/model configuration before running optimization.[/yellow]"
        )


@cli.command(name="models")
@click.option(
    "--provider",
    "-p",
    default="anthropic",
    show_default=True,
    help=(
        "Provider to preflight. Use 'bedrock' for AWS Bedrock IDs, or one of the "
        "registered direct providers such as anthropic/openai/gemini/mistral."
    ),
)
@click.option(
    "--check",
    "--model",
    "model_id",
    default=None,
    help="Optional model ID to validate against the provider's known model list.",
)
@click.option(
    "--region",
    default=None,
    help="AWS region for Bedrock model discovery. Ignored for non-Bedrock providers.",
)
@click.option(
    "--refresh",
    is_flag=True,
    default=False,
    help="Bypass cached provider discovery when the provider supports it.",
)
@click.option(
    "--json",
    "output_json",
    is_flag=True,
    default=False,
    help="Output model preflight details as JSON for scripts.",
)
def models(
    provider: str,
    model_id: str | None,
    region: str | None,
    refresh: bool,
    output_json: bool,
) -> None:
    """List and validate model IDs before a first optimization run."""
    normalized_provider = provider.lower()
    model_ids = _discover_model_ids(normalized_provider, refresh, region)
    is_valid = (
        _is_known_model_id(normalized_provider, model_id, model_ids)
        if model_id
        else None
    )

    verdict = None
    if model_id:
        verdict = _model_verdict(
            normalized_provider,
            model_id,
            bool(is_valid),
            _live_ids_for(normalized_provider),
        )
        is_valid = verdict in {"live", "snapshot-only"}

    if output_json:
        payload = _models_json_payload(
            normalized_provider, region, model_id, is_valid, verdict, model_ids
        )
        click.echo(json.dumps(payload, indent=2))
    else:
        _print_model_ids(normalized_provider, region, model_ids)
        if model_id:
            _print_model_check_result(normalized_provider, model_id, is_valid, verdict)
        if normalized_provider == "bedrock":
            console.print(
                "\n[dim]Note: Bedrock preflight lists regional foundation models only; "
                "it does not invoke a model or prove account entitlement.[/dim]"
            )

    if is_valid is False:
        raise click.exceptions.Exit(1)


async def _run_optimizations(
    optimizable_functions: list[tuple[str, Any]],
    optimize_kwargs: dict[str, Any],
    persistence: Any,
    algorithm: str,
    max_trials: int,
    verbose: bool,
) -> tuple[list[tuple[str, Any]], list[str]]:
    import traceback

    results: list[tuple[str, Any]] = []
    failed_functions: list[str] = []
    for func_name, func in optimizable_functions:
        console.print(f"\n[bold blue]Optimizing: {func_name}[/bold blue]")
        try:
            result = await func.optimize(**optimize_kwargs)
            failure = _failed_run_reason(result)
            if failure is not None:
                _display_failed_optimization_result(
                    func_name, result, failure, persistence, algorithm, max_trials
                )
                failed_functions.append(func_name)
                continue
            _display_optimization_result(
                func_name, result, persistence, algorithm, max_trials
            )
            results.append((func_name, result))
        except Exception as e:
            err_console.print(
                f"❌ [red]Error optimizing {escape(func_name)}: "
                f"{_safe_error_text(e)}[/red]"
            )
            if verbose:
                err_console.print(_safe_error_text(traceback.format_exc(), limit=None))
            failed_functions.append(func_name)
    return results, failed_functions


@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--algorithm", "-a", default="grid", help="Optimization algorithm to use")
@click.option(
    "--max-trials", "-n", type=int, default=10, help="Maximum number of trials"
)
@click.option(
    "--max-total-examples",
    type=int,
    help="Global sample budget across all trials",
)
@click.option(
    "--samples-include-pruned/--samples-exclude-pruned",
    default=True,
    show_default=True,
    help="Include pruned trials when applying the sample budget",
)
@click.option("--timeout", "-t", type=float, help="Optimization timeout in seconds")
@click.option("--function", "-f", help="Specific function name to optimize")
@click.option(
    "--output-dir", "-o", default=".traigent", help="Directory to save results"
)
@click.option("--verbose", "-v", is_flag=True, help="Show detailed output")
@click.option(
    "--tvl-spec",
    type=click.Path(exists=True),
    help="Load configuration from a TVL spec",
)
def optimize(
    file_path: str,
    algorithm: str,
    max_trials: int,
    max_total_examples: int | None,
    samples_include_pruned: bool,
    timeout: float,
    function: str,
    output_dir: str,
    verbose: bool,
    tvl_spec: str | None,
) -> None:
    """Optimize a Python file containing @traigent.optimize decorators.

    This command will execute the optimization for functions decorated with
    @traigent.optimize in the specified Python file.

    \b
    Args:
        file_path: Path to Python file containing optimizable functions
    """
    import asyncio
    import sys
    import traceback
    from pathlib import Path

    _print_optimization_header(
        file_path,
        algorithm,
        max_trials,
        timeout,
        max_total_examples,
        samples_include_pruned,
    )

    # Resolve paths
    file_path_obj = _resolve_user_cli_path(
        Path(file_path), "File path", must_exist=True
    )
    output_dir_resolved = _resolve_output_dir(output_dir)

    # Add parent directory to Python path temporarily
    parent_dir = file_path_obj.parent
    sys.path.insert(0, str(parent_dir))

    try:
        module = _load_user_module(file_path_obj)
        if module is None:
            sys.exit(1)

        optimizable_functions = _find_optimizable_functions(module, function)
        if not optimizable_functions:
            _handle_no_optimizable_functions(function)
            sys.exit(1)

        console.print(
            f"\n[green]Found {len(optimizable_functions)} optimizable function(s)[/green]"
        )

        optimize_kwargs = _build_optimize_kwargs(
            algorithm,
            max_trials,
            timeout,
            verbose,
            samples_include_pruned,
            max_total_examples,
            tvl_spec,
        )
        persistence = PersistenceManager(str(output_dir_resolved))

        results, failed_functions = asyncio.run(
            _run_optimizations(
                optimizable_functions,
                optimize_kwargs,
                persistence,
                algorithm,
                max_trials,
                verbose,
            )
        )
        if results:
            _display_optimization_summary(results, output_dir_resolved)
        if failed_functions:
            err_console.print(
                f"\n[red]❌ {len(failed_functions)} function(s) failed to "
                f"optimize: {', '.join(failed_functions)}[/red]"
            )
            sys.exit(1)

    except Exception as e:
        err_console.print(f"[red]Error loading file: {_safe_error_text(e)}[/red]")
        if verbose:
            err_console.print(_safe_error_text(traceback.format_exc(), limit=None))
        sys.exit(1)
    finally:
        if str(parent_dir) in sys.path:
            sys.path.remove(str(parent_dir))


@cli.command()
@click.argument("dataset_path", type=click.Path(exists=True))
@click.option(
    "--objectives",
    "-o",
    multiple=True,
    help=(
        "Objective names to check (repeatable). Built-in and custom metric "
        "names are both accepted; each must be a string, and a repeated "
        "name produces a warning."
    ),
)
@click.option("--verbose", "-v", is_flag=True, help="Show detailed validation output")
@click.option(
    "--strict",
    is_flag=True,
    help=(
        "Deprecated no-op. Validation failures always exit nonzero now "
        "(Traigent#1721); kept only so existing --strict invocations keep working."
    ),
)
def validate(
    dataset_path: str,
    objectives: tuple[str, ...],
    verbose: bool,
    strict: bool,
) -> None:
    """Validate dataset format and optimization configuration.

    Exits nonzero whenever dataset or objective validation fails.
    """
    if strict:
        console.print(
            "[yellow]--strict is deprecated and has no effect; validation "
            "failures always exit nonzero.[/yellow]"
        )
    console.print(f"\n[bold blue]Validating Dataset: {dataset_path}[/bold blue]\n")

    from traigent.evaluators.base import _resolve_dataset_source
    from traigent.utils.exceptions import ValidationError
    from traigent.utils.validation import Validators

    # Step 1: Validate using runtime path resolution (same as traigent.optimize)
    # This ensures CLI validation matches runtime behavior
    try:
        resolved_path, _registry_entry = _resolve_dataset_source(dataset_path)
        console.print("✅ [green]Dataset path validation passed[/green]")
        if verbose:
            console.print(f"   Resolved path: {resolved_path}")
    except ValidationError as e:
        err_console.print("❌ [red]Dataset path validation failed[/red]")
        err_console.print(f"   [red]{e}[/red]")
        err_console.print(
            "\n[yellow]Hint:[/yellow] Dataset paths must reside under the current "
            "working directory or the path specified by TRAIGENT_DATASET_ROOT."
        )
        raise click.ClickException("Dataset validation failed") from e

    # Step 2: Validate dataset content format
    path_result = Validators.validate_dataset(dataset_path)

    if path_result.is_valid:
        console.print("✅ [green]Dataset content validation passed[/green]")
    else:
        err_console.print("❌ [red]Dataset content validation failed[/red]")

    if not path_result.is_valid:
        err_console.print(path_result.get_feedback())
    elif verbose:
        console.print(path_result.get_feedback())

    has_failure = not path_result.is_valid

    # Validate objectives if provided
    if objectives:
        obj_result = Validators.validate_objectives(list(objectives))

        if obj_result.is_valid:
            console.print("✅ [green]Objectives validation passed[/green]")
        else:
            err_console.print("❌ [red]Objectives validation failed[/red]")
            err_console.print(obj_result.get_feedback())
            has_failure = True

    if has_failure:
        raise click.ClickException("Dataset validation failed")


def _load_run_session(
    session_id: str | None, run_artifact: str | None
) -> dict[str, Any] | None:
    """Load the run's local session for ``report-example-map`` (or ``None``)."""
    if session_id and run_artifact:
        raise click.ClickException("Pass only one of --session-id and --run-artifact")
    if run_artifact:
        data = json.loads(Path(run_artifact).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise click.ClickException("Run artifact must be a JSON object")
        return data
    if session_id:
        from dataclasses import asdict

        from traigent.config.types import TraigentConfig
        from traigent.storage.local_storage import LocalStorageManager

        storage = LocalStorageManager(
            TraigentConfig.from_environment().get_local_storage_path()
        )
        session = storage.load_session(session_id)
        if session is None:
            raise click.ClickException("Session not found in local storage")
        return asdict(session)
    return None


@cli.command(name="report-example-map")
@click.option(
    "--dataset",
    "dataset_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to source dataset (.jsonl or .json)",
)
@click.option(
    "--output",
    "output_path",
    required=True,
    type=click.Path(),
    help="Output file path for example-content map JSON",
)
@click.option(
    "--session-id",
    default=None,
    help=(
        "Local session (from the local sessions list) of the run whose sent "
        "example ids should key the map. Exact; recommended."
    ),
)
@click.option(
    "--run-artifact",
    "run_artifact",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Exported session JSON (`traigent local export`) of the run to key by.",
)
@click.option(
    "--target",
    type=click.Choice(["connected", "synced"]),
    default=None,
    help=(
        "Which portal session the map is for. 'connected' keys by the ids the "
        "live run sent; 'synced' keys by the ids `traigent sync` uploads. A "
        "connected run later recovered through sync appears in the portal as a "
        "second session: pick it with --target synced. Default: connected for "
        "a connected run's session, else synced. A connected map is refused for "
        "runs recorded in privacy mode (they post no per-example ids); runs "
        "recorded before that marker existed keep the old behaviour."
    ),
)
@click.option(
    "--assume-full-dataset",
    is_flag=True,
    default=False,
    help=(
        "For runs recorded before row provenance existed: treat result positions "
        "as dataset rows. Use only if the run did not use dataset subsets. "
        "Artifacts written by direct `submit_result` callers (bypassing the "
        "session manager) also lack row provenance."
    ),
)
@click.option(
    "--dataset-identifier",
    default=None,
    help="Deprecated and ignored; ids now come from the run artifact.",
)
@click.option(
    "--validate-schema/--no-validate-schema",
    default=True,
    show_default=True,
    help="Validate generated map against example_content_map_schema",
)
def report_example_map(
    dataset_path: str,
    output_path: str,
    session_id: str | None,
    run_artifact: str | None,
    target: str | None,
    assume_full_dataset: bool,
    dataset_identifier: str | None,
    validate_schema: bool,
) -> None:
    """Generate local-only example-content map for report enrichment."""
    from traigent.reporting.example_map import (
        build_example_content_map,
        validate_example_content_map,
    )

    try:
        # Resolved against the caller's CWD, never the SDK install dir: on an
        # installed SDK that is site-packages, which rejected every project
        # file (#2511, the sibling #1244 missed).
        resolved_dataset = _resolve_user_cli_path(
            Path(dataset_path),
            "Dataset file",
            must_exist=True,
        )
        resolved_output = _resolve_user_cli_path(
            Path(output_path),
            _OUTPUT_FILE_LABEL,
            for_write=True,
        )
        resolved_output.parent.mkdir(parents=True, exist_ok=True)

        run_session = _load_run_session(session_id, run_artifact)
        if run_session is None:
            console.print(
                "[yellow]Note: no --session-id/--run-artifact given; keys are "
                "example_<index>. Runs with content-identity keys or custom "
                "evaluators send other ids and will not match.[/yellow]"
            )
        if run_session is not None:
            from traigent.reporting.example_map import resolve_map_target

            used = resolve_map_target(run_session, target)
            other = "synced" if used == "connected" else "connected"
            console.print(
                f"Target: {used} portal session (use --target {other} for the "
                f"{other} one)."
            )
        payload = build_example_content_map(
            resolved_dataset,
            dataset_identifier=dataset_identifier,
            run_session=run_session,
            target=target,
            assume_full_dataset=assume_full_dataset,
        )
        if validate_schema:
            errors = validate_example_content_map(payload)
            if errors:
                raise click.ClickException(
                    f"Generated map failed schema validation: {errors[0]}"
                )

        serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        safe_write_text(resolved_output, serialized, resolved_output.parent)
    except click.ClickException:
        raise
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc

    console.print("\n[bold green]Example map generated successfully[/bold green]")
    console.print(f"Dataset: {resolved_dataset}")
    console.print(f"Output: {resolved_output}")
    console.print(f"Schema version: {payload['schema_version']}")
    console.print(f"Dataset fingerprint: {payload['dataset_fingerprint']}")
    console.print(f"Examples mapped: {len(payload['example_map'])}")
    console.print(
        "[dim]Local-only flow: generated file stays client-side unless you share it.[/dim]"
    )


# -----------------------------------------------------------------------------
# Helper functions for results commands (reduces cognitive complexity - S3776)
# -----------------------------------------------------------------------------


def _format_metric_value(value: Any) -> str:
    """Format a metric value for display."""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _format_best_score(value: Any) -> str:
    """Format best score with null-safe fallback."""
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return "N/A"


def _format_diff_colored(diff: float, fmt: str = ".4f") -> str:
    """Format a numeric diff with color coding (green=positive, red=negative)."""
    if diff > 0:
        return f"[green]+{diff:{fmt}}[/]"
    if diff < 0:
        return f"[red]{diff:{fmt}}[/]"
    return f"{diff:+{fmt}}"


def _visible_metric_names(*metric_sets: dict[str, Any] | None) -> list[str]:
    """Return sorted non-internal metric names across one or more metric dicts."""
    names = {
        metric
        for metrics in metric_sets
        for metric in (metrics or {})
        if not metric.startswith("_")
    }
    return sorted(names)


def _format_metric_diff(m1: Any, m2: Any) -> str:
    """Format the delta between two metric values when both are numeric."""
    if isinstance(m1, (int, float)) and isinstance(m2, (int, float)):
        return f"{m2 - m1:+.4f}"
    return "-"


def _consistency_summary_line(result: Any) -> str | None:
    """The per-example consistency line, or None when nothing was recorded.

    A stored report that cannot be read yields a one-line note instead of an
    error: showing a result must never fail on this optional section.
    """
    accessor = getattr(result, "example_consistency", None)
    if not callable(accessor):
        return None
    from traigent.utils.example_consistency import (
        format_consistency_line,
        normalize_stored_report,
    )

    unreadable = "Repeat outcomes: the stored report is unreadable and was skipped"
    stored = getattr(result, "example_consistency_report", None)
    if stored is None:
        return None
    try:
        if normalize_stored_report(stored) is None:
            return unreadable
        report = accessor()
        if not isinstance(report, dict):
            return None
        return format_consistency_line(report, "winner")
    except Exception:  # noqa: BLE001 - this optional line never changes the exit code
        return unreadable


def _print_result_summary(result: Any) -> None:
    """Print the summary section of a result."""
    console.print("[bold]Summary[/bold]")
    summary_table = Table(show_header=False, box=None)
    summary_table.add_column("Key", style="dim")
    summary_table.add_column("Value")

    summary_table.add_row("Function", getattr(result, "function_name", "unknown"))
    summary_table.add_row("Algorithm", getattr(result, "algorithm", "unknown"))
    summary_table.add_row(_MSG_TOTAL_TRIALS, str(len(result.trials)))
    summary_table.add_row("Successful Trials", str(len(result.successful_trials or [])))
    summary_table.add_row(_MSG_BEST_SCORE, _format_best_score(result.best_score))
    summary_table.add_row("Stop Reason", result.stop_reason or "unknown")
    if hasattr(result, "duration") and result.duration:
        summary_table.add_row("Duration", f"{result.duration:.1f}s")
    preset_selection = getattr(result, "preset_selection", None)
    if preset_selection is not None:
        summary_table.add_row(
            "Preset Selection",
            f"{preset_selection.preset_name} ({preset_selection.selection_grade})",
        )

    console.print(summary_table)
    consistency_line = _consistency_summary_line(result)
    if consistency_line is not None:
        console.print(consistency_line, markup=False)
    if preset_selection is not None:
        console.print(f"[dim]{_ADVISORY_SELECTION_NOTICE}[/dim]")


def _print_config_json(
    config: dict[str, Any] | None, title: str = "Best Configuration"
) -> None:
    """Print a config dict as formatted JSON."""
    console.print(f"\n[bold]{title}[/bold]")
    if config:
        config_syntax = Syntax(
            json.dumps(redact_mapping_for_log(config), indent=2),
            "json",
            theme="monokai",
        )
        console.print(config_syntax)
    else:
        console.print("[yellow]No best configuration found[/yellow]")


def _print_metrics_table(metrics: dict[str, Any] | None) -> None:
    """Print a metrics table, filtering out internal metrics."""
    if not metrics:
        return
    console.print("\n[bold]Best Metrics[/bold]")
    metrics_table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    metrics_table.add_column("Metric")
    metrics_table.add_column("Value", justify="right")
    for metric in _visible_metric_names(metrics):
        metrics_table.add_row(metric, _format_metric_value(metrics.get(metric)))
    console.print(metrics_table)


def _print_preset_selection(selection: PresetSelection | None) -> None:
    """Print advisory preset selection details."""
    if selection is None:
        return

    console.print("\n[bold]Preset Selection[/bold]")
    table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Preset", selection.preset_name)
    table.add_row("Grade", selection.selection_grade)
    table.add_row("Status", selection.status)
    table.add_row("Rationale", selection.selection_rationale)
    if selection.selected_trial_indices:
        table.add_row(
            "Trial Index",
            ", ".join(str(index) for index in selection.selected_trial_indices),
        )
    console.print(table)
    if selection.selected_config is not None:
        _print_config_json(selection.selected_config, "Advisory Selected Configuration")
    elif selection.selected_configs:
        console.print("\n[bold]Advisory Selected Configurations[/bold]")
        for index, config in enumerate(selection.selected_configs, 1):
            console.print(f"[dim]#{index}[/dim]")
            console.print(
                Syntax(
                    json.dumps(redact_mapping_for_log(config), indent=2),
                    "json",
                    theme="monokai",
                )
            )
    console.print(f"[dim]{_ADVISORY_SELECTION_NOTICE}[/dim]")


def _print_trials_table(trials: list[Any], max_display: int = 50) -> None:
    """Print a table of trials with config and score."""
    if not trials:
        return
    console.print(f"\n[bold]All Trials ({len(trials)})[/bold]")
    trials_table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    trials_table.add_column("#", justify="right")
    trials_table.add_column("Config")
    trials_table.add_column("Score", justify="right")
    trials_table.add_column("Status")

    for i, trial in enumerate(trials[:max_display], 1):
        config_str = str(redact_mapping_for_log(trial.config))
        if len(config_str) > 40:
            config_str = config_str[:37] + "..."
        primary_score = trial.metrics.get("overall") or trial.metrics.get("score")
        score_str = f"{primary_score:.4f}" if primary_score is not None else "N/A"
        status = getattr(trial, "status", "completed")
        trials_table.add_row(str(i), config_str, score_str, status)

    console.print(trials_table)
    if len(trials) > max_display:
        console.print(f"[dim]... and {len(trials) - max_display} more trials[/dim]")


def _build_comparison_summary_table(r1: Any, r2: Any, name1: str, name2: str) -> Table:
    """Build the main comparison summary table."""
    table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    table.add_column("Metric", style="bold")
    table.add_column(name1, style="cyan")
    table.add_column(name2, style="green")
    table.add_column("Δ", justify="right")

    # Best score
    if r1.best_score is not None and r2.best_score is not None:
        score_diff = r2.best_score - r1.best_score
        diff_col = _format_diff_colored(score_diff)
    else:
        diff_col = "N/A"
    table.add_row(
        _MSG_BEST_SCORE,
        _format_best_score(r1.best_score),
        _format_best_score(r2.best_score),
        diff_col,
    )

    # Trials count
    r1_total, r2_total = len(r1.trials), len(r2.trials)
    table.add_row(
        _MSG_TOTAL_TRIALS, str(r1_total), str(r2_total), str(r2_total - r1_total)
    )

    # Success rate
    sr1 = len(r1.successful_trials or []) / max(r1_total, 1)
    sr2 = len(r2.successful_trials or []) / max(r2_total, 1)
    table.add_row(
        _MSG_SUCCESS_RATE,
        f"{sr1:.1%}",
        f"{sr2:.1%}",
        _format_diff_colored(sr2 - sr1, ".1%"),
    )

    return table


def _build_config_comparison_table(
    config1: dict[str, Any] | None,
    config2: dict[str, Any] | None,
    name1: str,
    name2: str,
) -> Table:
    """Build a config comparison table highlighting differences."""
    config_table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    config_table.add_column("Parameter")
    config_table.add_column(name1)
    config_table.add_column(name2)

    all_keys = set((config1 or {}).keys()) | set((config2 or {}).keys())
    for key in sorted(all_keys):
        v1 = (config1 or {}).get(key, "-")
        v2 = (config2 or {}).get(key, "-")
        style = _STYLE_HIGHLIGHT if v1 != v2 else ""
        config_table.add_row(key, f"{style}{v1}[/]", f"{style}{v2}[/]")

    return config_table


def _build_metrics_comparison_table(
    metrics1: dict[str, Any] | None,
    metrics2: dict[str, Any] | None,
    name1: str,
    name2: str,
) -> Table | None:
    """Build a metrics comparison table, or None if no metrics."""
    if not metrics1 and not metrics2:
        return None

    metrics_table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    metrics_table.add_column("Metric")
    metrics_table.add_column(name1, justify="right")
    metrics_table.add_column(name2, justify="right")
    metrics_table.add_column("Δ", justify="right")

    for metric in _visible_metric_names(metrics1, metrics2):
        m1 = (metrics1 or {}).get(metric)
        m2 = (metrics2 or {}).get(metric)
        metrics_table.add_row(
            metric,
            _format_metric_value(m1) if m1 else "-",
            _format_metric_value(m2) if m2 else "-",
            _format_metric_diff(m1, m2),
        )

    return metrics_table


def _parse_weights(weights_str: str) -> dict[str, float]:
    """Parse and normalize weight string like 'accuracy=0.7,cost=0.3'.

    Returns the weights normalized to sum to 1. Raises ``click.ClickException``
    naming the offending token for a malformed pair, a duplicate metric, or a
    weight that is negative or not finite, or when all weights are zero
    (such weights produce meaningless scores).
    """
    weight_dict: dict[str, float] = {}
    for raw_pair in weights_str.split(","):
        pair = raw_pair.strip()
        key, sep, value = pair.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key or not value:
            raise click.ClickException(
                f"Invalid weights format at '{pair}'. "
                "Use format: --weights accuracy=0.7,cost=0.3"
            )
        try:
            weight = float(value)
        except ValueError:
            raise click.ClickException(
                f"Invalid weight '{value}' for '{key}': not a number"
            ) from None
        if not math.isfinite(weight) or weight < 0:
            raise click.ClickException(
                f"Invalid weight '{value}' for '{key}': must be a finite number >= 0"
            )
        if key in weight_dict:
            raise click.ClickException(f"Duplicate weight for '{key}'")
        weight_dict[key] = weight

    total = sum(weight_dict.values())
    if total <= 0:
        raise click.ClickException(
            "Invalid weights: at least one weight must be greater than 0"
        )
    return {k: v / total for k, v in weight_dict.items()}


def _declared_result_orientations(result: Any) -> dict[str, str]:
    """Per-objective orientations the run recorded in its objective schema."""
    metadata = getattr(result, "metadata", None)
    schema = metadata.get("objective_schema") if isinstance(metadata, dict) else None
    definitions = (
        schema.get("objectives")
        if isinstance(schema, dict)
        else getattr(schema, "objectives", None)
    )
    declared: dict[str, str] = {}
    for definition in definitions or []:
        if isinstance(definition, dict):
            name, orientation = definition.get("name"), definition.get("orientation")
        else:
            name = getattr(definition, "name", None)
            orientation = getattr(definition, "orientation", None)
        if isinstance(name, str) and orientation in ("maximize", "minimize"):
            declared[name] = orientation
    return declared


def _calculate_trial_score(
    trial: Any,
    weight_dict: dict[str, float],
    orientations: dict[str, str] | None = None,
) -> float | None:
    """Calculate weighted score for a trial. Returns None if no valid metrics.

    Minimize-oriented metrics (cost, latency, ...) subtract from the score so a
    higher score is always better. A metric with no declared orientation and no
    SDK-owned default raises ``ValueError`` rather than being guessed.
    """
    if not trial.metrics:
        return None

    from traigent.core.objective_directions import resolve_objective_orientation

    score = 0.0
    has_metrics = False
    for metric, weight in weight_dict.items():
        metric_value = trial.metrics.get(metric)
        if isinstance(metric_value, (int, float)) and not isinstance(
            metric_value, bool
        ):
            orientation = resolve_objective_orientation(
                metric, (orientations or {}).get(metric)
            )
            sign = -1.0 if orientation == "minimize" else 1.0
            score += sign * weight * float(metric_value)
            has_metrics = True

    return score if has_metrics else None


def _build_rerank_table(
    scored_trials: list[tuple[float, Any]], top_n: int = 5
) -> Table:
    """Build a table showing top re-ranked configurations."""
    table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    table.add_column("Rank", justify="right")
    table.add_column("New Score", justify="right")
    table.add_column("Original Score", justify="right")
    table.add_column("Config")

    for i, (new_score, trial) in enumerate(scored_trials[:top_n], 1):
        config_str = json.dumps(redact_mapping_for_log(trial.config), default=str)
        if len(config_str) > 50:
            config_str = config_str[:47] + "..."
        orig_score_val = trial.metrics.get("overall") or trial.metrics.get("score")
        orig_score = f"{orig_score_val:.4f}" if orig_score_val is not None else "N/A"
        table.add_row(str(i), f"{new_score:.4f}", orig_score, config_str)

    return table


def _local_session_algorithm(session: OptimizationSession) -> str:
    """Extract the closest algorithm label from a v2 local session."""
    optimization_config = session.optimization_config or {}
    if not isinstance(optimization_config, dict):
        return "local"
    algorithm = (
        optimization_config.get("algorithm")
        or optimization_config.get("optimizer")
        or optimization_config.get("strategy")
    )
    return str(algorithm) if algorithm else "local"


def _local_session_success_rate(session: OptimizationSession) -> float:
    completed_trials = session.completed_trials or len(session.trials or [])
    if completed_trials <= 0:
        return 0.0
    successful_trials = len(
        [trial for trial in (session.trials or []) if trial.error is None]
    )
    return successful_trials / completed_trials


def _local_session_to_result_info(session: OptimizationSession) -> dict[str, Any]:
    completed_trials = session.completed_trials or len(session.trials or [])
    # session.total_trials is the recorded-trial count and is reconciled on
    # load (#2032), so the fallback is now belt-and-braces for sessions built
    # in memory rather than read from disk.
    total_trials = session.total_trials or completed_trials
    return {
        "name": f"local:{session.session_id}",
        "function_name": session.function_name,
        "algorithm": _local_session_algorithm(session),
        "best_score": session.best_score,
        "total_trials": total_trials,
        "success_rate": _local_session_success_rate(session),
        "created_at": session.created_at,
        "status": session.status,
        "_source": "local_session",
    }


def _list_local_session_results(
    storage_dir: str | None,
) -> tuple[list[dict[str, Any]], Path]:
    local_storage = LocalStorageManager(storage_dir)
    results = [
        _local_session_to_result_info(session)
        for session in local_storage.list_sessions()
    ]
    return results, local_storage.storage_path


def _merge_result_infos(
    legacy_results: list[dict[str, Any]],
    local_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged_by_name: dict[str, dict[str, Any]] = {}
    for result_info in [*legacy_results, *local_results]:
        merged_by_name[result_info["name"]] = result_info
    merged = list(merged_by_name.values())
    merged.sort(key=result_created_at, reverse=True)
    return merged


_LOCAL_RESULT_PREFIX = "local:"


def _local_session_duration(session: OptimizationSession) -> float | None:
    """Seconds between the stored created/updated stamps, or None if unusable."""
    try:
        start = datetime.fromisoformat(str(session.created_at))
        end = datetime.fromisoformat(str(session.updated_at))
        seconds = (end - start).total_seconds()
    except (TypeError, ValueError):  # silent-ok: unusable stamps, no duration
        return None
    return seconds if seconds >= 0 else None


def _session_to_result_view(
    session: OptimizationSession, storage: LocalStorageManager | None = None
) -> Any:
    """Adapt a v2 local session to the result shape the results commands read.

    Objectives, orientation and duration come from the stored session; nothing
    is invented (an undeclared orientation stays absent).
    """
    from types import SimpleNamespace

    storage = storage or LocalStorageManager(None)
    config = session.optimization_config
    objective = storage._resolve_primary_objective_name(config)
    orientation = storage._resolve_primary_objective_orientation(config, objective)
    metadata = dict(session.metadata or {})
    if orientation is not None:
        orientations = dict(metadata.get("objective_orientations") or {})
        orientations.setdefault(objective, orientation)
        metadata["objective_orientations"] = orientations

    trials = [
        SimpleNamespace(
            trial_id=trial.trial_id,
            config=dict(trial.config or {}),
            metrics={objective: trial.score} if trial.score is not None else {},
            status="failed" if trial.error is not None else "completed",
            error=trial.error,
        )
        for trial in (session.trials or [])
    ]
    best_metrics = (
        {objective: session.best_score} if session.best_score is not None else {}
    )
    return SimpleNamespace(
        function_name=session.function_name,
        algorithm=_local_session_algorithm(session),
        trials=trials,
        successful_trials=[t for t in trials if t.status == "completed"],
        success_rate=_local_session_success_rate(session),
        best_config=session.best_config,
        best_score=session.best_score,
        best_metrics=best_metrics,
        stop_reason=session.status,
        objectives=[objective],
        metadata=metadata,
        duration=_local_session_duration(session),
    )


def _load_cli_result(result_name: str, storage_dir: str | None) -> Any:
    """Load a result by any name ``traigent results list`` prints.

    Saved results resolve through ``PersistenceManager``; ``local:<session_id>``
    rows (and a bare session id) resolve through the local session store.
    Raises ``FileNotFoundError`` when neither store has the name.
    """
    is_local_name = result_name.startswith(_LOCAL_RESULT_PREFIX)
    if not is_local_name:
        try:
            return PersistenceManager(storage_dir or ".traigent").load_result(
                result_name
            )
        except FileNotFoundError:  # silent-ok: falls through to session store
            pass
    session_id = result_name.removeprefix(_LOCAL_RESULT_PREFIX)
    local_storage = LocalStorageManager(storage_dir)
    try:
        session = local_storage.load_session(session_id)
    except Exception:  # noqa: BLE001 - an unreadable id is simply not found
        session = None
    if session is None:
        raise FileNotFoundError(result_name)
    return _session_to_result_view(session, local_storage)


def _result_not_found_error(result_name: str) -> click.ClickException:
    """The shared not-found failure: stderr message, exit 1, no path echoed."""
    return click.ClickException(
        f"Result '{result_name}' not found. {_MSG_RESULTS_LIST_HINT}"
    )


@cli.group()
def results() -> None:
    """Browse, compare, and manage optimization results.

    \b
    Examples:
        traigent results list                    # List all runs
        traigent results show my_run             # Show detailed view
        traigent results compare run1 run2       # Side-by-side comparison
        traigent results rerank my_run --weights accuracy=0.8,cost=0.2
        traigent results export-failures my_run --dataset eval.jsonl --out regressions.jsonl
    """
    pass


def _result_status_label(status: Any) -> str:
    """Status text for the results list; never guesses for legacy results."""
    if isinstance(status, str) and status.strip():
        return status.strip().lower()
    return "unknown"


@results.command("list")
@click.option("--storage-dir", "-d", default=None, help="Traigent storage directory")
def results_list(storage_dir: str | None) -> None:
    """List all optimization results with summary."""
    console.print("\n[bold blue]Traigent Optimization Results[/bold blue]\n")

    legacy_storage_dir = storage_dir or ".traigent"
    persistence = PersistenceManager(legacy_storage_dir)
    legacy_results = persistence.list_results()
    if persistence.last_skipped_results:
        console.print(
            f"[yellow]{persistence.last_skipped_results} result(s) unreadable "
            f"in {escape(str(persistence.base_dir))}: "
            f"{escape(', '.join(persistence.last_skipped_result_names))}[/yellow]"
        )
    local_results, local_storage_path = _list_local_session_results(storage_dir)
    all_results = _merge_result_infos(legacy_results, local_results)

    if not all_results:
        console.print("[yellow]No optimization results found[/yellow]")
        console.print(f"Results are stored in: {persistence.base_dir}")
        console.print(f"Local sessions are stored in: {local_storage_path}")
        return

    # Create results table with no_wrap to prevent truncation
    table = Table(show_header=True, header_style=_TABLE_HEADER_STYLE)
    table.add_column("Name", style="cyan", no_wrap=True, min_width=20)
    table.add_column("Function", style="green", no_wrap=True, min_width=15)
    table.add_column("Algorithm", no_wrap=True)
    table.add_column(_MSG_BEST_SCORE, justify="right")
    table.add_column("Trials", justify="right")
    table.add_column(_MSG_SUCCESS_RATE, justify="right")
    table.add_column("Status")
    table.add_column("Date", style="dim")

    for result_info in all_results:
        best_score = result_info.get("best_score")
        success_rate = result_info.get("success_rate")
        # A field missing from a hand-edited or partly written result shows
        # N/A; it must not hide the other results (#3131) or read as 0.0%.
        table.add_row(
            str(result_info.get("name", "N/A")),
            str(result_info.get("function_name") or "N/A"),
            str(result_info.get("algorithm") or "N/A"),
            (f"{best_score:.3f}" if _is_finite_real(best_score) else "N/A"),
            str(result_info.get("total_trials", "N/A")),
            (f"{success_rate:.1%}" if _is_finite_real(success_rate) else "N/A"),
            _result_status_label(result_info.get("status")),
            result_created_at(result_info).split("T")[0],  # Just date part
        )

    console.print(table)
    if local_results:
        console.print(
            f"\n[dim]Local session rows are loaded from: {local_storage_path}[/dim]"
        )


def _is_finite_real(value: Any) -> bool:
    """True for a finite real number that is not a bool."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@results.command("show")
@click.argument("result_name")
@click.option(
    "--storage-dir",
    "-d",
    default=None,
    help="Traigent storage directory (default: same as 'results list')",
)
@click.option("--trials", "-t", is_flag=True, help="Show all trial details")
def results_show(result_name: str, storage_dir: str | None, trials: bool) -> None:
    """Show detailed view of a specific optimization run.

    \b
    Examples:
        traigent results show my_run              # Summary view
        traigent results show my_run --trials     # Include all trials
    """
    console.print(f"\n[bold blue]Optimization Result: {result_name}[/bold blue]\n")

    try:
        result = _load_cli_result(result_name, storage_dir)

        _print_result_summary(result)
        _print_config_json(result.best_config)
        _print_metrics_table(result.best_metrics)
        _print_preset_selection(getattr(result, "preset_selection", None))

        if trials:
            _print_trials_table(result.trials)

    except FileNotFoundError as e:
        raise _result_not_found_error(result_name) from e
    except Exception as e:
        raise click.ClickException(f"Error loading result ({type(e).__name__})") from e


@results.command("compare")
@click.argument("result1")
@click.argument("result2")
@click.option(
    "--storage-dir",
    "-d",
    default=None,
    help="Traigent storage directory (default: same as 'results list')",
)
def results_compare(result1: str, result2: str, storage_dir: str | None) -> None:
    """Compare two optimization runs side-by-side.

    \b
    Examples:
        traigent results compare run_v1 run_v2
    """
    console.print(f"\n[bold blue]Comparing: {result1} vs {result2}[/bold blue]\n")

    try:
        r1 = _load_cli_result(result1, storage_dir)
        r2 = _load_cli_result(result2, storage_dir)

        # Summary comparison table
        summary_table = _build_comparison_summary_table(r1, r2, result1, result2)
        console.print(summary_table)

        # Config comparison
        console.print("\n[bold]Best Configurations[/bold]")
        config_table = _build_config_comparison_table(
            r1.best_config, r2.best_config, result1, result2
        )
        console.print(config_table)

        # Metrics comparison
        metrics_table = _build_metrics_comparison_table(
            r1.best_metrics, r2.best_metrics, result1, result2
        )
        if metrics_table:
            console.print("\n[bold]Metrics Comparison[/bold]")
            console.print(metrics_table)

    except FileNotFoundError as e:
        raise click.ClickException(f"Result not found. {_MSG_RESULTS_LIST_HINT}") from e
    except Exception as e:
        raise click.ClickException(
            f"Error comparing results ({type(e).__name__})"
        ) from e


def _is_rerank_eligible(trial: Any, primary: str, recorded_mode: Any) -> bool:
    from traigent.core.result_selection import _is_ranking_eligible

    if recorded_mode not in ("legacy", "warn", "strict"):
        return True
    eligible, unknown, _codes = _is_ranking_eligible(trial, primary, recorded_mode)
    return eligible or unknown


def _score_trials_for_rerank(
    result: Any, weight_dict: dict[str, float]
) -> list[tuple[float, Any]]:
    """Re-score trials using helper, applying the same ranking eligibility
    as the terminal selector (partially covered trials are excluded;
    trials without comparability data, e.g. old results, are kept)."""
    result_objectives = getattr(result, "objectives", None) or []
    primary = (
        str(result_objectives[0])
        if result_objectives
        else max(weight_dict, key=lambda k: weight_dict[k])
    )

    # Use the eligibility mode the run recorded; a run without one is
    # not filtered (the pre-existing behaviour).
    metadata = getattr(result, "metadata", None) or {}
    summary = metadata.get("session_summary") if isinstance(metadata, dict) else None
    ranking = summary.get("ranking") if isinstance(summary, dict) else None
    recorded_mode = (
        ranking.get("comparability_mode") if isinstance(ranking, dict) else None
    )

    declared_orientations = _declared_result_orientations(result)
    try:
        return [
            (score, trial)
            for trial in result.trials
            if _is_rerank_eligible(trial, primary, recorded_mode)
            and (
                score := _calculate_trial_score(
                    trial, weight_dict, declared_orientations
                )
            )
            is not None
        ]
    except ValueError as exc:
        # Direction is never guessed for a custom metric: say how to fix it.
        raise click.ClickException(
            "Cannot re-rank: a weighted metric has no declared orientation "
            "(maximize/minimize) in this run and no built-in default. "
            "Re-run with explicit objective orientations."
        ) from exc


def _print_rerank_best(result: Any, best_trial: Any) -> None:
    # Show new best config
    console.print("\n[bold green]New Best Configuration:[/bold green]")
    config_syntax = Syntax(
        json.dumps(redact_mapping_for_log(best_trial.config), indent=2),
        "json",
        theme="monokai",
    )
    console.print(config_syntax)

    # Compare with original best
    if result.best_config != best_trial.config:
        console.print(
            "\n[yellow]Note: This differs from the original best config.[/yellow]"
        )
        console.print("[dim]Original best config:[/dim]")
        console.print(json.dumps(redact_mapping_for_log(result.best_config), indent=2))


@results.command("rerank")
@click.argument("result_name")
@click.option(
    "--weights",
    "-w",
    required=True,
    help="Objective weights as key=value pairs (e.g., accuracy=0.7,cost=0.3)",
)
@click.option(
    "--storage-dir",
    "-d",
    default=None,
    help="Traigent storage directory (default: same as 'results list')",
)
def results_rerank(
    result_name: str,
    weights: str,
    storage_dir: str | None,
) -> None:
    """Recalculate best config with different objective weights.

    This re-scores all trials using new weights without re-running optimization.

    \b
    Examples:
        traigent results rerank my_run --weights accuracy=0.8,cost=0.2
        traigent results rerank my_run -w "accuracy=0.5,latency=0.3,cost=0.2"
    """
    console.print(
        f"\n[bold blue]Re-ranking: {result_name} with custom weights[/bold blue]\n"
    )

    weight_dict = _parse_weights(weights)

    console.print("[bold]Weights (normalized):[/bold]")
    for k, v in weight_dict.items():
        console.print(f"  {k}: {v:.2%}")

    try:
        result = _load_cli_result(result_name, storage_dir)

        if not result.trials:
            raise click.ClickException("No trials found in this result")

        positive = [key for key, weight in weight_dict.items() if weight > 0]
        if not any(key in (t.metrics or {}) for t in result.trials for key in positive):
            raise click.ClickException(
                "No trials have the specified metrics. "
                f"Available metrics: {list((result.trials[0].metrics or {}).keys())}"
            )

        scored_trials = _score_trials_for_rerank(result, weight_dict)

        if not scored_trials:
            if any(
                key in (trial.metrics or {})
                for trial in result.trials
                for key in weight_dict
            ):
                # The metrics exist; the run's recorded ranking rules excluded
                # every trial. That is an outcome, not invalid input.
                console.print(
                    "[yellow]No trial is eligible for ranking under this run's "
                    "recorded comparability rules.[/yellow]"
                )
                return
            raise click.ClickException(
                "No trials have the specified metrics. "
                f"Available metrics: {list((result.trials[0].metrics or {}).keys())}"
            )

        # Sort by new score (highest first)
        scored_trials.sort(key=lambda x: x[0], reverse=True)

        # Show results table
        console.print("\n[bold]Top 5 Configurations (re-ranked)[/bold]")
        console.print(_build_rerank_table(scored_trials))

        _print_rerank_best(result, scored_trials[0][1])

    except click.ClickException:
        raise
    except FileNotFoundError as e:
        raise _result_not_found_error(result_name) from e
    except Exception as e:
        raise click.ClickException(f"Error re-ranking ({type(e).__name__})") from e


def _select_run_failures(
    run: str, storage_dir: str, threshold: float, mode: str
) -> tuple[Any, list[str]]:
    """Load a saved result and select its failing example ids.

    Only saved results are accepted: the join back to dataset rows needs the
    per-example ``input_data`` the run evaluated, which saved results keep and
    optimization-logger run directories do not.
    """
    if run.startswith("local:"):
        raise click.ClickException(
            "Local session results ('local:<session_id>') are not supported by "
            "export-failures; pass a saved result name"
        )
    try:
        result = PersistenceManager(storage_dir).load_result(run)
    except Exception as exc:
        # Whatever the loader's reason (not found, or a path it refuses), a
        # directory argument that is not also a saved result gets the real
        # explanation; a saved result that fails to load keeps its own error.
        run_path = Path(run).expanduser()
        storage_root = Path(storage_dir).expanduser().resolve()
        is_saved_entry = (storage_root / run_path).exists() and (
            not run_path.is_absolute() or run_path.resolve().parent == storage_root
        )
        if run_path.is_dir() and not is_saved_entry:
            raise click.ClickException(
                f"'{run}' is a directory, not a saved result in {storage_dir}. "
                "export-failures reads a saved result name (see 'traigent "
                "results list'): optimization-logger run directories do not "
                "record the example inputs needed to join failures to dataset "
                "rows. Save the run with PersistenceManager(...).save_result(), "
                "or in Python call traigent.utils.regression_dataset."
                "select_examples_by_id(dataset, result.failing_examples(), "
                "result) on the in-memory result"
            ) from exc
        if isinstance(exc, FileNotFoundError):
            raise click.ClickException(
                f"Result '{run}' not found in {storage_dir}. {_MSG_RESULTS_LIST_HINT}"
            ) from exc
        raise click.ClickException(f"Error loading result '{run}': {exc}") from exc
    try:
        failing: list[str] = result.failing_examples(
            threshold=threshold, mode=cast(Any, mode)
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    return result, failing


def _same_file(a: Path, b: Path) -> bool:
    """Whether ``a`` and ``b`` name the same file.

    Fails closed: if the comparison itself cannot be made (e.g. a stat is
    refused), the caller must not go on to overwrite, so the error is raised as
    a ClickException rather than read as "different files".
    """
    if a == b:
        return True
    try:
        return a.exists() and b.exists() and a.samefile(b)
    except OSError as exc:
        raise click.ClickException(
            f"Cannot tell whether {a} is the source dataset {b}: {exc}; "
            "refusing to write"
        ) from exc


@results.command("export-failures")
@click.argument("run")
@click.option(
    "--dataset",
    "dataset_path",
    required=True,
    help="The original JSONL/JSON dataset the run evaluated",
)
@click.option(
    "--out",
    "out_path",
    required=True,
    help="Where to write the failing examples as JSONL",
)
@click.option(
    "--threshold",
    type=float,
    default=0.5,
    show_default=True,
    help="Per-example score below which an example fails (equality passes)",
)
@click.option(
    "--mode",
    type=click.Choice(["all_configs", "best_config"]),
    default="all_configs",
    show_default=True,
    help="all_configs: failed in every trial; best_config: failed in the winner's trials",
)
@click.option(
    "--storage-dir", "-d", default=".traigent", help="Traigent storage directory"
)
def results_export_failures(
    run: str,
    dataset_path: str,
    out_path: str,
    threshold: float,
    mode: str,
    storage_dir: str,
) -> None:
    """Export the examples a run got wrong as a regression JSONL dataset.

    RUN is a saved result name (as in 'traigent results show'). Failing ids
    come from the run's outcome matrix. Each id is joined to the one row of
    --dataset whose input and expected_output equal what the run recorded for
    that id (both compared in the redacted form the run stores; export with
    the SDK version that ran the optimization), so --dataset must be the
    dataset the run evaluated. If any id has no recorded input, matches no
    row, or matches more than one row, nothing is written. Rows without a metadata example_id gain their source id
    (example_<index>). Everything stays local: nothing is uploaded.

    \b
    Examples:
        traigent results export-failures my_run --dataset eval.jsonl --out regressions.jsonl
        traigent results export-failures my_run --dataset eval.jsonl \\
            --out regressions.jsonl --mode best_config
    """
    from traigent.evaluators.base import Dataset
    from traigent.utils.regression_dataset import (
        UnresolvedExampleIdError,
        select_examples_by_id,
    )

    out_resolved = _resolve_user_cli_path(Path(out_path), "Output path", for_write=True)
    if out_resolved.is_dir():
        raise click.ClickException(f"Output path is a directory: {out_resolved}")

    try:
        dataset = Dataset.from_jsonl(dataset_path)
    except Exception as exc:
        raise click.ClickException(
            f"Cannot load dataset '{dataset_path}': {exc}"
        ) from exc
    source_path = Path(str((dataset.metadata or {}).get("source_path", dataset_path)))
    if _same_file(out_resolved, source_path.resolve()):
        raise click.ClickException(
            f"--out resolves to the source dataset {source_path}; refusing to "
            "overwrite it"
        )

    run_result, failing_ids = _select_run_failures(run, storage_dir, threshold, mode)
    if not failing_ids:
        console.print("No failing examples; no dataset written")
        return

    try:
        subset = select_examples_by_id(dataset, failing_ids, run_result)
    except UnresolvedExampleIdError as exc:
        raise click.ClickException(str(exc)) from exc
    except (TypeError, ValueError) as exc:
        raise click.ClickException(f"Cannot select failing examples: {exc}") from exc

    try:
        out_resolved.parent.mkdir(parents=True, exist_ok=True)
        subset.to_jsonl(out_resolved)
    except (OSError, TypeError, ValueError) as exc:
        raise click.ClickException(f"Cannot write {out_resolved}: {exc}") from exc

    console.print(
        f"Wrote {len(subset)} failing example(s) to {out_resolved}", soft_wrap=True
    )


@cli.command()
@click.argument("result_name")
@click.option(
    "--output",
    "-o",
    default=None,
    help="Output file path (default: configs/<result_name>.json)",
)
@click.option(
    "--format",
    "-f",
    "export_format",
    type=click.Choice(["slim", "full"]),
    default="slim",
    help="Export format: slim (~1KB, git-friendly) or full (includes trials)",
)
@click.option(
    "--storage-dir",
    "-d",
    default=None,
    help="Traigent storage directory (default: same as 'results list')",
)
def export(
    result_name: str, output: str | None, export_format: str, storage_dir: str | None
) -> None:
    """Export an optimization result to a portable config file.

    This exports the best configuration from a previous optimization run
    to a JSON file suitable for version control and deployment.

    The slim format (~1KB) contains only:
    - config: The best parameter values
    - metrics: Objective scores achieved
    - function_name, exported_at, traigent_version

    The full format additionally includes:
    - Complete trial history
    - Optimization metadata
    - Configuration space

    \b
    Examples:
        traigent export my_run -o configs/prod.json      # Export for git
        traigent export my_run --format=full              # Include all data
        traigent export my_run                            # Default: configs/my_run.json
    """
    console.print(
        f"\n[bold blue]Exporting: {result_name} ({export_format} format)[/bold blue]\n"
    )

    try:
        result = _load_cli_result(result_name, storage_dir)

        if not result.best_config:
            raise click.ClickException("No best configuration found in this result")

        # Determine output path
        if output is None:
            output_path = Path("configs") / f"{result_name}.json"
        else:
            output_path = Path(output)

        output_path = _resolve_user_cli_path(
            output_path, _OUTPUT_FILE_LABEL, for_write=True
        )
        if output_path.is_dir():
            raise click.ClickException(
                f"Output file is a directory, not a file path: {output_path}"
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Build export data based on format
        from traigent import __version__

        if export_format == "slim":
            export_data: dict[str, Any] = {
                "config": result.best_config,
                "function_name": getattr(result, "function_name", result_name),
                "exported_at": datetime.now(UTC).isoformat(),
                "traigent_version": __version__,
            }
            if result.best_metrics:
                export_data["metrics"] = {
                    k: v
                    for k, v in result.best_metrics.items()
                    if not k.startswith("_")
                }
        else:  # full
            export_data = {
                "config": result.best_config,
                "function_name": getattr(result, "function_name", result_name),
                "exported_at": datetime.now(UTC).isoformat(),
                "traigent_version": __version__,
                "trials": [
                    {
                        "trial_id": t.trial_id,
                        "config": t.config,
                        "metrics": t.metrics,
                        "status": getattr(t, "status", "completed"),
                    }
                    for t in (result.trials or [])
                ],
                "optimization": {
                    "total_trials": len(result.trials),
                    "stop_reason": result.stop_reason,
                },
            }
            if result.best_metrics:
                export_data["metrics"] = result.best_metrics

        # Write to file with path validation
        safe_write_text(
            output_path,
            json.dumps(export_data, indent=2, default=str),
            output_path.parent,
            encoding="utf-8",
        )

        console.print(f"✅ [green]Exported to: {output_path}[/green]")

        # Show preview
        config_preview = json.dumps(
            redact_mapping_for_log(result.best_config), indent=2
        )
        if len(config_preview) > 200:
            config_preview = config_preview[:197] + "..."
        console.print(f"\n[bold]Best config:[/bold]\n{config_preview}")

        # Show usage hint
        console.print("\n[dim]To use in production:[/dim]")
        console.print(
            f'[cyan]@traigent.optimize(load_from="{output_path}", ...)[/cyan]'
        )

    except click.ClickException:
        raise
    except FileNotFoundError as e:
        raise _result_not_found_error(result_name) from e
    except Exception as e:
        raise click.ClickException(
            f"Error exporting result ({type(e).__name__}); re-run with the "
            "result name and storage dir checked."
        ) from e


@cli.command()
@click.argument("result_name")
@click.option(
    "--storage-dir",
    "-d",
    default=None,
    help="Traigent storage directory (default: same as 'results list')",
)
@click.option(
    "--plot-type",
    "-p",
    type=click.Choice(["progress", "pareto", "report"]),
    default="progress",
    help="Type of plot to generate",
)
def plot(result_name: str, storage_dir: str | None, plot_type: str) -> None:
    """Generate plots for optimization results."""
    console.print(
        f"\n[bold blue]Generating {plot_type} plot for: {result_name}[/bold blue]\n"
    )

    try:
        result = _load_cli_result(result_name, storage_dir)

        # Generate plot
        plot_output = create_quick_plot(result, plot_type)
        console.print(plot_output)

    except FileNotFoundError as e:
        raise _result_not_found_error(result_name) from e
    except Exception as e:
        raise click.ClickException(f"Error generating plot ({type(e).__name__})") from e


@cli.command()
@click.argument("config_file", type=click.Path(exists=True))
def validate_config(config_file: str) -> None:
    """Validate optimization configuration file."""
    console.print(f"\n[bold blue]Validating Configuration: {config_file}[/bold blue]\n")

    try:
        config_path = _resolve_user_cli_path(
            Path(config_file),
            "Config file",
            must_exist=True,
        )
        with safe_open(
            config_path, config_path.parent, mode="r", encoding="utf-8"
        ) as f:
            config = json.load(f)

        # Removed parameters must be reported, not silently dropped.
        removed = sorted(REMOVED_MOCK_PARAMETERS & set(config))
        if removed:
            console.print("❌ [red]Configuration validation failed[/red]")
            for name in removed:
                console.print(f"[red]{removed_mock_parameter_message(name)}[/red]")
            sys.exit(1)

        # Extract configuration components
        config_space = config.get("configuration_space", {})
        objectives = config.get("objectives", ["accuracy"])
        dataset_path = config.get("eval_dataset")
        algorithm = config.get("algorithm", "grid")

        # Validate configuration
        result = OptimizationValidator.validate_optimization_config(
            config_space, objectives, dataset_path, algorithm
        )

        if result.is_valid:
            console.print("✅ [green]Configuration validation passed[/green]")
        else:
            console.print("❌ [red]Configuration validation failed[/red]")

        console.print(result.get_feedback())
        if not result.is_valid:
            sys.exit(1)

    except json.JSONDecodeError as e:
        raise click.ClickException(f"Invalid JSON in config file: {e}") from e
    except (OSError, ValueError, AttributeError, TypeError) as e:
        raise click.ClickException(f"Error reading config file: {e}") from e


@cli.command()
@click.option(
    "--template",
    "-t",
    type=click.Choice(["basic", "multi-objective", "langchain", "openai"]),
    default="basic",
    help="Example template to generate",
)
@click.option("--output", "-o", default="traigent_example.py", help="Output file name")
def generate(template: str, output: str) -> None:
    """Generate example code templates."""
    console.print(
        f"\n[bold blue]Generating {template} template: {output}[/bold blue]\n"
    )

    templates = {
        "basic": _get_basic_template(),
        "multi-objective": _get_multi_objective_template(),
        "langchain": _get_langchain_template(),
        "openai": _get_openai_template(),
    }

    template_code = templates[template]

    output_path = _resolve_user_cli_path(
        Path(output),
        _OUTPUT_FILE_LABEL,
        for_write=True,
    )

    # Check if file already exists
    if output_path.exists():
        if not click.confirm(f"File {output} already exists. Overwrite?"):
            console.print("[yellow]Generation cancelled[/yellow]")
            return

    # Write template to file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    safe_write_text(output_path, template_code, output_path.parent, encoding="utf-8")

    console.print(f"✅ [green]Template generated: {output}[/green]")

    # Show syntax highlighted preview
    syntax = Syntax(template_code, "python", theme="monokai", line_numbers=True)
    console.print("\n[bold]Preview:[/bold]")
    console.print(syntax)


@cli.command()
def examples() -> None:
    """Show comprehensive usage examples."""
    console.print("\n[bold blue]Traigent SDK Usage Examples[/bold blue]\n")

    examples = [
        {
            "title": "1. Basic Function Optimization",
            "code": """import traigent

        @traigent.optimize(
            eval_dataset="evals.jsonl",
            configuration_space={
                "model": ["gpt-4o-mini", "GPT-4o"],
                "temperature": [0.0, 0.5, 1.0]
            }
        )
        def my_agent(query: str, **config) -> str:
            # Your LLM logic here with config parameters
            return process_query(query, **config)

        # Run optimization
        import asyncio
        results = asyncio.run(my_agent.optimize())
        best_config = my_agent.get_best_config()""",
        },
        {
            "title": "2. Multi-Objective with Constraints",
            "code": """@traigent.optimize(
            eval_dataset="evals.jsonl",
            objectives=["accuracy", "cost", "latency"],
            configuration_space={
                "model": ["gpt-4o-mini", "GPT-4o"],
                "max_tokens": (100, 2000)
            }
        )
        def content_generator(prompt: str, **config) -> str:
            return generate_content(prompt, **config)

        # Add constraints
        from traigent.utils.constraints import model_cost_constraint
        content_generator.add_constraint(model_cost_constraint(max_cost_per_1k_tokens=0.05))

        # Find Pareto-optimal solutions
        results = asyncio.run(content_generator.optimize())""",
        },
        {
            "title": "3. OpenAI Integration",
            "code": """import traigent
from traigent.integrations import enable_openai_optimization

# Enable OpenAI SDK optimization
enable_openai_optimization()

@traigent.optimize(
    eval_dataset="data/qa_dataset.jsonl",
    objectives=["accuracy", "cost"],
    configuration_space={
        "model": ["gpt-4o-mini", "gpt-4o"],
        "temperature": [0.0, 0.5, 1.0]
    }
)
def chat_agent(query: str) -> str:
    import openai
    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": query}]
    )
    return response.choices[0].message.content

# Run optimization
import asyncio
results = asyncio.run(chat_agent.optimize())
print(f"Best config: {results.best_config}")""",
        },
        {
            "title": "4. Production Features",
            "code": """# With persistence and callbacks
        from traigent import PersistenceManager, ProgressBarCallback

        persistence = PersistenceManager(".my_optimizations")
        callbacks = [ProgressBarCallback()]

        @traigent.optimize(
            eval_dataset="evals.jsonl",
            objectives=["accuracy", "latency"],
            configuration_space={"temperature": (0.0, 1.0)},
        )
        def my_function(input_text: str, **config) -> str:
            return process(input_text, **config)

        # Run with persistence
        result = asyncio.run(my_function.optimize(callbacks=callbacks))
        persistence.save_result(result, "my_optimization_v1")""",
        },
    ]

    for example in examples:
        console.print(f"[bold green]{example['title']}[/bold green]")
        syntax = Syntax(example["code"], "python", theme="monokai")
        console.print(syntax)
        console.print()


def _get_basic_template() -> str:
    """Get basic optimization template."""
    return '''"""Basic Traigent optimization example."""

import asyncio
import traigent

# Dataset format (JSONL): {"input": {"question": "..."}, "output": "expected_result"}
# Use the example dataset or create your own:
DATASET = "data/qa_samples.jsonl"


@traigent.optimize(
    eval_dataset=DATASET,
    objectives=["accuracy"],
    configuration_space={
        "model": ["gpt-4o-mini", "gpt-4o"],
        "temperature": [0.1, 0.5, 0.9],  # Use list for grid/random search
        "max_tokens": [100, 250, 500]
    }
)
def my_function(question: str, **config) -> str:
    """Your function to optimize."""
    # Replace with your actual logic
    model = config.get("model", "gpt-4o-mini")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 150)

    # Example: call your LLM here
    result = f"Answer to '{question}' using {model} (temp={temperature})"
    return result


async def main():
    """Run optimization."""
    print("Starting optimization...")

    # Run optimization
    result = await my_function.optimize(
        algorithm="random",
        max_trials=10
    )

    print(f"Best score: {result.best_score:.3f}")
    print(f"Best config: {result.best_config}")

    # Use optimized function
    optimized_result = my_function("test input")
    print(f"Optimized result: {optimized_result}")


if __name__ == "__main__":
    asyncio.run(main())
'''


def _get_multi_objective_template() -> str:
    """Get multi-objective optimization template."""
    return '''"""Multi-objective optimization with Traigent."""

import asyncio
import traigent
from traigent.core.objectives import ObjectiveDefinition, ObjectiveSchema

# Dataset format (JSONL): {"input": {"question": "..."}, "output": "expected_result"}
# Use the example dataset or create your own:
DATASET = "data/qa_samples.jsonl"

# Define custom objectives with weights
custom_objectives = ObjectiveSchema.from_objectives([
    ObjectiveDefinition("accuracy", orientation="maximize", weight=0.7),
    ObjectiveDefinition("cost", orientation="minimize", weight=0.3),
])


@traigent.optimize(
    eval_dataset=DATASET,
    objectives=custom_objectives,
    configuration_space={
        "model": ["gpt-4o-mini", "gpt-4o"],
        "temperature": [0.1, 0.5, 0.9],  # Use list for grid/random search
        "max_tokens": [100, 250, 500]
    }
)
def multi_objective_function(question: str, **config) -> str:
    """Function with multiple objectives to optimize.

    Traigent automatically tracks:
    - accuracy: compared against expected output
    - cost: token usage costs
    """
    # Your LLM call here - Traigent tracks metrics automatically
    model = config.get("model", "gpt-4o-mini")
    return f"Answer to '{question}' using {model}"


async def main():
    """Run multi-objective optimization."""
    print("Starting multi-objective optimization...")
    print("Balancing: accuracy (70%), cost (30%)")

    result = await multi_objective_function.optimize(
        algorithm="random",
        max_trials=20
    )

    print(f"\\nTotal trials: {len(result.trials)}")
    print(f"Best score: {result.best_score:.3f}")
    print(f"Best config: {result.best_config}")

    # Show trade-off analysis
    if hasattr(result, 'trials') and result.trials:
        print("\\nTop 3 configurations:")
        sorted_trials = sorted(result.trials, key=lambda t: t.score, reverse=True)[:3]
        for i, trial in enumerate(sorted_trials, 1):
            print(f"  {i}. {trial.config} -> score={trial.score:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
'''


def _get_langchain_template() -> str:
    """Get LangChain integration template."""
    return '''"""LangChain integration with Traigent."""

import asyncio
import traigent

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    print("LangChain not installed. Install with: pip install langchain-openai")
    exit(1)

# Dataset format (JSONL): {"input": {"question": "..."}, "output": "expected_result"}
# Use the example dataset or create your own:
DATASET = "data/qa_samples.jsonl"


@traigent.optimize(
    eval_dataset=DATASET,
    objectives=["accuracy", "cost"],
    configuration_space={
        "model": ["gpt-4o-mini", "gpt-4o"],
        "temperature": [0.0, 0.5, 1.0],
        "max_tokens": [100, 250, 500]
    }
)
def langchain_agent(question: str) -> str:
    """LangChain-based agent that Traigent will optimize.

    Traigent automatically intercepts ChatOpenAI parameters and
    injects optimized values during trials.
    """
    llm = ChatOpenAI(
        model="gpt-4o-mini",  # Traigent will override
        temperature=0.7,      # Traigent will override
        max_tokens=150        # Traigent will override
    )
    response = llm.invoke(f"Question: {question}\\nAnswer:")
    return response.content


async def main():
    """Run LangChain optimization."""
    print("Optimizing LangChain agent...")

    result = await langchain_agent.optimize(
        algorithm="random",
        max_trials=10
    )

    print(f"Best score: {result.best_score:.3f}")
    print(f"Best config: {result.best_config}")

    # Apply best config for future calls
    langchain_agent.apply_best_config(result)

    # Test with optimized parameters
    answer = langchain_agent("What is machine learning?")
    print(f"\\nOptimized answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
'''


def _get_openai_template() -> str:
    """Get OpenAI integration template."""
    return '''"""OpenAI SDK integration with Traigent."""

import asyncio
import traigent
from traigent.integrations import enable_openai_optimization

# Enable OpenAI SDK optimization (intercepts openai.chat.completions.create)
enable_openai_optimization()

# Dataset format (JSONL): {"input": {"question": "..."}, "output": "expected_result"}
# Use the example dataset or create your own:
DATASET = "data/qa_samples.jsonl"


@traigent.optimize(
    eval_dataset=DATASET,
    objectives=["accuracy", "cost"],
    configuration_space={
        "model": ["gpt-4o-mini", "gpt-4o"],
        "temperature": [0.0, 0.5, 1.0],
        "max_tokens": [100, 250, 500]
    },
    max_trials=15
)
def chat_agent(question: str) -> str:
    """Chat function that Traigent will optimize."""
    from openai import OpenAI
    client = OpenAI()

    response = client.chat.completions.create(
        model="gpt-4o-mini",  # Traigent will override this
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": question}
        ],
        temperature=0.7,  # Traigent will override this
        max_tokens=150    # Traigent will override this
    )
    return response.choices[0].message.content


async def main():
    """Run optimization and use the result."""
    print("Optimizing OpenAI chat completion...")

    # Run optimization
    result = await chat_agent.optimize()

    print(f"Best score: {result.best_score:.3f}")
    print(f"Best config: {result.best_config}")

    # Apply best config for future calls
    chat_agent.apply_best_config(result)

    # Test with optimized parameters
    response = chat_agent("Explain quantum computing in simple terms")
    print(f"\\nOptimized response: {response}")


if __name__ == "__main__":
    asyncio.run(main())
'''


def _exit_missing_functions(missing: list[str], available: list[str]) -> NoReturn:
    err_console.print(
        f"\n[red]❌ Requested function(s) not found: {', '.join(missing)}[/red]"
    )
    err_console.print(
        "Available @traigent.optimize functions: "
        f"{', '.join(available) if available else '(none)'}"
    )
    sys.exit(1)


def _report_no_functions(*messages: str, allow_empty: bool) -> None:
    """Print why nothing is left to check; exit 1 unless ``allow_empty``."""
    # --allow-empty makes this a non-failure (exit 0): stay on stdout.
    target = console if allow_empty else err_console
    for message in messages:
        target.print(message)
    if not allow_empty:
        sys.exit(1)


def _missing_requested_functions(
    function_filter: list[str] | None, discovered_functions: list[Any]
) -> list[str]:
    """Names asked for with ``--functions`` that discovery did not find."""
    if not function_filter:
        return []
    found = {func_info.name for func_info in discovered_functions}
    return [name for name in function_filter if name not in found]


async def _run_validations(
    validator: Any, discovered_functions: list[Any]
) -> tuple[list[Any], int, int]:
    results: list[Any] = []
    passed, failed = 0, 0
    for func_info in discovered_functions:
        console.print(f"\n[bold cyan]Validating: {func_info.name}[/bold cyan]")
        try:
            result = await validator.validate_optimization(func_info)
            results.append(result)
            if result.should_block:
                err_console.print(f"[red]{result.get_summary()}[/red]")
                failed += 1
            else:
                console.print(f"[green]{result.get_summary()}[/green]")
                passed += 1
        except Exception as e:
            err_console.print(
                f"[red]❌ Error validating {escape(func_info.name)}: "
                f"{_safe_error_text(e)}[/red]"
            )
            # Keep the error as a result so the closing verdict can tell it
            # apart from a genuine no-improvement outcome.
            results.append(
                ValidationResult(
                    function_name=func_info.name,
                    baseline_metrics={},
                    optimized_metrics={},
                    is_superior=False,
                    improvement_details={},
                    blocking_issues=[f"Validation error: {_safe_error_text(e)}"],
                )
            )
            failed += 1
    return results, passed, failed


def _report_check_dry_run(discovered_functions: list[Any]) -> None:
    """Print the dry-run verdict for ``traigent check``; exit 1 if it would be blocked."""
    import sys

    from traigent.cli.function_discovery import classify_discovered_functions

    blocking_issues, _ = classify_discovered_functions(discovered_functions)
    if blocking_issues:
        err_console.print(
            f"\n[red]❌ Dry run found {len(blocking_issues)} blocking "
            "issue(s); the real run would be BLOCKED[/red]"
        )
        sys.exit(1)
    console.print(
        f"\n[green]✅ Dry run completed - found {len(discovered_functions)} function(s) ready for validation[/green]"
    )


@cli.command()
@click.argument("module_path", type=str)
@click.option("--functions", help="Comma-separated function names to check")
@click.option(
    "--threshold",
    default=10.0,
    type=click.FloatRange(min=0, max=None),
    callback=_require_finite_threshold,
    help="Improvement threshold percentage (finite, >= 0; the gain must exceed it)",
)
@click.option(
    "--objectives",
    help=(
        "Comma-separated objectives to compare; functions declaring none of "
        "them are skipped"
    ),
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Show what would be checked without running optimization",
)
@click.option(
    "--allow-empty",
    is_flag=True,
    default=False,
    help=(
        "Exit 0 when no optimizable functions are discovered (or none match "
        "the filters), instead of the default nonzero exit."
    ),
)
def check(
    module_path: str,
    functions: str,
    threshold: float,
    objectives: str,
    dry_run: bool,
    allow_empty: bool,
) -> None:
    """Validate Traigent optimization improves over default parameters.

    This command automatically discovers functions decorated with @traigent.optimize
    and validates that optimization actually improves over the function's default parameters
    using Pareto efficiency analysis.

    \b
    Args:
        module_path: Path to a Python file, or a dotted module path
            (``pkg.module``) importable from the current directory

    \b
    Examples:
        traigent check my_module.py                    # Check all functions
        traigent check my_module.py --functions="func1,func2"  # Check specific functions
        traigent check my_module.py --threshold=15     # Require 15% improvement
        traigent check my_module.py --dry-run          # Preview what would be checked
        traigent check mypkg.agents.run                # Module inside a package
        traigent check my_module.py --allow-empty      # Zero functions is OK (exit 0)
    """
    import asyncio

    from traigent.cli.function_discovery import (
        classify_discovered_functions,
        discover_optimized_functions,
        print_discovery_summary,
    )
    from traigent.cli.optimization_validator import OptimizationValidator

    _print_check_header(module_path, threshold, dry_run)

    function_filter = _parse_comma_separated_list(functions)
    objectives_filter = _parse_comma_separated_list(objectives)

    try:
        _print_filter_info(function_filter, objectives_filter)

        console.print("\n[bold yellow]📋 Step 1: Function Discovery[/bold yellow]")
        available_names: list[str] = []
        discovered_functions = discover_optimized_functions(
            module_path, function_filter, available_names=available_names
        )

        blocking_issues, notes = classify_discovered_functions(discovered_functions)
        print_discovery_summary(discovered_functions, blocking_issues, notes)

        missing = _missing_requested_functions(function_filter, discovered_functions)
        if missing:
            _exit_missing_functions(missing, available_names)

        if not discovered_functions:
            _report_no_functions(
                f"\n[red]❌ No optimizable functions found in {module_path}[/red]",
                "Make sure your functions are decorated with @traigent.optimize",
                allow_empty=allow_empty,
            )
            return

        if objectives_filter:
            discovered_functions = _filter_functions_by_objectives(
                discovered_functions, objectives_filter
            )
            if not discovered_functions:
                _report_no_functions(
                    f"\n[red]❌ No functions found with objectives: {objectives_filter}[/red]",
                    allow_empty=allow_empty,
                )
                return

        if dry_run:
            _report_check_dry_run(discovered_functions)
            return

        console.print(
            "\n[bold yellow]⚖️  Step 2: Optimization Validation[/bold yellow]",
        )
        validator = OptimizationValidator(threshold_pct=threshold)

        results, passed_count, failed_count = asyncio.run(
            _run_validations(validator, discovered_functions)
        )
        _print_check_summary(discovered_functions, passed_count, failed_count, results)
        _handle_check_exit(results)

    except Exception as e:
        err_console.print(f"[red]Error during validation: {_safe_error_text(e)}[/red]")
        exit(1)


# Register local result-management commands
register_local_commands(cli)
# Top-level `traigent sync`.
register_sync_command(cli)
# `traigent regression ...`.
register_regression_commands(cli)
# `traigent egress ...`.
register_egress_commands(cli)

cli.add_command(auth)
cli.add_command(certify)
cli.add_command(checkout)
cli.add_command(snapshot_diff)
cli.add_command(snapshot_log)
cli.add_command(snapshot_copy)
cli.add_command(hooks)
from traigent.cli.detect_tvars_command import detect_tvars  # noqa: E402

cli.add_command(detect_tvars)

from traigent.cli.generate_config_command import generate_config  # noqa: E402

cli.add_command(generate_config)

from traigent.cli.plan_command import plan  # noqa: E402

cli.add_command(plan)

from traigent.cli.playbook_commands import playbook  # noqa: E402

cli.add_command(playbook)

from traigent.cli.onboard_commands import first_prompt, onboard  # noqa: E402

cli.add_command(onboard)
cli.add_command(first_prompt)

from traigent.cli.requirements_commands import requirements  # noqa: E402

cli.add_command(requirements)

from traigent.cli.tuning_commands import tune  # noqa: E402

cli.add_command(tune)

from traigent.cli.doctor_command import doctor  # noqa: E402

cli.add_command(doctor)
cli.add_command(doctor, name="diagnose")

if __name__ == "__main__":
    cli()  # pylint: disable=no-value-for-parameter
