"""CLI command: traigent plan.

Fetches a backend-provided, client-safe pre-run optimization plan. Requires a
backend version that exposes POST /api/v1/optimization/plan.
"""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any

import click
from rich.console import Console
from rich.table import Table

from traigent.analytics.optimization_plan import OptimizationPlanClient
from traigent.config.backend_config import BackendConfig, EndpointNotConfiguredError
from traigent.config.plan_endpoint import (
    PLAN_BACKEND_URL_ENV_VARS,
    resolve_api_key,
    resolve_backend_url,
)

# BackendConfig stays importable here: existing tests patch
# ``traigent.cli.plan_command.BackendConfig`` (the class is shared, so the
# patch also reaches the shared resolver in traigent.config.plan_endpoint).
__all__ = ["BackendConfig", "plan"]

_STYLE_BOLD_MAGENTA = "bold magenta"


def _parse_positive_int(value: Any) -> int | None:
    """Return ``value`` as an int >= 1, or None. Never raises, never echoes."""
    try:
        number = int(value)
    # silent-ok: None is a checked signal; the caller fails with fixed text, no echo
    except (TypeError, ValueError):
        return None
    return number if number >= 1 else None


def _parse_positive_finite_float(value: Any) -> float | None:
    """Return ``value`` as a finite float > 0, or None. Never raises."""
    try:
        number = float(value)
    # silent-ok: None is a checked signal; the caller fails with fixed text, no echo
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


class _PositiveInt(click.ParamType):
    """Integer >= 1. Failure text is fixed: click's own range and int types echo the value."""

    name = "integer"

    def convert(self, value: Any, param: Any, ctx: Any) -> int:
        # Parsed in a helper and failed outside any ``except``: the rejected
        # text is never held by an exception context or a traceback frame.
        number = _parse_positive_int(value)
        if number is not None:
            return number
        value = None
        self.fail("must be a positive integer", param, ctx)
        raise AssertionError("click fail() always raises")


class _PositiveFiniteFloat(click.ParamType):
    """Finite number > 0 (rejects NaN, infinity, zero and negatives); fixed failure text."""

    name = "number"

    def convert(self, value: Any, param: Any, ctx: Any) -> float:
        number = _parse_positive_finite_float(value)
        if number is not None:
            return number
        value = None
        self.fail("must be a positive finite number", param, ctx)
        raise AssertionError("click fail() always raises")


console = Console(width=120)


_resolve_backend_url = resolve_backend_url
_resolve_api_key = resolve_api_key


@click.command("plan")
@click.option(
    "--task-description",
    required=True,
    help="Short natural-language description of the optimization task.",
)
@click.option(
    "--dataset-size",
    required=True,
    type=_PositiveInt(),
    help="Number of examples available for optimization planning.",
)
@click.option(
    "--has-holdout/--no-holdout",
    default=False,
    show_default=True,
    help="Whether the dataset already has a holdout split.",
)
@click.option(
    "--objective",
    "objectives",
    required=True,
    multiple=True,
    help="Objective metric name. Can be repeated.",
)
@click.option(
    "--max-trials",
    required=True,
    type=_PositiveInt(),
    help="Maximum trial count requested for the planned run.",
)
@click.option(
    "--cost-limit",
    "cost_limit_usd",
    required=True,
    type=_PositiveFiniteFloat(),
    help="Maximum approved spend for the planned run, in USD.",
)
@click.option(
    "--task-type",
    default=None,
    help="Optional safe task category supplied to the backend.",
)
@click.option(
    "--json",
    "output_json",
    is_flag=True,
    default=False,
    help="Output the raw backend payload as JSON.",
)
@click.option(
    "--backend-url",
    default=None,
    envvar=list(PLAN_BACKEND_URL_ENV_VARS),
    help=(
        "Backend API base URL. Requires the optimization plan endpoint. "
        "Defaults to the backend URL stored by `traigent auth login`, then "
        "the local default backend. "
        "(env: TRAIGENT_BACKEND_URL / TRAIGENT_API_URL)"
    ),
)
@click.option(
    "--api-key",
    default=None,
    help="API key (else TRAIGENT_API_KEY env var, then stored CLI credentials).",
)
def plan(
    task_description: str,
    dataset_size: int,
    has_holdout: bool,
    objectives: tuple[str, ...],
    max_trials: int,
    cost_limit_usd: float,
    task_type: str | None,
    output_json: bool,
    backend_url: str | None,
    api_key: str | None,
) -> None:
    """Show a backend-provided pre-run optimization plan."""
    try:
        resolved_backend_url, backend_url_explicit = _resolve_backend_url(backend_url)
    except EndpointNotConfiguredError as exc:
        raise click.ClickException(str(exc)) from exc
    except ValueError as exc:
        # The message names the kind of problem and never echoes the value.
        raise click.ClickException(str(exc)) from None
    resolved_api_key = _resolve_api_key(api_key)

    if not output_json and not backend_url_explicit:
        console.print(
            f"[dim]Using backend URL from stored CLI credentials/default: "
            f"{resolved_backend_url}[/dim]"
        )

    try:
        payload = asyncio.run(
            _fetch_optimization_plan(
                task_description=task_description,
                dataset_size=dataset_size,
                dataset_has_holdout=has_holdout,
                objectives=objectives,
                max_trials=max_trials,
                cost_limit_usd=cost_limit_usd,
                task_type=task_type,
                backend_url=resolved_backend_url,
                api_key=resolved_api_key,
            )
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc

    if output_json:
        click.echo(json.dumps(payload, indent=2))
        return

    _print_plan_table(payload)


async def _fetch_optimization_plan(
    *,
    task_description: str,
    dataset_size: int,
    dataset_has_holdout: bool,
    objectives: tuple[str, ...],
    max_trials: int,
    cost_limit_usd: float,
    task_type: str | None,
    backend_url: str,
    api_key: str | None,
) -> dict[str, Any]:
    async with OptimizationPlanClient(
        backend_url=backend_url, api_key=api_key
    ) as client:
        return await client.get_optimization_plan(
            task_description=task_description,
            dataset_size=dataset_size,
            dataset_has_holdout=dataset_has_holdout,
            objectives=objectives,
            max_trials=max_trials,
            cost_limit_usd=cost_limit_usd,
            task_type=task_type,
        )


def _print_plan_table(payload: dict[str, Any]) -> None:
    plan_payload = payload.get("plan") or {}
    console.print("\n[bold blue]Optimization Plan[/bold blue]\n")
    console.print(f"[bold]Phase:[/bold] {payload.get('phase', '')}")
    console.print(f"[bold]Evidence:[/bold] {payload.get('evidence_level', '')}")
    console.print(f"[bold]Advisory:[/bold] {payload.get('advisory', '')}")

    if isinstance(plan_payload, dict):
        console.print(
            "[bold]Budget:[/bold] "
            f"{plan_payload.get('max_trials', '')} trials, "
            f"${plan_payload.get('cost_limit_usd', '')} limit"
        )
        console.print(f"[bold]Algorithm:[/bold] {plan_payload.get('algorithm', '')}")
        console.print(f"[bold]Offline:[/bold] {plan_payload.get('offline', '')}")

        _print_objectives_table(plan_payload.get("objectives") or [])
        _print_models_table(plan_payload.get("models") or [])
        _print_knobs_table(plan_payload.get("knobs") or [])

    _print_steps_table(payload.get("steps") or [])
    console.print(f"\n[bold]Caveat:[/bold] {payload.get('caveat', '')}")


def _print_objectives_table(objectives: list[dict[str, Any]]) -> None:
    if not objectives:
        return

    table = Table(show_header=True, header_style=_STYLE_BOLD_MAGENTA)
    table.add_column("Objective", style="cyan", no_wrap=True)
    table.add_column("Weight", justify="right", no_wrap=True)
    table.add_column("Orientation", no_wrap=True)
    for objective in objectives:
        table.add_row(
            str(objective.get("name", "")),
            str(objective.get("weight", "")),
            str(objective.get("orientation", "")),
        )
    console.print("\n[bold]Objectives[/bold]")
    console.print(table)


def _print_models_table(models: list[str]) -> None:
    if not models:
        return

    table = Table(show_header=True, header_style=_STYLE_BOLD_MAGENTA)
    table.add_column("Models", style="cyan")
    for model in models:
        table.add_row(str(model))
    console.print("\n[bold]Models[/bold]")
    console.print(table)


def _print_knobs_table(knobs: list[dict[str, Any]]) -> None:
    if not knobs:
        return

    table = Table(show_header=True, header_style=_STYLE_BOLD_MAGENTA)
    table.add_column("Knob", style="cyan", no_wrap=True)
    table.add_column("Values", overflow="fold")
    for knob in knobs:
        values = knob.get("values") or []
        table.add_row(str(knob.get("name", "")), ", ".join(map(str, values)))
    console.print("\n[bold]Knobs[/bold]")
    console.print(table)


def _print_steps_table(steps: list[dict[str, Any]]) -> None:
    if not steps:
        console.print("\n[yellow]No steps were returned by the backend.[/yellow]")
        return

    table = Table(show_header=True, header_style=_STYLE_BOLD_MAGENTA)
    table.add_column("Step", style="cyan", no_wrap=True)
    table.add_column("Label", overflow="fold")
    table.add_column("Command", overflow="fold")
    for step in steps:
        table.add_row(
            str(step.get("id", "")),
            str(step.get("label", "")),
            str(step.get("command_template", "")),
        )
    console.print("\n[bold]Steps[/bold]")
    console.print(table)
