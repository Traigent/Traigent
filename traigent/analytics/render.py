"""Local chart rendering for backend analytics payloads.

This module turns a canonical, backend-produced analytics payload (a
``run_pareto`` or ``run_correlations`` document, per the frozen v0 contracts)
into an image file on disk and returns the path.

It is a **pure presentation layer**: it renders pixels *from the numbers the
backend already computed*. It never recomputes a frontier, a correlation, a
p-value, or any other analytic — doing so would risk the chart disagreeing with
the backend's own report. If a value is missing from the payload, the point is
skipped, not invented.

``matplotlib`` is imported lazily inside :func:`render_chart` so it stays an
optional dependency (``pip install 'traigent[analytics]'`` or
``traigent[visualization]``) and the base SDK install is not bloated.
"""

# Traceability: CONC-Layer-Infra FUNC-ANALYTICS

from __future__ import annotations

import io
import math
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from traigent.utils.logging import get_logger
from traigent.utils.secure_path import write_bytes_nofollow

logger = get_logger(__name__)

ChartKind = Literal["run_pareto", "run_correlations"]

_SUPPORTED_KINDS: frozenset[str] = frozenset({"run_pareto", "run_correlations"})
_DEFAULT_FORMAT = "png"
_SUPPORTED_FORMATS: frozenset[str] = frozenset({"png", "svg"})

_MATPLOTLIB_INSTALL_MESSAGE = (
    "Chart rendering requires matplotlib. "
    "Install it with: pip install 'traigent[analytics]'"
)


class ChartRenderError(ValueError):
    """Raised when a payload cannot be rendered into a chart."""


def _import_pyplot() -> Any:
    """Import matplotlib's pyplot lazily with a non-interactive backend."""
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - covered by import guard test
        raise ChartRenderError(_MATPLOTLIB_INSTALL_MESSAGE) from exc

    # Force a headless backend so rendering works in agent/CI environments with
    # no display. Set before pyplot is imported.
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _resolve_output_path(
    output_path: str | Path | None,
    *,
    kind: str,
    run_id: str | None,
    fmt: str,
    root: Path,
    raw_root: Path | None = None,
) -> Path:
    """Return the destination, lexically confined to ``root``.

    ``output_path`` may be relative to ``root`` or absolute under it. Nothing
    here touches the filesystem; the write itself refuses symlinks.
    """
    if output_path is not None:
        path = Path(output_path).expanduser()
        if path.suffix.lower().lstrip(".") not in _SUPPORTED_FORMATS:
            raise ChartRenderError(
                f"output_path must end in one of {sorted(_SUPPORTED_FORMATS)}: {path}"
            )
        if not path.is_absolute():
            path = root / path
        # ``root`` is resolved; accept the spelling of it the caller used (a
        # symlinked cwd such as /var -> /private/var) and rebase it onto the
        # resolved root so the no-follow walk still starts from the real dir.
        for base in (root, raw_root):
            if base is not None and path.is_relative_to(base):
                return root / path.relative_to(base)
        # A path spelled through a symlinked directory (e.g. a symlinked cwd
        # reached by its alias): accept it when its parent really resolves
        # inside the root, and rebase onto the real location. The final name
        # is not resolved, so the writer still refuses a symlink there.
        try:
            real_parent = path.parent.resolve()
        except (OSError, RuntimeError):
            real_parent = None
        if real_parent is not None and real_parent.is_relative_to(root):
            return real_parent / path.name
        raise ChartRenderError(  # no-echo-ok: output directory and path on the caller's machine
            f"output_path must stay inside the output directory ({root}): {path}"
        )

    safe_run = "".join(
        ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in (run_id or "run")
    )
    return root / f"{kind}.{safe_run}.{fmt}"


def _as_float(value: Any) -> float | None:
    """Best-effort numeric coercion; returns None when not a finite number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        try:
            result = float(value)
        except ValueError:
            return None
    else:
        return None
    # Reject NaN/inf so matplotlib never plots a meaningless point.
    if not math.isfinite(result):
        return None
    return result


def _require_mapping(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ChartRenderError("payload must be a mapping (decoded JSON object).")
    return payload


def _resolve_axis_metric_key(measures: Any, axis: str) -> str:
    """Resolve a canonical axis name to the payload's actual metric key."""
    if not isinstance(measures, dict):
        return axis
    resolved = measures.get(axis)
    if isinstance(resolved, str) and resolved:
        return resolved
    return axis


def _plottable_points(
    points: Any, cost_key: str, quality_key: str
) -> Iterator[tuple[dict[str, Any], float, float]]:
    """Yield ``(point, cost, quality)`` for each point with both numeric axes."""
    for point in points:
        if not isinstance(point, dict):
            continue
        metrics = point.get("metrics") or {}
        cost = _as_float(metrics.get(cost_key))
        quality = _as_float(metrics.get(quality_key))
        if cost is None or quality is None:
            continue
        yield point, cost, quality


def _draw_pareto_series(
    ax: Any,
    front_x: list[float],
    front_y: list[float],
    dom_x: list[float],
    dom_y: list[float],
    knee_xy: tuple[float, float] | None,
) -> None:
    if dom_x:
        ax.scatter(dom_x, dom_y, c="#bbbbbb", marker="x", label="dominated", zorder=2)
    if front_x:
        # Sort frontier by cost so the connecting line reads left-to-right.
        order = sorted(range(len(front_x)), key=lambda i: front_x[i])
        sx = [front_x[i] for i in order]
        sy = [front_y[i] for i in order]
        ax.plot(sx, sy, color="#1f77b4", linewidth=1.0, alpha=0.6, zorder=3)
        ax.scatter(
            front_x, front_y, c="#1f77b4", marker="o", label="frontier", zorder=4
        )
    if knee_xy is not None:
        ax.scatter(
            [knee_xy[0]],
            [knee_xy[1]],
            facecolors="none",
            edgecolors="#d62728",
            s=180,
            linewidths=2,
            label="knee",
            zorder=5,
        )


def _pareto_title(payload: dict[str, Any]) -> str:
    run_id = payload.get("run_id") or "run"
    shape = payload.get("shape")
    title = f"Pareto frontier — {run_id}"
    if shape:
        title = f"{title} ({shape})"
    return title


def _render_pareto(plt: Any, payload: dict[str, Any]) -> Any:
    """Plot a cost/quality scatter from a ``run_pareto`` payload.

    Frontier points are emphasized (the knee is annotated); dominated points are
    drawn faded. Axes are read straight from each config's ``metrics`` — nothing
    is recomputed.
    """
    measures = payload.get("measures") or {}
    quality_key = _resolve_axis_metric_key(measures, "quality")
    cost_key = _resolve_axis_metric_key(measures, "cost")

    fig, ax = plt.subplots(figsize=(7, 5))

    frontier = payload.get("frontier") or []
    dominated = payload.get("dominated_points") or payload.get("dominated") or []

    knee_xy: tuple[float, float] | None = None

    front_x: list[float] = []
    front_y: list[float] = []
    for point, cost, quality in _plottable_points(frontier, cost_key, quality_key):
        front_x.append(cost)
        front_y.append(quality)
        if point.get("is_knee"):
            knee_xy = (cost, quality)
        label = point.get("config_id")
        if label:
            ax.annotate(
                str(label),
                (cost, quality),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=7,
            )

    dom_x: list[float] = []
    dom_y: list[float] = []
    for _point, cost, quality in _plottable_points(dominated, cost_key, quality_key):
        dom_x.append(cost)
        dom_y.append(quality)

    plotted_any = bool(front_x or dom_x)

    _draw_pareto_series(ax, front_x, front_y, dom_x, dom_y, knee_xy)

    if not plotted_any:
        raise ChartRenderError(
            "run_pareto payload had no plottable points "
            f"(need frontier/dominated entries with metrics.{cost_key} "
            f"and metrics.{quality_key})."
        )

    quality_meta = measures.get(quality_key) if isinstance(measures, dict) else None
    cost_meta = measures.get(cost_key) if isinstance(measures, dict) else None
    ax.set_xlabel(_axis_label("cost", cost_meta))
    ax.set_ylabel(_axis_label("quality", quality_meta))
    title = _pareto_title(payload)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    return fig


def _axis_label(default: str, meta: Any) -> str:
    if isinstance(meta, dict):
        name = meta.get("label") or meta.get("name")
        unit = meta.get("unit")
        if name and unit:
            return f"{name} ({unit})"
        if name:
            return str(name)
    return default


def _collect_correlations(
    correlations: list[Any],
) -> tuple[list[str], list[float]]:
    """Return (labels, r values) for entries that carry a numeric ``r``."""
    labels: list[str] = []
    values: list[float] = []
    for entry in correlations:
        if not isinstance(entry, dict):
            continue
        r = _as_float(entry.get("r"))
        if r is None:
            continue
        x = entry.get("x")
        y = entry.get("y")
        labels.append(f"{x}↔{y}" if x and y else str(entry.get("strength", "?")))
        values.append(r)
    return labels, values


def _correlations_title(payload: dict[str, Any]) -> str:
    method = payload.get("method")
    run_id = payload.get("run_id") or "run"
    sample = payload.get("sample_size")
    title = f"Measure correlations — {run_id}"
    if method or sample is not None:
        suffix = ", ".join(
            part
            for part in (
                str(method) if method else None,
                f"n={sample}" if sample is not None else None,
            )
            if part
        )
        title = f"{title} ({suffix})"
    return title


def _render_correlations(plt: Any, payload: dict[str, Any]) -> Any:
    """Plot a bar chart of measure correlations from a ``run_correlations`` payload.

    Each bar is one ``measure_correlations`` entry's ``r`` value. Values are read
    directly from the payload; nothing is recomputed.
    """
    labels, values = _collect_correlations(payload.get("measure_correlations") or [])

    if not values:
        raise ChartRenderError(
            "run_correlations payload had no plottable measure_correlations "
            "entries with a numeric 'r'."
        )

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in values]
    positions = list(range(len(values)))
    ax.bar(positions, values, color=colors)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Pearson r")
    ax.set_ylim(-1.05, 1.05)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_title(_correlations_title(payload))
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    return fig


def render_chart(
    payload: dict[str, Any],
    kind: ChartKind,
    output_path: str | Path | None = None,
    *,
    fmt: str | None = None,
    output_root: str | Path | None = None,
    output_root_id: tuple[int, int] | None = None,
) -> str:
    """Render a canonical analytics payload to an image file and return its path.

    Args:
        payload: A backend-produced ``run_pareto`` or ``run_correlations``
            document (the frozen v0 contract). Values are plotted as-is; this
            function never recomputes analytics.
        kind: ``"run_pareto"`` or ``"run_correlations"``.
        output_path: Destination file. When ``None`` a name is derived from the
            kind and ``run_id`` and written under the current working directory.
            The extension (``.png`` / ``.svg``) determines the format.
        fmt: Optional explicit format (``"png"`` or ``"svg"``) used only when
            ``output_path`` is ``None``.
        output_root: Directory the image must stay inside (default: the
            current working directory). ``output_path`` is resolved against it
            and anything outside it is refused; missing directories are not
            created and no symlink is followed when writing.
        output_root_id: Optional ``(st_dev, st_ino)`` of ``output_root`` as
            validated by the caller; the write is refused if the directory
            opened is a different one (swapped after that check), or if it
            is not owned by the current user or is group/world-writable.

    Returns:
        The absolute path to the written image, as a string.

    Raises:
        ChartRenderError: If ``kind`` is unsupported, ``matplotlib`` is missing,
            the format is unsupported, the payload has no plottable data, or
            the destination is outside ``output_root`` / a symlink / not
            writable.
    """
    if kind not in _SUPPORTED_KINDS:
        raise ChartRenderError(
            f"Unsupported chart kind {kind!r}. "
            f"Supported kinds: {sorted(_SUPPORTED_KINDS)}."
        )
    payload = _require_mapping(payload)

    chosen_fmt = (fmt or _DEFAULT_FORMAT).lower().lstrip(".")
    if chosen_fmt not in _SUPPORTED_FORMATS:
        raise ChartRenderError(
            f"Unsupported format {chosen_fmt!r}. "
            f"Supported formats: {sorted(_SUPPORTED_FORMATS)}."
        )

    raw_root = Path(output_root).expanduser() if output_root else Path(os.getcwd())
    if not raw_root.is_absolute():
        raw_root = Path(os.getcwd()) / raw_root
    root = raw_root.resolve()
    if root.parent == root:
        raise ChartRenderError(  # no-echo-ok: the caller's own directory path
            f"Refusing to render into the filesystem root ({root}): the server's "
            "working directory is '/'. Set the chart directory "
            "(TRAIGENT_CHART_DIR for the MCP server) or pass output_root."
        )
    resolved = _resolve_output_path(
        output_path,
        kind=kind,
        run_id=(
            payload.get("run_id") if isinstance(payload.get("run_id"), str) else None
        ),
        fmt=chosen_fmt,
        root=root,
        raw_root=raw_root,
    )

    plt = _import_pyplot()
    if kind == "run_pareto":
        fig = _render_pareto(plt, payload)
    else:
        fig = _render_correlations(plt, payload)

    # Render to memory, then write with the no-follow writer: savefig(path)
    # would follow a symlink planted at the destination.
    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format=resolved.suffix.lower().lstrip("."))
    finally:
        plt.close(fig)

    try:
        write_bytes_nofollow(
            resolved,
            buffer.getvalue(),
            overwrite=True,
            root=root,
            mode=None,
            expected_root_id=output_root_id,
        )
    except OSError as exc:
        if isinstance(exc, FileNotFoundError):
            raise ChartRenderError(  # no-echo-ok: the caller's own output path
                f"Cannot write chart to {resolved}: directory does not exist; "
                "create it first"
            ) from exc
        raise ChartRenderError(  # no-echo-ok: local output path and file-system error text
            f"Cannot write chart to {resolved} (outside the output directory, "
            f"a symlink, or not writable): {exc}"
        ) from exc

    logger.debug("Rendered %s chart to %s", kind, resolved)
    return str(resolved)
