"""Progress tracking and callback system for Traigent optimization."""

# Traceability: CONC-Layer-Core CONC-Quality-Maintainability CONC-Quality-Observability FUNC-ORCH-LIFECYCLE REQ-ORCH-003 SYNC-OptimizationFlow

from __future__ import annotations

import concurrent.futures
import contextvars
import copy
import sys
import threading
import time
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..security.redaction import redact_mapping_for_log
from ..utils.discrete_domains import distinct_values
from ..utils.logging import get_logger

if TYPE_CHECKING:
    from ..api.types import OptimizationResult, TrialResult

logger = get_logger(__name__)

# Emoji/unicode chars used in progress output and their ASCII fallbacks.
_UNICODE_FALLBACKS: dict[str, str] = {
    "🚀": "[>]",
    "📊": "[~]",
    "⚙️": "[*]",
    "✅": "[OK]",
    "❌": "[!!]",
    "⏱️": "[T]",
    "🏆": "[best]",
    "📈": "[%]",
    "🛑": "[stop]",
    "🔖": "[run]",
    "🔗": "[url]",
    "🎯": "[obj]",
    "🔧": "[cfg]",
    "▶️": "[>]",
    "⚠️": "[WARN]",
    "✨": "[**]",
    "█": "#",
    "░": "-",
    "•": "*",
}


def _safe_print(*args: Any, **kwargs: Any) -> None:
    """Print with graceful fallback for non-UTF-8 consoles (e.g. Windows cp1252).

    Replaces characters that the current stdout encoding cannot represent with
    ASCII equivalents instead of raising UnicodeEncodeError.

    Writes directly to ``sys.stdout`` (resolved at call time) so that test
    fixtures that patch ``sys.stdout`` at the module level are respected.
    """
    stream = sys.stdout
    encoding = getattr(stream, "encoding", "utf-8") or "utf-8"
    sep = str(kwargs.get("sep", " "))
    end = str(kwargs.get("end", "\n"))
    flush = bool(kwargs.get("flush", False))
    text = sep.join(str(a) for a in args) + end
    try:
        text.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        for uni, asc in _UNICODE_FALLBACKS.items():
            text = text.replace(uni, asc)
        try:
            text.encode(encoding)
        except (UnicodeEncodeError, LookupError):
            text = text.encode(encoding, errors="replace").decode(encoding)
    stream.write(text)
    if flush:
        stream.flush()


# Control characters that get a readable escape rather than a numeric one.
_CONTROL_ESCAPES: dict[str, str] = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}

# Bounds for operator-supplied labels in console output. Generous enough for
# any real objective or algorithm name, small enough that one pathological
# name -- or a pathological number of them -- cannot flood a log line.
_MAX_LABEL_LENGTH = 120
_MAX_LABEL_LIST_LENGTH = 400
_TRUNCATION_MARKER = "...[truncated]"


def _truncate(text: str, limit: int) -> str:
    """Cap ``text`` at ``limit`` characters, marking that it was cut."""
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(_TRUNCATION_MARKER))] + _TRUNCATION_MARKER


def _sanitize_user_label(value: Any, limit: int = _MAX_LABEL_LENGTH) -> str:
    """Render a caller-supplied label as one bounded, control-character-free line.

    ``objectives`` and ``algorithm`` are unrestricted caller-chosen strings that
    the console callbacks print verbatim to stdout, and stdout is captured by
    log collectors. Printed raw, an embedded newline lets a caller **forge
    additional log lines**, and an ANSI escape introducer lets one rewrite what
    an operator sees in a terminal.

    The label itself is preserved -- it is the operator's own name for the thing
    and the output cannot be read without it. Only its control characters are
    escaped and its length bounded.

    Escapes rather than deletes: a stripped newline silently joins two words
    into one plausible-looking token, whereas a literal ``\\n`` in the output
    tells the reader exactly what the label contained. Diagnosability is the
    whole point of this output.
    """
    text = value if isinstance(value, str) else str(value)
    pieces: list[str] = []
    for char in text:
        escape = _CONTROL_ESCAPES.get(char)
        if escape is not None:
            pieces.append(escape)
            continue
        code = ord(char)
        # C0 controls (incl. ESC 0x1b, the ANSI introducer), DEL, and C1
        # controls. Ordinary non-ASCII text (>= U+00A0) is left alone so
        # non-English labels still render.
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            pieces.append(f"\\x{code:02x}")
            continue
        pieces.append(char)
    return _truncate("".join(pieces), limit)


def _sanitize_user_labels(
    values: Any, limit: int = _MAX_LABEL_LIST_LENGTH, separator: str = ", "
) -> str:
    """Join caller-supplied labels for display, each sanitized, the whole bounded.

    Bounding the joined result as well as each item matters: a caller controls
    how many objectives there are, not just how long each name is.
    """
    try:
        items = list(values)
    except TypeError:
        items = [values]
    return _truncate(
        separator.join(_sanitize_user_label(item) for item in items), limit
    )


def _is_user_cancelled(result: Any) -> bool:
    """True when the run ended because the user cancelled it (#2666)."""
    reason = getattr(result, "stop_reason", None)
    return str(getattr(reason, "value", reason)) == "user_cancelled"


def _run_status_text(result: Any) -> str:
    """Map a run's status onto the closed status set, never interpolating it raw.

    ``result.status`` can carry a value from a backend response, so it is not
    guaranteed to be an ``OptimizationStatus``. Interpolating it raw put an
    externally-influenced string straight into a printed line; anything outside
    the enum now becomes the neutral ``unknown`` instead of being echoed.
    """
    # Imported here, not at module scope: ``..api.types`` is deliberately kept
    # behind TYPE_CHECKING above to avoid an import cycle through the package.
    from ..api.types import OptimizationStatus

    status = getattr(result, "status", None)
    raw = getattr(status, "value", status)
    if raw is None:
        return "finished"
    try:
        # ``str()`` on a StrEnum member is its value, and keeps this typed as
        # ``str`` rather than the ``Any`` that ``.value`` is annotated with.
        return str(OptimizationStatus(raw))
    except (ValueError, TypeError):
        return str(OptimizationStatus.UNKNOWN)


CallbackInvocationKey = tuple[int, str]


def _snapshot_callback_arg(arg: Any) -> Any:
    """Return an isolated callback argument when it can be copied safely."""
    try:
        return copy.deepcopy(arg)
    except Exception as exc:
        logger.debug("Could not snapshot callback argument %r: %s", type(arg), exc)
        return arg


def _shutdown_callback_executor(
    executor: concurrent.futures.ThreadPoolExecutor,
) -> None:
    """Shut down a shared callback executor without blocking process exit."""
    executor.shutdown(wait=False, cancel_futures=True)


def _count_executed_trials(trials: Any) -> int:
    """Count trials that actually ran, skipping never-started placeholders.

    The orchestrator keeps permit-denied / constraint-rejected configurations
    in ``result.trials`` flagged ``abandoned`` (and ``_traigent_never_started``);
    they spent nothing and must not count toward the closing progress total.
    Failed or pruned trials that did start are counted. The metadata keys are
    the orchestrator's ``_ABANDONED_TRIAL_METADATA_KEY`` and
    ``mandatory_metrics.NEVER_STARTED_METADATA_KEY`` (not imported: cycle).
    """
    count = 0
    for trial in trials or []:
        metadata = getattr(trial, "metadata", None)
        if isinstance(metadata, dict) and (
            metadata.get("abandoned") or metadata.get("_traigent_never_started")
        ):
            continue
        count += 1
    return count


@dataclass
class ProgressInfo:
    """Information about optimization progress."""

    current_trial: int
    total_trials: int
    completed_trials: int
    successful_trials: int
    failed_trials: int
    best_score: float | None
    best_config: dict[str, Any] | None
    elapsed_time: float
    estimated_remaining: float | None
    current_algorithm: str

    @property
    def progress_percent(self) -> float:
        """Calculate progress percentage."""
        if self.total_trials == 0:
            return 0.0
        return (self.completed_trials / self.total_trials) * 100

    @property
    def success_rate(self) -> float:
        """Calculate success rate percentage."""
        if self.completed_trials == 0:
            return 0.0
        return (self.successful_trials / self.completed_trials) * 100


class OptimizationCallback(ABC):
    """Abstract base class for optimization callbacks."""

    @abstractmethod
    def on_optimization_start(
        self, config_space: dict[str, Any], objectives: list[str], algorithm: str
    ) -> None:
        """Called when optimization starts."""
        raise NotImplementedError

    def on_run_settings(self, settings: dict[str, Any]) -> None:
        """Called just before ``on_optimization_start`` with run-level settings.

        Optional hook (default no-op). ``settings`` carries closed, non-content
        values such as ``example_timeout`` (the per-example limit, in seconds).
        """
        return None

    @abstractmethod
    def on_trial_start(self, trial_number: int, config: dict[str, Any]) -> None:
        """Called when a trial starts."""
        raise NotImplementedError

    @abstractmethod
    def on_trial_complete(self, trial: TrialResult, progress: ProgressInfo) -> None:
        """Called when a trial completes."""
        raise NotImplementedError

    @abstractmethod
    def on_optimization_complete(self, result: OptimizationResult) -> None:
        """Called when optimization completes."""
        raise NotImplementedError


class ProgressBarCallback(OptimizationCallback):
    """Progress bar callback using simple text output."""

    def __init__(
        self,
        width: int = 50,
        update_interval: float = 1.0,
        *,
        mode_label: str | None = None,
        metric_overrides: dict[str, list[float]] | None = None,
        metric_override_factory: (
            Callable[[Any], dict[str, list[float]] | None] | None
        ) = None,
        footer_note: str | None = None,
        show_best: bool = True,
    ) -> None:
        """Initialize progress bar callback.

        Args:
            width: Width of progress bar in characters
            update_interval: Minimum seconds between updates
            mode_label: Optional label for the trailing results table.
            metric_overrides: Optional fixed display metric overrides.
            metric_override_factory: Optional per-result display override factory.
            footer_note: Optional note printed after the trailing results table.
            show_best: False to omit the "Overall Best" star and legend (#1690).
        """
        self.width = width
        self.update_interval = update_interval
        self._table_mode_label = mode_label
        self._table_metric_overrides = metric_overrides
        self._table_metric_override_factory = metric_override_factory
        self._table_footer_note = footer_note
        self._table_show_best = show_best
        self.last_update = 0.0
        self.start_time = 0.0
        # Track last progress for final update
        self._last_progress: ProgressInfo | None = None
        self._config_space: dict[str, Any] = {}
        self._objectives: list[str] = []
        self._example_timeout: float | None = None
        self._timed_out_examples = 0

    def on_run_settings(self, settings: dict[str, Any]) -> None:
        """Remember the per-example limit so the start banner can print it."""
        value = settings.get("example_timeout")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            self._example_timeout = float(value)

    def on_optimization_start(
        self, config_space: dict[str, Any], objectives: list[str], algorithm: str
    ) -> None:
        """Called when optimization starts."""
        self.start_time = time.time()
        self._config_space = dict(config_space)
        self._objectives = list(objectives)
        # Note: ProgressBarCallback uses print for interactive console output
        # This is intentional for user-facing progress display.
        # ``algorithm`` and ``objectives`` are caller-chosen strings, so they go
        # through _sanitize_user_label* before reaching stdout -- printed raw, an
        # embedded newline forges extra log lines and an ANSI escape rewrites
        # what an operator sees.
        _safe_print(f"🚀 Starting optimization with {_sanitize_user_label(algorithm)}")
        _safe_print(f"📊 Objectives: {_sanitize_user_labels(objectives)}")
        _safe_print(f"⚙️  Configuration space: {len(config_space)} parameters")
        if self._example_timeout is not None:
            _safe_print(
                f"⏳ Per-example time limit: {self._example_timeout:g}s "
                "(examples over it count as failed)"
            )
        _safe_print()

    def on_trial_start(self, trial_number: int, config: dict[str, Any]) -> None:
        """Called when a trial starts."""
        return None  # Update occurs on completion for cleaner output

    def _timeout_segment(self) -> str:
        if self._timed_out_examples <= 0:
            return ""
        return f"⌛ {self._timed_out_examples} timed out "

    def on_trial_complete(self, trial: TrialResult, progress: ProgressInfo) -> None:
        """Called when a trial completes."""
        # Always store last progress for final update
        self._last_progress = progress
        metadata = getattr(trial, "metadata", None)
        timed_out = (
            metadata.get("timed_out_examples") if isinstance(metadata, dict) else None
        )
        if isinstance(timed_out, int) and not isinstance(timed_out, bool):
            self._timed_out_examples += max(timed_out, 0)

        current_time = time.time()

        # Throttle updates
        if current_time - self.last_update < self.update_interval:
            return

        self.last_update = current_time

        # Create progress bar
        filled_width = int(self.width * progress.progress_percent / 100)
        bar = "█" * filled_width + "░" * (self.width - filled_width)

        # Format time
        elapsed = _format_elapsed(progress.elapsed_time)

        # Format best score - handle None case properly
        best_score_str = (
            f"{progress.best_score:.3f}" if progress.best_score is not None else "N/A"
        )

        # Print progress line - using print for interactive console output
        _safe_print(
            f"\r[{bar}] {progress.progress_percent:5.1f}% "
            f"({progress.completed_trials}/{progress.total_trials}) "
            f"✅ {progress.successful_trials} "
            f"❌ {progress.failed_trials} "
            f"{self._timeout_segment()}"
            f"⏱️  {elapsed}"
            + (f" 🏆 {best_score_str}" if self._table_show_best else ""),
            end="",
            flush=True,
        )

    def on_optimization_complete(self, result: OptimizationResult) -> None:
        """Called when optimization completes."""
        # Draw final 100% progress bar (throttle may have skipped the last update)
        if self._last_progress is not None:
            trials = getattr(result, "trials", None)
            self._print_final_progress_bar(
                self._last_progress,
                # Without a usable trial list keep the recorded total.
                executed_trials=(
                    _count_executed_trials(trials) if isinstance(trials, list) else None
                ),
            )

        _safe_print("\n")
        self._print_completion_status(result)
        best_score_str = (
            f"{result.best_score:.3f}" if result.best_score is not None else "N/A"
        )
        if self._table_show_best:
            _safe_print(f"🏆 Best score: {best_score_str}")
        _safe_print(f"⏱️  Total time: {result.duration:.1f}s")
        _safe_print(f"📈 Success rate: {result.success_rate:.1%}")

        if result.stop_reason and result.stop_reason != "timeout":
            _safe_print(f"🛑 Stop reason: {result.stop_reason}")

        self._print_run_links(result)

        self._print_results_table(result)

    def _print_final_progress_bar(
        self, progress: ProgressInfo, executed_trials: int | None = None
    ) -> None:
        """Print the closing 100% progress line from the last recorded progress.

        ``progress.total_trials`` is the *budget* (``max_trials``); a finite
        search space (e.g. a 4-point grid with ``max_trials=8``) can finish
        sooner. When the executed count is known, close on that so the line
        never claims trials that did not run (Traigent#3207).
        """
        bar = "█" * self.width
        elapsed = _format_elapsed(progress.elapsed_time)
        best_score_str = (
            f"{progress.best_score:.3f}" if progress.best_score is not None else "N/A"
        )
        total = (
            executed_trials if executed_trials is not None else progress.total_trials
        )
        # Using print for final progress display output
        _safe_print(
            f"\r[{bar}] 100.0% "
            f"({total}/{total}) "
            f"✅ {progress.successful_trials} "
            f"❌ {progress.failed_trials} "
            f"{self._timeout_segment()}"
            f"⏱️  {elapsed}"
            + (f" 🏆 {best_score_str}" if self._table_show_best else ""),
            flush=True,
        )

    @staticmethod
    def _print_completion_status(result: OptimizationResult) -> None:
        """Print the headline outcome line (cancelled, timeout or complete)."""
        if _is_user_cancelled(result):
            _safe_print("🛑 Optimization CANCELLED BY USER; results are partial.")
        elif result.stop_reason == "timeout" or result.status == "cancelled":
            timeout_value = None
            if isinstance(result.metadata, dict):
                timeout_value = result.metadata.get("timeout")
            timeout_hint = f" ({timeout_value}s)" if timeout_value else ""
            _safe_print(f"⚠️ Optimization stopped: timeout reached{timeout_hint}.")
        else:
            _safe_print("✅ Optimization complete!")

    @staticmethod
    def _print_run_links(result: OptimizationResult) -> None:
        """Print the run label and where to view (or sync) the run."""
        if result.run_label:
            _safe_print(f"🔖 Run: {result.run_label}")
        if result.cloud_url:
            _safe_print(f"🔗 View: {result.cloud_url}")
        elif (
            result.run_label
            and isinstance(result.metadata, dict)
            and result.metadata.get("offline_mode")
        ):
            _safe_print("   Run locally — sync to cloud with `traigent sync`")

    def _print_results_table(self, result: OptimizationResult) -> None:
        """Render the canonical optimization results table when enough context exists."""
        if not getattr(result, "trials", None):
            return
        if not self._config_space or not self._objectives:
            return

        try:
            from traigent.utils.results_table import print_results_table

            metric_overrides = self._table_metric_overrides
            if self._table_metric_override_factory is not None:
                metric_overrides = self._table_metric_override_factory(result)
            table_objectives = (result.metadata or {}).get("objective_schema")
            if table_objectives is None:
                table_objectives = self._objectives
            print_results_table(
                result,
                self._config_space,
                table_objectives,
                mode_label=self._table_mode_label,
                metric_overrides=metric_overrides,
                show_best=self._table_show_best,
            )
            if self._table_footer_note:
                _safe_print(self._table_footer_note)
        except Exception as exc:
            logger.warning("Failed to render results table: %s", exc)


class ResultsTableCallback(OptimizationCallback):
    """Lightweight callback that renders the results table after optimization.

    Unlike ``ProgressBarCallback``, this callback produces *no* output during
    optimization and only prints the rich results table once optimization
    completes.  It is auto-injected by ``_resolve_callbacks`` so that users
    always see a results summary — even in non-interactive terminals where the
    progress bar is suppressed.
    """

    def __init__(
        self,
        *,
        mode_label: str | None = None,
        metric_overrides: dict[str, list[float]] | None = None,
        metric_override_factory: (
            Callable[[Any], dict[str, list[float]] | None] | None
        ) = None,
        footer_note: str | None = None,
        show_best: bool = True,
    ) -> None:
        self._config_space: dict[str, Any] = {}
        self._objectives: list[str] = []
        self._table_mode_label = mode_label
        self._table_metric_overrides = metric_overrides
        self._table_metric_override_factory = metric_override_factory
        self._table_footer_note = footer_note
        self._table_show_best = show_best

    def on_optimization_start(
        self, config_space: dict[str, Any], objectives: list[str], algorithm: str
    ) -> None:
        self._config_space = dict(config_space)
        self._objectives = list(objectives)

    def on_trial_start(self, trial_number: int, config: dict[str, Any]) -> None:
        return None

    def on_trial_complete(self, trial: TrialResult, progress: ProgressInfo) -> None:
        return None

    def on_optimization_complete(self, result: OptimizationResult) -> None:
        if not getattr(result, "trials", None):
            return
        if not self._config_space or not self._objectives:
            return
        try:
            from traigent.utils.results_table import print_results_table

            metric_overrides = self._table_metric_overrides
            if self._table_metric_override_factory is not None:
                metric_overrides = self._table_metric_override_factory(result)
            table_objectives = (result.metadata or {}).get("objective_schema")
            if table_objectives is None:
                table_objectives = self._objectives
            print_results_table(
                result,
                self._config_space,
                table_objectives,
                mode_label=self._table_mode_label,
                metric_overrides=metric_overrides,
                show_best=self._table_show_best,
            )
            if self._table_footer_note:
                _safe_print(self._table_footer_note)
        except Exception as exc:
            logger.warning("Failed to render results table: %s", exc)


def _format_elapsed(seconds: float) -> str:
    """Format elapsed seconds, keeping hours.

    ``time.strftime("%M:%S", time.gmtime(s))`` silently wraps at one hour, so a
    3725-second run renders as ``02:05``. Managed runs are exactly the long ones
    (reasoning models, many configs), so the hours matter here more than
    anywhere else.
    """
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class ManagedProgressCallback(OptimizationCallback):
    """Per-config heartbeat for the managed (hybrid) execution path (Traigent#1601).

    The managed path had no client-side per-config progress: each config is
    evaluated against Traigent's backend-guided optimizer, often for minutes
    (reasoning models), and a managed run is commonly launched
    non-interactively (a script, notebook, or background process) rather than
    watched in a live terminal. ``ProgressBarCallback`` only auto-injects in
    an interactive TTY (``sys.stdin.isatty()``), and ``ResultsTableCallback``
    -- the non-interactive fallback -- only prints once, at the very end. So a
    non-interactive managed run produced zero output between start and
    finish, and the only way to tell a slow run from a hung one was manually
    polling the portal API.

    Emits one line per completed config via stdout (``_safe_print``, so it is
    never silently dropped by a logger configured at WARNING+), with no
    ``\\r`` redraws -- safe to redirect to a file or pipe. Never throttled:
    managed configs are minutes apart, not the sub-second cadence a progress
    bar throttles for.
    """

    def on_optimization_start(
        self, config_space: dict[str, Any], objectives: list[str], algorithm: str
    ) -> None:
        """Called when optimization starts."""
        # flush=True on every line here: this callback exists for runs whose
        # output is redirected (a script, notebook or background process), and
        # a non-tty stream is block-buffered, so an unflushed heartbeat is not
        # written until the buffer fills or the process exits -- invisible in
        # exactly the case it was written for.
        _safe_print(
            f"[traigent] managed run starting: "
            f"algorithm={_sanitize_user_label(algorithm)} "
            f"objectives={_sanitize_user_labels(objectives)}",
            flush=True,
        )

    def on_trial_start(self, trial_number: int, config: dict[str, Any]) -> None:
        """Called when a trial starts."""
        return None  # Heartbeat fires on completion, like the progress bar.

    def on_trial_complete(self, trial: TrialResult, progress: ProgressInfo) -> None:
        """Called when a trial completes."""
        status = "OK" if trial.is_successful else "FAIL"
        total = progress.total_trials if progress.total_trials else "?"
        best_score_str = (
            f"{progress.best_score:.4f}" if progress.best_score is not None else "N/A"
        )
        elapsed = _format_elapsed(progress.elapsed_time)
        _safe_print(
            f"[traigent] config {progress.completed_trials}/{total} {status} "
            f"best_single={best_score_str} elapsed={elapsed}",
            flush=True,
        )

    def on_optimization_complete(self, result: OptimizationResult) -> None:
        """Called when optimization finishes, however it finished."""
        best_score_str = (
            f"{result.best_score:.4f}" if result.best_score is not None else "N/A"
        )
        # Report the actual status rather than always saying "complete": this
        # callback also fires for a cancelled or timed-out run, and telling a
        # user their run completed when it was cut short is worse than silence.
        # Mapped strictly onto the known status set rather than interpolated
        # raw, so an unexpected value cannot inject text into this line.
        status_text = _run_status_text(result)
        _safe_print(
            f"[traigent] managed run {status_text}: best={best_score_str} "
            f"success_rate={result.success_rate:.1%} duration={result.duration:.1f}s",
            flush=True,
        )


_LOGGING_CALLBACK_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
# stdlib aliases that logging has always accepted (Logger.warn / Logger.fatal).
_LOGGING_CALLBACK_ALIASES = {"WARN": "WARNING", "FATAL": "CRITICAL"}


def _canonical_logging_level(name: str) -> str:
    """Upper-case level name with stdlib aliases resolved (WARN -> WARNING)."""
    upper = name.upper()
    return _LOGGING_CALLBACK_ALIASES.get(upper, upper)


class LoggingCallback(OptimizationCallback):
    """Callback that logs optimization progress."""

    def __init__(self, logger: Any | None = None, log_level: str = "INFO") -> None:
        """Initialize logging callback.

        Args:
            logger: Logger instance (uses print if None)
            log_level: Logging level
        """
        if (
            not isinstance(log_level, str)
            or _canonical_logging_level(log_level) not in _LOGGING_CALLBACK_LEVELS
        ):
            raise ValueError(
                "log_level must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL "
                "(case-insensitive)"
            )
        self.logger = logger
        self.log_level = log_level

    def _log(self, message: str) -> None:
        """Log message."""
        if self.logger:
            getattr(self.logger, _canonical_logging_level(self.log_level).lower())(
                message
            )
        else:
            # Fallback to module logger if no logger provided
            getattr(logger, _canonical_logging_level(self.log_level).lower())(message)

    def on_optimization_start(
        self, config_space: dict[str, Any], objectives: list[str], algorithm: str
    ) -> None:
        """Called when optimization starts."""
        self._log(
            f"Starting optimization: algorithm={_sanitize_user_label(algorithm)}, "
            f"objectives={objectives}"
        )

    def on_trial_start(self, trial_number: int, config: dict[str, Any]) -> None:
        """Called when a trial starts."""
        self._log(
            f"Trial {trial_number} started: config={redact_mapping_for_log(config)}"
        )

    def on_trial_complete(self, trial: TrialResult, progress: ProgressInfo) -> None:
        """Called when a trial completes."""
        self._log(
            f"Trial {progress.current_trial} complete: "
            f"status={trial.status}, "
            f"metrics={trial.metrics}, "
            f"progress={progress.progress_percent:.1f}%"
        )

    def on_optimization_complete(self, result: OptimizationResult) -> None:
        """Called when optimization completes."""
        best_score_str = (
            f"{result.best_score:.3f}" if result.best_score is not None else "N/A"
        )
        outcome = (
            "Optimization CANCELLED BY USER (partial)"
            if _is_user_cancelled(result)
            else "Optimization complete"
        )
        self._log(
            f"{outcome}: "
            f"best_score={best_score_str}, "
            f"success_rate={result.success_rate:.1%}, "
            f"duration={result.duration:.1f}s"
        )


def _primary_objective_name(objectives: Any) -> str | None:
    """First declared objective name, or None when none was declared."""
    if objectives:
        first = objectives[0]
        if isinstance(first, str) and first:
            return first
        name = getattr(first, "name", None)
        if isinstance(name, str) and name:
            return name
    return None


def _declared_objective_score(trial: Any, primary_objective: str | None) -> Any:
    """The trial's value for the declared objective; None when unmeasured.

    Never substitutes ``accuracy`` for a declared objective (#2676). Runs that
    declared no objective keep the legacy ``accuracy`` then ``score`` lookup.
    """
    metrics = getattr(trial, "metrics", None) or {}
    if primary_objective is not None:
        return metrics.get(primary_objective)
    value = metrics.get("accuracy")
    return value if value is not None else metrics.get("score")


def _parameter_importance_for_values(stats_owner: Any, values: list[Any]) -> float:
    """Calculate one parameter's between-value score variance."""
    if len(values) < 2:
        return 0.0

    # Group scores by parameter value.
    value_scores: dict[Any, list[float]] = {}
    for i, value in enumerate(values):
        if (
            i < len(stats_owner.stats["scores_by_trial"])
            and stats_owner.stats["scores_by_trial"][i] is not None
        ):
            if value not in value_scores:
                value_scores[value] = []
            value_scores[value].append(stats_owner.stats["scores_by_trial"][i])

    if len(value_scores) < 2:
        return 0.0

    # Calculate variance between different parameter values.
    group_means = [
        sum(scores) / len(scores) for scores in value_scores.values() if scores
    ]
    if len(group_means) >= 2:
        overall_mean = sum(group_means) / len(group_means)
        return sum((mean - overall_mean) ** 2 for mean in group_means) / len(
            group_means
        )
    return 0.0


class StatisticsCallback(OptimizationCallback):
    """Callback that collects optimization statistics."""

    def __init__(self) -> None:
        """Initialize statistics callback."""
        self.stats: dict[str, Any] = {
            "trial_times": [],
            "scores_by_trial": [],
            "configs_tried": [],
            "failure_reasons": [],
            "parameter_values": {},
        }
        self._primary_objective: str | None = None

    def on_optimization_start(
        self, config_space: dict[str, Any], objectives: list[str], algorithm: str
    ) -> None:
        """Called when optimization starts."""
        self.stats["algorithm"] = algorithm
        self.stats["objectives"] = objectives
        self.stats["config_space"] = config_space
        self._primary_objective = _primary_objective_name(objectives)

        # Initialize parameter tracking
        for param in config_space.keys():
            self.stats["parameter_values"][param] = []

    def on_trial_start(self, trial_number: int, config: dict[str, Any]) -> None:
        """Called when a trial starts."""
        self.stats["configs_tried"].append(config)

        # Track parameter values
        for param, value in config.items():
            if param in self.stats["parameter_values"]:
                self.stats["parameter_values"][param].append(value)

    def on_trial_complete(self, trial: TrialResult, progress: ProgressInfo) -> None:
        """Called when a trial completes."""
        self.stats["trial_times"].append(trial.duration)

        if trial.status == "completed":
            # Extract primary objective score
            score = _declared_objective_score(trial, self._primary_objective)
            self.stats["scores_by_trial"].append(score)
        else:
            self.stats["scores_by_trial"].append(None)
            self.stats["failure_reasons"].append(trial.error_message or "Unknown error")

    def on_optimization_complete(self, result: OptimizationResult) -> None:
        """Called when optimization completes."""
        self.stats["total_duration"] = result.duration
        self.stats["best_score"] = result.best_score
        self.stats["best_config"] = result.best_config

    def get_parameter_importance(self) -> dict[str, float]:
        """Calculate parameter importance based on score variance.

        Returns:
            Dictionary mapping parameter names to importance scores
        """
        importance = {}

        for param, values in self.stats["parameter_values"].items():
            importance[param] = _parameter_importance_for_values(self, values)

        # Normalize importance scores
        max_importance = max(importance.values()) if importance.values() else 1.0
        if max_importance > 0:
            importance = {k: v / max_importance for k, v in importance.items()}

        return importance


def _redacted_config(config: Any) -> dict[str, Any]:
    """``config`` with credential-named values masked, always a dict.

    ``redact_mapping_for_log`` fails closed by returning its marker string; a caller
    that needs ``.items()`` / ``.get()`` gets that marker under one key instead.
    """
    redacted = redact_mapping_for_log(config)
    return redacted if isinstance(redacted, dict) else {"config": redacted}


def _format_trial_config(config: dict[str, Any]) -> str:
    """Format the details shown when a trial starts (credential values masked)."""
    config_parts = []

    # Read the caller's config in the characterised order (primary lookups, then one
    # ``items()``) and mask only what was read, so redaction never touches the original.
    primary_key = None
    primary_param = None
    for candidate in ("model", "approach", "method"):
        primary_param = config.get(candidate)
        if primary_param:
            primary_key = candidate
            break
    items = dict(config.items())
    if primary_key is not None:
        masked = _redacted_config({primary_key: primary_param})
        # A failed walk keys its marker under "config": show that, never the raw value.
        primary_param = masked.get(primary_key, masked.get("config"))
    if primary_param:
        config_parts.append(str(primary_param))

    # Add other important parameters
    for key, value in _redacted_config(items).items():
        if key not in ["model", "approach", "method"] and value is not None:
            # Format the value nicely
            if isinstance(value, float):
                config_parts.append(f"{key}={value:.1f}")
            else:
                config_parts.append(f"{key}={value}")

    return ", ".join(config_parts) if config_parts else "config"


class _StartedTrials:
    """Remember which trial number started with which config.

    Parallel batches fire ``on_trial_start`` for every trial before any
    completes, so the completion line cannot rely on the last-started number.
    """

    def __init__(self) -> None:
        self._started: list[tuple[int, Any]] = []

    @staticmethod
    def _normalise(config: Any) -> Any:
        # Results carry the config with internal keys removed (Optuna ids,
        # subset indices); strip them the same way so both sides compare equal.
        from ..core.orchestrator_helpers import prepare_evaluation_config

        return copy.deepcopy(prepare_evaluation_config(config))

    def start(self, number: int, config: Any) -> None:
        # Only keep a reference: start-time handlers must not read the config
        # (characterised); it is normalised when a completion looks it up.
        self._started.append((number, config))

    def take(self, config: Any, fallback: int) -> int:
        """Number of the oldest started trial with ``config``, else ``fallback``.

        The completion hook carries no trial index, so identical configs are
        matched in start order (a per-config FIFO).
        """
        if config is None:
            return fallback
        wanted = self._normalise(config)
        for index, (number, started_config) in enumerate(self._started):
            if self._normalise(started_config) == wanted:
                del self._started[index]
                return number
        return fallback


class SimpleProgressCallback(OptimizationCallback):
    """Simple progress callback for basic console output.

    This callback provides simple progress tracking suitable for demos
    and quick prototyping, with configurable output destinations.
    """

    def __init__(self, output: str | Any = "print", show_details: bool = True) -> None:
        """Initialize simple progress callback.

        Args:
            output: Output destination - "print" for console, "log" for logger,
                   or a callable that accepts strings
            show_details: Whether to show detailed progress information
        """
        self.output = output
        self.show_details = show_details
        self.total_trials = 0
        self._primary_objective: str | None = None
        self.current_trial = 0
        self._started_trials = _StartedTrials()
        self.best_score: float | None = None
        self._output_handler = self._get_output_handler(output)

    def _get_output_handler(self, output: str | Any) -> Any:
        """Get the appropriate output handler."""
        if output == "print":
            return print
        elif output == "log":
            return logger.info
        elif callable(output):
            return output
        else:
            # Default to print if invalid output specified
            logger.warning(f"Invalid output type {output}, defaulting to print")
            return print

    def _output(self, message: str) -> None:
        """Output a message using the configured handler."""
        self._output_handler(message)

    def on_optimization_start(
        self, config_space: dict[str, Any], objectives: list[str], algorithm: str
    ) -> None:
        """Called when optimization starts."""
        self._primary_objective = _primary_objective_name(objectives)
        # Calculate total configurations
        if config_space:
            total_configs = 1
            for _, values in config_space.items():
                if isinstance(values, list):
                    total_configs *= len(distinct_values(values))
            self.total_trials = total_configs

        self._output(
            f"\n🔄 Starting {_sanitize_user_label(algorithm)} optimization "
            f"with {self.total_trials} configurations..."
        )
        if self.show_details:
            self._output(f"📊 Objectives: {_sanitize_user_labels(objectives)}")

    def on_trial_start(self, trial_number: int, config: dict[str, Any]) -> None:
        """Called when a trial starts."""
        self.current_trial = trial_number + 1
        self._started_trials.start(self.current_trial, config)

        if self.show_details:
            config_str = _format_trial_config(config)
            self._output(
                f"[{self.current_trial}/{self.total_trials}] Testing: {config_str}"
            )

    def on_trial_complete(self, trial: TrialResult, progress: ProgressInfo) -> None:
        """Called when a trial completes."""
        trial_number = self._started_trials.take(
            getattr(trial, "config", None), self.current_trial
        )
        if progress.best_score is not None:
            self.best_score = progress.best_score

        if self.show_details and trial.status == "completed":
            # Extract primary metric
            score = _declared_objective_score(trial, self._primary_objective)

            if score is not None:
                best_str = (
                    f"{self.best_score:.1%}" if self.best_score is not None else "n/a"
                )
                self._output(
                    f"[{trial_number}/{self.total_trials}] "
                    f"Completed. Score: {score:.1%} | Best so far: {best_str}"
                )
            elif self.best_score is not None:
                self._output(
                    f"[{trial_number}/{self.total_trials}] "
                    f"Completed. Best score so far: {self.best_score:.1%}"
                )

    def on_optimization_complete(self, result: OptimizationResult) -> None:
        """Called when optimization completes."""
        if _is_user_cancelled(result):
            self._output("\n🛑 Optimization CANCELLED BY USER; results are partial.")
        else:
            self._output("\n✨ Optimization complete!")
        if self.show_details and result.best_score is not None:
            self._output(f"🏆 Best score: {result.best_score:.3f}")
            if result.best_config:
                self._output(
                    f"⚙️  Best config: {redact_mapping_for_log(result.best_config)}"
                )


@dataclass
class CallbackFailure:
    """Records a callback failure for reporting.

    Attributes:
        callback_name: Name of the callback class that failed
        method: The callback method that failed (e.g., 'on_trial_complete')
        error_type: Type of error ('timeout' or 'exception')
        error_message: Human-readable error description
        timestamp: When the failure occurred
    """

    callback_name: str
    method: str
    error_type: str  # 'timeout' or 'exception'
    error_message: str
    timestamp: float = field(default_factory=time.time)


class CallbackManager:
    """Manages multiple optimization callbacks with timeout and exception isolation.

    This class ensures that callback failures (exceptions or timeouts) do not
    block or crash the optimization process. All failures are logged and tracked
    for reporting.

    Timeout semantics are intentionally conservative:

    - the optimization loop stops waiting once the timeout expires
    - a timed-out callback may continue running in its worker thread
    - ``future.cancel()`` only prevents execution if the callback has not started yet

    For callbacks with side effects, prefer idempotent operations and avoid holding
    locks or scarce resources for long periods. If a callback must complete before
    optimization proceeds, disable timeout protection for that manager instance.

    Attributes:
        callbacks: List of registered callbacks
        timeout: Maximum seconds to wait for a callback (default 5.0)
        max_callback_threads: Maximum concurrent callback worker threads
        callback_failures: List of recorded callback failures
    """

    DEFAULT_TIMEOUT: float = 5.0
    DEFAULT_MAX_CALLBACK_THREADS: int = 4

    def __init__(
        self,
        callbacks: list[OptimizationCallback] | None = None,
        timeout: float | None = None,
        max_callback_threads: int = DEFAULT_MAX_CALLBACK_THREADS,
    ) -> None:
        """Initialize callback manager.

        Args:
            callbacks: List of callback instances
            timeout: Maximum seconds to wait for a callback (default 5.0).
                Set to 0 to disable timeout protection; passing None uses the
                default timeout (5.0 seconds). When a timeout occurs,
                optimization continues immediately, but the callback thread may
                still run to completion in the background.
            max_callback_threads: Maximum number of shared callback worker
                threads used when timeout protection is enabled.
        """
        if max_callback_threads <= 0:
            raise ValueError("max_callback_threads must be greater than 0")

        self.callbacks = []
        for callback in callbacks or []:
            self._validate_callback(callback)
            self.callbacks.append(callback)
        self.timeout = timeout if timeout is not None else self.DEFAULT_TIMEOUT
        self.max_callback_threads = max_callback_threads
        self.callback_failures: list[CallbackFailure] = []
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._executor_lock = threading.Lock()
        self._executor_finalizer: weakref.finalize | None = None
        self._running_callbacks: dict[
            CallbackInvocationKey, concurrent.futures.Future[Any]
        ] = {}
        self._running_callbacks_lock = threading.Lock()
        self._warned_missing_hooks: set[tuple[int, str]] = set()

    def _ensure_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        """Create or return the shared callback executor."""
        executor = self._executor
        if executor is not None:
            return executor

        with self._executor_lock:
            executor = self._executor
            if executor is None:
                executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.max_callback_threads,
                    thread_name_prefix="callback",
                )
                self._executor = executor
                self._executor_finalizer = weakref.finalize(
                    self,
                    _shutdown_callback_executor,
                    executor,
                )
            return executor

    def close(self) -> None:
        """Release callback worker threads owned by this manager."""
        with self._executor_lock:
            finalizer = self._executor_finalizer
            self._executor = None
            self._executor_finalizer = None

        with self._running_callbacks_lock:
            self._running_callbacks.clear()

        if finalizer is not None and finalizer.alive:
            finalizer()

    def _clear_running_callback(
        self,
        key: CallbackInvocationKey,
        future: concurrent.futures.Future[Any],
    ) -> None:
        """Remove a completed callback from the running-callback registry."""
        with self._running_callbacks_lock:
            current_future = self._running_callbacks.get(key)
            if current_future is future:
                self._running_callbacks.pop(key, None)

    def _record_callback_exception(
        self,
        callback_name: str,
        method_name: str,
        exc: BaseException,
    ) -> None:
        """Record and log a callback exception, including BaseException panics."""
        error_message = str(exc) or exc.__class__.__name__
        self._record_failure(callback_name, method_name, "exception", error_message)
        logger.warning(
            f"Callback {callback_name}.{method_name} failed: {error_message} "
            "- continuing optimization",
            exc_info=(type(exc), exc, exc.__traceback__),
        )

    def _run_callback_safe(
        self,
        callback_name: str,
        method_name: str,
        method_func: Callable[..., Any],
        *args: Any,
    ) -> None:
        """Run a callback method and contain failures other than shutdown interrupts."""
        try:
            method_func(*args)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: B036 - pyo3 panics bypass Exception.
            self._record_callback_exception(callback_name, method_name, exc)

    def _consume_callback_future(
        self,
        callback_name: str,
        method_name: str,
        future: concurrent.futures.Future[Any],
    ) -> None:
        """Consume a callback future so executor-captured failures are observable."""
        try:
            future.result()
        except concurrent.futures.CancelledError:
            return
        except BaseException as exc:  # noqa: B036 - future may hold a pyo3 panic.
            self._record_callback_exception(callback_name, method_name, exc)

    def _submit_callback(
        self,
        callback_name: str,
        callback: OptimizationCallback,
        method_name: str,
        method_func: Callable[..., Any],
        *args: Any,
    ) -> concurrent.futures.Future[Any] | None:
        """Submit a callback unless the same method is already running."""
        executor = self._ensure_executor()
        key = (id(callback), method_name)

        with self._running_callbacks_lock:
            current_future = self._running_callbacks.get(key)
            if current_future is not None:
                if current_future.done():
                    self._running_callbacks.pop(key, None)
                else:
                    logger.warning(
                        f"Callback {callback_name}.{method_name} is still running "
                        "from a previous invocation - skipping"
                    )
                    return None

            # Start callbacks in a fresh context so pooled worker threads do not
            # retain or inherit caller-specific contextvars across invocations.
            future = executor.submit(
                contextvars.Context().run,
                self._run_callback_safe,
                callback_name,
                method_name,
                method_func,
                *args,
            )
            self._running_callbacks[key] = future

        self_ref = weakref.ref(self)

        def _on_done(done_future: concurrent.futures.Future[Any]) -> None:
            manager = self_ref()
            if manager is not None:
                try:
                    manager._consume_callback_future(
                        callback_name, method_name, done_future
                    )
                finally:
                    manager._clear_running_callback(key, done_future)

        future.add_done_callback(_on_done)
        return future

    def _invoke_callback_safe(
        self,
        callback: OptimizationCallback,
        method_name: str,
        method_func: Callable[..., Any],
        *args: Any,
    ) -> None:
        """Safely invoke a callback method with timeout and exception handling.

        Args:
            callback: The callback instance
            method_name: Name of the method being called (for logging)
            method_func: The actual method to call
            *args: Arguments to pass to the method

        Notes:
            Timeout protection is best-effort only. A timeout stops waiting on
            the callback future but does not forcibly terminate a callback that
            is already running.
        """
        callback_name = callback.__class__.__name__

        # If timeout is disabled, invoke directly with exception handling only
        if not self.timeout or self.timeout <= 0:
            self._run_callback_safe(callback_name, method_name, method_func, *args)
            return

        callback_args = tuple(_snapshot_callback_arg(arg) for arg in args)

        # Use a shared ThreadPoolExecutor for timeout protection to avoid
        # creating a new thread pool per callback invocation.
        future = self._submit_callback(
            callback_name,
            callback,
            method_name,
            method_func,
            *callback_args,
        )
        if future is None:
            return

        try:
            future.result(timeout=self.timeout)
        except concurrent.futures.TimeoutError:
            self._record_failure(
                callback_name,
                method_name,
                "timeout",
                f"Timed out after {self.timeout}s",
            )
            logger.warning(
                f"Callback {callback_name}.{method_name} timed out "
                f"after {self.timeout}s - continuing optimization"
            )
            # Cancel if possible (may not stop already-running threads)
            future.cancel()
        except (KeyboardInterrupt, SystemExit):
            # Propagate shutdown interrupts from either the caller or the callback.
            raise
        except BaseException as exc:  # noqa: B036 - future may hold a pyo3 panic.
            self._record_callback_exception(callback_name, method_name, exc)

    def _record_failure(
        self, callback_name: str, method: str, error_type: str, error_message: str
    ) -> None:
        """Record a callback failure for later reporting."""
        self.callback_failures.append(
            CallbackFailure(
                callback_name=callback_name,
                method=method,
                error_type=error_type,
                error_message=error_message,
            )
        )

    def get_failure_summary(self) -> dict[str, Any]:
        """Get a summary of all callback failures.

        Returns:
            Dictionary with failure counts and details
        """
        if not self.callback_failures:
            return {"total_failures": 0, "failures": []}

        return {
            "total_failures": len(self.callback_failures),
            "timeout_count": sum(
                1 for f in self.callback_failures if f.error_type == "timeout"
            ),
            "exception_count": sum(
                1 for f in self.callback_failures if f.error_type == "exception"
            ),
            "failures": [
                {
                    "callback": f.callback_name,
                    "method": f.method,
                    "type": f.error_type,
                    "message": f.error_message,
                }
                for f in self.callback_failures
            ],
        }

    _LIFECYCLE_HOOKS = (
        "on_optimization_start",
        "on_trial_start",
        "on_trial_complete",
        "on_optimization_complete",
    )

    @classmethod
    def _validate_callback(cls, callback: Any) -> None:
        """Reject an entry that is not a callback at all, at registration.

        A mistyped entry (``None``, a bare function) has none of the lifecycle
        hooks and could only be skipped on every event of the run. A partial
        callback stays allowed: ``_optional_hook`` warns once per missing hook.
        """
        if not any(
            callable(getattr(callback, hook, None)) for hook in cls._LIFECYCLE_HOOKS
        ):
            error = TypeError(
                "callbacks must be OptimizationCallback instances; "
                "an entry has no lifecycle hook"
            )
            error.add_note(f"Received type: {type(callback).__name__}")
            raise error

    def add_callback(self, callback: OptimizationCallback) -> None:
        """Add a callback."""
        self._validate_callback(callback)
        self.callbacks.append(callback)

    def remove_callback(self, callback: OptimizationCallback) -> None:
        """Remove a callback."""
        if callback in self.callbacks:
            self.callbacks.remove(callback)

    def _optional_hook(
        self, callback: Any, method_name: str
    ) -> Callable[..., Any] | None:
        """Look up a hook; warn once and return None if the callback lacks it.

        Only the attribute lookup is guarded. Exceptions raised *inside* a hook
        still go through ``_invoke_callback_safe`` and are recorded as before.
        """
        hook = getattr(callback, method_name, None)
        if callable(hook):
            return hook  # type: ignore[no-any-return]
        key = (id(callback), method_name)
        if key not in self._warned_missing_hooks:
            self._warned_missing_hooks.add(key)
            logger.warning(
                f"Callback {callback.__class__.__name__} has no {method_name}; "
                "skipping it (subclass OptimizationCallback to implement every hook)"
            )
        return None

    def on_run_settings(self, settings: dict[str, Any]) -> None:
        """Notify callbacks that implement the optional run-settings hook."""
        for callback in self.callbacks:
            hook = getattr(callback, "on_run_settings", None)
            if not callable(hook):
                continue
            self._invoke_callback_safe(callback, "on_run_settings", hook, settings)

    def on_optimization_start(
        self, config_space: dict[str, Any], objectives: list[str], algorithm: str
    ) -> None:
        """Notify all callbacks of optimization start."""
        logger.debug(
            f"on_optimization_start called with {len(self.callbacks)} callbacks"
        )
        for i, callback in enumerate(self.callbacks):
            logger.debug(f"Calling callback {i}: {callback.__class__.__name__}")
            hook = self._optional_hook(callback, "on_optimization_start")
            if hook is None:
                continue
            self._invoke_callback_safe(
                callback,
                "on_optimization_start",
                hook,
                config_space,
                objectives,
                algorithm,
            )

    def on_trial_start(self, trial_number: int, config: dict[str, Any]) -> None:
        """Notify all callbacks of trial start."""
        for callback in self.callbacks:
            hook = self._optional_hook(callback, "on_trial_start")
            if hook is None:
                continue
            self._invoke_callback_safe(
                callback,
                "on_trial_start",
                hook,
                trial_number,
                config,
            )

    def on_trial_complete(self, trial: TrialResult, progress: ProgressInfo) -> None:
        """Notify all callbacks of trial completion."""
        for callback in self.callbacks:
            hook = self._optional_hook(callback, "on_trial_complete")
            if hook is None:
                continue
            self._invoke_callback_safe(
                callback,
                "on_trial_complete",
                hook,
                trial,
                progress,
            )

    def on_optimization_complete(self, result: OptimizationResult) -> None:
        """Notify all callbacks of optimization completion."""
        try:
            for callback in self.callbacks:
                hook = self._optional_hook(callback, "on_optimization_complete")
                if hook is None:
                    continue
                self._invoke_callback_safe(
                    callback,
                    "on_optimization_complete",
                    hook,
                    result,
                )
        finally:
            self.close()


class DetailedProgressCallback(OptimizationCallback):
    """Detailed progress callback that shows comprehensive optimization information.

    This callback provides detailed progress tracking with:
    - Configuration space overview
    - Trial-by-trial configuration details
    - Metrics for each trial
    - Visual progress bar
    - Running best score tracking
    """

    def __init__(
        self, show_config_details: bool = True, show_metrics: bool = True
    ) -> None:
        """Initialize detailed progress callback.

        Args:
            show_config_details: Whether to show configuration details for each trial
            show_metrics: Whether to show metrics after each trial
        """
        self.show_config_details = show_config_details
        self.show_metrics = show_metrics
        self.trial_count = 0
        self._started_trials = _StartedTrials()
        self.total_trials = 0
        self.configs_tested: list[Any] = []

    def on_optimization_start(
        self, config_space: dict[str, Any], objectives: list[str], algorithm: str
    ) -> None:
        """Called when optimization starts."""
        # Calculate total number of configurations
        total = 1
        for _param, values in config_space.items():
            if isinstance(values, list):
                total *= len(distinct_values(values))
        if total <= 0:
            logger.warning(
                "Calculated configuration combinations is zero; detailed progress "
                "will fall back to runtime counts."
            )
            self.total_trials = 0
        else:
            self.total_trials = total

        _safe_print("\n" + "=" * 60)
        _safe_print("🚀 OPTIMIZATION STARTING")
        _safe_print("=" * 60)
        _safe_print(f"📊 Algorithm: {_sanitize_user_label(algorithm)}")
        _safe_print(f"🎯 Objectives: {_sanitize_user_labels(objectives)}")
        _safe_print("🔧 Configuration Space:")

        for param, values in _redacted_config(config_space).items():
            _safe_print(f"   • {param}: {values}")

        if self.total_trials > 0:
            _safe_print(f"\n📈 Total configurations to test: {self.total_trials}")
        else:
            _safe_print(
                "\n📈 Total configurations to test: unknown (will infer from observed trials)"
            )
        _safe_print("-" * 60 + "\n")

    def on_trial_start(self, trial_number: int, config: dict[str, Any]) -> None:
        """Called when a trial starts."""
        self.trial_count = trial_number + 1
        self._started_trials.start(self.trial_count, config)
        self.configs_tested.append(config)

        total_display = self.total_trials if self.total_trials > 0 else "?"
        _safe_print(f"▶️  Trial {self.trial_count}/{total_display} starting...")

        if self.show_config_details:
            _safe_print("   Configuration:")
            for key, value in _redacted_config(config).items():
                if isinstance(value, float):
                    _safe_print(f"     • {key}: {value:.2f}")
                else:
                    _safe_print(f"     • {key}: {value}")

    def on_trial_complete(self, trial: TrialResult, progress: ProgressInfo) -> None:
        """Called when a trial completes."""
        status_icon = "✅" if trial.status == "completed" else "❌"
        trial_number = self._started_trials.take(
            getattr(trial, "config", None), self.trial_count
        )

        total_display = self.total_trials or progress.total_trials
        if not total_display or total_display <= 0:
            total_display_str = "?"
        else:
            total_display_str = str(total_display)

        _safe_print(f"{status_icon} Trial {trial_number}/{total_display_str} completed")

        if self.show_metrics and trial.metrics:
            _safe_print("   Metrics:")
            for metric, value in trial.metrics.items():
                shown = f"{value:.3f}" if isinstance(value, float) else value
                _safe_print(f"     • {metric}: {shown}")

        if progress.best_score is not None:
            _safe_print(f"   🏆 Best score so far: {progress.best_score:.3f}")

        bar, percent = self._progress_bar(progress)
        _safe_print(f"   Progress: [{bar}] {percent:.0f}%")
        # Flush once, at the end of the trial's block. `_safe_print` defaults to
        # flush=False, so without this the whole report sits in stdout's buffer
        # whenever output is redirected (a pipe, a log file, nohup) -- which is
        # exactly the non-interactive managed run this callback is trusted to
        # keep from going silent. The heartbeat defers to this callback, so
        # "it printed" has to mean "the user received it", not "it reached the
        # buffer". Flushing here rather than on all seven writes keeps one
        # syscall per trial instead of seven.
        _safe_print(flush=True)

    def _progress_bar(self, progress: ProgressInfo) -> tuple[str, float]:
        """Render the 40-cell progress bar and the completed percentage."""
        denominator_candidates = [
            progress.total_trials,
            self.total_trials,
        ]
        denominator = next(
            (
                value
                for value in denominator_candidates
                if isinstance(value, (int, float)) and value > 0
            ),
            None,
        )

        if denominator is None:
            denominator = max(progress.completed_trials, self.trial_count, 1)

        completed_count = max(progress.completed_trials, self.trial_count)
        completed_ratio = min(completed_count / max(denominator, 1), 1.0)
        percent = completed_ratio * 100

        bar_length = 40
        filled = int(bar_length * percent / 100)
        bar = "█" * filled + "░" * (bar_length - filled)
        return bar, percent

    def _print_header(self, result: OptimizationResult) -> None:
        """Print the completion header."""
        _safe_print("\n" + "=" * 60)
        is_early_stop = result.stop_reason == "timeout" or result.status == "cancelled"
        if _is_user_cancelled(result):
            _safe_print("🛑 OPTIMIZATION CANCELLED BY USER (partial results)")
        elif is_early_stop:
            timeout_value = (
                result.metadata.get("timeout")
                if isinstance(result.metadata, dict)
                else None
            )
            timeout_hint = f" ({timeout_value}s)" if timeout_value else ""
            _safe_print(f"⚠️ OPTIMIZATION STOPPED EARLY: TIMEOUT REACHED{timeout_hint}")
        else:
            _safe_print("✨ OPTIMIZATION COMPLETE!")
        _safe_print("=" * 60)

    def _print_config(self, config: dict[str, Any]) -> None:
        """Print the best configuration."""
        _safe_print("⚙️  Best Configuration:")
        for key, value in _redacted_config(config).items():
            formatted = f"{value:.2f}" if isinstance(value, float) else str(value)
            _safe_print(f"   • {key}: {formatted}")

    def on_optimization_complete(self, result: OptimizationResult) -> None:
        """Called when optimization completes."""
        self._print_header(result)

        if result.best_score is not None:
            _safe_print(f"🏆 Best Score: {result.best_score:.3f}")

        if result.best_config:
            self._print_config(result.best_config)

        if result.duration:
            _safe_print(f"⏱️  Total Time: {result.duration:.1f} seconds")

        if result.success_rate:
            _safe_print(f"📊 Success Rate: {result.success_rate:.1%}")

        if result.stop_reason and result.stop_reason != "timeout":
            _safe_print(f"🛑 Stop reason: {result.stop_reason}")

        if result.run_label:
            _safe_print(f"🔖 Run: {result.run_label}")
        if result.cloud_url:
            _safe_print(f"🔗 View: {result.cloud_url}")
        elif (
            result.run_label
            and isinstance(result.metadata, dict)
            and result.metadata.get("offline_mode")
        ):
            _safe_print("   Run locally — sync to cloud with `traigent sync`")

        _safe_print("=" * 60 + "\n")


# Convenience functions for common callback combinations
def get_default_callbacks() -> list[OptimizationCallback]:
    """Get default callbacks for optimization."""
    return [ProgressBarCallback(), StatisticsCallback()]


def get_verbose_callbacks() -> list[OptimizationCallback]:
    """Get verbose callbacks for detailed logging."""
    return [ProgressBarCallback(), LoggingCallback(), StatisticsCallback()]


def get_detailed_callbacks() -> list[OptimizationCallback]:
    """Get detailed callbacks with comprehensive progress tracking."""
    return [DetailedProgressCallback(), StatisticsCallback()]
