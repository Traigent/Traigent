"""Opt-in upload of a run's examples at session create (``upload_examples``).

Off by default: no example text leaves the machine. When on, the typed
``POST /api/v1/sessions`` of a connected run carries the closed
``evaluation_examples`` block: ``row_count`` and, per example, ``row`` (0-based
position in the run's full dataset, before any cap), ``input`` and
``expected_output``.
Nothing else of an example is sent.

A create that carried the block counts only when the answer's
``evaluation_examples_stored`` equals the number of rows sent.

The block is customer content. It is held only by :class:`ExampleUpload`, which
never prints it, and no message here quotes a value: refusals name row numbers
and counts.

A value that is not a string is sent as JSON text: sorted keys, no spaces,
UTF-8 not escaped, NaN and infinity refused. Strings are sent as they are.

Contract: TraigentSchema ``datasets/session_evaluation_examples_schema.json``.
"""

# Traceability: CONC-Layer-Core CONC-Quality-Security FUNC-SECURITY

from __future__ import annotations

import json
import os
from typing import Any
from urllib.parse import urlsplit

from traigent.cloud.client import SessionContractError
from traigent.config.backend_config import BackendConfig
from traigent.utils import optimization_only_egress as oo_egress
from traigent.utils.env_config import is_backend_offline, is_truthy
from traigent.utils.example_manifest import contains_held_out, dataset_rows
from traigent.utils.exceptions import ConfigurationError
from traigent.utils.logging import get_logger

logger = get_logger(__name__)

ENV_VAR = "TRAIGENT_UPLOAD_EXAMPLES"
FIELD = "evaluation_examples"
STORED_FIELD = "evaluation_examples_stored"
MAX_ROWS = 1000
MAX_TEXT_CHARS = 50_000
_ON = frozenset({"1", "true", "yes", "on"})
_OFF = frozenset({"0", "false", "no", "off"})
_SHOWN_ROWS = 10


class ExampleUploadError(SessionContractError):
    """The SDK stopped the run because its examples could not be uploaded.

    A :class:`SessionContractError`, so it is never absorbed into a local
    fallback or a retry with another request shape. Carries a status and a
    closed error code only.
    """

    def __init__(
        self,
        status_code: int | None = None,
        error_code: str = "",
        *,
        unconfirmed: bool = False,
        reason: str = "",
    ) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.unconfirmed = unconfirmed
        answer = ""
        if status_code is not None:
            answer = f" (HTTP {status_code}{', ' + error_code if error_code else ''})"
        if reason:
            pass
        elif unconfirmed:
            reason = (
                "the examples were sent, and the server did not confirm that it "
                "stored all of them; the server may have created the session. It "
                "may need an update"
            )
        elif status_code == 413:
            reason = (
                f"the request is larger than the server accepts{answer}, about "
                "1 MiB in total for one request. Upload a smaller dataset"
            )
        else:
            reason = f"the server did not accept or did not confirm the example upload{answer}"
        outcome = (
            "The SDK stopped the run" if unconfirmed else "The run was not started"
        )
        super().__init__(
            f"{outcome}: {reason}. It is not retried without the "
            "examples and nothing runs locally instead. Turn upload_examples off "
            "to run without uploading."
        )


class ExampleUpload:
    """The rows one run uploads. Never printed: its repr holds only the count."""

    __slots__ = ("_rows", "api_base", "option")

    def __init__(
        self,
        rows: tuple[tuple[str, str | None], ...],
        option: bool | None = None,
        api_base: str = "",
    ) -> None:
        self._rows = rows
        #: The backend address resolved at the start: the only one posted to.
        self.api_base = api_base
        #: The decorator's setting, read again just before the request.
        self.option = option

    def still_wanted(self) -> bool:
        """Consent re-read at send time: off anywhere means nothing is sent."""
        policy = oo_egress.policy_from_headers(self.api_base, _key_headers())
        return (
            upload_requested(self.option)
            and not is_backend_offline()
            and not _globally_offline()
            and not is_truthy(os.getenv("TRAIGENT_PRIVACY_MODE"))
            and not oo_egress.is_active(policy)
        )

    @property
    def row_count(self) -> int:
        return len(self._rows)

    def to_wire(self) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for position, (text, expected) in enumerate(self._rows):
            row: dict[str, Any] = {"row": position, "input": text}
            if expected is not None:
                row["expected_output"] = expected
            rows.append(row)
        return {"row_count": len(rows), "rows": rows}

    def __repr__(self) -> str:
        return f"ExampleUpload(row_count={self.row_count})"


def upload_requested(option: Any, env: Any = None) -> bool:
    """Whether upload is on. Either place that says off wins over one that says on."""
    if option is not None and not isinstance(option, bool):
        raise ConfigurationError("upload_examples must be True or False.")
    source = os.environ if env is None else env
    value = source.get(ENV_VAR)
    raw = None if value is None else str(value).strip().lower()
    if raw is not None and raw not in _ON | _OFF:
        raise ConfigurationError(  # no-echo-ok: variable name and fixed values
            f"{ENV_VAR} must be one of {', '.join(sorted(_ON | _OFF))} or unset; "
            "a blank value is not unset."
        )
    if raw in _OFF or option is False:
        return False
    return raw in _ON or option is True


def _key_headers() -> dict[str, str] | None:
    """The run's API key as the header its backend client sends."""
    key = BackendConfig.get_api_key()
    return {"X-API-Key": key} if key else None


def _globally_offline() -> bool:
    """Whether ``traigent.initialize(config=...)`` asked for offline runs."""
    from traigent.api.functions import get_global_config

    return get_global_config().get("offline") is True


def nothing_leaves() -> bool:
    """Whether a global offline setting forbids any upload."""
    return is_backend_offline() or _globally_offline()


def _address(url: str) -> tuple[str, str, int | None, str]:
    """A base URL as comparable (scheme, host, port, path)."""
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        port = -1
    if port == {"https": 443, "http": 80}.get(parts.scheme):
        port = None
    return parts.scheme, parts.hostname or "unknown host", port, parts.path.rstrip("/")


def _host(url: str) -> str:
    _, name, port, _ = _address(url)
    return f"{name}:{port}" if port else name


def run_api_base() -> str:
    """The base address the run's backend client will use."""
    return BackendConfig.build_api_base(BackendConfig.get_backend_url())


def check_backend(api_base: str) -> None:
    """Refuse when ``initialize(api_url=...)`` names another address than the run's."""
    from traigent.api.functions import get_global_config

    configured = get_global_config().get("traigent_api_url")
    if not configured or _address(configured) == _address(api_base):
        return
    hosts = (
        f"the global configuration names {_host(configured)} but this run would "
        f"upload to {_host(api_base)}"
    )
    if _host(configured) == _host(api_base):
        differ = (
            "paths" if _address(configured)[3] != _address(api_base)[3] else "schemes"
        )
        hosts += f" (the {differ} differ)"
    raise ConfigurationError(  # no-echo-ok: host names only
        f"upload_examples refused: {hosts}. Make them the same "
        "(TRAIGENT_BACKEND_URL) or turn the option off."
    )


def check_unmoved(upload: ExampleUpload, client_base: str) -> None:
    """Refuse when the client no longer points where the run started."""
    if _address(client_base) != _address(upload.api_base):
        raise ExampleUploadError(
            reason=(
                "the backend address changed after the run started, so the "
                "examples were not sent"
            )
        )


def check_settings(
    *, dataset_id: str | None, content_less: bool, privacy: bool
) -> None:
    """Refuse an upload that the run's settings do not allow."""
    if content_less:
        raise ConfigurationError(
            "upload_examples cannot be used with content_less "
            "(content_less=True or TRAIGENT_CONTENT_LESS): turn one of them off."
        )
    if privacy:
        raise ConfigurationError(
            "upload_examples cannot be used in privacy mode "
            "(privacy_enabled or TRAIGENT_PRIVACY_MODE): turn one of them off."
        )
    # The run's credential: a refusal remembered for it counts like the setting.
    policy = oo_egress.policy_from_headers(run_api_base(), _key_headers())
    if oo_egress.is_active(policy):
        raise ConfigurationError(  # no-echo-ok: variable name only
            "upload_examples cannot be used with optimization_only "
            f"({oo_egress.ENV_VAR}): turn one of them off."
        )
    if not dataset_id:
        raise ConfigurationError(
            "upload_examples needs an explicit dataset id: add "
            "evaluation=EvaluationOptions(dataset_id='<a stable name you choose>') "
            "to @traigent.optimize. It is never derived from a file name."
        )


def _as_text(value: Any) -> str | None:
    """``value`` as it is sent, or ``None`` when it has no JSON text form."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError, RecursionError):  # silent-ok: the run is refused
        # The message could quote the value: it is dropped, not chained.
        return None


def _text_problem(text: str) -> str | None:
    if len(text) > MAX_TEXT_CHARS:
        return f"longer than {MAX_TEXT_CHARS} characters"
    if "\x00" in text:
        return "contains a NUL character"
    try:
        text.encode("utf-8")
    except UnicodeError:
        return "contains an unpaired surrogate"
    return None


def _checked_row(example: Any) -> tuple[tuple[str, str | None], str | None]:
    """``((input, expected_output), problem)`` of one example."""
    if example.input_data is None or example.input_data == "":
        return ("", None), "empty input"
    text = _as_text(example.input_data)
    expected = None
    if example.expected_output is not None:
        expected = _as_text(example.expected_output)
        if expected is None:
            return ("", None), "expected output has no JSON form"
    if text is None:
        return ("", None), "input has no JSON form"
    problem = _text_problem(text)
    if problem:
        return ("", None), f"input {problem}"
    if expected is not None and (problem := _text_problem(expected)):
        return ("", None), f"expected output {problem}"
    return (text, expected), None


def _numbers(rows: list[int]) -> str:
    shown = ", ".join(map(str, rows[:_SHOWN_ROWS]))
    return shown + (", ..." if len(rows) > _SHOWN_ROWS else "")


def build_upload(
    dataset: Any, option: bool | None = None, api_base: str = ""
) -> ExampleUpload:
    """The block for ``dataset``, the run's full dataset. Refuses, never trims."""
    if contains_held_out(dataset):
        raise ConfigurationError(
            "upload_examples cannot upload a dataset that is, or contains, held-out "
            "test data: use a dataset without test rows or turn the option off."
        )
    count = len(dataset.examples)
    mapping = dataset_rows(dataset)
    if mapping != (list(range(count)), count):
        raise ConfigurationError(
            "upload_examples needs a dataset whose rows are numbered from 0 as the "
            "run reports them; this one is a selection or reordering of a larger "
            "dataset. Use the whole dataset or turn the option off."
        )
    if not 1 <= count <= MAX_ROWS:
        raise ConfigurationError(  # no-echo-ok: row counts only
            f"upload_examples accepts 1 to {MAX_ROWS} rows; this dataset has {count}."
        )
    rows: list[tuple[str, str | None]] = []
    problems: dict[str, list[int]] = {}
    for position, example in enumerate(dataset.examples):
        row, problem = _checked_row(example)
        if problem:
            problems.setdefault(problem, []).append(position)
        rows.append(row)
    if problems:
        bad = sum(len(found) for found in problems.values())
        detail = "; ".join(
            f"{problem}: rows {_numbers(found)}" for problem, found in problems.items()
        )
        raise ConfigurationError(  # no-echo-ok: fixed text, row numbers and counts
            f"upload_examples refused {bad} of {count} rows (0-based). {detail}."
        )
    return ExampleUpload(tuple(rows), option, api_base)


def attach(payload: dict[str, Any], upload: ExampleUpload) -> dict[str, Any]:
    """``payload`` with the block; only a typed, declared-dataset create takes it."""
    if (
        "configuration_space" not in payload
        or "capabilities" in payload
        or payload.get("dataset_id_source") != "declared"
        or not str(payload.get("dataset_id") or "").strip()
    ):
        raise ExampleUploadError()
    return {**payload, FIELD: upload.to_wire()}


def confirm_stored(body: Any, sent: int) -> None:
    """Require the answer to say it stored exactly the rows sent."""
    stored = body.get(STORED_FIELD) if isinstance(body, dict) else None
    if type(stored) is not int or stored != sent:
        raise ExampleUploadError(unconfirmed=True)


def log_nothing_uploaded() -> None:
    logger.warning(
        "upload_examples is on, but this run is offline, not connected or turned "
        "off before the request: nothing was uploaded."
    )


def log_stored(rows: int, api_base: str, dataset_id: str) -> None:
    logger.warning(  # no-echo-ok: count, host and dataset id
        "Stored %d examples on %s for dataset %s.", rows, _host(api_base), dataset_id
    )
