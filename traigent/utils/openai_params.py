"""Fit tuned generation settings to what an OpenAI model's API accepts."""

# Traceability: CONC-Layer-Integration CONC-Quality-Compatibility FUNC-INTEGRATIONS REQ-INT-008

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Any

from traigent.utils.exceptions import ConfigurationError

_SAMPLING_PARAMS = ("temperature", "top_p")
_PENALTY_PARAMS = ("frequency_penalty", "presence_penalty")
_MODEL_PARAMS = ("model", "model_name")
_GPT_5_6 = re.compile(r"gpt-5\.6([-:].*)?")


def is_gpt_5_6(model: Any) -> bool:
    """Whether ``model`` names the gpt-5.6 family, under any provider prefix."""
    name = str(model or "").rsplit("/", 1)[-1].removeprefix("openai.")
    return _GPT_5_6.fullmatch(name) is not None


def _is_written(value: Any) -> bool:
    """False for None and the OpenAI SDK's omitted-argument markers."""
    return value is not None and type(value).__name__ not in ("NotGiven", "Omit")


def _written_efforts(settings: Mapping[str, Any]) -> list[Any]:
    """Reasoning efforts the caller wrote in ``settings``, in any accepted shape."""
    efforts: list[Any] = []
    for key in ("reasoning_effort", "reasoning"):
        value = settings.get(key)
        if not _is_written(value):
            continue
        efforts.append(value.get("effort") if isinstance(value, Mapping) else value)
    for key in ("extra_body", "model_kwargs"):
        nested = settings.get(key)
        if isinstance(nested, Mapping):
            efforts.extend(_written_efforts(nested))
    return efforts


def adapt_openai_params(
    params: Mapping[str, Any],
    model: Any,
    tuned: Collection[str],
    *,
    client: Any = None,
    tuned_effort: Any = None,
) -> dict[str, Any]:
    """Return ``params`` in the form the model's API accepts.

    gpt-5.6 models refuse ``max_tokens`` and the two penalties, and refuse a
    custom ``temperature`` or ``top_p`` unless reasoning is off. Other models
    are returned unchanged.

    A zero penalty, and ``top_p=1`` while reasoning, are left out: each is the
    API default, so the call behaves as if it had been sent.

    When Traigent chose the model, the caller wrote the other settings for a
    different one, so they are fitted in the same way as tuned values.

    Args:
        params: Arguments about to be sent.
        model: Model the call is for.
        tuned: Names in ``params`` whose final value Traigent set.
        client: Object that may carry the caller's own reasoning setting
            (for example a LangChain chat model).
        tuned_effort: Reasoning effort named by the trial configuration. It is
            sent unless the caller wrote a reasoning setting.

    Raises:
        ConfigurationError: A tuned value cannot be sent as it is. It is never
            dropped silently, and the caller's reasoning setting is never
            replaced.
    """
    adapted = dict(params)
    applied = set(tuned) & adapted.keys()
    if not is_gpt_5_6(model) or not (applied or tuned_effort is not None):
        return adapted

    client_sampling = False
    if applied.intersection(_MODEL_PARAMS):
        fitted = {*_PENALTY_PARAMS, *_SAMPLING_PARAMS}
        if not _is_written(adapted.get("max_completion_tokens")):
            fitted.add("max_tokens")
        applied |= {key for key in fitted if _is_written(adapted.get(key))}
        client_sampling = any(
            isinstance(getattr(client, key, None), (int, float))
            for key in _SAMPLING_PARAMS
        )

    for key in _PENALTY_PARAMS:
        if key in applied:
            if adapted[key]:
                raise ConfigurationError(
                    "gpt-5.6 models accept no frequency or presence penalty. Remove "
                    "the penalties from the configuration space, or from the call, "
                    "for these models."
                )
            del adapted[key]  # zero is the API default

    written = _written_efforts(adapted)
    if not written and client is not None:
        written = _written_efforts(
            {
                key: getattr(client, key, None)
                for key in (
                    "reasoning_effort",
                    "reasoning",
                    "extra_body",
                    "model_kwargs",
                )
            }
        )
    if not written and tuned_effort is not None:
        adapted["reasoning_effort"] = tuned_effort
    effective = written or ([] if tuned_effort is None else [tuned_effort])
    reasoning = any(effort != "none" for effort in effective)

    if "max_tokens" in applied:
        adapted["max_completion_tokens"] = adapted.pop("max_tokens")
    elif "max_completion_tokens" in applied:
        adapted.pop("max_tokens", None)

    sampling = [key for key in _SAMPLING_PARAMS if key in applied]
    if reasoning:
        for key in sampling:
            if adapted[key] != 1:
                raise ConfigurationError(
                    "gpt-5.6 models accept a tuned temperature or top_p only with "
                    "reasoning_effort='none', and another reasoning setting is in "
                    "place. Set it to 'none' or remove temperature and top_p from "
                    "the configuration space and the call."
                )
        if "top_p" in sampling:
            del adapted["top_p"]  # 1 is the API default, refused while reasoning
        return adapted

    turned_off = bool(sampling or client_sampling) and not written
    if turned_off:
        adapted["reasoning_effort"] = "none"
    # The caller's own limit would fail the call Traigent just made reasoning-free.
    # A caller who wrote both token fields keeps both.
    if (
        (turned_off or (not written and tuned_effort is not None))
        and "max_tokens" in adapted
        and not _is_written(adapted.get("max_completion_tokens"))
    ):
        adapted["max_completion_tokens"] = adapted.pop("max_tokens")
    return adapted
