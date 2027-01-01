"""Fit tuned generation settings to what an OpenAI model's API accepts."""

# Traceability: CONC-Layer-Integration CONC-Quality-Compatibility FUNC-INTEGRATIONS REQ-INT-008

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from traigent.utils.exceptions import ConfigurationError

_SAMPLING_PARAMS = ("temperature", "top_p")
_PENALTY_PARAMS = ("frequency_penalty", "presence_penalty")


def _written_efforts(settings: Mapping[str, Any]) -> list[Any]:
    """Reasoning efforts the caller wrote in ``settings``, in any accepted shape."""
    efforts: list[Any] = []
    for key in ("reasoning_effort", "reasoning"):
        value = settings.get(key)
        # None and the OpenAI SDK's omitted-argument markers mean "not written".
        if value is None or type(value).__name__ in ("NotGiven", "Omit"):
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

    Args:
        params: Arguments about to be sent.
        model: Model the call is for.
        tuned: Names in ``params`` whose values Traigent applied.
        client: Object that may carry the caller's own reasoning setting
            (for example a LangChain chat model).
        tuned_effort: Reasoning effort named by the trial configuration.

    Raises:
        ConfigurationError: A tuned value cannot be sent as it is. It is never
            dropped silently, and the caller's reasoning setting is never
            replaced.
    """
    adapted = dict(params)
    name = str(model or "").removeprefix("openai/").removeprefix("azure/")
    applied = set(tuned) & adapted.keys()
    if not name.startswith("gpt-5.6") or not applied:
        return adapted

    for key in _PENALTY_PARAMS:
        if key in applied:
            if adapted[key]:
                raise ConfigurationError(
                    "gpt-5.6 models accept no frequency or presence penalty. Remove "
                    "the penalties from the configuration space for these models."
                )
            del adapted[key]  # zero is the API default

    if "max_tokens" in applied:
        adapted["max_completion_tokens"] = adapted.pop("max_tokens")
    elif "max_completion_tokens" in applied:
        adapted.pop("max_tokens", None)

    sampling = [key for key in _SAMPLING_PARAMS if key in applied]
    if not sampling:
        return adapted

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
    effective = written or ([] if tuned_effort is None else [tuned_effort])
    if all(effort == "none" for effort in effective):
        if not written:
            adapted["reasoning_effort"] = "none"
        return adapted

    for key in sampling:
        if adapted[key] == 1:
            continue
        raise ConfigurationError(
            "gpt-5.6 models accept a tuned temperature or top_p only with "
            "reasoning_effort='none', and another reasoning setting is in place. "
            "Set it to 'none' or remove temperature and top_p from the "
            "configuration space."
        )
    if "top_p" in sampling:
        del adapted["top_p"]  # 1 is the API default, refused while reasoning
    return adapted
