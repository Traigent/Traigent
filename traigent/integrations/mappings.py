"""Static parameter and method mappings for framework overrides.

This module is the single active source of truth for framework parameter mappings.
FrameworkOverrideManager loads these directly — there is no separate plugin-precedence
layer on top of them. They are used for:
1. Class-level (constructor) parameter injection — ONLY constructor-valid kwargs
2. Method-level parameter injection — specifying which params each method accepts
3. Method-specific parameter name translations (see METHOD_PARAMETER_TRANSLATIONS)

IMPORTANT — constructor vs method params:
  Class-level PARAMETER_MAPPINGS must contain ONLY parameters that are valid kwargs
  for the class __init__. Generation params (temperature, max_tokens, top_p, etc.)
  that are NOT accepted by __init__ must NOT appear in PARAMETER_MAPPINGS — doing so
  causes TypeError when the constructor override injects them. Generation params for
  such classes belong exclusively in METHOD_MAPPINGS and METHOD_PARAMETER_TRANSLATIONS.

# Traceability: CONC-Layer-Integration CONC-Quality-Compatibility FUNC-INTEGRATIONS REQ-INT-008
"""

from __future__ import annotations

_OPENAI_CLIENT = "openai.OpenAI"
_OPENAI_ASYNC_CLIENT = "openai.AsyncOpenAI"
_LANGCHAIN_CHAT_OPENAI = "langchain_openai.ChatOpenAI"
_ANTHROPIC_CLIENT = "anthropic.Anthropic"
_ANTHROPIC_ASYNC_CLIENT = "anthropic.AsyncAnthropic"
_METHOD_COMPLETIONS_CREATE = "completions.create"
_METHOD_CHAT_COMPLETIONS_CREATE = "chat.completions.create"
_METHOD_MESSAGES_CREATE = "messages.create"
_METHOD_MESSAGES_STREAM = "messages.stream"
_HF_ASYNC_INFERENCE_CLIENT = "huggingface_hub.AsyncInferenceClient"

_HF_INFERENCE_CLIENT = "huggingface_hub.InferenceClient"

# Parameter mappings from Traigent canonical names to framework-specific parameter names.
# Keys are fully-qualified class names, values are dicts mapping traigent_param -> framework_param
PARAMETER_MAPPINGS: dict[str, dict[str, str]] = {
    # OpenAI SDK mappings
    _OPENAI_CLIENT: {
        "model": "model",
        "temperature": "temperature",
        "max_tokens": "max_tokens",
        "top_p": "top_p",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
        "stream": "stream",
        "tools": "tools",
    },
    _OPENAI_ASYNC_CLIENT: {
        "model": "model",
        "temperature": "temperature",
        "max_tokens": "max_tokens",
        "top_p": "top_p",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
        "stream": "stream",
        "tools": "tools",
    },
    # LangChain mappings
    "langchain.llms.OpenAI": {
        "model": "model_name",
        "temperature": "temperature",
        "max_tokens": "max_tokens",
        "top_p": "top_p",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
    },
    "langchain_openai.OpenAI": {
        "model": "model",
        "temperature": "temperature",
        "max_tokens": "max_tokens",
        "top_p": "top_p",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
        "streaming": "streaming",
    },
    _LANGCHAIN_CHAT_OPENAI: {
        "model": "model",
        "temperature": "temperature",
        "max_tokens": "max_tokens",
        "top_p": "top_p",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
        "streaming": "streaming",
    },
    # Anthropic mappings
    _ANTHROPIC_CLIENT: {
        "model": "model",
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "stop_sequences": "stop_sequences",
        "stream": "stream",
        "tools": "tools",
        "system_prompt": "system",
    },
    _ANTHROPIC_ASYNC_CLIENT: {
        "model": "model",
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "stop_sequences": "stop_sequences",
        "stream": "stream",
        "tools": "tools",
        "system_prompt": "system",
    },
    # LangChain Anthropic mappings
    "langchain_anthropic.ChatAnthropic": {
        "model": "model",
        "temperature": "temperature",
        "max_tokens": "max_tokens",
        "top_p": "top_p",
        "top_k": "top_k",
        "stop_sequences": "stop",
        "streaming": "streaming",
    },
    # Cohere mappings
    "cohere.Client": {
        "model": "model",
        "temperature": "temperature",
        "max_tokens": "max_tokens",
        "top_p": "p",
        "top_k": "k",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
        "stop_sequences": "stop_sequences",
        "stream": "stream",
        "tools": "tools",
    },
    "cohere.AsyncClient": {
        "model": "model",
        "temperature": "temperature",
        "max_tokens": "max_tokens",
        "top_p": "p",
        "top_k": "k",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
        "stop_sequences": "stop_sequences",
        "stream": "stream",
        "tools": "tools",
    },
    # HuggingFace mappings (transformers — legacy/direct-model path)
    "transformers.pipeline": {
        "model": "model",
        "temperature": "temperature",
        "max_tokens": "max_new_tokens",
        "top_p": "top_p",
        "top_k": "top_k",
        "stop_sequences": "stop",
        "stream": "streamer",
    },
    "transformers.AutoModelForCausalLM": {
        "model": "pretrained_model_name_or_path",
        "temperature": "temperature",
        "max_tokens": "max_new_tokens",
        "top_p": "top_p",
        "top_k": "top_k",
    },
    # HuggingFace Hub InferenceClient mappings (primary auto-override surface)
    #
    # CONSTRUCTOR-ONLY params: InferenceClient.__init__ accepts model, token, timeout,
    # base_url, headers, cookies, api_key — it does NOT accept generation kwargs such as
    # temperature, max_tokens/max_new_tokens, top_p, top_k, stop, or stream.
    # Injecting those into __init__ raises TypeError (issue #1570).
    #
    # Generation params live ONLY in METHOD_MAPPINGS (to control which methods receive them)
    # and METHOD_PARAMETER_TRANSLATIONS (for max_tokens → max_new_tokens in text_generation).
    _HF_INFERENCE_CLIENT: {
        "model": "model",
    },
    _HF_ASYNC_INFERENCE_CLIENT: {
        "model": "model",
    },
    # PydanticAI mappings — discovery/documentation only.
    # IMPORTANT: PydanticAI requires these params inside the `model_settings` dict,
    # NOT as top-level kwargs. Actual injection must go through
    # PydanticAIPlugin.apply_overrides() which handles the nesting.
    "pydantic_ai.Agent": {
        "temperature": "temperature",
        "max_tokens": "max_tokens",
        "top_p": "top_p",
    },
    # Mock classes for testing
    "MockOpenAI": {
        "model": "model",
        "temperature": "temperature",
        "max_tokens": "max_tokens",
    },
    "MockLangChainOpenAI": {
        "model": "model",
        "temperature": "temperature",
        "max_tokens": "max_tokens",
    },
}

# Pairs of tuned names that set the same provider argument and may not be used
# together. Neither may win silently: up to 0.37.2 Cohere's own name was applied and
# the canonical one ignored, while elsewhere in these tables the canonical name wins.
_COHERE_EXCLUSIVE_NAMES = (("p", "top_p"), ("k", "top_k"))
EXCLUSIVE_PARAMETER_NAMES: dict[str, tuple[tuple[str, str], ...]] = {
    "cohere.Client": _COHERE_EXCLUSIVE_NAMES,
    "cohere.AsyncClient": _COHERE_EXCLUSIVE_NAMES,
}

# NOTE: "stop" is canonical and must be listed AFTER its alias "stop_sequences" so it
# wins when both are configured (the injection loop applies params in list order).
# Method mappings: Maps class names to methods and which parameters each method accepts.
# Used for method-level parameter injection (e.g., chat.completions.create).
METHOD_MAPPINGS: dict[str, dict[str, list[str]]] = {
    # OpenAI SDK methods that accept parameters
    _OPENAI_CLIENT: {
        # Capture-only entries: usage is recorded for the trial's cost, but no
        # trial parameters are injected into these calls (issue #2444).
        "chat.completions.parse": [],
        "responses.create": [],
        "responses.parse": [],
        _METHOD_COMPLETIONS_CREATE: [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "stop_sequences",
            "stop",
            "stream",
        ],
        _METHOD_CHAT_COMPLETIONS_CREATE: [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "stop_sequences",
            "stop",
            "stream",
            "tools",
        ],
    },
    _OPENAI_ASYNC_CLIENT: {
        # Capture-only entries: usage is recorded for the trial's cost, but no
        # trial parameters are injected into these calls (issue #2444).
        "chat.completions.parse": [],
        "responses.create": [],
        "responses.parse": [],
        _METHOD_COMPLETIONS_CREATE: [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "stop_sequences",
            "stop",
            "stream",
        ],
        _METHOD_CHAT_COMPLETIONS_CREATE: [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "stop_sequences",
            "stop",
            "stream",
            "tools",
        ],
    },
    # Anthropic methods
    _ANTHROPIC_CLIENT: {
        _METHOD_MESSAGES_CREATE: [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "stop_sequences",
            "stop",
            "stream",
            "tools",
            "system",
        ],
        _METHOD_MESSAGES_STREAM: [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "stop_sequences",
            "stop",
            "tools",
            "system",
        ],
    },
    _ANTHROPIC_ASYNC_CLIENT: {
        _METHOD_MESSAGES_CREATE: [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "stop_sequences",
            "stop",
            "stream",
            "tools",
            "system",
        ],
        _METHOD_MESSAGES_STREAM: [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "stop_sequences",
            "stop",
            "tools",
            "system",
        ],
    },
    # LangChain methods
    _LANGCHAIN_CHAT_OPENAI: {
        "invoke": [
            "model",
            "temperature",
            "max_tokens",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "stop_sequences",
            "stop",
        ],
        "stream": [
            "model",
            "temperature",
            "max_tokens",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "stop_sequences",
            "stop",
        ],
        "ainvoke": [
            "model",
            "temperature",
            "max_tokens",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "stop_sequences",
            "stop",
        ],
        "astream": [
            "model",
            "temperature",
            "max_tokens",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "stop_sequences",
            "stop",
        ],
    },
    "langchain_anthropic.ChatAnthropic": {
        "invoke": ["model", "temperature", "max_tokens"],
        "stream": ["model", "temperature", "max_tokens"],
        "astream": ["model", "temperature", "max_tokens"],
    },
    # Cohere methods. Both spellings are accepted: the canonical "top_p"/"top_k" and
    # Cohere's own "p"/"k", the only ones that worked up to 0.37.2. Setting both
    # spellings of one argument is refused, see EXCLUSIVE_PARAMETER_NAMES.
    "cohere.Client": {
        "generate": [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "p",
            "k",
            "stream",
        ],
        "chat": [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "p",
            "k",
            "stream",
            "tools",
        ],
    },
    "cohere.AsyncClient": {
        "generate": [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "p",
            "k",
            "stream",
        ],
        "chat": [
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "p",
            "k",
            "stream",
            "tools",
        ],
    },
    # HuggingFace Hub InferenceClient methods (primary auto-override surface)
    #
    # The two methods accept DIFFERENT generation-param NAMES (verified against the
    # installed huggingface_hub signatures — issue #1570 round-3):
    #   * InferenceClient.chat_completion(..., max_tokens, temperature, top_p, stop, stream)
    #       — OpenAI-style names; accepts max_tokens NATIVELY; does NOT accept top_k.
    #   * InferenceClient.text_generation(..., max_new_tokens, temperature, top_p, top_k,
    #       stop, stream) — HF-native names; uses max_new_tokens (NOT max_tokens).
    #
    # Each method lists ONLY the canonical Traigent params it can actually accept.
    # The framework-name translation (e.g. max_tokens -> max_new_tokens for text_generation)
    # is applied per-method via METHOD_PARAMETER_TRANSLATIONS below; chat_completion needs
    # no translation because every param it accepts uses its canonical name (max_tokens is
    # native), so the identity fallback in _create_override_method handles it.
    _HF_INFERENCE_CLIENT: {
        "text_generation": [
            "model",
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "stop",
            "stream",
        ],
        "chat_completion": [
            "model",
            "max_tokens",
            "temperature",
            "top_p",
            "stop",
            "stream",
        ],
    },
    _HF_ASYNC_INFERENCE_CLIENT: {
        "text_generation": [
            "model",
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "stop",
            "stream",
        ],
        "chat_completion": [
            "model",
            "max_tokens",
            "temperature",
            "top_p",
            "stop",
            "stream",
        ],
    },
    # PydanticAI is intentionally absent: Agent.run*/run_stream* take sampling
    # params inside ``model_settings``, not as keyword arguments, and this table
    # only injects top-level kwargs. Tuned values are NOT injected for
    # pydantic_ai.Agent through framework_targets (OptimizedFunction warns about
    # this, #2924). PydanticAIPlugin.apply_overrides does the nesting but this
    # path never calls it; read the trial values with traigent.get_trial_config().
}

# Method-level parameter name translations.
# Used when a method's framework param name differs from the Traigent canonical name
# AND the class-level PARAMETER_MAPPINGS does not carry that translation (because the
# param is not a constructor arg and therefore was intentionally excluded from
# PARAMETER_MAPPINGS to prevent TypeError on __init__).
#
# Structure: class_name -> method_name -> {traigent_param: framework_param}
#
# These translations are merged by FrameworkOverrideManager._create_override_method
# with the class-level PARAMETER_MAPPINGS and an identity fallback for remaining
# supported_params, so only entries that differ from the canonical name are needed.
METHOD_PARAMETER_TRANSLATIONS: dict[str, dict[str, dict[str, str]]] = {
    # stop / stop_sequences aliasing (#2925): ``stop`` is the canonical name; each
    # provider receives the keyword its method accepts.
    _OPENAI_CLIENT: {
        _METHOD_CHAT_COMPLETIONS_CREATE: {"stop_sequences": "stop"},
        _METHOD_COMPLETIONS_CREATE: {"stop_sequences": "stop"},
    },
    _OPENAI_ASYNC_CLIENT: {
        _METHOD_CHAT_COMPLETIONS_CREATE: {"stop_sequences": "stop"},
        _METHOD_COMPLETIONS_CREATE: {"stop_sequences": "stop"},
    },
    _ANTHROPIC_CLIENT: {
        _METHOD_MESSAGES_CREATE: {"stop": "stop_sequences"},
        _METHOD_MESSAGES_STREAM: {"stop": "stop_sequences"},
    },
    _ANTHROPIC_ASYNC_CLIENT: {
        _METHOD_MESSAGES_CREATE: {"stop": "stop_sequences"},
        _METHOD_MESSAGES_STREAM: {"stop": "stop_sequences"},
    },
    _LANGCHAIN_CHAT_OPENAI: {
        m: {"stop_sequences": "stop"}
        for m in ("invoke", "ainvoke", "stream", "astream")
    },
    # HuggingFace text_generation: the framework param is max_new_tokens, not max_tokens.
    # All other generation params use the canonical Traigent name (temperature, top_p, etc.).
    _HF_INFERENCE_CLIENT: {
        "text_generation": {
            "max_tokens": "max_new_tokens",
        },
        # chat_completion accepts max_tokens NATIVELY (OpenAI-style), so no translation is
        # needed — the identity fallback maps max_tokens -> max_tokens. Adding a
        # max_tokens -> max_new_tokens entry here would WRONGLY drop the configured value
        # (chat_completion has no max_new_tokens kwarg). Keep this empty.
        "chat_completion": {},
    },
    _HF_ASYNC_INFERENCE_CLIENT: {
        "text_generation": {
            "max_tokens": "max_new_tokens",
        },
        "chat_completion": {},
    },
}


def get_method_parameter_translation(
    class_name: str, method_name: str
) -> dict[str, str]:
    """Get method-level parameter translations for a specific class and method.

    These supplement the class-level PARAMETER_MAPPINGS for cases where a method's
    framework param name differs from the Traigent canonical name but the param is
    NOT a valid constructor arg (and therefore absent from PARAMETER_MAPPINGS).

    Args:
        class_name: Fully-qualified class name (e.g., "huggingface_hub.InferenceClient")
        method_name: Method name (e.g., "text_generation")

    Returns:
        Dict mapping traigent_param -> framework_param for this method, or empty dict
    """
    return METHOD_PARAMETER_TRANSLATIONS.get(class_name, {}).get(method_name, {})


def get_parameter_mapping(class_name: str) -> dict[str, str]:
    """Get parameter mapping for a framework class.

    Args:
        class_name: Fully-qualified class name (e.g., "openai.OpenAI")

    Returns:
        Parameter mapping dict, or empty dict if not found
    """
    return PARAMETER_MAPPINGS.get(class_name, {})


def get_method_mapping(class_name: str) -> dict[str, list[str]]:
    """Get method mapping for a framework class.

    Args:
        class_name: Fully-qualified class name (e.g., "openai.OpenAI")

    Returns:
        Method mapping dict (method_name -> list of supported params), or empty dict
    """
    return METHOD_MAPPINGS.get(class_name, {})


def get_method_params(class_name: str, method_name: str) -> list[str]:
    """Get supported parameters for a specific method.

    Args:
        class_name: Fully-qualified class name
        method_name: Method name (e.g., "chat.completions.create")

    Returns:
        List of parameter names the method accepts, or empty list
    """
    return METHOD_MAPPINGS.get(class_name, {}).get(method_name, [])


def register_parameter_mapping(class_name: str, mapping: dict[str, str]) -> None:
    """Register a custom parameter mapping for a class.

    Note: For new integrations, prefer creating an LLMPlugin subclass instead.
    This function is provided for dynamic registration at runtime.

    Args:
        class_name: Fully-qualified class name
        mapping: Parameter mapping dict (traigent_param -> framework_param)
    """
    PARAMETER_MAPPINGS[class_name] = mapping


def register_method_mapping(class_name: str, mapping: dict[str, list[str]]) -> None:
    """Register a custom method mapping for a class.

    Args:
        class_name: Fully-qualified class name
        mapping: Method mapping dict (method_name -> list of params)
    """
    METHOD_MAPPINGS[class_name] = mapping


def get_all_supported_classes() -> list[str]:
    """Get list of all classes with parameter mappings.

    Returns:
        List of fully-qualified class names
    """
    return list(PARAMETER_MAPPINGS.keys())


def get_supported_frameworks() -> list[str]:
    """Get list of supported framework class names.

    This is an alias for get_all_supported_classes() with a more intuitive name
    for external API use.

    Returns:
        List of fully-qualified class names that have parameter mappings
    """
    return get_all_supported_classes()


def has_mapping(class_name: str) -> bool:
    """Check if a class has a parameter mapping defined.

    Args:
        class_name: Fully-qualified class name

    Returns:
        True if mapping exists, False otherwise
    """
    return class_name in PARAMETER_MAPPINGS
