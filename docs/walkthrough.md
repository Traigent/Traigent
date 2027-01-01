# Walkthrough - 9 Runnable Examples

Step through Traigent's features with 9 progressive examples (steps 1-8 are the core path; step 9 is an optional extra). All run in mock mode with cost approval pre-set for local dry runs - no provider API keys, no provider spend.

## Setup

The bundled `walkthrough/mock/*` scripts self-select mock behavior for local demos. For your own tutorial code, prefer the in-code helper:

```python
from traigent.testing import enable_mock_mode_for_quickstart

enable_mock_mode_for_quickstart()
```

For a dry run outside the bundled scripts, simulated calls cost nothing, but
the pre-run cost estimate still applies and can refuse a large dataset. Use a
smaller dataset slice, or set `TRAIGENT_COST_PREFLIGHT_MOCK_EXEMPT=true` together
with an explicit non-production environment such as `ENVIRONMENT=development`
(an unset environment counts as production). Do not use `cost_approved=True` or
`TRAIGENT_COST_APPROVED=true` for a dry run: approval also covers the later real
run. Mock mode simulates only LiteLLM `completion`/`acompletion` and the LangChain `ChatOpenAI`, `ChatAnthropic` and `langchain_aws` Bedrock chat classes; embeddings and other chat classes (for example `ChatGoogleGenerativeAI`) are not mocked, and every other LiteLLM `@client` function (embedding, rerank, image, audio, responses, and so on), `moderation`, `ocr`, the Assistants API, `cancel_batch`, `list_fine_tuning_jobs`, `file_content_streaming`, `acount_tokens`, `anthropic_messages_handler`, `aresponses_api_with_mcp`, `acancel_batch`, `alist_fine_tuning_jobs` and the Rust bridge dispatch raise an error in mock mode instead of reaching the provider (`adapter_completion`/`aadapter_completion` are blocked, not mocked). A raw `openai`/`anthropic` call to a known provider host (the default hosts of the providers listed in `docs/getting-started/testing.md`, not every provider) is blocked with an error when it goes through httpx, aiohttp, requests, botocore (boto3) or gRPC; a call over any other transport, or to a host not on the list, is not blocked and can be real.

The legacy `TRAIGENT_MOCK_LLM=true` env var remains available outside production for shell fixtures and backwards compatibility, but direct user-set activation emits `DeprecationWarning`.

## Steps

| # | Run | What you'll learn |
|---|-----|-------------------|
| 1 | `python walkthrough/mock/01_tuning_qa.py` | Basic model + temperature optimization |
| 2 | `python walkthrough/mock/02_zero_code_change.py` | Seamless mode — zero code changes to existing code |
| 3 | `python walkthrough/mock/03_parameter_mode.py` | Explicit config access via `traigent.get_config()` |
| 4 | `python walkthrough/mock/04_multi_objective.py` | Balance accuracy, cost, and latency |
| 5 | `python walkthrough/mock/05_rag_parallel.py` | RAG optimization with parallel evaluation |
| 6 | `python walkthrough/mock/06_custom_evaluator.py` | Define your own success metrics |
| 7 | `python walkthrough/mock/07_multi_provider.py` | Compare OpenAI, Anthropic, Google in one run |
| 8 | `python walkthrough/mock/08_privacy_modes.py` | Portal-backed routing vs `offline=True` zero-egress runs |

## What to expect

Each script prints trial results to the console. In mock mode the SDK
intercepts the LLM call layer with canned/deterministic responses; the
walkthrough scripts themselves use a helper called `get_mock_accuracy`
to produce illustrative accuracy numbers (the helper is example-only,
not part of the SDK runtime).

When you switch to real LLMs (do not call the helper, unset the legacy `TRAIGENT_MOCK_LLM` env var if present, set your API keys, and run the `walkthrough/real/*` scripts), your custom evaluator
or the built-in `LocalEvaluator` accuracy calculator scores the real
LLM outputs end-to-end — the SDK does not fabricate evaluator scores
in either mode.

> Note: The inert `mock=...` / `mock_mode_config=...` parameters (and
> `MockModeOptions`) were removed and now raise `TypeError`. Mock mode is
> activated by `traigent.testing.enable_mock_mode_for_quickstart()` in local
> code. The legacy `TRAIGENT_MOCK_LLM=true` env var remains for shell
> fixtures and emits `DeprecationWarning` when users set it directly.

## Optional Extras

These are not part of the core 8-step path, but they complement it:

- `python walkthrough/mock/09_rag_multi_objective.py`
- `python walkthrough/demo/rag_agent.py` (requires `OPENAI_API_KEY`)
- `python walkthrough/demo/optimize_rag.py`

## Browse source

Browse source in the repository: `walkthrough/mock/`.
