# Testing Guide

This guide covers running tests in the Traigent SDK project.

## Quick Start

### Install Test Dependencies

```bash
# Using pip
pip install -e ".[test]"

# Or install dev dependencies (includes test + linting tools)
pip install -e ".[dev]"
```

### Run Tests

```bash
# Run all tests through the legacy shell fixture path
# (may emit DeprecationWarning; prefer enable_mock_mode_for_quickstart() in code)
TRAIGENT_MOCK_LLM=true TRAIGENT_OFFLINE=1 pytest

# Run with coverage through the same legacy shell fixture path
TRAIGENT_MOCK_LLM=true TRAIGENT_OFFLINE=1 pytest --cov=traigent --cov-report=html

# Run all unit tests with repo-default ignores
TRAIGENT_MOCK_LLM=true TRAIGENT_OFFLINE=1 pytest tests/unit -q --tb=short

# Run tests matching a pattern
TRAIGENT_MOCK_LLM=true TRAIGENT_OFFLINE=1 pytest -k "test_optimization" -v
```

## Failing a Provider Call on Purpose

`traigent.testing.inject_vendor_failures` makes provider calls (made through
Traigent's LiteLLM interceptor) fail with a retryable 429 or 503, so you can see
how many attempts Traigent made and what they cost. It works in mock mode and
real mode, and does nothing when not active. It is scoped to the current
task/thread context, not the whole process. It is refused in production and
(fail-closed) whenever the environment is unset or unknown: set
`ENVIRONMENT=development` (or `test`) before using it.

```python
import os
from traigent.testing import inject_vendor_failures

os.environ["ENVIRONMENT"] = "development"
os.environ["TRAIGENT_VENDOR_MAX_RETRIES"] = "1"
os.environ["TRAIGENT_VENDOR_RETRY_BACKOFF"] = "0"

# One failed attempt across the whole run, then everything succeeds.
with inject_vendor_failures(1, kind="rate_limit", per_call=False):
    result = await my_func.optimize(max_trials=2)

print(result.metadata["vendor_call_attempts"])   # calls + 1
print(result.metadata["vendor_call_retries"])    # 1
# Per trial: trial.metadata["vendor_call_attempt_records"]
```

`per_call=True` (default) fails every call `count` times before it succeeds;
`per_call=False` shares `count` failures across all attempts. A failed attempt
records `usage=None, usage_known=False` (unknown, never zero); the successful
attempt records the provider's token usage.

A call that failed and was retried has no cost telemetry, so its trial is
flagged `cost_unmeasured` (known spend is kept as a lower bound). With strict
cost accounting (the default when `cost` is an objective or a cost limit is
set) the run raises `CostTrackingRequiredError`; set
`TRAIGENT_STRICT_COST_ACCOUNTING=false` to warn and continue with the trial
marked unmeasured. Streaming calls record their outcome when the stream is
consumed; a stream that fails mid-way is recorded as failed and not retried.

## Test Dependencies

The `[test]` extra includes:

- **pytest>=9.0.3** - Testing framework
- **pytest-asyncio>=0.21.0** - Async test support
- **pytest-cov>=4.0.0** - Coverage reporting
- **pytest-mock>=3.10.0** - Mocking utilities
- **coverage>=7.0.0** - Code coverage tracking
- RAGAS examples are optional and skipped when `ragas` is not installed.
- **rapidfuzz>=3.14.0** - Fuzzy string matching

## Test Categories

### Unit Tests

Located in `tests/unit/`, these test individual components in isolation:

```bash
# Run all unit tests
pytest tests/unit/ -v

# Run specific module tests
pytest tests/unit/core/ -v
pytest tests/unit/api/ -v
pytest tests/unit/security/ -v
```

### Integration Tests

Located in `tests/integration/`, these test cross-component functionality:

```bash
# Run all integration tests
pytest tests/integration/ -v

# Run optimizer integration tests
pytest tests/integration/optimizers/ -v
```

The test suite does not read your `.env`: `tests/conftest.py` sets
`TRAIGENT_SKIP_DOTENV=1` (the SDK's loader) and `LITELLM_MODE=PRODUCTION`
(litellm otherwise loads `.env` on import), so a local key file never leaks into
a run. Tests that need real keys only see the ones exported in the shell (as CI
provides them). Live tests can call paid providers.

### Security Tests

Located in `tests/security/`, these validate security features:

```bash
# Run security tests
pytest tests/security/ -v
```

## Coverage Reports

### Generate Coverage Report

```bash
# HTML report (opens in browser)
pytest --cov=traigent --cov-report=html
python -m http.server -d htmlcov 8080  # View at http://localhost:8080

# Terminal report
pytest --cov=traigent --cov-report=term-missing

# XML report (for CI/CD)
pytest --cov=traigent --cov-report=xml
```

### Coverage Targets

Use the generated report (`coverage.xml` or `htmlcov/`) to track current coverage. Follow any active sprint or team-specific targets in the repository tracking docs.

## Mock Mode Testing

Traigent includes a mock mode for testing LiteLLM/LangChain calls without real provider API calls. In local tutorial or test code, use the in-code helper:

```python
from traigent.testing import enable_mock_mode_for_quickstart

enable_mock_mode_for_quickstart()
```

For shell-only fixtures and older scripts, the legacy env var still works outside production, but direct user-set activation emits `DeprecationWarning`:

```bash
TRAIGENT_MOCK_LLM=true pytest tests/
TRAIGENT_MOCK_LLM=true python examples/core/rag-optimization/run.py
```

If the pre-run cost preflight refuses a simulated run (estimated cost over the
limit or an unpriced model), add `ENVIRONMENT=development
TRAIGENT_COST_PREFLIGHT_MOCK_EXEMPT=true`; an unset `ENVIRONMENT` counts as
production, where the exemption does not apply.

**Mock Mode Features:**
- No API keys required when optimized functions call LiteLLM `completion`/
  `acompletion` or the LangChain `ChatOpenAI`, `ChatAnthropic` or `langchain_aws`
  Bedrock chat classes.
- Fast execution — those calls are intercepted and replaced with canned
  responses so those trials don't hit the provider network. Embeddings
  (`litellm.embedding`, LangChain `Embeddings`) and other chat classes (for
  example `ChatGoogleGenerativeAI`) are not mocked. Every LiteLLM `@client`
  function other than `completion`/`acompletion` (embedding, rerank, image,
  audio, responses, and so on) and each of these raises an error in mock mode
  instead of reaching the provider: `moderation`, `ocr`, `aocr`, `ahealth_check`,
  `anthropic_messages`, `anthropic_messages_handler`, `completion_with_retries`,
  `acompletion_with_retries`, `responses_with_retries`,
  `aresponses_with_retries`, `aresponses_api_with_mcp`, the Assistants API
  functions (`get_assistants`, `create_assistants`, `delete_assistant`,
  `create_thread`, `get_thread`, `add_message`, `get_messages`, `run_thread`,
  `run_thread_stream` and their async forms: `aget_assistants`,
  `acreate_assistants`, `adelete_assistant`, `acreate_thread`, `aget_thread`,
  `a_add_message`, `aget_messages`, `arun_thread`, `arun_thread_stream`),
  `cancel_batch`/`acancel_batch`, `list_fine_tuning_jobs`/
  `alist_fine_tuning_jobs`, `file_content_streaming` (one form only) and
  `acount_tokens` (async only), plus LiteLLM's Rust bridge dispatch
  (`litellm.rust_bridge.runtime` `run`/`arun`). `adapter_completion` and
  `aadapter_completion`, and any completion LiteLLM makes through its own
  internal references, are blocked, not mocked: the error says the call is not
  mocked. `Router` completion and `batch_completion`/`batch_completion_models` are mocked
  and return the mock response (not blocked).
  Residual: an unwrapped-call reference (`moderation`, Assistants API, batches,
  ...) captured before mock mode was activated and held anywhere other than a module
  global (dict, class attribute, closure, default argument) still reaches an
  unlisted custom `api_base`; listed provider hosts stay blocked by the
  transport guard. With `TRAIGENT_MOCK_LLM=true` in the environment or in a `.env` read by
  `import traigent`, the LiteLLM guards are installed at `import traigent` (or at
  the first `import litellm`, when LiteLLM is not imported yet), so references
  captured after that are guarded. A flag set in `os.environ` after `import
  traigent` takes effect at the first evaluation (or call
  `enable_mock_mode_for_quickstart()`).
- Raw SDK calls such as `openai.chat.completions.create(...)` and
  `anthropic.messages.create(...)` are not intercepted by mock mode. A request to
  a known provider host over httpx, aiohttp, requests, botocore (boto3) or gRPC
  is blocked with an error. Covered hosts are the defaults of OpenAI, Anthropic,
  Google/Vertex, Mistral, Cohere, Hugging Face, Azure OpenAI, AWS Bedrock and
  SageMaker, Nous, Replicate, Voyage, watsonx, GitHub Copilot, GigaChat, ChatGPT
  and a list of LiteLLM-routed providers (Groq, Together, DeepSeek, OpenRouter,
  xAI, Fireworks, Perplexity, Cerebras, SambaNova, Jina, AI21, Codestral, NVIDIA);
  other providers, other transports and unlisted custom endpoints are not blocked.
- The pre-run cost estimate still runs in mock mode. For a dry run use a smaller
  dataset slice, or `TRAIGENT_COST_PREFLIGHT_MOCK_EXEMPT=true` with
  `ENVIRONMENT=development`; do not use `cost_approved=True` /
  `TRAIGENT_COST_APPROVED=true`, which also approves the later real run. There
  is no separate `dry_run` flag.
- Evaluator scoring is unchanged — your `metric_functions`, custom
  evaluator, or the built-in `LocalEvaluator` accuracy calculator runs
  the same scoring logic in both mock and real modes. There is no
  fabricated random-score path.

> Note: The inert `mock=...` / `mock_mode_config=...` parameters (and
> `MockModeOptions`) were removed and now raise `TypeError`. Mock mode is
> activated by `traigent.testing.enable_mock_mode_for_quickstart()` in local
> code. The legacy `TRAIGENT_MOCK_LLM=true` env var remains for shell
> fixtures and emits `DeprecationWarning` when users set it directly.

## Development Testing Workflow

### 1. Setup Development Environment

```bash
# Clone repository
git clone https://github.com/Traigent/Traigent.git
cd Traigent

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or: .venv\Scripts\activate  # Windows

# Install dev dependencies (includes test)
pip install -e ".[dev]"
```

### 2. Run Tests Before Committing

```bash
# Run all tests through the legacy shell fixture path
TRAIGENT_MOCK_LLM=true TRAIGENT_OFFLINE=1 pytest

# Run with coverage through the same legacy shell fixture path
TRAIGENT_MOCK_LLM=true TRAIGENT_OFFLINE=1 pytest --cov=traigent --cov-report=term-missing

# Run linters
ruff check traigent/
ruff format traigent/ --check
mypy traigent/
```

### 3. Pre-commit Hooks

```bash
# Install pre-commit hooks
pre-commit install

# Run manually
pre-commit run --all-files
```

## Testing Best Practices

### Writing Tests

1. **Organize by module**: Match test structure to source structure
2. **Use fixtures**: Leverage pytest fixtures for setup/teardown
3. **Mock external calls**: Use `pytest-mock` for API calls
4. **Test edge cases**: Include boundary conditions and error cases
5. **Use parametrize**: Test multiple inputs with `@pytest.mark.parametrize`

### Example Test

```python
import pytest
from traigent.api.decorators import optimize

@pytest.mark.asyncio
async def test_optimization_basic():
    """Test basic optimization workflow"""

    @optimize(
        configuration_space={"x": [1, 2, 3]},
        objectives=["accuracy"],
        eval_dataset="test.jsonl"
    )
    def test_func(x: int) -> str:
        return f"result-{x}"

    # Run optimization
    results = await test_func.optimize()

    # Assertions
    assert results.best_config is not None
    assert "x" in results.best_config
    assert results.best_config["x"] in [1, 2, 3]
```

## Troubleshooting

### Import Errors

```bash
# Make sure the recommended bundle is installed
pip install "traigent[recommended]"

# Check installation
python -c "import traigent; print(traigent.__version__)"
```

### Test Discovery Issues

```bash
# Run from project root
cd /path/to/Traigent
pytest

# Explicitly specify test directory
pytest tests/ -v
```

### Async Test Issues

```bash
# Make sure pytest-asyncio is installed
pip install pytest-asyncio

# Check pytest configuration in pyproject.toml
grep -A 5 'tool.pytest' pyproject.toml
```

### Mock Mode Not Working

```bash
# Legacy shell fixture path only
echo $TRAIGENT_MOCK_LLM
```

Preferred explicit activation in local tutorial or test code:

```python
from traigent.testing import enable_mock_mode_for_quickstart

enable_mock_mode_for_quickstart()
```

## 📈 Continuous Integration

### GitHub Actions Example

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.12", "3.13"]

    steps:
    - uses: actions/checkout@v3

    - name: Set up Python ${{ matrix.python-version }}
      uses: actions/setup-python@v4
      with:
        python-version: ${{ matrix.python-version }}

    - name: Install dependencies
      run: |
        pip install -e ".[test]"

    - name: Run tests
      run: pytest --cov=traigent --cov-report=xml

    - name: Upload coverage
      uses: codecov/codecov-action@v3
```

## 🔗 Related Documentation

- [Installation Guide](installation.md)
- [Contributing Guide](../contributing/CONTRIBUTING.md)
- [Development Setup](../architecture/project-structure.md)

---

**Questions?** Check our [GitHub Issues](https://github.com/Traigent/Traigent/issues) or [Discussions](https://github.com/Traigent/Traigent/discussions).
