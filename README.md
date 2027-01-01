# Traigent: auto-tune AI agents from Claude Code or Codex

<!-- mcp-name: io.github.Traigent/traigent -->

<p align="center">
  <a href="https://github.com/Traigent/Traigent/actions/workflows/tests.yml"><img src="https://github.com/Traigent/Traigent/actions/workflows/tests.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Traigent/Traigent/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-AGPL_v3-blue.svg" alt="License: AGPL-3.0"></a>
  <a href="https://pypi.org/project/traigent/"><img src="https://img.shields.io/pypi/v/traigent.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/traigent/"><img src="https://img.shields.io/pypi/pyversions/traigent.svg" alt="Python versions"></a>
  <a href="https://github.com/Traigent/Traigent/blob/main/docs/getting-started/GETTING_STARTED.md"><img src="https://img.shields.io/badge/docs-getting%20started-brightgreen.svg" alt="Docs"></a>
</p>

Traigent is an open-source Python SDK for agent optimization. You declare which settings may vary (prompts, model, temperature, retrieval settings), give it your evaluation examples, and it runs the trials and reports accuracy for each configuration, plus cost and latency where they can be measured, so every choice comes with its evidence. You can drive it from your own code, or let Claude Code or Codex do it through the Traigent agent skills and the local MCP server.

> **Runs multiple LLM trials** — run `python -m traigent.examples.quickstart` for a no-cost demo, or call `enable_mock_mode_for_quickstart()` from `traigent.testing` in local tutorial code. Set `TRAIGENT_RUN_COST_LIMIT=2.0` as a best-effort local guardrail and set hard caps with your LLM/cloud providers; actual billing is determined by those providers. The legacy `TRAIGENT_MOCK_LLM=true` env var remains for backwards compatibility and is disabled when `ENVIRONMENT=production`. See [Cost Management](#cost-management).

**Quick Install:**

Install from PyPI — no clone required (Python 3.12+):

```bash
# pip
pip install "traigent[recommended]"

# uv (into the active venv, or `uv add` into a uv project)
uv pip install "traigent[recommended]"
uv add "traigent[recommended]"
```

<details>
<summary>Prefer an isolated virtual environment first?</summary>

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "traigent[recommended]"
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install "traigent[recommended]"
```

</details>

For more options, see [Installation details](#installation).

**Try it now - no API keys needed:**

```bash
pip install "traigent[integrations]"
python -m traigent.examples.quickstart
```

Or from a source checkout:

```bash
python hello_world.py
```

**Here's what the quickstart does - one decorator, automatic optimization:**

```python
from langchain_openai import ChatOpenAI
import traigent

@traigent.optimize(
    configuration_space={
        "model": ["gpt-5.4-mini", "gpt-5.2"],
        "temperature": [0.0, 0.7, 1.0],
    },
    objectives=["accuracy"],
    eval_dataset="qa_samples.jsonl",
)
def answer(question: str) -> str:
    cfg = traigent.get_config()
    llm = ChatOpenAI(model=cfg["model"], temperature=cfg["temperature"])
    return llm.invoke(question).content
```

---

## Use it from your coding agent

Install the optional MCP extra and start the local stdio MCP server (it runs on your machine):

```bash
pip install "traigent[mcp]"
traigent mcp serve
```

Then configure your coding agent to launch `traigent mcp serve` as a stdio MCP server. Optimization runs default to mock mode; real runs need `confirm=true` and a cost limit.

Install the Traigent agent skills, then print a first prompt to paste into your agent (`claude`, `cursor`, `codex` and `copilot` are accepted):

```bash
npx skills add Traigent/traigent-skills --skill '*'
traigent first-prompt --agent codex
```

`traigent onboard` detects your project and agent and prints or runs these setup steps.

Tutorial: [Tune an AI agent from Claude Code or Codex](docs/guides/tune-an-agent-from-claude-code.md).

Details: [Local MCP server](docs/features/mcp-server.md), [Onboarding and CLI](docs/features/onboarding.md), [Agent skill](docs/agent-skill.md).

## Using it in your own code

Add `@traigent.optimize()` to any function that calls an LLM — no framework required:

```python
import traigent
import litellm                    # or openai, anthropic, requests …

@traigent.optimize(
    configuration_space={
        "model": ["gpt-5.4-mini", "gpt-5.2"],
        "temperature": [0.0, 0.7, 1.0],
    },
    objectives=["accuracy"],
    eval_dataset="path/to/your_evals.jsonl",
)
def your_function(question: str) -> str:
    cfg = traigent.get_config()
    response = litellm.completion(
        model=cfg["model"],
        temperature=cfg["temperature"],
        messages=[{"role": "user", "content": question}],
    )
    return response.choices[0].message.content


# Run it — this executes the trials and returns the winner
result = your_function.optimize_sync(max_trials=10)
print(result.best_config, result.best_score)
```

Works with any LLM provider — [OpenAI](https://platform.openai.com/docs), [Anthropic](https://docs.anthropic.com), [LiteLLM](https://github.com/BerriAI/litellm) (100+ providers), or plain HTTP calls.

<p align="center">
  <a href="https://portal.traigent.ai">Portal</a> &middot;
  <a href="https://github.com/Traigent/Traigent/blob/main/docs/getting-started/GETTING_STARTED.md">Quickstart</a> &middot;
  <a href="https://github.com/Traigent/Traigent/tree/main/examples">Examples</a> &middot;
  <a href="https://github.com/Traigent/Traigent/blob/main/docs/agent-skill.md">Skill</a> &middot;
  <a href="https://github.com/Traigent/Traigent/blob/main/docs/walkthrough.md">Walkthrough</a>
</p>

---

## Integrations

Traigent ships integration modules for these providers and frameworks:

[OpenAI](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/llms/openai_plugin.py), [Azure OpenAI](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/llms/azure_openai_plugin.py), [Anthropic](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/llms/anthropic_plugin.py), [Gemini](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/llms/gemini_plugin.py), [Mistral](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/llms/mistral_plugin.py), [Cohere](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/llms/cohere_plugin.py), [AWS Bedrock](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/llms/bedrock_plugin.py), [Hugging Face](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/llms/huggingface_plugin.py), [LiteLLM](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/llms/litellm_plugin.py), [LangChain](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/llms/langchain_plugin.py), [LlamaIndex](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/llms/llamaindex_plugin.py), [Pydantic AI](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/pydantic_ai/plugin.py), [DSPy](https://github.com/Traigent/Traigent/blob/main/traigent/integrations/dspy_adapter.py)

---

## Choose Your Path

| Goal | Resource | Time |
|------|----------|------|
| **Get started quickly** | [Quick Start Guide](https://github.com/Traigent/Traigent/blob/main/docs/getting-started/GETTING_STARTED.md) | 5 min |
| **Understand the architecture** | [Architecture Overview](https://github.com/Traigent/Traigent/blob/main/docs/architecture/ARCHITECTURE.md) | 5 min |
| **Track runs in the portal** | [Portal tracking](#portal-tracking) | 5 min |
| **Try examples locally, then make runs portal-visible** | [Mock walkthrough](https://github.com/Traigent/Traigent/tree/main/walkthrough/mock) (9 steps) → [Portal](https://portal.traigent.ai) | 15 min |
| **Read the full API reference** | [Decorator Reference →](https://github.com/Traigent/Traigent/blob/main/docs/api-reference/decorator-reference.md) | — |

<details>
<summary>Full documentation index</summary>

| | |
| --- | --- |
| **Get started** | [Installation](https://github.com/Traigent/Traigent/blob/main/docs/getting-started/installation.md) · [5-minute tutorial](https://github.com/Traigent/Traigent/blob/main/docs/getting-started/GETTING_STARTED.md) |
| **User guides** | [Injection Modes](https://github.com/Traigent/Traigent/blob/main/docs/user-guide/injection_modes.md) · [Configuration Spaces](https://github.com/Traigent/Traigent/blob/main/docs/user-guide/configuration-spaces.md) · [Evaluation](https://github.com/Traigent/Traigent/blob/main/docs/user-guide/evaluation_guide.md) |
| **Tunable Variable Language** | [TVL Guide](https://github.com/Traigent/Traigent/blob/main/docs/user-guide/tuned_variables.md) |
| **Advanced** | [Agent Optimization](https://github.com/Traigent/Traigent/blob/main/docs/user-guide/agent_optimization.md) |
| **API reference** | [Decorator Reference](https://github.com/Traigent/Traigent/blob/main/docs/api-reference/decorator-reference.md) · [Constraint DSL](https://github.com/Traigent/Traigent/blob/main/docs/features/constraint-dsl.md) |

</details>

---

<details>
<summary>🎬 See Traigent in Action — click to play demos</summary>

| Demo | |
|------|-|
| **LLM Agent Optimization** | [![Optimization Demo](https://github.com/Traigent/Traigent/raw/main/docs/demos/output/optimize-still.svg)](https://github.com/Traigent/Traigent/raw/main/docs/demos/output/optimize.svg) |
| **Optimization Callbacks** | [![Callbacks Demo](https://github.com/Traigent/Traigent/raw/main/docs/demos/output/hooks-still.svg)](https://github.com/Traigent/Traigent/raw/main/docs/demos/output/hooks.svg) |
| **Agent Configuration Hooks** | [![Agent Hooks Demo](https://github.com/Traigent/Traigent/raw/main/docs/demos/output/github-hooks-still.svg)](https://github.com/Traigent/Traigent/raw/main/docs/demos/output/github-hooks.svg) |

</details>

<a id="architecture-overview"></a>

<details>
<summary>🏗️ Architecture Overview — how it works</summary>

1. **Suggest** — the optimizer proposes a configuration to test
2. **Inject** — Traigent overrides your function's parameters with the proposed config
3. **Evaluate** — your function runs against the dataset, scored by the evaluator
4. **Record** — results update the optimizer's model
5. **Repeat** — loop continues until budget/trials exhausted, then outputs results

![Architecture Overview](https://github.com/Traigent/Traigent/raw/main/docs/demos/output/architecture.svg)

**[Read the full architecture guide →](https://github.com/Traigent/Traigent/blob/main/docs/architecture/ARCHITECTURE.md)**

</details>

---

## 🚀 Walkthrough — 9 runnable examples

The walkthrough examples use local mock mode through the quickstart/testing helpers with cost approval pre-set for dry runs — no provider API keys needed when calls go through LiteLLM or LangChain.

<details>
<summary>Show all 9 walkthrough steps</summary>

| # | Run | What you'll learn |
|---|-----|-------------------|
| 1 | `python walkthrough/mock/01_tuning_qa.py` | Basic model + temperature optimization |
| 2 | `python walkthrough/mock/02_zero_code_change.py` | Seamless mode — zero code changes to existing code |
| 3 | `python walkthrough/mock/03_parameter_mode.py` | Explicit config access via `traigent.get_config()` |
| 4 | `python walkthrough/mock/04_multi_objective.py` | Balance accuracy, cost, and latency |
| 5 | `python walkthrough/mock/05_rag_parallel.py` | RAG optimization with parallel evaluation |
| 6 | `python walkthrough/mock/06_custom_evaluator.py` | Define your own success metrics |
| 7 | `python walkthrough/mock/07_multi_provider.py` | Compare OpenAI, Anthropic, Google in one run |
| 8 | `python walkthrough/mock/08_privacy_modes.py` | No-egress local execution |
| 9 | `python walkthrough/mock/09_rag_multi_objective.py` | RAG multi-objective: accuracy, cost, and latency |

</details>

**[Browse reference examples →](https://github.com/Traigent/Traigent/tree/main/examples) · [Injection modes →](https://github.com/Traigent/Traigent/blob/main/docs/user-guide/injection_modes.md)**

---

<a id="portal-tracking"></a>

### ☁️ Traigent Portal Tracking

Connect to [Traigent Portal](https://portal.traigent.ai) to view results, compare trials, and collaborate. Portal tracking is enabled automatically when `TRAIGENT_API_KEY` is set; most users do not need any routing settings.

The default run uses Traigent's smart optimizer when portal credentials are available. Local `grid` and `random` searches still sync results to the portal when authenticated. Use `offline=True` only when a run must avoid Traigent backend egress; offline runs do not sync.

1. **Sign up** at [portal.traigent.ai](https://portal.traigent.ai) — verify your email to activate
2. **Create an API key** — click your name (top-right) → **API Keys** → **+ Create API Key**
3. **Connect** — run `traigent auth login` or set `export TRAIGENT_API_KEY="sk_..."`  <!-- pragma: allowlist secret -->
4. **Run** — portal tracking is automatic

<details>
<summary>Credential priority and multi-provider setup</summary>

| Credential  | 1st (highest)                  | 2nd                    | 3rd (default)        |
|-------------|--------------------------------|------------------------|----------------------|
| API Key     | `TRAIGENT_API_KEY` env var     | Stored CLI credentials | None (local only)    |
| Backend URL | `TRAIGENT_BACKEND_URL` env var | Stored CLI credentials | `portal.traigent.ai` |

> **Tip:** No env vars needed after `traigent auth login` — the SDK picks up stored credentials automatically.

**Multi-provider optimization** — use [LiteLLM](https://github.com/BerriAI/litellm) to compare OpenAI, Anthropic, Google, Mistral, and 100+ providers:

```python
@traigent.optimize(
    configuration_space={
        "model": ["gpt-5.4-mini", "claude-haiku-4-5-20251001", "gemini-3.8-flash"],
        "temperature": [0.1, 0.5, 0.9],
    },
    objectives=["accuracy", "cost"],
    eval_dataset="data/qa_samples.jsonl",
)
def multi_provider_agent(question: str) -> str:
    config = traigent.get_config()
    response = litellm.completion(
        model=config.get("model"),
        temperature=config.get("temperature"),
        messages=[{"role": "user", "content": question}],
    )
    return response.choices[0].message.content
```

</details>

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Zero-code integration** | Add `@traigent.optimize()` to existing code — no refactoring |
| **Multi-algorithm** | Random and Grid locally; managed search algorithms via the Traigent cloud |
| **Multi-objective** | Optimize accuracy, latency, cost, and custom metrics simultaneously |
| **Framework support** | LangChain, OpenAI SDK, Anthropic, LiteLLM, and any LLM provider |
| **Cost tracking** | Prices from LiteLLM's model-cost table, with custom pricing for private models |
| **Parallel execution** | Concurrent trials and example-level parallelism |
| **Error resilience** | Interactive pause on rate limits and budget caps — resume or stop gracefully |
| **Live progress** | Auto-enabled progress bar in interactive terminals (`progress_bar=False` to disable) |
| **No-egress option** | `offline=True` keeps Traigent optimization traffic local when policy requires it |

---

<details>
<summary>📦 Installation details, optimization routing, CLI, and more</summary>

### Installation

Python 3.12+ on Linux, macOS, or Windows. The published package on [PyPI](https://pypi.org/project/traigent/) is the recommended way to install — `pip install "traigent[recommended]"` or `uv add "traigent[recommended]"`. No repository checkout is required to use the SDK or its `traigent` CLI.

Commitment linking is POSIX-only for now: it relies on owner-only (mode 0600) bundle files and directory fsync. `traigent certify finalize` is POSIX-only for now, with or without `--link-commitments`, because it always writes a client bundle; `traigent certify verify --open-commitments` is likewise POSIX-only. On other platforms these commands refuse with `LINKAGE_UNSUPPORTED_PLATFORM` before any secret is generated or read and before any request is sent.

| Feature Set | Description |
|-------------|-------------|
| `[recommended]` | All user-facing features (default) |
| `[integrations]` | LangChain, OpenAI, Anthropic adapters |
| `[analytics]` | Visualization and analytics |
| `[bayesian]` | Bayesian optimization dependencies (used by the Traigent cloud; not available locally) |
| `[all]` | Everything |

**[Full installation guide →](https://github.com/Traigent/Traigent/blob/main/docs/getting-started/installation.md)**

Contributor / source install (only needed to hack on Traigent itself or run the
coordinated release-validation suite — not required to use the SDK):

```bash
git clone https://github.com/Traigent/Traigent.git
cd Traigent
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[recommended]"
```

### Cost Management

| Setting | How |
|---------|-----|
| Testing (no API calls) | Import and call `enable_mock_mode_for_quickstart()` from `traigent.testing`, or run `python -m traigent.examples.quickstart` for the demo |
| Cost Limit | `TRAIGENT_RUN_COST_LIMIT=2.0` (default: $2/run) |

Cost estimates, budgets, limits, alerts, and thresholds are best-effort software controls, not
provider-side billing guarantees. Actual billing is determined by your LLM/cloud providers, and you
remain responsible for provider charges. The legacy `TRAIGENT_MOCK_LLM=true` env var is supported
only for backwards-compatible local scripts and is disabled when `ENVIRONMENT=production`.
Mock mode does not skip the cost-approval or pricing preflights (for a keyless demo use a smaller
dataset slice, or `TRAIGENT_COST_PREFLIGHT_MOCK_EXEMPT=true` with `ENVIRONMENT=development`; avoid
`TRAIGENT_COST_APPROVED=true`, which also approves the later real run); direct provider calls made outside the integration/interceptor
path should be stubbed explicitly for a guaranteed $0 rehearsal. See [DISCLAIMER.md](https://github.com/Traigent/Traigent/blob/main/DISCLAIMER.md)
for details.

### Evaluation

Provide a JSONL dataset — Traigent scores outputs by exact / case-insensitive match by default. For semantic scoring (paraphrases, summarization, translation), supply a `scoring_function` (embeddings or LLM-judge) or a `custom_evaluator`:

```jsonl
{"input": {"question": "What is AI?"}, "output": "Artificial Intelligence"}
{"input": {"question": "Explain ML"}, "output": "Machine learning uses data and algorithms"}
```

- `input` (required): your function's parameter names as keys
- `output` (optional): expected output for accuracy scoring

**[Evaluation guide →](https://github.com/Traigent/Traigent/blob/main/docs/guides/evaluation.md)** — custom evaluators, dataset formats, troubleshooting

### Optimization Routing

| Request | Where optimization decisions come from | Portal sync |
|------|--------|---------|
| Omit routing settings | Traigent smart optimizer when authenticated | Yes |
| `algorithm="grid"` or `"random"` | Local search in your Python process | Yes, unless `offline=True` |
| Smart algorithm name, such as `"bayesian"` or `"optuna_tpe"` | Traigent cloud optimizer | Yes |
| `offline=True` | Local only, zero Traigent backend egress | No |

Most users should omit these settings. Use `grid` or `random` for explicit local search; use `offline=True` only for no-egress runs.

**[Optimization routing guide →](https://github.com/Traigent/Traigent/blob/main/docs/guides/execution-modes.md)** — defaults, local search, portal sync, and migration notes

### Quick Reference

| Parameter | Where | Description |
|-----------|-------|-------------|
| `configuration_space` | `@traigent.optimize()` | Parameters to test (required) |
| `objectives` | `@traigent.optimize()` | Metrics to optimize for |
| `eval_dataset` | `@traigent.optimize()` | Dataset for evaluation |
| `algorithm` | `.optimize()` call | `"random"`, `"grid"` (local); smart algorithms run in the Traigent cloud |
| `max_trials` | `.optimize()` call | Number of configurations to test |
| `progress_bar` | `.optimize()` call | `True` / `False` / `None` (auto) — live progress bar |

### Injection Modes

| Mode | Best for | How |
|------|----------|-----|
| **Context** (default) | Most cases | Inside the decorated function, call `traigent.get_config()` to read the active configuration (`config.get("key", default)`). |
| **Seamless** | Existing functions with simple local config defaults | Pass `injection_mode="seamless"`; Traigent rewrites simple local variable assignments that match configuration keys. |
| **Parameter** | New development | Pass `injection_mode="parameter"`; the decorated function receives a `config` argument with explicit `config.get("key")` access. |

**[Injection modes guide →](https://github.com/Traigent/Traigent/blob/main/docs/user-guide/injection_modes.md)**

### CLI

```bash
traigent optimize module.py -a grid -n 10   # Run optimization
traigent validate data.jsonl -o accuracy     # Validate dataset
traigent results list                        # List past runs
traigent plot <name> -p progress             # Visualize results
traigent auth login                          # Authenticate with portal
traigent --help                              # Full command reference
```

### Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | `pip install -e ".[recommended]"` or check venv is activated |
| 0.0% accuracy | Check dataset format; for local demos, import and call `enable_mock_mode_for_quickstart()` from `traigent.testing` |
| Missing API keys | Copy `.env.example` to `.env`; or run `python -m traigent.examples.quickstart` for a no-key demo |
| `pytest` rejects `-n` / `--dist` | Install dev test tooling first: `pip install -e ".[all,dev]"` |
| `uv sync --all-extras --dev` breaks `pytest tests/unit` collection (`ModuleNotFoundError: No module named 'langchain.schema'`) | Use `uv sync --all-extras --no-extra deepeval --dev` — `deepeval` is opt-in only (see Development below) |
| `execution={"runtime": "node"}` fails | Python SDK 0.12.0 removed the temporary JS bridge. Use native `@traigent/sdk`; see [JS bridge migration](https://github.com/Traigent/Traigent/blob/main/docs/guides/js-bridge.md). |
| Permission errors | Create a fresh venv and reinstall dependencies |

</details>

---

## 🛠️ Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"              # Install with dev dependencies
pytest                                   # Run tests
make format && make lint                 # Format and lint
```

Using `uv` (this repo commits `uv.lock`): run `uv sync --all-extras --no-extra deepeval --dev`,
**not** bare `uv sync --all-extras --dev`. The `deepeval` extra is deliberately excluded from the
`all`/`recommended`/`enterprise` bundles (opt-in only, pending an upstream telemetry-exfiltration
fix — see `pyproject.toml`), but `--all-extras` installs every extra regardless, including the
excluded one. The installed `deepeval` then imports `langchain.schema`, which the `langchain`
version `--all-extras` also resolves no longer provides, and `pytest tests/unit` fails to collect.
CI installs with `pip install -e ".[all,dev]"`, which never selects `deepeval`, so this only shows
up locally with `uv sync --all-extras`.

**[Architecture guide →](https://github.com/Traigent/Traigent/blob/main/docs/architecture/ARCHITECTURE.md) · [Project structure →](https://github.com/Traigent/Traigent/blob/main/docs/architecture/project-structure.md)**

## 🤝 Contributing

We welcome bug reports and feature requests via [GitHub Issues](https://github.com/Traigent/Traigent/issues). See [CONTRIBUTING.md](https://github.com/Traigent/Traigent/blob/main/CONTRIBUTING.md) and our [Code of Conduct](https://github.com/Traigent/Traigent/blob/main/CODE_OF_CONDUCT.md). For security vulnerabilities, please email security@traigent.ai (see [SECURITY.md](https://github.com/Traigent/Traigent/blob/main/SECURITY.md)).

## 💬 Support

Questions: [GitHub Discussions](https://github.com/Traigent/Traigent/discussions). Bugs: [GitHub Issues](https://github.com/Traigent/Traigent/issues). Details: [SUPPORT.md](https://github.com/Traigent/Traigent/blob/main/SUPPORT.md).

## 📄 License

This project is **dual-licensed**: the GNU Affero General Public License v3.0 only (AGPL-3.0-only) - see [LICENSE](https://github.com/Traigent/Traigent/blob/main/LICENSE) - **or** a Traigent commercial license under a separate written agreement (see [COMMERCIAL-LICENSE.md](https://github.com/Traigent/Traigent/blob/main/COMMERCIAL-LICENSE.md)). SPDX: `AGPL-3.0-only OR LicenseRef-Traigent-Commercial`. Commercial inquiries: legal@traigent.ai.

---

**[Get Started →](https://github.com/Traigent/Traigent/blob/main/docs/getting-started/GETTING_STARTED.md)** | **[Examples →](https://github.com/Traigent/Traigent/tree/main/examples)** | **[Portal →](https://portal.traigent.ai)** | **[Skill →](https://github.com/Traigent/Traigent/blob/main/docs/agent-skill.md)** | **[Walkthrough →](https://github.com/Traigent/Traigent/blob/main/docs/walkthrough.md)** | **[GitHub Issues](https://github.com/Traigent/Traigent/issues)** | **[Discussions](https://github.com/Traigent/Traigent/discussions)**
