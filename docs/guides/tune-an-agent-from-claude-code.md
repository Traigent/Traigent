# Tune an AI agent from Claude Code or Codex

By the end of this tutorial your coding agent will have run a scored comparison of model and temperature settings for a small agent function, and written an evidence report. The score is accuracy, plus cost and latency where they can be measured. Everything runs locally in mock mode first, so you need no model key and spend nothing.

Time: about 15 minutes.

## Prerequisites

- Python 3.12 or newer.
- Claude Code (`claude`) or Codex (`codex`) installed and signed in.
- A new empty project directory. Start the server and your coding agent from it: the tools reject script paths outside it (see Troubleshooting, `path_rejected`).

## 1. Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "traigent[mcp]"
traigent mcp --help
```

`traigent mcp --help` lists one command, `serve`. That command starts the local stdio MCP server.

> **Note:** this guide uses a fix that is not yet in a released version (the latest release is 0.35.0). Until the next release, install from the develop branch instead:
> `pip install "traigent[mcp] @ git+https://github.com/Traigent/Traigent.git@develop"`

## 2. Connect the MCP server

Register the server from inside your project directory, with the virtual environment active so the agent can find the `traigent` command.

Claude Code:

```bash
claude mcp add traigent -- "$(which traigent)" mcp serve
claude mcp list
```

Codex:

```bash
codex mcp add traigent -- "$(which traigent)" mcp serve
codex mcp list
```

Using the full path from `which traigent` means the agent does not depend on your shell `PATH`. Start a new `claude` or `codex` session after registering. Ask it "which MCP tools do you have from traigent?" It should list `auth_status`, `detect_tvars`, `scaffold_eval`, `validate_dataset`, `estimate_cost`, `get_optimization_plan`, `run_optimization`, `get_results` and `export_evidence`.

Optional: install the Traigent agent skills, which add guidance for the agent, and print a first prompt for your agent:

```bash
npx skills add Traigent/traigent-skills --skill '*'
traigent first-prompt --agent claude   # or: codex
```

## 3. Create a small agent and an eval set

Save this as `support_agent.py`. The function stands in for an LLM call, so it needs no API key. `traigent.with_usage` reports the cost and token counts of each call.

```python
import traigent

PRICE = {"claude-haiku-5-5": 0.0002, "claude-sonnet-5-5": 0.002}


def exact_match(output, expected, **_):
    return 1.0 if str(expected).strip().lower() in str(output).lower() else 0.0


@traigent.optimize(
    eval_dataset="eval.jsonl",
    objectives=["accuracy", "cost"],
    scoring_function=exact_match,
    configuration_space={
        "model": ["claude-haiku-5-5", "claude-sonnet-5-5"],
        "temperature": [0.0, 0.7],
    },
    offline=True,
)
def answer(question: str):
    cfg = traigent.get_config()
    model = cfg.get("model", "claude-haiku-5-5")
    # Stand-in for a real LLM call. Replace it with your provider client.
    reply = {"What is 2+2?": "4", "Capital of France?": "Paris"}.get(question, "unknown")
    if model == "claude-haiku-5-5" and cfg.get("temperature", 0) > 0.5:
        reply = "unknown"
    return traigent.with_usage(reply, total_cost=PRICE[model], input_tokens=20, output_tokens=5)
```

Save this as `eval.jsonl`, one example per line:

```json
{"input": {"question": "What is 2+2?"}, "output": "4"}
{"input": {"question": "Capital of France?"}, "output": "Paris"}
```

Use real model names such as `claude-haiku-5-5`.

## 4. Ask the agent to tune it

Start `claude` (or `codex`) in the project directory and type:

```text
Use the traigent MCP tools to tune the function `answer` in support_agent.py.
Find its tunable variables, check the eval dataset, estimate cost, run a mock
optimization with 4 trials, then show me the results and export the evidence.
Do not run anything in real mode.
```

The agent should call these tools in order. The excerpts below are real output from the tool functions, shortened.

**`detect_tvars`** with `file_path="support_agent.py"`, `function_name="answer"` finds two candidates in the function:

```json
"configuration_space": {
  "model": {"values": ["claude-haiku-5-5", "claude-sonnet-5-5"]},
  "temperature": {"low": 0.0, "high": 2.0, "default": 0.7}
}
```

**`validate_dataset`** with `path="eval.jsonl"`:

```json
{"ok": true, "errors": [], "warnings": [], "feedback": "✅ Validation passed!"}
```

If your project has no dataset yet, the agent can call **`scaffold_eval`** instead. It writes `eval.draft.jsonl` and a manifest, and returns `"approval_status": "draft"`. Draft examples are placeholders. Review or replace every one before you trust a result.

**`estimate_cost`** with `dataset_path="eval.jsonl"`, `max_trials=4`, `model="claude-haiku-5-5"`:

```json
{"dataset_examples": 2, "max_trials": 4, "llm_calls_upper_bound": 8,
 "estimated_total_cost_usd": 0.0024, "pricing_source": "sdk_pricing_resolver"}
```

The upper bound is `max_trials` times the number of examples. It assumes one model call per example and 1000 tokens per call.

**`run_optimization`** with `script_path="support_agent.py"`, `mode="mock"`, `max_trials=4`, `algorithm="grid"`:

```json
{"ok": true, "mode": "mock", "algorithm": "grid",
 "results": [{"function_name": "answer",
   "best_config": {"temperature": 0.0, "model": "claude-haiku-5-5"},
   "best_metrics": {"accuracy": 1.0, "cost": 0.0004},
   "total_trials": 4, "stop_reason": "max_trials_reached"}]}
```

The response also carries the printed trial table:

```text
│ ★  1 │  claude-haiku-5-5  │     0.0      │  100.0%   │ $0.00040  │    2/2    │
│    2 │ claude-sonnet-5-5  │     0.0      │  100.0%   │ $0.00400  │    2/2    │
│    3 │  claude-haiku-5-5  │     0.7      │   0.0%    │ $0.00040  │    2/2    │
│    4 │ claude-sonnet-5-5  │     0.7      │  100.0%   │ $0.00400  │    2/2    │
```

Trial 1 wins: it is as accurate as trial 2 and ten times cheaper. Trial 3 shows why temperature matters for this function.

**`get_results`** with no arguments lists saved runs from `.traigent/` in your project. Each entry has a `name` (pass it as `result_name` to `get_results` or `export_evidence`), plus keys such as `best_config`, `best_score`, `objectives`, `status`, `total_trials` and `session_summary`.

**`export_evidence`** writes a Markdown and a JSON report:

```json
{"ok": true, "evidence_status": "draft_evidence",
 "markdown_path": ".../.traigent/evidence/answer_..._grid_4_....evidence.md"}
```

The report is marked `draft_evidence` unless the project has an eval manifest and every manifest in it is approved. A hand-written `eval.jsonl` with no manifest, as in this tutorial, therefore gives `draft_evidence`. A manifest written by `scaffold_eval` starts as `draft`; set its `approval_status` to `user_approved` after a human reviews the dataset.

You can run the same run without the agent: `python -c "import asyncio, support_agent as s; print(asyncio.run(s.answer.optimize(algorithm='grid', max_trials=4)).best_config)"` with `TRAIGENT_MOCK_LLM=true` set.

## 5. Run it for real

Mock numbers are placeholders from a simulated run, not measurements of any model. To get real numbers:

1. Replace the stand-in reply in `support_agent.py` with a call to your provider, and export its API key, for example `ANTHROPIC_API_KEY`. Also remove the hard-coded `PRICE` table and the fixed `total_cost`, `input_tokens` and `output_tokens` values in the `traigent.with_usage` call, because they would keep reporting placeholder cost. Either pass the usage and cost your provider returns for each call to `with_usage`, or use a client whose usage the SDK captures itself (for example the Anthropic SDK with `override_anthropic()`, LangChain chat models, LiteLLM). See [Token and cost capture](../user-guide/cost_capture.md) for which clients are covered.
2. Review your dataset. Real mode refuses a draft manifest that no human approved.
3. Ask the agent to call `run_optimization` with `mode="real"`, `confirm=true` and a positive `cost_limit` in US dollars.

With `mode="real"` and no `confirm=true`, the tool returns:

```json
{"ok": false, "refused": true,
 "message": "Real optimization spends provider tokens/money. Re-run with confirm=true and an explicit positive cost_limit to start a real run."}
```

With `confirm=true` but no positive `cost_limit`, it returns:

```json
{"ok": false, "refused": true,
 "message": "Real optimization requires an explicit positive cost_limit."}
```

A real run blocks the MCP server until it finishes, so keep `max_trials` small the first time.

## Troubleshooting

**`The optional MCP dependency is not installed. Install it with: pip install 'traigent[mcp]'`**
You ran `traigent mcp serve` without the extra. Run `pip install "traigent[mcp]"` in the same environment.

**The agent shows the `traigent` server as failed, or `No such file or directory: 'traigent'`.**
The agent could not find the command. Register it with the full path, as in step 2, and make sure the virtual environment still exists.

**`path_rejected` with `file_path must stay under the current working directory`**
The server only reads files under the directory it was started in. Start the agent from your project directory. For datasets in another place, set `TRAIGENT_DATASET_ROOT` to that directory.

**`Cost coverage preflight failed before any optimization trial started: pricing is unavailable for ...`**
The model name is not in the SDK price table. Use a known model name, or set `TRAIGENT_CUSTOM_MODEL_PRICING_JSON` or `TRAIGENT_CUSTOM_MODEL_PRICING_FILE` with per-token prices. Mock mode alone does not skip this check.

**`Real optimization spends provider tokens/money. Re-run with confirm=true ...`**
Working as designed. Pass `confirm=true` and a `cost_limit`, after you have reviewed the dataset.

## Next steps

- [Local MCP server](../features/mcp-server.md): the tool list and the path rules.
- [Onboarding and CLI](../features/onboarding.md): `traigent onboard` and `traigent first-prompt`.
- [Evaluation](evaluation.md): scoring functions and datasets.
- [Execution modes](execution-modes.md): local, cloud and hybrid runs.
- [Tuned variables](../user-guide/tuned_variables.md): what you can tune beyond model and temperature.
- [Agent skill](../agent-skill.md): the Traigent agent skills.
