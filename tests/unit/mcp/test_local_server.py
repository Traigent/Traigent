"""Tests for the local stdio MCP server surface."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession

try:
    from mcp.client import Client
except ImportError:
    from mcp.shared.memory import create_connected_server_and_client_session

    Client = None

from traigent.mcp.server import create_server
from traigent.mcp.tools import V1_TOOL_NAMES


@pytest.fixture(autouse=True)
def reset_traigent_mock_mode() -> None:
    yield
    from traigent.testing import _reset_for_tests

    _reset_for_tests()


@asynccontextmanager
async def mcp_session() -> AsyncIterator[Any]:
    server = create_server()
    if Client is not None:
        async with Client(server) as client:
            yield client
    else:
        async with create_connected_server_and_client_session(server) as session:
            yield session


async def call_tool(
    session: ClientSession,
    name: str,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = await session.call_tool(name, arguments or {})
    structured = (
        result.structured_content if Client is not None else result.structuredContent
    )
    assert structured is not None
    return dict(structured)


def write_fixture_agent(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "import traigent",
                "",
                "@traigent.optimize(",
                "    eval_dataset=[",
                "        {'input': {'query': 'a'}, 'expected': 'A'},",
                "        {'input': {'query': 'b'}, 'expected': 'B'},",
                "    ],",
                "    objectives=['accuracy'],",
                "    configuration_space={'temperature': [0.0, 1.0]},",
                ")",
                "def answer(query: str) -> str:",
                "    temperature = 0.0",
                "    return {'a': 'A', 'b': 'B'}[query]",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_fixture_dataset(path: Path) -> None:
    rows = [
        {"input": {"query": "a"}, "output": "A"},
        {"input": {"query": "b"}, "output": "B"},
        {"input": {"query": "c"}, "output": "C"},
    ]
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


async def test_tool_listing_matches_v1_set() -> None:
    async with mcp_session() as session:
        result = await session.list_tools()

    assert [tool.name for tool in result.tools] == list(V1_TOOL_NAMES)
    assert "scaffold_eval" in {tool.name for tool in result.tools}
    assert "get_optimization_plan" in {tool.name for tool in result.tools}
    assert "export_evidence" in {tool.name for tool in result.tools}
    assert "significant_variables" not in {tool.name for tool in result.tools}
    assert "generate_examples" not in {tool.name for tool in result.tools}


async def test_get_optimization_plan_delegates_to_backend_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "schema_version": "1.0.0",
        "phase": "P1_STATIC",
        "plan": {
            "objectives": [
                {"name": "accuracy", "weight": 1.0, "orientation": "maximize"}
            ],
            "models": ["gpt-4o-mini"],
            "knobs": [{"name": "temperature", "values": ["0.0", "0.3"]}],
            "algorithm": "auto",
            "max_trials": 4,
            "cost_limit_usd": 5.0,
            "offline": False,
        },
        "steps": [
            {
                "id": "review_plan",
                "label": "Review plan",
                "command_template": "traigent optimize agent.py --max-trials 4",
            }
        ],
        "evidence_level": "medium",
        "caveat": "Plans are advisory until a run starts.",
        "advisory": True,
    }
    calls: list[dict[str, Any]] = []

    class FakeOptimizationPlanClient:
        def __init__(self, backend_url: str, api_key: str | None = None) -> None:
            self.backend_url = backend_url
            self.api_key = api_key

        async def __aenter__(self) -> FakeOptimizationPlanClient:
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
            return None

        async def get_optimization_plan(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return payload

    monkeypatch.setattr(
        "traigent.mcp.tools.OptimizationPlanClient",
        FakeOptimizationPlanClient,
    )

    async with mcp_session() as session:
        result = await call_tool(
            session,
            "get_optimization_plan",
            {
                "task_description": "Tune a support chatbot.",
                "dataset_size": 20,
                "dataset_has_holdout": True,
                "objectives": ["accuracy", "latency"],
                "max_trials": 4,
                "cost_limit_usd": 5.0,
                "task_type": "chatbot",
                "agent_shape": "tool_agent",
                "weights": {"accuracy": 0.8, "latency": 0.2},
                "offline": False,
            },
        )

    assert result == payload
    assert calls == [
        {
            "task_description": "Tune a support chatbot.",
            "dataset_size": 20,
            "dataset_has_holdout": True,
            "objectives": ["accuracy", "latency"],
            "max_trials": 4,
            "cost_limit_usd": 5.0,
            "task_type": "chatbot",
            "agent_shape": "tool_agent",
            "weights": {"accuracy": 0.8, "latency": 0.2},
            "offline": False,
        }
    ]


async def test_detect_validate_and_estimate_happy_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    agent_file = tmp_path / "agent.py"
    dataset = tmp_path / "eval.jsonl"
    write_fixture_agent(agent_file)
    write_fixture_dataset(dataset)
    monkeypatch.setenv("TRAIGENT_DATASET_ROOT", str(tmp_path))

    async with mcp_session() as session:
        detected = await call_tool(
            session,
            "detect_tvars",
            {"file_path": "agent.py", "function_name": "answer"},
        )
        validation = await call_tool(
            session, "validate_dataset", {"path": "eval.jsonl"}
        )
        estimate = await call_tool(
            session,
            "estimate_cost",
            {
                "dataset_path": "eval.jsonl",
                "max_trials": 4,
                "model": "gpt-4o-mini",
            },
        )

    assert detected["ok"] is True
    assert detected["results"][0]["function_name"] == "answer"
    assert any(
        candidate["name"] == "temperature"
        for candidate in detected["results"][0]["candidates"]
    )

    assert validation["ok"] is True
    assert validation["errors"] == []

    assert estimate["ok"] is True
    assert estimate["dataset_examples"] == 3
    assert estimate["llm_calls_upper_bound"] == 12
    assert estimate["estimated_total_cost_usd"] is not None
    assert any("max_trials * dataset" in item for item in estimate["assumptions"])


async def test_scaffold_eval_creates_draft_dataset_and_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    async with mcp_session() as session:
        scaffolded = await call_tool(
            session,
            "scaffold_eval",
            {
                "agent_type": "rag",
                "output_path": "evals/eval.draft.jsonl",
                "example_count": 2,
            },
        )

    assert scaffolded["ok"] is True
    assert scaffolded["approval_status"] == "draft"
    assert scaffolded["evidence_status"] == "draft_evidence"
    assert scaffolded["validation"]["ok"] is True

    dataset_path = Path(scaffolded["dataset_path"])
    manifest_path = Path(scaffolded["manifest_path"])
    assert dataset_path.exists()
    assert manifest_path.exists()
    assert len(dataset_path.read_text(encoding="utf-8").splitlines()) == 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "traigent.eval_provenance.v1"
    assert manifest["approval_status"] == "draft"
    assert manifest["provenance"] == "draft_scaffold"


async def test_run_optimization_refusal_matrix_and_mock_happy_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    agent_file = tmp_path / "agent.py"
    write_fixture_agent(agent_file)

    async with mcp_session() as session:
        no_confirm = await call_tool(
            session,
            "run_optimization",
            {"script_path": "agent.py", "mode": "real"},
        )
        no_cost_limit = await call_tool(
            session,
            "run_optimization",
            {"script_path": "agent.py", "mode": "real", "confirm": True},
        )
        mock_run = await call_tool(
            session,
            "run_optimization",
            {"script_path": "agent.py", "max_trials": 2, "algorithm": "random"},
        )
        listed = await call_tool(session, "get_results")
        shown = await call_tool(
            session,
            "get_results",
            {"result_name": mock_run["results"][0]["result_name"]},
        )

    assert no_confirm["ok"] is False
    assert no_confirm["refused"] is True
    assert "confirm=true" in no_confirm["message"]

    assert no_cost_limit["ok"] is False
    assert no_cost_limit["refused"] is True
    assert "cost_limit" in no_cost_limit["message"]

    assert mock_run["ok"] is True
    assert mock_run["mode"] == "mock"
    assert mock_run["results"][0]["total_trials"] == 2
    assert mock_run["results"][0]["result_name"]
    from traigent.testing import is_mock_mode_enabled

    assert is_mock_mode_enabled() is False

    result_names = {item["name"] for item in listed["results"]}
    assert mock_run["results"][0]["result_name"] in result_names

    assert shown["ok"] is True
    assert shown["result"]["best_config"] is not None


async def test_run_optimization_real_refuses_unapproved_draft_eval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    agent_file = tmp_path / "agent.py"
    write_fixture_agent(agent_file)

    async with mcp_session() as session:
        scaffolded = await call_tool(
            session,
            "scaffold_eval",
            {"output_path": "eval.draft.jsonl"},
        )
        result = await call_tool(
            session,
            "run_optimization",
            {
                "script_path": "agent.py",
                "mode": "real",
                "confirm": True,
                "cost_limit": 5.0,
            },
        )

    assert scaffolded["ok"] is True
    assert result["ok"] is False
    assert result["refused"] is True
    assert result["code"] == "draft_eval_unapproved"
    assert result["unapproved_evals"][0]["approval_status"] == "draft"
    assert "results" not in result


async def test_run_optimization_real_allows_user_approved_eval_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    agent_file = tmp_path / "agent.py"
    write_fixture_agent(agent_file)

    async with mcp_session() as session:
        scaffolded = await call_tool(
            session,
            "scaffold_eval",
            {"output_path": "eval.draft.jsonl"},
        )

        manifest_path = Path(scaffolded["manifest_path"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["approval_status"] = "user_approved"
        manifest["approved_by"] = "pytest"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        def fake_run(
            *args: Any, **kwargs: Any
        ) -> tuple[list[dict[str, Any]], str, str]:
            return (
                [
                    {
                        "function_name": "answer",
                        "result_name": "answer_fake_real",
                        "algorithm": "random",
                        "best_config": {"temperature": 0.0},
                        "best_score": 1.0,
                        "best_metrics": {"accuracy": 1.0},
                        "total_trials": 1,
                        "successful_trials": 1,
                        "stop_reason": None,
                        "duration": 0.1,
                    }
                ],
                "",
                "",
            )

        monkeypatch.setattr("traigent.utils.env_config.is_mock_llm", lambda: False)
        monkeypatch.setattr("traigent.mcp.tools._run_loaded_optimizations", fake_run)

        result = await call_tool(
            session,
            "run_optimization",
            {
                "script_path": "agent.py",
                "mode": "real",
                "confirm": True,
                "cost_limit": 5.0,
                "max_trials": 1,
            },
        )

    assert result["ok"] is True
    assert result["mode"] == "real"
    assert result["results"][0]["result_name"] == "answer_fake_real"


async def test_export_evidence_labels_unapproved_scaffold_as_draft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    agent_file = tmp_path / "agent.py"
    write_fixture_agent(agent_file)

    async with mcp_session() as session:
        scaffolded = await call_tool(session, "scaffold_eval")
        mock_run = await call_tool(
            session,
            "run_optimization",
            {"script_path": "agent.py", "max_trials": 2, "algorithm": "random"},
        )
        exported = await call_tool(
            session,
            "export_evidence",
            {"result_name": mock_run["results"][0]["result_name"]},
        )

    assert scaffolded["ok"] is True
    assert mock_run["ok"] is True
    assert exported["ok"] is True
    assert exported["evidence_status"] == "draft_evidence"
    assert exported["dataset_approval"]["approval_status"] == "draft"

    json_path = Path(exported["json_path"])
    markdown_path = Path(exported["markdown_path"])
    assert json_path.exists()
    assert markdown_path.exists()
    bundle = json.loads(json_path.read_text(encoding="utf-8"))
    assert bundle["schema_version"] == "traigent.evidence_bundle.v1"
    assert bundle["evidence_status"] == "draft_evidence"
    assert bundle["dataset_approval"]["unapproved_manifests"]


async def test_auth_status_masks_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full_key = "sk_" + "test_secret_1234567890"
    monkeypatch.setattr(
        "traigent.mcp.tools.CredentialManager.get_credentials",
        lambda: {
            "api_key": full_key,
            "backend_url": "https://backend.example.test",
            "tenant_id": "tenant_123",
            "project_id": "project_456",
            "source": "test",
        },
    )

    async with mcp_session() as session:
        payload = await call_tool(session, "auth_status")
    serialized = json.dumps(payload)

    assert payload["ok"] is True
    assert payload["api_key"]["present"] is True
    assert payload["api_key"]["prefix"] == "sk_t"
    assert payload["api_key"]["last4"] == "7890"
    assert full_key not in serialized


async def test_path_containment_rejections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "agent.py").write_text("def answer(): pass\n", encoding="utf-8")
    (outside / "eval.jsonl").write_text(
        '{"input": "x", "output": "y"}\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(root)
    monkeypatch.setenv("TRAIGENT_DATASET_ROOT", str(root))

    async with mcp_session() as session:
        detect = await call_tool(
            session,
            "detect_tvars",
            {"file_path": str(outside / "agent.py")},
        )
        validate = await call_tool(
            session,
            "validate_dataset",
            {"path": str(outside / "eval.jsonl")},
        )
        run = await call_tool(
            session,
            "run_optimization",
            {"script_path": str(outside / "agent.py")},
        )

    assert detect["ok"] is False
    assert detect["code"] == "path_rejected"

    assert validate["ok"] is False
    assert validate["code"] == "path_rejected"

    assert run["ok"] is False
    assert run["code"] == "path_rejected"


async def test_auth_status_check_swallows_validator_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full_key = "sk_" + "live_supersecret_abcdefghijklmnop"
    backend_url = "https://backend.example.test"
    monkeypatch.setattr(
        "traigent.mcp.tools.CredentialManager.get_credentials",
        lambda: {
            "api_key": full_key,
            "backend_url": backend_url,
            "source": "test",
        },
    )

    leaky_url = "https://internal.secret.test/keys/validate"

    async def _raise(self: Any, api_key: str, verbose: bool = False) -> Any:
        raise RuntimeError(f"backend returned 500 for key {full_key} at {leaky_url}")

    monkeypatch.setattr(
        "traigent.cli.auth_commands.TraigentAuthCLI._check_api_key_state",
        _raise,
    )

    async with mcp_session() as session:
        payload = await call_tool(session, "auth_status", {"check": True})
    serialized = json.dumps(payload)

    # Exception must not propagate; structured failure with a generic message.
    assert payload["ok"] is True
    assert payload["validity"]["checked"] is True
    assert payload["validity"]["valid"] is None
    assert payload["validity"]["source"] == "backend"
    assert payload["validity"]["message"] == "Live validation could not be completed."
    # Neither the full key nor the leaky URL may appear anywhere in the output.
    assert full_key not in serialized
    assert leaky_url not in serialized
    assert "internal.secret.test" not in serialized


async def test_auth_status_strips_userinfo_from_backend_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "traigent.mcp.tools.CredentialManager.get_credentials",
        lambda: {
            "api_key": "sk_test_1234567890",  # pragma: allowlist secret
            "backend_url": "https://alice:hunter2@backend.example.test:8443/api",  # pragma: allowlist secret
            "source": "test",
        },
    )

    async with mcp_session() as session:
        payload = await call_tool(session, "auth_status")
    serialized = json.dumps(payload)

    assert payload["backend_url"] == "https://backend.example.test:8443/api"
    assert "hunter2" not in serialized
    assert "alice" not in serialized
    assert "alice:hunter2@" not in serialized


async def test_validate_dataset_symlink_escape_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    secret = outside / "secret.jsonl"
    secret.write_text('{"input": "x", "output": "y"}\n', encoding="utf-8")
    # Symlink lives *inside* the dataset root but points outside it.
    link = root / "linked.jsonl"
    link.symlink_to(secret)

    monkeypatch.chdir(root)
    monkeypatch.setenv("TRAIGENT_DATASET_ROOT", str(root))

    async with mcp_session() as session:
        validate = await call_tool(
            session,
            "validate_dataset",
            {"path": "linked.jsonl"},
        )

    assert validate["ok"] is False
    assert validate["code"] == "path_rejected"


async def test_validate_dataset_missing_dataset_root_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "does_not_exist"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAIGENT_DATASET_ROOT", str(missing))

    async with mcp_session() as session:
        validate = await call_tool(
            session,
            "validate_dataset",
            {"path": "eval.jsonl"},
        )

    # A missing TRAIGENT_DATASET_ROOT must not crash the tool call.
    assert validate["ok"] is False
    assert validate["code"] == "path_rejected"


async def test_validate_dataset_non_enoent_resolution_error_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client-supplied path can fail resolution with more than ENOENT.

    ``notadir.jsonl`` is a file, so resolving ``notadir.jsonl/eval.jsonl``
    raises NotADirectoryError rather than FileNotFoundError. The tool must
    still answer with a structured failure instead of propagating the OSError
    out of the tool call.
    """
    run_dir = tmp_path / "run"
    root = run_dir / "traigent-runs"
    root.mkdir(parents=True)
    (run_dir / "notadir.jsonl").write_text(
        '{"input": "x", "output": "y"}\n', encoding="utf-8"
    )

    monkeypatch.chdir(run_dir)
    monkeypatch.setenv("TRAIGENT_DATASET_ROOT", str(root))

    async with mcp_session() as session:
        validate = await call_tool(
            session,
            "validate_dataset",
            {"path": "notadir.jsonl/eval.jsonl"},
        )

    assert validate["ok"] is False
    assert validate["code"] == "path_rejected"


async def test_run_optimization_real_refused_when_mock_mode_forced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    agent_file = tmp_path / "agent.py"
    write_fixture_agent(agent_file)

    from traigent.testing import enable_mock_mode_for_quickstart

    # Force process-local mock mode on, then request a real run with a valid
    # confirm + positive cost_limit. The server must honestly refuse rather than
    # silently executing a mock run labeled as real.
    enable_mock_mode_for_quickstart()

    async with mcp_session() as session:
        result = await call_tool(
            session,
            "run_optimization",
            {
                "script_path": "agent.py",
                "mode": "real",
                "confirm": True,
                "cost_limit": 5.0,
            },
        )

    assert result["ok"] is False
    assert result["refused"] is True
    assert "mock mode" in result["message"]
    assert "results" not in result


# Traigent#2441 (review of #2447, F3): an explicit max_trials is consent to
# run that many trials when their cost cannot be measured, so the MCP tool
# must pass one only when the caller supplied it.


@pytest.mark.parametrize(
    ("mode", "supplied", "expected"),
    [("real", None, None), ("real", 7, 7), ("mock", None, 4), ("mock", 3, 3)],
)
def test_run_optimization_passes_max_trials_only_when_supplied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    supplied: int | None,
    expected: int | None,
) -> None:
    from traigent.mcp import tools

    monkeypatch.chdir(tmp_path)
    (tmp_path / "agent.py").write_text("x = 1\n", encoding="utf-8")
    seen: dict[str, Any] = {}

    def fake_run(script_path, *, mode, cost_limit, max_trials, algorithm):
        seen["max_trials"] = max_trials
        return [], "", ""

    monkeypatch.setattr("traigent.utils.env_config.is_mock_llm", lambda: False)
    monkeypatch.setattr(tools, "_run_loaded_optimizations", fake_run)
    result = tools.run_optimization_tool(
        script_path="agent.py",
        mode=mode,
        confirm=True,
        cost_limit=5.0,
        max_trials=supplied,
    )
    assert result["ok"] is True
    assert seen["max_trials"] == expected
    assert result["max_trials"] == expected


@pytest.mark.parametrize("max_trials", [None, 6])
def test_loaded_optimizations_omit_max_trials_when_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_trials: int | None
) -> None:
    from traigent.mcp import tools

    monkeypatch.chdir(tmp_path)
    calls: list[dict[str, Any]] = []

    class FakeFunction:
        def optimize_sync(self, **kwargs: Any) -> object:
            calls.append(kwargs)
            return object()

    monkeypatch.setattr(tools, "_load_user_module", lambda path: object())
    monkeypatch.setattr(
        tools,
        "_find_optimizable_functions",
        lambda module: [("answer", FakeFunction())],
    )
    monkeypatch.setattr(tools.PersistenceManager, "save_result", lambda *a, **k: None)
    monkeypatch.setattr(
        tools, "_serialize_optimization_result_summary", lambda *a, **k: {}
    )

    tools._run_loaded_optimizations(
        tmp_path / "agent.py",
        mode="real",
        cost_limit=5.0,
        max_trials=max_trials,
        algorithm="random",
    )
    (kwargs,) = calls
    if max_trials is None:
        assert "max_trials" not in kwargs
    else:
        assert kwargs["max_trials"] == max_trials


def test_scaffold_eval_swapped_parent_creates_no_directory_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traigent.mcp import tools

    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(project)
    real = tools._resolve_cwd_output_file

    def _resolve_then_swap(*args, **kwargs):  # type: ignore[no-untyped-def]
        resolved = real(*args, **kwargs)
        (project / "evals").symlink_to(outside)
        return resolved

    monkeypatch.setattr(tools, "_resolve_cwd_output_file", _resolve_then_swap)

    result = tools.scaffold_eval_tool(
        agent_type="rag", output_path="evals/deeper/eval.draft.jsonl"
    )

    assert result["ok"] is False
    assert list(outside.iterdir()) == []
