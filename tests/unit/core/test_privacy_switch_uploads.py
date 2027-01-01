"""Privacy switched on after construction keeps trial results on the machine.

Each test runs a connected optimization against a local stand-in service and
counts the result uploads that reached it.
"""

from __future__ import annotations

import asyncio
import copy
import gzip
import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

import traigent
from traigent.core.optimized_function import OptimizedFunction
from traigent.evaluators.base import Dataset, EvaluationExample

pytestmark = pytest.mark.backend_online

_API_KEY = "sk_" + "a" * 43  # pragma: allowlist secret (fake test key)
_PROMPTS = ["tuned prompt A", "tuned prompt B"]
_SPACE = {"prompt": _PROMPTS}


class _Service(BaseHTTPRequestHandler):
    """Traigent service and external agent service in one local server."""

    def log_message(self, *args: Any) -> None:
        pass

    def _reply(self) -> None:
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        if self.headers.get("content-encoding") == "gzip":
            raw = gzip.decompress(raw)
        path = self.path.split("?")[0]
        log = self.server.log  # type: ignore[attr-defined]
        log.append((path, raw.decode()))
        allowed = {"valid": True, "optimization_only": False}
        status, reply = 200, {**allowed, "data": allowed, "id": "x"}
        if path.endswith("/sessions"):
            status = 201
            reply = {
                "session_id": f"s{len(log)}",
                "status": "created",
                "metadata": {"experiment_id": "e", "experiment_run_id": "r"},
            }
        elif path.endswith("/next-trial"):
            number = sum(p.endswith("/next-trial") for p, _ in log)
            reply = {
                "suggestion": {
                    "trial_id": f"t{number}",
                    "session_id": path.split("/")[-2],
                    "trial_number": number,
                    "config": {"prompt": _PROMPTS[number % 2]},
                    "dataset_subset": {
                        "indices": [0, 1],
                        "selection_strategy": "full_dataset",
                        "confidence_level": 1.0,
                        "estimated_representativeness": 1.0,
                    },
                    "exploration_type": "exploration",
                },
                "should_continue": True,
            }
        elif path.endswith("/capabilities"):
            reply = {"version": "1.0", "supports_evaluate": False}
        elif path.endswith("/config-space"):
            reply = {
                "schema_version": "0.9",
                "tunable_id": "t",
                "tunables": [{"name": "prompt", "type": "enum", "values": _PROMPTS}],
            }
        elif path.endswith("/execute"):
            body = json.loads(raw)
            reply = {
                "request_id": body["request_id"],
                "execution_id": "x",
                "status": "completed",
                "outputs": [
                    {"example_id": row["example_id"], "output": "a", "cost_usd": 0.001}
                    for row in body["examples"]
                ],
                "operational_metrics": {"total_cost_usd": 0.002},
                "quality_metrics": {"accuracy": 1.0},
            }
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_PUT = do_PATCH = _reply


@pytest.fixture
def service(tmp_path, monkeypatch) -> Iterator[ThreadingHTTPServer]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Service)
    server.log = []  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    server.url = url  # type: ignore[attr-defined]
    for name, value in {
        "ENVIRONMENT": "development",
        "HOME": str(tmp_path),
        "TRAIGENT_RESULTS_FOLDER": str(tmp_path / "results"),
        "TRAIGENT_BACKEND_URL": url,
        "TRAIGENT_API_URL": f"{url}/api/v1",
        "TRAIGENT_API_KEY": _API_KEY,
        "TRAIGENT_MOCK_LLM": "true",
        "TRAIGENT_COST_APPROVED": "true",
        "TRAIGENT_OFFLINE": "false",
        "TRAIGENT_OFFLINE_MODE": "false",
    }.items():
        monkeypatch.setenv(name, value)
    yield server
    server.shutdown()
    server.server_close()


def _uploads(service: Any) -> list[str]:
    return [body for path, body in service.log if path.endswith("/results")]


def _dataset() -> Dataset:
    return Dataset(
        examples=[
            EvaluationExample(input_data={"text": f"row {i}"}, expected_output="a")
            for i in range(2)
        ],
        name="rows",
    )


def _options(**extra: Any) -> dict[str, Any]:
    return {
        "eval_dataset": _dataset(),
        "objectives": ["accuracy"],
        "configuration_space": _SPACE,
        "max_trials": 2,
        "algorithm": "grid",
        **extra,
    }


def _agent(text: str) -> str:
    return "a"


def _decorated(service: Any, **extra: Any) -> OptimizedFunction:
    return traigent.optimize(**_options(**extra))(_agent)


def _constructed(service: Any) -> OptimizedFunction:
    return OptimizedFunction(_agent, **_options(execution_mode="hybrid"))


def _service_guided(service: Any) -> OptimizedFunction:
    return _decorated(service, algorithm="bayesian")


def _external_agent(service: Any) -> OptimizedFunction:
    return _decorated(
        service,
        execution_mode="hybrid_api",
        hybrid_api_endpoint=service.url,
        tunable_id="t",
    )


def _run(function: OptimizedFunction) -> Any:
    return function.optimize_sync(progress_bar=False)


def _run_with_overrides(function: OptimizedFunction) -> Any:
    return function.optimize_sync(
        algorithm="random",
        max_trials=2,
        configuration_space=_SPACE,
        eval_dataset=_dataset(),
        progress_bar=False,
    )


def _run_copy(function: OptimizedFunction) -> Any:
    return _run(copy.copy(function))


@pytest.mark.parametrize(
    ("make", "run"),
    [
        pytest.param(_decorated, _run, id="decorated"),
        pytest.param(_decorated, _run_with_overrides, id="per-call-overrides"),
        pytest.param(_decorated, _run_copy, id="copied"),
        pytest.param(_constructed, _run, id="constructed"),
        pytest.param(_service_guided, _run, id="service-guided"),
        pytest.param(_external_agent, _run, id="external-agent"),
    ],
)
def test_switch_decides_whether_results_are_uploaded(
    service: Any, make: Callable[..., OptimizedFunction], run: Callable[..., Any]
) -> None:
    function = make(service)

    assert len(run(function).trials) == 2
    assert len(_uploads(service)) == 2  # the stand-in does see uploads

    service.log.clear()
    function.privacy_enabled = True
    assert len(run(function).trials) == 2
    assert _uploads(service) == []
    assert any(path.endswith("/sessions") for path, _ in service.log)

    service.log.clear()
    function.privacy_enabled = False
    assert len(run(function).trials) == 2
    assert len(_uploads(service)) == 2


def test_resumed_run_follows_the_switch(service: Any) -> None:
    function = _decorated(service)
    first = function.optimize_sync(max_trials=1, progress_bar=False)
    service.log.clear()

    function.privacy_enabled = True
    resumed = function.optimize_sync(resume_from=first, progress_bar=False)

    assert len(resumed.trials) == 2
    assert _uploads(service) == []


def test_clearing_the_switch_during_preparation_does_not_publish_the_run(
    service: Any,
) -> None:
    function = _decorated(
        service,
        configuration_space={},
        execution_mode="hybrid_api",
        hybrid_api_endpoint=service.url,
        tunable_id="t",
        hybrid_api_auto_discover_tvars=True,
    )
    function.privacy_enabled = True

    async def run() -> Any:
        task = asyncio.create_task(function.optimize(progress_bar=False))
        # The run now waits for the external service, or has already failed.
        while not service.log and not task.done():
            await asyncio.sleep(0)
        function.privacy_enabled = False
        return await task

    assert len(asyncio.run(run()).trials) == 2
    assert _uploads(service) == []
