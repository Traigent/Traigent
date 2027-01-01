"""Workflow traces integration for LangGraph visualization.

This module provides integration with the Traigent backend for multi-agent
workflow visualization with trace graphs, attribution analysis, and
performance recommendations.

Usage:
    # Initialize tracker
    tracker = WorkflowTracesTracker(
        backend_url="http://backend:5000",
        auth_token="your_token"
    )

    # Send workflow graph
    graph_id = tracker.send_workflow_graph(
        experiment_id="exp_123",
        experiment_run_id="run_456",
        graph=langgraph_app
    )

    # Start trial tracing
    with tracker.trace_trial(configuration_run_id="config_run_789"):
        # Execute LangGraph workflow
        result = app.invoke(inputs)

For OpenTelemetry integration, use TraigentSpanExporter:
    exporter = TraigentSpanExporter(backend_url, auth_token)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    # Spans are only exported while a configuration_run_id is bound:
    exporter.set_configuration_run_id("config_run_789")
"""

# Traceability: CONC-Layer-Integration CONC-Quality-Observability FUNC-INTEGRATIONS FUNC-ANALYTICS REQ-INT-008 REQ-ANLY-011

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import math
import os
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from traigent._version import get_version
from traigent.cloud.url_security import (
    validate_cloud_base_url,
)
from traigent.config.backend_config import BackendConfig
from traigent.labels.transport_gate import (
    freeze_json_body,
    gate_session,
    observe_requests_response,
    preflight_requests,
)
from traigent.utils.bounded_read import (
    ResponseDepthError,
    ResponseTooLargeError,
    async_json_from_response,
    closing_response,
    json_from_response,
)
from traigent.utils.logging import get_logger

logger = get_logger(__name__)

# Check for optional dependencies
try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    OTEL_AVAILABLE = True
except ImportError:
    OTEL_AVAILABLE = False
    trace = None  # type: ignore[assignment]
    ReadableSpan = None  # type: ignore[assignment,misc]
    SpanExporter = object  # type: ignore[assignment,misc]
    SpanExportResult = None  # type: ignore[assignment]

try:
    import aiohttp

    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    aiohttp = None  # type: ignore[assignment]

try:
    import requests

    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    requests = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan as ReadableSpanType


# =============================================================================
# Enums and Constants
# =============================================================================


class SpanStatus(StrEnum):
    """OpenTelemetry-compatible span status values."""

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    REJECTED = "REJECTED"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"


class SpanType(StrEnum):
    """Types of spans in a workflow trace."""

    NODE = "node"
    LLM_CALL = "llm_call"
    TOOL = "tool"
    EDGE = "edge"


# =============================================================================
# Data Models / DTOs
# =============================================================================


def _optional_span_cost(value: Any) -> float | None:
    """A span attribute as a cost, or ``None`` when it carries no finite number.

    An absent (or non-numeric) ``llm.cost_usd`` is "no cost reported", which
    is not a measured $0 (Traigent#2517); the span omits it.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        cost = float(value)
    except (TypeError, ValueError):
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


#: Reserved span ``metadata`` key (the schema's open object) marking a span whose
#: ``cost_usd`` is only the reported floor. Never written at the top level.
SPAN_COST_UNMEASURED_KEY = "traigent.cost_unmeasured"


def unmeasured_span_floor(lower_bound: float | None) -> float:
    """The ``cost_usd`` an unmeasured span sends: the reported floor, else 0.0."""
    bound = _optional_span_cost(lower_bound)
    return bound if bound is not None else 0.0


@dataclass
class SpanPayload:
    """Span data payload for backend ingestion.

    Matches the backend TraceSpan model schema.
    """

    # Required fields
    span_id: str
    trace_id: str
    configuration_run_id: str
    span_name: str
    span_type: str
    start_time: str

    # Optional fields
    parent_span_id: str | None = None
    node_id: str | None = None
    end_time: str | None = None
    status: str = SpanStatus.RUNNING.value
    error_message: str | None = None
    decision_reason: str | None = None

    # Metrics
    input_tokens: int = 0
    output_tokens: int = 0
    # None = unmeasured cost. The wire contract requires a number, so an
    # unmeasured span sends the reported floor (``cost_lower_bound``; 0.0 when
    # nothing was reported) as ``cost_usd`` plus the reserved metadata flag
    # below -- the flag, never the number, says it is not a measurement.
    cost_usd: float | None = 0.0
    cost_lower_bound: float | None = None

    # Data
    input_data: dict[str, Any] | None = None
    output_data: dict[str, Any] | None = None

    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API submission."""
        result: dict[str, Any] = {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "configuration_run_id": self.configuration_run_id,
            "span_name": self.span_name,
            "span_type": self.span_type,
            "start_time": self.start_time,
            "status": self.status,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }
        metadata = dict(self.metadata) if self.metadata else {}
        if self.cost_usd is not None:
            result["cost_usd"] = self.cost_usd
        else:
            result["cost_usd"] = unmeasured_span_floor(self.cost_lower_bound)
            metadata[SPAN_COST_UNMEASURED_KEY] = True

        # Add optional fields only if present
        if self.parent_span_id:
            result["parent_span_id"] = self.parent_span_id
        if self.node_id:
            result["node_id"] = self.node_id
        if self.end_time:
            result["end_time"] = self.end_time
        if self.error_message:
            result["error_message"] = self.error_message
        if self.decision_reason:
            result["decision_reason"] = self.decision_reason
        if self.input_data:
            result["input_data"] = self.input_data
        if self.output_data:
            result["output_data"] = self.output_data
        if metadata:
            result["metadata"] = metadata

        return result


@dataclass
class WorkflowNode:
    """Node in a workflow graph."""

    id: str
    type: str
    display_name: str
    tunable_params: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API submission."""
        return {
            "id": self.id,
            "type": self.type,
            "display_name": self.display_name,
            "tunable_params": self.tunable_params,
            "metadata": self.metadata,
        }


@dataclass
class WorkflowEdge:
    """Edge in a workflow graph."""

    from_node: str
    to_node: str
    edge_type: str = "default"
    condition: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API submission."""
        result: dict[str, Any] = {
            "from_node": self.from_node,
            "to_node": self.to_node,
            "edge_type": self.edge_type,
        }
        if self.condition:
            result["condition"] = self.condition
        if self.metadata:
            result["metadata"] = self.metadata
        return result


@dataclass
class WorkflowLoop:
    """Loop in a workflow graph."""

    loop_id: str
    entry_node: str
    exit_condition: str
    max_iterations: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API submission."""
        result: dict[str, Any] = {
            "loop_id": self.loop_id,
            "entry_node": self.entry_node,
            "exit_condition": self.exit_condition,
        }
        if self.max_iterations is not None:
            result["max_iterations"] = self.max_iterations
        if self.metadata:
            result["metadata"] = self.metadata
        return result


@dataclass
class WorkflowGraphPayload:
    """Workflow graph topology payload for backend ingestion."""

    experiment_id: str
    nodes: list[WorkflowNode]
    edges: list[WorkflowEdge]
    loops: list[WorkflowLoop] = field(default_factory=list)
    experiment_run_id: str | None = None
    sdk_version: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API submission."""
        result: dict[str, Any] = {
            "experiment_id": self.experiment_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "loops": [loop.to_dict() for loop in self.loops],
            "sdk_version": self.sdk_version or get_version(),
        }
        if self.experiment_run_id:
            result["experiment_run_id"] = self.experiment_run_id
        if self.metadata:
            result["metadata"] = self.metadata
        return result

    def compute_hash(self) -> str:
        """Compute SHA256 hash of the graph structure for deduplication."""
        # Create a normalized representation
        nodes_data = sorted([n.to_dict() for n in self.nodes], key=lambda x: x["id"])
        edges_data = sorted(
            [e.to_dict() for e in self.edges],
            key=lambda x: (x["from_node"], x["to_node"]),
        )
        loops_data = sorted(
            [loop.to_dict() for loop in self.loops], key=lambda x: x["loop_id"]
        )

        hash_content = json.dumps(
            {"nodes": nodes_data, "edges": edges_data, "loops": loops_data},
            sort_keys=True,
        )
        return hashlib.sha256(hash_content.encode()).hexdigest()


@dataclass
class TraceIngestionRequest:
    """Request payload for trace ingestion endpoint."""

    graph: WorkflowGraphPayload | None = None
    spans: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API submission."""
        result: dict[str, Any] = {}
        if self.graph:
            result["graph"] = self.graph.to_dict()
        if self.spans:
            result["spans"] = self.spans
        return result


@dataclass
class TraceIngestionResponse:
    """Response from trace ingestion endpoint.

    ``spans_ingested_reported`` is False when the backend response carried no
    non-negative integer ``spans_ingested``; ``spans_ingested`` is then 0 and
    must not be read as "the backend ingested zero spans". A directly
    constructed response states its count only when ``spans_ingested`` is
    passed: ``TraceIngestionResponse(success=True)`` is unreported, while
    ``spans_ingested=0`` states zero. After construction ``spans_ingested`` is
    always an int and ``spans_ingested_reported`` always a bool.
    """

    success: bool
    graph_id: str | None = None
    spans_ingested: int | None = None
    trace_id: str | None = None
    error: str | None = None
    spans_ingested_reported: bool | None = None
    skipped_duplicates: int = 0

    def __post_init__(self) -> None:
        if self.spans_ingested_reported is None:
            self.spans_ingested_reported = self.spans_ingested is not None
        if self.spans_ingested is None:
            self.spans_ingested = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TraceIngestionResponse:
        """Create from API response dictionary."""
        response_data = data.get("data", {})
        spans_ingested = response_data.get("spans_ingested")
        skipped_duplicates = response_data.get("skipped_duplicates")
        reported = _is_count(spans_ingested)
        return cls(
            success=data.get("success", False),
            graph_id=response_data.get("graph_id"),
            spans_ingested=spans_ingested if reported else 0,
            trace_id=response_data.get("trace_id"),
            error=data.get("error"),
            spans_ingested_reported=reported,
            skipped_duplicates=(
                skipped_duplicates if _is_count(skipped_duplicates) else 0
            ),
        )


def _is_count(value: Any) -> bool:
    """Return True for a non-negative int that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


# =============================================================================
# LangGraph Extraction Utilities
# =============================================================================


def extract_nodes_from_langgraph(graph: Any) -> list[WorkflowNode]:
    """Extract nodes from a LangGraph StateGraph or CompiledStateGraph.

    Args:
        graph: A LangGraph StateGraph or CompiledStateGraph instance

    Returns:
        List of WorkflowNode objects
    """
    nodes: list[WorkflowNode] = []

    try:
        nodes.extend(_extract_graph_nodes(graph))
        _insert_entry_node(nodes, graph)
        _append_end_node_if_used(nodes, graph)

    except Exception as e:
        logger.warning(f"Failed to extract nodes from LangGraph: {e}")

    return nodes


def extract_edges_from_langgraph(graph: Any) -> list[WorkflowEdge]:
    """Extract edges from a LangGraph StateGraph or CompiledStateGraph.

    Args:
        graph: A LangGraph StateGraph or CompiledStateGraph instance

    Returns:
        List of WorkflowEdge objects
    """
    edges: list[WorkflowEdge] = []

    try:
        _extend_primary_graph_edges(edges, graph)
        _extend_conditional_graph_edges(edges, graph)
        _insert_entry_edge(edges, graph)

    except Exception as e:
        logger.warning(f"Failed to extract edges from LangGraph: {e}")

    return edges


def detect_loops_in_graph(graph: Any) -> list[WorkflowLoop]:
    """Detect loops in a LangGraph by analyzing conditional edges.

    Args:
        graph: A LangGraph StateGraph or CompiledStateGraph instance

    Returns:
        List of WorkflowLoop objects
    """
    loops: list[WorkflowLoop] = []

    try:
        adjacency = _build_langgraph_adjacency(graph)
        visited: set[str] = set()
        rec_stack: set[str] = set()

        # Start DFS from all nodes
        for start_node in adjacency:
            if start_node not in visited:
                _find_cycles_in_langgraph(
                    start_node, adjacency, visited, rec_stack, loops, []
                )

    except Exception as e:
        logger.warning(f"Failed to detect loops in LangGraph: {e}")

    return loops


def _get_graph_nodes(graph: Any) -> tuple[dict[Any, Any], bool]:
    """Return graph nodes and whether compiled-node metadata should be emitted."""
    node_dict = getattr(graph, "nodes", None)
    if isinstance(node_dict, dict):
        return node_dict, True

    node_dict = getattr(graph, "_nodes", None)
    if isinstance(node_dict, dict):
        return node_dict, False

    return {}, False


def _build_workflow_node(
    node_id: Any, node_func: Any, *, include_metadata: bool
) -> WorkflowNode:
    """Build a workflow node record from a graph node entry."""
    metadata: dict[str, Any] = {}
    if include_metadata:
        metadata["function_name"] = getattr(node_func, "__name__", str(node_func))

    return WorkflowNode(
        id=str(node_id),
        type=_infer_node_type(node_func),
        display_name=_get_display_name(node_id, node_func),
        tunable_params=_extract_tunable_params(node_func),
        metadata=metadata,
    )


def _extract_graph_nodes(graph: Any) -> list[WorkflowNode]:
    """Extract normal graph nodes, excluding synthetic entry/exit nodes."""
    node_dict, include_metadata = _get_graph_nodes(graph)
    return [
        _build_workflow_node(node_id, node_func, include_metadata=include_metadata)
        for node_id, node_func in node_dict.items()
    ]


def _insert_entry_node(nodes: list[WorkflowNode], graph: Any) -> None:
    """Insert synthetic start node when the graph defines an entry point."""
    entry_point = getattr(graph, "entry_point", None)
    if not entry_point:
        return
    nodes.insert(0, WorkflowNode(id="__start__", type="entry", display_name="Start"))


def _graph_uses_end_node(graph: Any) -> bool:
    """Return True when the graph contains an explicit end edge."""
    edge_data = getattr(graph, "_edges", None)
    if not isinstance(edge_data, dict):
        return False
    return any(
        to_node == "__end__" or str(to_node) == "END" for to_node in edge_data.values()
    )


def _append_end_node_if_used(nodes: list[WorkflowNode], graph: Any) -> None:
    """Append synthetic end node when the graph routes to END."""
    if not _graph_uses_end_node(graph):
        return
    if any(node.id == "__end__" for node in nodes):
        return
    nodes.append(WorkflowNode(id="__end__", type="exit", display_name="End"))


def _append_edge(
    edges: list[WorkflowEdge],
    from_node: Any,
    to_node: Any,
    *,
    edge_type: str,
    condition: Any | None = None,
) -> None:
    """Append a single normalized workflow edge."""
    edges.append(
        WorkflowEdge(
            from_node=str(from_node),
            to_node=str(to_node),
            edge_type=edge_type,
            condition=str(condition) if condition is not None else None,
        )
    )


def _extend_compiled_graph_edges(
    edges: list[WorkflowEdge], edge_data: dict[Any, Any]
) -> None:
    """Extend edges from compiled graph edge data."""
    for from_node, to_nodes in edge_data.items():
        if isinstance(to_nodes, dict):
            for condition, to_node in to_nodes.items():
                _append_edge(
                    edges,
                    from_node,
                    to_node,
                    edge_type="conditional",
                    condition=condition,
                )
            continue
        if isinstance(to_nodes, (list, tuple)):
            for to_node in to_nodes:
                _append_edge(edges, from_node, to_node, edge_type="default")
            continue
        _append_edge(edges, from_node, to_nodes, edge_type="default")


def _extend_uncompiled_graph_edges(
    edges: list[WorkflowEdge], edge_data: dict[Any, Any]
) -> None:
    """Extend edges from uncompiled graph edge data."""
    for from_node, to_node in edge_data.items():
        _append_edge(edges, from_node, to_node, edge_type="default")


def _extend_primary_graph_edges(edges: list[WorkflowEdge], graph: Any) -> None:
    """Extend edges from the graph's primary edge mapping."""
    edge_data = getattr(graph, "edges", None)
    if isinstance(edge_data, dict):
        _extend_compiled_graph_edges(edges, edge_data)
        return

    edge_data = getattr(graph, "_edges", None)
    if isinstance(edge_data, dict):
        _extend_uncompiled_graph_edges(edges, edge_data)


def _extend_conditional_graph_edges(edges: list[WorkflowEdge], graph: Any) -> None:
    """Extend edges from LangGraph conditional edge mappings."""
    conditional_edges = getattr(graph, "_conditional_edges", None)
    if not isinstance(conditional_edges, dict):
        return

    for from_node, conditionals in conditional_edges.items():
        if not isinstance(conditionals, dict):
            continue
        for mappings in conditionals.values():
            if not isinstance(mappings, dict):
                continue
            for condition_value, to_node in mappings.items():
                _append_edge(
                    edges,
                    from_node,
                    to_node,
                    edge_type="conditional",
                    condition=condition_value,
                )


def _insert_entry_edge(edges: list[WorkflowEdge], graph: Any) -> None:
    """Insert synthetic entry edge when the graph defines an entry point."""
    entry_point = getattr(graph, "entry_point", None)
    if not entry_point:
        return
    edges.insert(
        0,
        WorkflowEdge(
            from_node="__start__",
            to_node=str(entry_point),
            edge_type="entry",
        ),
    )


def _add_adjacency_edge(
    adjacency: dict[str, set[str]], from_node: Any, to_node: Any
) -> None:
    """Add a normalized edge to the adjacency map."""
    adjacency.setdefault(str(from_node), set()).add(str(to_node))


def _build_langgraph_adjacency(graph: Any) -> dict[str, set[str]]:
    """Build a normalized adjacency list for loop detection."""
    adjacency: dict[str, set[str]] = {}

    edge_data = getattr(graph, "_edges", None)
    if isinstance(edge_data, dict):
        for from_node, to_node in edge_data.items():
            _add_adjacency_edge(adjacency, from_node, to_node)

    conditional_edges = getattr(graph, "_conditional_edges", None)
    if not isinstance(conditional_edges, dict):
        return adjacency

    for from_node, conditionals in conditional_edges.items():
        adjacency.setdefault(str(from_node), set())
        if not isinstance(conditionals, dict):
            continue
        for mappings in conditionals.values():
            if not isinstance(mappings, dict):
                continue
            for to_node in mappings.values():
                _add_adjacency_edge(adjacency, from_node, to_node)

    return adjacency


def _append_cycle_if_valid(
    loops: list[WorkflowLoop], node: str, path: list[str]
) -> bool:
    """Append a loop entry when the current DFS path closes a cycle."""
    if node not in path:
        return False

    cycle_start = path.index(node)
    cycle_nodes = path[cycle_start:]
    if len(cycle_nodes) < 2:
        return True

    loops.append(
        WorkflowLoop(
            loop_id=f"loop_{'_'.join(cycle_nodes[:3])}",
            entry_node=cycle_nodes[0],
            exit_condition="cycle_complete",
            metadata={"cycle_nodes": cycle_nodes},
        )
    )
    return True


def _find_cycles_in_langgraph(
    node: str,
    adjacency: dict[str, set[str]],
    visited: set[str],
    rec_stack: set[str],
    loops: list[WorkflowLoop],
    path: list[str],
) -> None:
    """Depth-first search helper for LangGraph cycle detection."""
    if node in rec_stack:
        _append_cycle_if_valid(loops, node, path)
        return
    if node in visited:
        return

    visited.add(node)
    rec_stack.add(node)
    path.append(node)

    for neighbor in adjacency.get(node, []):
        if neighbor not in {"__end__", "END"}:
            _find_cycles_in_langgraph(
                neighbor, adjacency, visited, rec_stack, loops, path.copy()
            )

    rec_stack.discard(node)


def _infer_node_type(node_func: Any) -> str:
    """Infer the node type from the function or object."""
    func_name = getattr(node_func, "__name__", str(node_func)).lower()

    if any(kw in func_name for kw in ["llm", "model", "chat", "generate"]):
        return "llm"
    elif any(kw in func_name for kw in ["tool", "search", "retrieve", "fetch"]):
        return "tool"
    elif any(kw in func_name for kw in ["agent"]):
        return "agent"
    elif any(kw in func_name for kw in ["router", "branch", "switch"]):
        return "router"
    else:
        return "agent"


def _get_display_name(node_id: str, node_func: Any) -> str:
    """Get a display-friendly name for the node."""
    # Try to get a descriptive name
    if hasattr(node_func, "__name__"):
        name = node_func.__name__
        # Convert snake_case to Title Case
        return " ".join(word.capitalize() for word in name.split("_"))
    return str(node_id).replace("_", " ").title()


def _extract_tunable_params(node_func: Any) -> list[str]:
    """Extract tunable parameters from a node function."""
    params: list[str] = []

    # Common LLM parameters
    common_params = [
        "temperature",
        "max_tokens",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "model",
    ]

    try:
        # Check function signature
        import inspect

        if callable(node_func):
            sig = inspect.signature(node_func)
            for param_name in sig.parameters:
                if param_name in common_params:
                    params.append(param_name)

        # Check for config or llm attribute
        if hasattr(node_func, "config") or hasattr(node_func, "llm"):
            # Add common LLM params as potentially tunable
            params.extend(["temperature", "max_tokens"])

    except Exception:
        pass

    # sorted, not list(set()): set order follows the per-process string hash
    # seed, which made the payload and compute_hash() unstable (#3129).
    return sorted(set(params))


# =============================================================================
# Workflow Traces Client
# =============================================================================


class WorkflowTracesClient:
    """Client for sending workflow traces to the backend.

    Supports both synchronous and asynchronous operations.
    """

    def __init__(
        self,
        backend_url: str,
        auth_token: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        """Initialize the workflow traces client.

        Args:
            backend_url: Base URL of the backend (e.g., "http://backend:5000")
            auth_token: Bearer token for authentication
            timeout: Request timeout in seconds
        """
        backend_url = backend_url.rstrip("/")
        self.backend_url = validate_cloud_base_url(
            backend_url, purpose="workflow traces request"
        )
        self.auth_token = (
            auth_token
            or os.environ.get("TRAIGENT_API_KEY")
            or os.environ.get("TRAIGENT_API_TOKEN")
        )
        self.timeout = timeout
        self._session: aiohttp.ClientSession | None = None  # type: ignore[assignment]
        self._lock = threading.Lock()
        self._auth_ingestion_error_logged: bool = False

    def _get_headers(self) -> dict[str, str]:
        """Get request headers with authentication."""
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            # Backend expects API key in X-API-Key header
            headers["X-API-Key"] = self.auth_token
        return headers

    @staticmethod
    def _build_ingest_payload(
        graph: WorkflowGraphPayload | None,
        spans: list[SpanPayload] | None,
        trace_id: str | None,
        configuration_run_id: str | None,
    ) -> dict[str, Any]:
        """Build the ingestion request body from the graph and/or spans."""
        request_payload: dict[str, Any] = {}

        if graph:
            request_payload["graph"] = graph.to_dict()

        if spans and trace_id and configuration_run_id:
            request_payload["spans"] = {
                "trace_id": trace_id,
                "configuration_run_id": configuration_run_id,
                "spans": [s.to_dict() for s in spans],
            }
        return request_payload

    def _rejected_ingest_status(self, status: int) -> TraceIngestionResponse | None:
        """Return a failure response for a redirect or auth status, else None."""
        if 300 <= status < 400:
            return TraceIngestionResponse(
                success=False,
                error=f"Redirect refused ({status})",
            )
        # Auth failures: instance-scoped dedup at DEBUG
        if status in (401, 403):
            if not self._auth_ingestion_error_logged:
                logger.debug(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
                    "Trace ingestion auth rejected (%s)",
                    status,
                )
                self._auth_ingestion_error_logged = True
            return TraceIngestionResponse(
                success=False,
                error=f"Auth failed ({status})",
            )
        return None

    def ingest_traces(
        self,
        graph: WorkflowGraphPayload | None = None,
        spans: list[SpanPayload] | None = None,
        trace_id: str | None = None,
        configuration_run_id: str | None = None,
    ) -> TraceIngestionResponse:
        """Send workflow graph and/or spans to the backend.

        Args:
            graph: Workflow graph topology (send once per experiment run)
            spans: List of span payloads
            trace_id: Trace ID grouping all spans for one trial
            configuration_run_id: Links spans to a specific trial

        Returns:
            TraceIngestionResponse with ingestion results
        """
        from traigent.utils import optimization_only_egress as oo_egress
        from traigent.utils.send_policy import may_send_telemetry

        if not may_send_telemetry():
            return TraceIngestionResponse(success=False, error="offline")

        restricted = oo_egress.is_active(
            oo_egress.policy_from_headers(self.backend_url, self._get_headers())
        )
        if not may_send_telemetry():
            return TraceIngestionResponse(success=False, error="offline")
        if restricted:
            return TraceIngestionResponse(success=False, error="optimization_only")
        # ONE snapshot of destination + credential, validated and sent as-is.
        snap_url = self.backend_url
        snap_headers = self._get_headers()
        if not may_send_telemetry():
            return TraceIngestionResponse(success=False, error="offline")
        allowed = oo_egress.ensure_trace_egress_allowed(
            snap_headers.get("X-API-Key"), snap_url, headers=snap_headers
        )
        if not may_send_telemetry():
            return TraceIngestionResponse(success=False, error="offline")
        if not allowed:
            return TraceIngestionResponse(success=False, error="optimization_only")

        if not REQUESTS_AVAILABLE:
            raise ImportError(
                "requests is required for sync operations. "
                "Install with: pip install requests"
            )

        request_payload = self._build_ingest_payload(
            graph, spans, trace_id, configuration_run_id
        )

        if not request_payload:
            return TraceIngestionResponse(
                success=False, error="Either graph or spans must be provided"
            )

        try:
            ingest_url = f"{snap_url}/api/v1/traces/ingest"
            # Under the self-hosted opt-in the credential-bearing origin never
            # follows a redirect; a 3xx is reported as a refusal below.
            request_payload = freeze_json_body(request_payload)
            if not may_send_telemetry():
                return TraceIngestionResponse(success=False, error="offline")
            preflight_requests(
                "POST", ingest_url, json=request_payload, headers=snap_headers
            )
            response = (
                requests.post(
                    ingest_url,
                    json=request_payload,
                    headers=snap_headers,
                    timeout=self.timeout,
                    allow_redirects=False,
                    stream=True,  # body is read through the response cap
                )
                if may_send_telemetry()
                else None
            )
            if response is None:
                return TraceIngestionResponse(success=False, error="offline")
            observe_requests_response(response)
            with closing_response(response):
                rejected = self._rejected_ingest_status(response.status_code)
                if rejected is not None:
                    return rejected
                response.raise_for_status()
                return TraceIngestionResponse.from_dict(json_from_response(response))
        except requests.exceptions.RequestException as e:
            logger.exception(f"Failed to ingest traces: {e}")
            return TraceIngestionResponse(success=False, error=str(e))
        except (ResponseTooLargeError, ResponseDepthError) as e:
            logger.warning(
                "Trace ingestion response refused: %s", e
            )  # no-echo-ok: own size or depth limit error text only
            return TraceIngestionResponse(success=False, error=str(e))

    async def ingest_traces_async(
        self,
        graph: WorkflowGraphPayload | None = None,
        spans: list[SpanPayload] | None = None,
        trace_id: str | None = None,
        configuration_run_id: str | None = None,
    ) -> TraceIngestionResponse:
        """Async version of ingest_traces.

        Args:
            graph: Workflow graph topology
            spans: List of span payloads
            trace_id: Trace ID grouping all spans
            configuration_run_id: Links spans to a specific trial

        Returns:
            TraceIngestionResponse with ingestion results
        """
        from traigent.utils import optimization_only_egress as oo_egress
        from traigent.utils.send_policy import may_send_telemetry

        if not may_send_telemetry():
            return TraceIngestionResponse(success=False, error="offline")

        restricted = oo_egress.is_active(
            oo_egress.policy_from_headers(self.backend_url, self._get_headers())
        )
        if not may_send_telemetry():
            return TraceIngestionResponse(success=False, error="offline")
        if restricted:
            return TraceIngestionResponse(success=False, error="optimization_only")
        # the gate may wait on a bounded key validation: keep it off the event loop
        snap_url = self.backend_url
        snap_headers = self._get_headers()
        allowed = await asyncio.to_thread(
            lambda: (
                may_send_telemetry()
                and oo_egress.ensure_trace_egress_allowed(
                    snap_headers.get("X-API-Key"), snap_url, headers=snap_headers
                )
            )
        )
        if not may_send_telemetry():
            return TraceIngestionResponse(success=False, error="offline")
        if not allowed:
            return TraceIngestionResponse(success=False, error="optimization_only")

        if not AIOHTTP_AVAILABLE:
            raise ImportError(
                "aiohttp is required for async operations. "
                "Install with: pip install aiohttp"
            )

        request_payload = self._build_ingest_payload(
            graph, spans, trace_id, configuration_run_id
        )

        if not request_payload:
            return TraceIngestionResponse(
                success=False, error="Either graph or spans must be provided"
            )

        try:
            url = f"{snap_url}/api/v1/traces/ingest"
            headers = snap_headers

            async with gate_session(aiohttp.ClientSession(trust_env=True)) as session:
                if not may_send_telemetry():
                    return TraceIngestionResponse(success=False, error="offline")
                async with session.post(
                    url,
                    json=request_payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=self.timeout),
                    allow_redirects=False,
                ) as response:
                    # never follow a redirect: the Location is not a validated origin
                    rejected = self._rejected_ingest_status(response.status)
                    if rejected is not None:
                        return rejected
                    response.raise_for_status()
                    data = await async_json_from_response(response)
                    return TraceIngestionResponse.from_dict(data)
        except aiohttp.ClientError as e:
            logger.exception(f"Failed to ingest traces: {e}")
            return TraceIngestionResponse(success=False, error=str(e))
        except (ResponseTooLargeError, ResponseDepthError) as e:
            logger.warning(
                "Trace ingestion response refused: %s", e
            )  # no-echo-ok: own size or depth limit error text only
            return TraceIngestionResponse(success=False, error=str(e))


# =============================================================================
# OpenTelemetry Span Exporter
# =============================================================================

if OTEL_AVAILABLE:

    class TraigentSpanExporter(SpanExporter):
        """OpenTelemetry span exporter that sends traces to the Traigent backend.

        This exporter integrates with the OpenTelemetry SDK to automatically
        capture and export spans during LangGraph execution.

        Usage:
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            provider = TracerProvider()
            exporter = TraigentSpanExporter(
                backend_url="http://backend:5000",
                auth_token="your_token"
            )
            provider.add_span_processor(BatchSpanProcessor(exporter))
            trace.set_tracer_provider(provider)

            # Spans are only exported while a configuration_run_id is bound
            # (here, or via configuration_run_id_getter); unbound spans are
            # dropped with one WARNING and counted in dropped_span_count.
            exporter.set_configuration_run_id("config_run_789")
        """

        def __init__(
            self,
            backend_url: str,
            auth_token: str | None = None,
            configuration_run_id_getter: Any | None = None,
        ) -> None:
            """Initialize the Traigent span exporter.

            Args:
                backend_url: Base URL of the backend
                auth_token: Bearer token for authentication
                configuration_run_id_getter: Callable that returns the current
                    configuration_run_id for span association
            """
            self.client = WorkflowTracesClient(backend_url, auth_token)
            self._config_run_getter = configuration_run_id_getter
            self._current_config_run_id: str | None = None
            self._lock = threading.Lock()
            self._dropped_span_count = 0
            self._warned_missing_run_id = False

        @property
        def dropped_span_count(self) -> int:
            """Spans not sent: no configuration_run_id bound, or conversion failed."""
            with self._lock:
                return self._dropped_span_count

        def set_configuration_run_id(self, config_run_id: str) -> None:
            """Set the current configuration run ID for span association."""
            with self._lock:
                self._current_config_run_id = config_run_id

        def clear_configuration_run_id(self) -> None:
            """Clear the current configuration run ID."""
            with self._lock:
                self._current_config_run_id = None

        def _get_config_run_id(self) -> str | None:
            """Get the current configuration run ID."""
            if self._config_run_getter:
                result = self._config_run_getter()
                return str(result) if result else None
            with self._lock:
                return self._current_config_run_id

        def _record_missing_run_id(self, spans: list[ReadableSpanType]) -> None:
            with self._lock:
                self._dropped_span_count += len(spans)
                first_drop = not self._warned_missing_run_id
                self._warned_missing_run_id = True
            log = logger.warning if first_drop else logger.debug
            log(
                "No configuration_run_id bound to TraigentSpanExporter; "
                "dropping %d span(s). Pass configuration_run_id_getter or "
                "call set_configuration_run_id().",
                len(spans),
            )

        def _export_trace_groups(
            self,
            trace_groups: dict[str, list[SpanPayload]],
            config_run_id: str,
            all_success: bool,
        ) -> bool:
            for trace_id, span_payloads in trace_groups.items():
                try:
                    response = self.client.ingest_traces(
                        spans=span_payloads,
                        trace_id=trace_id,
                        configuration_run_id=config_run_id,
                    )
                    if not response.success:
                        logger.warning(f"Failed to export spans: {response.error}")
                        all_success = False
                except Exception as e:
                    logger.exception(f"Error exporting spans: {e}")
                    all_success = False

            return all_success

        def export(self, spans: list[ReadableSpanType]) -> SpanExportResult:
            """Export spans to the Traigent backend.

            Args:
                spans: List of OpenTelemetry spans to export

            Returns:
                SpanExportResult indicating success or failure
            """
            if not spans:
                return SpanExportResult.SUCCESS

            config_run_id = self._get_config_run_id()
            if not config_run_id:
                TraigentSpanExporter._record_missing_run_id(self, spans)
                return SpanExportResult.FAILURE

            # Group spans by trace_id
            trace_groups: dict[str, list[SpanPayload]] = {}

            conversion_failures = 0
            first_error: Exception | None = None
            for otel_span in spans:
                try:
                    span_payload = self._convert_span(otel_span, config_run_id)
                    trace_id = span_payload.trace_id
                    if trace_id not in trace_groups:
                        trace_groups[trace_id] = []
                    trace_groups[trace_id].append(span_payload)
                except Exception as e:
                    conversion_failures += 1
                    if first_error is None:
                        first_error = e

            if conversion_failures:
                with self._lock:
                    self._dropped_span_count += conversion_failures
                logger.warning(
                    "Dropping %d of %d span(s) that failed conversion: %s",
                    conversion_failures,
                    len(spans),
                    first_error,
                )

            # Export each trace group; any dropped span fails the export
            all_success = conversion_failures == 0
            all_success = TraigentSpanExporter._export_trace_groups(
                self, trace_groups, config_run_id, all_success
            )

            return SpanExportResult.SUCCESS if all_success else SpanExportResult.FAILURE

        def _convert_span(
            self, otel_span: ReadableSpanType, config_run_id: str
        ) -> SpanPayload:
            """Convert an OpenTelemetry span to SpanPayload format.

            Args:
                otel_span: OpenTelemetry span to convert
                config_run_id: Configuration run ID to associate with the span

            Returns:
                SpanPayload ready for backend ingestion
            """
            context = otel_span.get_span_context()
            parent = otel_span.parent

            # Convert timestamps (nanoseconds to ISO 8601)
            start_time = datetime.fromtimestamp(
                otel_span.start_time / 1e9, tz=UTC
            ).isoformat()
            end_time = None
            if otel_span.end_time:
                end_time = datetime.fromtimestamp(
                    otel_span.end_time / 1e9, tz=UTC
                ).isoformat()

            # Extract attributes
            attributes = dict(otel_span.attributes) if otel_span.attributes else {}

            # Map OpenTelemetry status to SpanStatus
            status = SpanStatus.COMPLETED.value
            error_message = None
            if otel_span.status:
                if otel_span.status.is_ok:
                    status = SpanStatus.COMPLETED.value
                elif otel_span.status.status_code.name == "ERROR":
                    status = SpanStatus.FAILED.value
                    error_message = otel_span.status.description

            return SpanPayload(
                span_id=format(context.span_id, "016x"),
                trace_id=format(context.trace_id, "032x"),
                configuration_run_id=config_run_id,
                span_name=otel_span.name,
                span_type=attributes.get("span.type", SpanType.NODE.value),
                start_time=start_time,
                parent_span_id=format(parent.span_id, "016x") if parent else None,
                node_id=attributes.get("node.id"),
                end_time=end_time,
                status=status,
                error_message=error_message,
                decision_reason=attributes.get("decision.reason"),
                input_tokens=int(attributes.get("llm.input_tokens", 0)),
                output_tokens=int(attributes.get("llm.output_tokens", 0)),
                # No ``llm.cost_usd`` attribute means the span reported no
                # cost: omitted from the payload, never a measured $0 (#2517).
                cost_usd=_optional_span_cost(attributes.get("llm.cost_usd")),
                metadata={
                    k: v
                    for k, v in attributes.items()
                    if not k.startswith(("span.", "node.", "llm.", "decision."))
                },
            )

        def shutdown(self) -> None:
            """Shutdown the exporter."""
            pass

        def force_flush(self, timeout_millis: int = 30000) -> bool:
            """Force flush any pending spans.

            Args:
                timeout_millis: Timeout in milliseconds

            Returns:
                True if flush was successful
            """
            return True

else:
    # Stub class when OpenTelemetry is not available
    class TraigentSpanExporter:  # type: ignore[no-redef]
        """Stub for TraigentSpanExporter when OpenTelemetry is not available."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "OpenTelemetry is required for TraigentSpanExporter. "
                "Install with: pip install opentelemetry-sdk"
            )


# =============================================================================
# Workflow Traces Tracker (High-Level API)
# =============================================================================


class WorkflowTracesTracker:
    """High-level tracker for workflow traces with automatic span collection.

    This class provides a convenient interface for:
    - Extracting and sending workflow graphs from LangGraph
    - Collecting spans during trial execution
    - Automatic attribution triggering

    Example:
        tracker = WorkflowTracesTracker(
            backend_url="http://backend:5000",
            auth_token="your_token"
        )

        # Send graph once
        tracker.send_workflow_graph(
            experiment_id="exp_123",
            experiment_run_id="run_456",
            graph=langgraph_app
        )

        # Trace each trial
        with tracker.trace_trial("config_run_789") as trace_ctx:
            result = app.invoke(inputs)
            # Spans are collected automatically if OTEL is configured
    """

    def __init__(
        self,
        backend_url: str | None = None,
        auth_token: str | None = None,
        auto_send: bool = True,
        batch_size: int = 100,
    ) -> None:
        """Initialize the workflow traces tracker.

        Args:
            backend_url: Base URL of the backend (defaults to env var
                TRAIGENT_BACKEND_URL or the configured cloud backend)
            auth_token: Bearer token for authentication (defaults to env var TRAIGENT_API_TOKEN)
            auto_send: Automatically send spans at end of trial context.
                With ``auto_send=False``, call ``flush()`` inside the
                ``trace_trial`` context: spans still buffered when it exits
                are discarded with a WARNING and counted in
                ``dropped_span_count``.
            batch_size: Number of spans to batch before sending
        """
        backend_url = (
            backend_url
            or os.environ.get("TRAIGENT_BACKEND_URL")
            or BackendConfig.get_cloud_backend_url()
        )
        self.auth_token = (
            auth_token
            or os.environ.get("TRAIGENT_API_KEY")
            or os.environ.get("TRAIGENT_API_TOKEN")
        )
        self.auto_send = auto_send
        self.batch_size = batch_size

        self.client = WorkflowTracesClient(
            backend_url,
            self.auth_token,  # type: ignore[arg-type]
        )
        self.backend_url = self.client.backend_url

        # ContextVar-based storage for trial context.
        # contextvars.ContextVar is safe for concurrent async coroutines on the
        # same event-loop thread: each asyncio Task gets its own context copy so
        # coroutines running concurrently (e.g. via asyncio.gather) cannot
        # overwrite each other's trace state.  threading.local() is NOT safe
        # here because all coroutines on a single OS thread share one slot.
        self._cv_spans: contextvars.ContextVar[list[SpanPayload] | None] = (
            contextvars.ContextVar("workflow_spans", default=None)
        )
        self._cv_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            "workflow_trace_id", default=None
        )
        self._cv_config_run_id: contextvars.ContextVar[str | None] = (
            contextvars.ContextVar("workflow_config_run_id", default=None)
        )
        self._graph_id: str | None = None
        self._lock = threading.Lock()
        self._dropped_span_count = 0

    @property
    def dropped_span_count(self) -> int:
        """Spans discarded unsent at trace_trial exit (auto_send=False)."""
        with self._lock:
            return self._dropped_span_count

    @property
    def _spans(self) -> list[SpanPayload]:
        """Get context-local span buffer."""
        spans = self._cv_spans.get(None)  # type: ignore[arg-type]
        if spans is None:
            spans = []
            self._cv_spans.set(spans)
        return spans

    @property
    def _current_trace_id(self) -> str | None:
        """Get context-local current trace ID."""
        return self._cv_trace_id.get(None)

    @property
    def _current_config_run_id(self) -> str | None:
        """Get context-local current configuration run ID."""
        return self._cv_config_run_id.get(None)

    def send_workflow_graph(
        self,
        experiment_id: str,
        experiment_run_id: str,
        graph: Any,
        sdk_version: str | None = None,
    ) -> str | None:
        """Extract and send a workflow graph from a LangGraph instance.

        Args:
            experiment_id: ID of the experiment
            experiment_run_id: ID of the experiment run
            graph: LangGraph StateGraph or CompiledStateGraph instance
            sdk_version: SDK version string

        Returns:
            Graph ID if successful, None otherwise
        """
        # Extract graph components
        nodes = extract_nodes_from_langgraph(graph)
        edges = extract_edges_from_langgraph(graph)
        loops = detect_loops_in_graph(graph)

        graph_payload = WorkflowGraphPayload(
            experiment_id=experiment_id,
            experiment_run_id=experiment_run_id,
            nodes=nodes,
            edges=edges,
            loops=loops,
            sdk_version=sdk_version or get_version(),
        )

        response = self.client.ingest_traces(graph=graph_payload)

        if response.success and response.graph_id:
            with self._lock:
                self._graph_id = response.graph_id
            logger.info(f"Workflow graph sent successfully: {response.graph_id}")
            return response.graph_id
        else:
            logger.error(f"Failed to send workflow graph: {response.error}")
            return None

    def send_workflow_graph_raw(
        self,
        experiment_id: str,
        experiment_run_id: str,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        loops: list[dict[str, Any]] | None = None,
        sdk_version: str | None = None,
    ) -> str | None:
        """Send a raw workflow graph without LangGraph extraction.

        Args:
            experiment_id: ID of the experiment
            experiment_run_id: ID of the experiment run
            nodes: List of node dictionaries
            edges: List of edge dictionaries
            loops: Optional list of loop dictionaries
            sdk_version: SDK version string

        Returns:
            Graph ID if successful, None otherwise
        """
        graph_payload = WorkflowGraphPayload(
            experiment_id=experiment_id,
            experiment_run_id=experiment_run_id,
            nodes=[
                WorkflowNode(
                    id=n["id"],
                    type=n.get("type", "agent"),
                    display_name=n.get("display_name", n["id"]),
                    tunable_params=n.get("tunable_params", []),
                    metadata=n.get("metadata", {}),
                )
                for n in nodes
            ],
            edges=[
                WorkflowEdge(
                    from_node=e["from_node"],
                    to_node=e["to_node"],
                    edge_type=e.get("edge_type", "default"),
                    condition=e.get("condition"),
                    metadata=e.get("metadata", {}),
                )
                for e in edges
            ],
            loops=[
                WorkflowLoop(
                    loop_id=loop["loop_id"],
                    entry_node=loop["entry_node"],
                    exit_condition=loop["exit_condition"],
                    max_iterations=loop.get("max_iterations"),
                    metadata=loop.get("metadata", {}),
                )
                for loop in (loops or [])
            ],
            sdk_version=sdk_version or get_version(),
        )

        response = self.client.ingest_traces(graph=graph_payload)

        if response.success and response.graph_id:
            with self._lock:
                self._graph_id = response.graph_id
            logger.info(f"Workflow graph sent successfully: {response.graph_id}")
            return response.graph_id
        else:
            logger.error(f"Failed to send workflow graph: {response.error}")
            return None

    @contextmanager
    def trace_trial(
        self,
        configuration_run_id: str,
        trace_id: str | None = None,
    ) -> Generator[dict[str, str | None], None, None]:
        """Context manager for tracing a trial execution.

        Args:
            configuration_run_id: ID of the configuration run (trial)
            trace_id: Optional trace ID (auto-generated if not provided)

        Yields:
            Dictionary with trace context information

        Example:
            with tracker.trace_trial("config_run_123") as ctx:
                result = app.invoke(inputs)
                print(f"Trace ID: {ctx['trace_id']}")
        """
        import uuid

        # Generate trace ID if not provided
        _trace_id = trace_id or str(uuid.uuid4()).replace("-", "")

        # Set context-local state via ContextVar tokens so that each
        # concurrent coroutine (asyncio Task) has its own isolated copy.
        token_trace = self._cv_trace_id.set(_trace_id)
        token_config = self._cv_config_run_id.set(configuration_run_id)
        token_spans = self._cv_spans.set([])

        context = {
            "trace_id": _trace_id,
            "configuration_run_id": configuration_run_id,
            "graph_id": self._graph_id,
        }

        try:
            yield context
        finally:
            # Send collected spans if auto_send is enabled
            if self.auto_send and self._spans:
                self._flush_spans()
            elif self._spans:
                unflushed = len(self._spans)
                with self._lock:
                    self._dropped_span_count += unflushed
                logger.warning(
                    "Discarding %d unflushed span(s) at trace_trial exit "
                    "(auto_send=False); call flush() inside the trace_trial "
                    "context to send them.",
                    unflushed,
                )

            # Restore previous context-local state using tokens
            self._cv_trace_id.reset(token_trace)
            self._cv_config_run_id.reset(token_config)
            self._cv_spans.reset(token_spans)

    def add_span(
        self,
        span_id: str,
        span_name: str,
        span_type: str | SpanType,
        start_time: datetime | str,
        end_time: datetime | str | None = None,
        parent_span_id: str | None = None,
        node_id: str | None = None,
        status: str | SpanStatus = SpanStatus.COMPLETED,
        error_message: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Manually add a span to the current trial trace.

        Args:
            span_id: Unique span ID (from OTEL or custom)
            span_name: Display name for the span
            span_type: Type of span (node, llm_call, tool, edge)
            start_time: Span start time
            end_time: Span end time (None if still running)
            parent_span_id: ID of parent span
            node_id: ID of the associated workflow node
            status: Span status
            error_message: Error message if failed
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            cost_usd: Cost in USD. ``None`` (the default) means the caller
                reported no cost: it is omitted from the payload rather than
                uploaded as a measured ``0.0``.
            metadata: Additional metadata
        """
        if not self._current_trace_id or not self._current_config_run_id:
            logger.warning("No active trial context. Call trace_trial() first.")
            return

        # Convert datetime to ISO string if needed
        if isinstance(start_time, datetime):
            start_time_str = start_time.isoformat()
        else:
            start_time_str = start_time

        end_time_str = None
        if end_time:
            if isinstance(end_time, datetime):
                end_time_str = end_time.isoformat()
            else:
                end_time_str = end_time

        # Convert enums to strings
        if isinstance(span_type, SpanType):
            span_type = span_type.value
        if isinstance(status, SpanStatus):
            status = status.value

        span = SpanPayload(
            span_id=span_id,
            trace_id=self._current_trace_id,
            configuration_run_id=self._current_config_run_id,
            span_name=span_name,
            span_type=span_type,
            start_time=start_time_str,
            end_time=end_time_str,
            parent_span_id=parent_span_id,
            node_id=node_id,
            status=status,
            error_message=error_message,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            metadata=metadata or {},
        )

        self._spans.append(span)

        # Flush if batch size reached
        if len(self._spans) >= self.batch_size:
            self._flush_spans()

    def _flush_spans(self) -> None:
        """Flush collected spans to the backend."""
        if not self._spans:
            return

        if not self._current_trace_id or not self._current_config_run_id:
            logger.warning("No trace context for flushing spans")
            return

        spans_to_send = self._spans.copy()
        self._cv_spans.set([])

        response = self.client.ingest_traces(
            spans=spans_to_send,
            trace_id=self._current_trace_id,
            configuration_run_id=self._current_config_run_id,
        )

        if response.success:
            logger.debug(f"Flushed {response.spans_ingested} spans")
        else:
            logger.error(f"Failed to flush spans: {response.error}")

    def flush(self) -> None:
        """Manually flush any pending spans."""
        self._flush_spans()

    async def ingest_traces_async(
        self,
        spans: list[SpanPayload],
        trace_id: str,
        configuration_run_id: str,
        graph: WorkflowGraphPayload | None = None,
    ) -> TraceIngestionResponse:
        """Async method to ingest traces directly.

        This is a convenience wrapper around the client's async ingestion
        for use by the orchestrator's workflow trace submission.

        Args:
            spans: List of span payloads to ingest
            trace_id: Trace ID grouping all spans
            configuration_run_id: Links spans to a specific trial
            graph: Optional workflow graph topology

        Returns:
            TraceIngestionResponse with ingestion results
        """
        return await self.client.ingest_traces_async(
            graph=graph,
            spans=spans,
            trace_id=trace_id,
            configuration_run_id=configuration_run_id,
        )


# =============================================================================
# Convenience Functions
# =============================================================================


def create_workflow_tracker(
    backend_url: str | None = None,
    auth_token: str | None = None,
) -> WorkflowTracesTracker:
    """Create a workflow traces tracker instance.

    Args:
        backend_url: Backend URL (defaults to env var)
        auth_token: Auth token (defaults to env var)

    Returns:
        Configured WorkflowTracesTracker instance
    """
    return WorkflowTracesTracker(backend_url=backend_url, auth_token=auth_token)


def setup_workflow_tracing(
    backend_url: str | None = None,
    auth_token: str | None = None,
    configuration_run_id_getter: Callable[[], str | None] | None = None,
) -> TraigentSpanExporter | None:
    """Set up OpenTelemetry tracing with the Traigent exporter.

    This function configures OpenTelemetry to automatically capture
    and export spans to the Traigent backend.

    Every span must be linked to a configuration run (trial). Spans
    exported while no configuration_run_id is bound are NOT sent: the
    exporter logs one WARNING, counts them in ``dropped_span_count`` and
    returns ``FAILURE``. Bind the id either with
    ``configuration_run_id_getter`` or by calling
    ``set_configuration_run_id()`` on the returned exporter. The getter runs
    on the span processor's export thread, so read the id from state that
    thread can see (not a ContextVar of the calling task).

    Args:
        backend_url: Backend URL (defaults to env var)
        auth_token: Auth token (defaults to env var)
        configuration_run_id_getter: Callable returning the current
            configuration_run_id (or None) for span association

    Returns:
        TraigentSpanExporter instance if OTEL is available, None otherwise
    """
    if not OTEL_AVAILABLE:
        logger.warning(
            "OpenTelemetry not available. Install with: pip install opentelemetry-sdk"
        )
        return None

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resolved_url = (
        backend_url
        or os.environ.get("TRAIGENT_BACKEND_URL")
        or BackendConfig.get_cloud_backend_url()
    )
    from traigent.utils import optimization_only_egress as oo_egress
    from traigent.utils.send_policy import may_send_telemetry

    if not may_send_telemetry():
        return None
    if not oo_egress.ensure_trace_egress_allowed(
        auth_token
        or os.environ.get("TRAIGENT_API_KEY")
        or os.environ.get("TRAIGENT_API_TOKEN"),
        resolved_url,
    ):
        logger.info("Workflow tracing not configured: Traigent trace export is off")
        return None
    exporter = TraigentSpanExporter(
        backend_url=resolved_url,  # type: ignore[arg-type]
        auth_token=auth_token,
        configuration_run_id_getter=configuration_run_id_getter,
    )

    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    logger.info("OpenTelemetry workflow tracing configured")
    return exporter


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Enums
    "SpanStatus",
    "SpanType",
    # Data Models
    "SpanPayload",
    "WorkflowNode",
    "WorkflowEdge",
    "WorkflowLoop",
    "WorkflowGraphPayload",
    "TraceIngestionRequest",
    "TraceIngestionResponse",
    # LangGraph Extraction
    "extract_nodes_from_langgraph",
    "extract_edges_from_langgraph",
    "detect_loops_in_graph",
    # Client
    "WorkflowTracesClient",
    # OpenTelemetry
    "TraigentSpanExporter",
    "OTEL_AVAILABLE",
    # High-Level API
    "WorkflowTracesTracker",
    # Convenience Functions
    "create_workflow_tracker",
    "setup_workflow_tracing",
]
