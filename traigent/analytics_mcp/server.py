"""Agent-facing stdio MCP server for Traigent optimization-results analytics.

This is a NEW, separate MCP from the local ``traigent.mcp`` server. Where the
local server only sees ``.traigent/`` results on disk, this analytics MCP is an
authenticated **cloud-read** client: its tools call the backend analytics
endpoints (through ``client.analytics`` /
:class:`traigent.cloud.analytics_client.BackendAnalyticsClient`) using the
user's existing SDK credentials, plus a local chart-render helper.

Console entry point: ``traigent-analytics-mcp`` (see ``pyproject.toml``).

Security posture:

* Every cloud tool requires an explicit ``project_id`` (no implicit "latest").
* No tool accepts a ``tenant_id`` — the backend owns tenancy from the
  authenticated principal.
* ``health_check`` / ``auth_status`` never return credential material and make
  no network call.
"""

# Traceability: CONC-Layer-Infra CONC-Security FUNC-ANALYTICS

from __future__ import annotations

import logging
from typing import Any

from traigent.analytics_mcp.tools import (
    agent_decision_answer_tool,
    agent_decision_ensure_tool,
    agent_decision_latest_tool,
    analytics_compare_runs_tool,
    analytics_get_correlation_matrix_tool,
    analytics_get_example_insights_tool,
    analytics_get_experiment_group_tool,
    analytics_get_experiment_run_ref_tool,
    analytics_get_parameter_insights_tool,
    analytics_get_project_overview_tool,
    analytics_get_run_decision_brief_tool,
    analytics_get_run_leaderboard_tool,
    analytics_get_run_report_tool,
    analytics_get_single_run_pareto_tool,
    analytics_list_experiment_group_configuration_runs_tool,
    analytics_list_experiment_groups_tool,
    analytics_render_chart_tool,
    auth_status_tool,
    director_start_tool,
    director_state_tool,
    director_turn_tool,
    health_check_tool,
    observability_build_change_brief_tool,
    observability_compare_cohorts_tool,
    observability_get_analysis_insights_tool,
    observability_get_issue_tool,
    observability_get_related_changes_tool,
    observability_get_tool_analysis_tool,
    observability_get_trace_slice_tool,
    observability_list_issues_tool,
    observability_search_traces_tool,
)
from traigent.cloud.analytics_client import (
    AGENT_DECISION_ANSWERS,
    DIRECTOR_INTENTS,
    DIRECTOR_REPORT_STATUSES,
    DIRECTOR_WORKFLOW_KINDS,
    OBSERVABILITY_MAX_TAGS,
    OBSERVABILITY_OUTCOME_KINDS,
    SUPPORTED_DECISION_INTENTS,
)

_MCP_INSTALL_MESSAGE = (
    "The optional MCP dependency is not installed. "
    "Install it with: pip install 'traigent[mcp]'"
)


def create_server() -> Any:
    """Create the Traigent analytics MCP server.

    The optional ``mcp`` package is imported lazily so
    ``traigent-analytics-mcp --help`` and import-time checks still work in
    environments that have not installed ``traigent[mcp]``.
    """
    from traigent.mcp._compat import mcp_server_class

    try:
        server_class = mcp_server_class()
    except ImportError as exc:  # pragma: no cover - covered by CLI/entrypoint test
        raise RuntimeError(_MCP_INSTALL_MESSAGE) from exc

    server = server_class(
        "traigent-analytics",
        instructions=(
            "Agent-facing Traigent analytics MCP. Tools read optimization "
            "results from the Traigent backend using your existing SDK "
            "credentials and render charts locally. Every cloud tool requires "
            "an explicit project_id; no tool accepts a tenant_id (the backend "
            "owns tenancy). Credentials are never returned."
        ),
    )

    @server.tool(
        description=(
            "Report analytics-MCP readiness: SDK import status, sanitized "
            "backend URL, and whether chart rendering is available. No network "
            "call; no credentials returned."
        )
    )
    async def health_check() -> dict[str, Any]:
        return await health_check_tool()

    @server.tool(
        description=(
            "Report local Traigent auth posture for the analytics MCP. API key "
            "output is masked to prefix and last4 only. No network call."
        )
    )
    async def auth_status() -> dict[str, Any]:
        return await auth_status_tool()

    @server.tool(
        description=(
            "Get a run's public experiment_run_ref from its run id; the run "
            "report and decision brief tools take only that reference. Requires "
            "explicit project_id and run_id and backend auth."
        )
    )
    async def analytics_get_experiment_run_ref(
        project_id: str, run_id: str
    ) -> dict[str, Any]:
        return await analytics_get_experiment_run_ref_tool(project_id, run_id)

    @server.tool(
        description=(
            "Fetch the backend's full analytics report for one optimization "
            "run. Requires explicit project_id and the run's public "
            "experiment_run_ref (experiment_run_ + 32 hex; see "
            "analytics_get_experiment_run_ref) and backend auth."
        )
    )
    async def analytics_get_run_report(
        project_id: str, experiment_run_ref: str
    ) -> dict[str, Any]:
        return await analytics_get_run_report_tool(project_id, experiment_run_ref)

    @server.tool(
        description=(
            "Fetch the backend's cross-run overview for a project. Requires an "
            "explicit project_id and backend auth."
        )
    )
    async def analytics_get_project_overview(project_id: str) -> dict[str, Any]:
        return await analytics_get_project_overview_tool(project_id)

    @server.tool(
        description=(
            "Compare two or more runs within a project. Requires an explicit "
            "project_id and a list of at least two run_ids, plus backend auth."
        )
    )
    async def analytics_compare_runs(
        project_id: str, run_ids: list[str]
    ) -> dict[str, Any]:
        return await analytics_compare_runs_tool(project_id, run_ids)

    @server.tool(
        description=(
            "Fetch the backend's decision brief (decision_payload v0) for a "
            "run: a headline, confidence, recommended action, and evidence. "
            "Requires explicit project_id and the run's public experiment_run_ref "
            "(see analytics_get_experiment_run_ref); optional intent "
            f"({', '.join(SUPPORTED_DECISION_INTENTS)}, default iterate). "
            "Backend auth required."
        )
    )
    async def analytics_get_run_decision_brief(
        project_id: str,
        experiment_run_ref: str,
        intent: str = "iterate",
    ) -> dict[str, Any]:
        return await analytics_get_run_decision_brief_tool(
            project_id, experiment_run_ref, intent
        )

    @server.tool(
        description=(
            "Fetch the backend's Pareto frontier (run_pareto v0) for one "
            "optimization run. Requires explicit project_id and run_id; "
            "optional x_measure, y_measure, and request_count query params. "
            "Backend auth required."
        )
    )
    async def analytics_get_single_run_pareto(
        project_id: str,
        run_id: str,
        x_measure: str = "cost",
        y_measure: str = "quality",
        request_count: int = 1,
    ) -> dict[str, Any]:
        return await analytics_get_single_run_pareto_tool(
            project_id,
            run_id,
            x_measure,
            y_measure,
            request_count,
        )

    @server.tool(
        description=(
            "Fetch the backend's correlation matrix (run_correlations v0) for "
            "one optimization run. Requires explicit project_id and run_id; "
            "optional method (pearson/spearman) and min_sample query params. "
            "Backend auth required."
        )
    )
    async def analytics_get_correlation_matrix(
        project_id: str,
        run_id: str,
        method: str = "pearson",
        min_sample: int = 3,
    ) -> dict[str, Any]:
        return await analytics_get_correlation_matrix_tool(
            project_id,
            run_id,
            method,
            min_sample,
        )

    @server.tool(
        description=(
            "Fetch the backend's ranked configuration leaderboard "
            "(run_leaderboard v0) for one optimization run. Requires explicit "
            "project_id and run_id; optional objective, weights, constraints, "
            "request_count, and limit query params. weights/constraints are "
            "JSON-object values on the wire. Backend auth required."
        )
    )
    async def analytics_get_run_leaderboard(
        project_id: str,
        run_id: str,
        objective: str = "weighted",
        weights: dict[str, object] | str | None = None,
        constraints: dict[str, object] | str | None = None,
        request_count: int = 1,
        limit: int = 50,
    ) -> dict[str, Any]:
        return await analytics_get_run_leaderboard_tool(
            project_id,
            run_id,
            objective,
            weights,
            constraints,
            request_count,
            limit,
        )

    @server.tool(
        description=(
            "Fetch the backend's parameter-importance insights "
            "(run_parameter_insights v0) for one optimization run. Requires "
            "explicit project_id and run_id; optional target_measure, "
            "min_trials, and top_k query params. Backend auth required."
        )
    )
    async def analytics_get_parameter_insights(
        project_id: str,
        run_id: str,
        target_measure: str = "quality",
        min_trials: int = 10,
        top_k: int = 10,
    ) -> dict[str, Any]:
        return await analytics_get_parameter_insights_tool(
            project_id,
            run_id,
            target_measure,
            min_trials,
            top_k,
        )

    @server.tool(
        description=(
            "Fetch privacy-bounded example insights for one optimization run. "
            "Requires explicit project_id and run_id. The backend returns only "
            "safe-agent-projection data: coarse counts, dataset-quality "
            "buckets, safe example refs, templated recommendations, and "
            "redaction metadata. Backend auth required."
        )
    )
    async def analytics_get_example_insights(
        project_id: str,
        run_id: str,
    ) -> dict[str, Any]:
        return await analytics_get_example_insights_tool(project_id, run_id)

    @server.tool(
        description=(
            "Render a canonical analytics payload (a run_pareto or "
            "run_correlations document from the backend) to a PNG/SVG file on "
            "disk and return the path. output_path must stay inside the server's "
            "configured chart directory (TRAIGENT_CHART_DIR) or, when unset, the "
            "server's current working directory (missing directories are not created, "
            "symlinks are refused); omit it for a default name there. Renders "
            "pixels from the payload's "
            "numbers; never recomputes analytics. kind must be 'run_pareto' or "
            "'run_correlations'."
        )
    )
    def analytics_render_chart(
        payload: dict[str, Any],
        kind: str,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        return analytics_render_chart_tool(payload, kind, output_path)

    @server.tool(
        description=(
            "List experiment-group cohorts for a project — source-preserving "
            "groups of optimization runs keyed by (agent_id + dataset_id). A "
            "group is a browsing/aggregation view over source runs, never a "
            "merged analytics run. Optional agent_id/dataset_id filters. "
            "Backend auth required."
        )
    )
    async def analytics_list_experiment_groups(
        project_id: str,
        agent_id: str | None = None,
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        return await analytics_list_experiment_groups_tool(
            project_id,
            agent_id,
            dataset_id,
        )

    @server.tool(
        description=(
            "Fetch one experiment group's summary (counts and status rollup) "
            "and its column manifest by group_id. The group is a source-preserving "
            "cohort keyed by (agent_id + dataset_id); join on source ids, "
            "never on config hash. Backend auth required."
        )
    )
    async def analytics_get_experiment_group(
        project_id: str,
        group_id: str,
    ) -> dict[str, Any]:
        return await analytics_get_experiment_group_tool(project_id, group_id)

    @server.tool(
        description=(
            "Fetch the group's aggregated multi-run results table: one row per "
            "configuration-run across the cohort's runs, each carrying "
            "configuration, measures, status, trial_number, and the source "
            "ids (experiment_run_id, configuration_run_id, experiment_id). "
            "Rows remain individual source runs — grouped, not merged or "
            "deduped by config hash. Returns one page of limit (1..100, "
            "default 20) rows; while has_more is true, pass next_cursor back "
            "unchanged as cursor. Backend auth required."
        )
    )
    async def analytics_list_experiment_group_configuration_runs(
        project_id: str,
        group_id: str,
        cursor: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        return await analytics_list_experiment_group_configuration_runs_tool(
            project_id,
            group_id,
            cursor,
            limit,
        )

    @server.tool(
        description=(
            "Search traces in an explicit window of at most 31 days. Optional "
            "filters: model (exact observation model name), tags (exact, all "
            f"must match, at most {OBSERVABILITY_MAX_TAGS}), outcome_kind "
            f"({', '.join(OBSERVABILITY_OUTCOME_KINDS)}), and has_outcome "
            "(true/false). Returns only bounded "
            "content-free summaries; names, user/session IDs, tags, metadata, "
            "inputs, outputs, comments, and error text are excluded."
        )
    )
    async def observability_search_traces(
        project_id: str,
        start_time: str,
        end_time: str,
        page: int = 1,
        per_page: int = 50,
        status: str | None = None,
        environment: str | None = None,
        release: str | None = None,
        *,
        model: str | None = None,
        tags: list[str] | None = None,
        outcome_kind: str | None = None,
        has_outcome: bool | None = None,
    ) -> dict[str, Any]:
        return await observability_search_traces_tool(
            project_id,
            start_time,
            end_time,
            page,
            per_page,
            status,
            environment,
            release,
            model=model,
            tags=tags,
            outcome_kind=outcome_kind,
            has_outcome=has_outcome,
        )

    @server.tool(
        description=(
            "List durable recurring observability issues for an explicit project. "
            "Results are paginated to at most 100 aggregate-safe issue records."
        )
    )
    async def observability_list_issues(
        project_id: str,
        page: int = 1,
        per_page: int = 50,
        state: str | None = None,
        detector_family: str | None = None,
        severity: str | None = None,
    ) -> dict[str, Any]:
        return await observability_list_issues_tool(
            project_id,
            page,
            per_page,
            state,
            detector_family,
            severity,
        )

    @server.tool(
        description=(
            "Fetch one durable issue with bounded occurrence evidence. Evidence "
            "contains immutable trace/span references and closed signal taxonomy, "
            "never copied trace content."
        )
    )
    async def observability_get_issue(
        project_id: str,
        issue_id: str,
        occurrence_page: int = 1,
        occurrences_per_page: int = 50,
    ) -> dict[str, Any]:
        return await observability_get_issue_tool(
            project_id,
            issue_id,
            occurrence_page,
            occurrences_per_page,
        )

    @server.tool(
        description=(
            "Fetch a cursor-bounded content-free trace slice of at most 500 "
            "observations. No raw content option exists in this MCP."
        )
    )
    async def observability_get_trace_slice(
        project_id: str,
        trace_id: str,
        cursor: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        return await observability_get_trace_slice_tool(
            project_id, trace_id, cursor, limit
        )

    @server.tool(
        description=(
            "Fetch aggregate tool attempts, failures, retries, fallbacks, latency, "
            "and cost for a window of at most 31 days. This reports execution "
            "outcomes and does not claim the selected tool was semantically correct."
        )
    )
    async def observability_get_tool_analysis(
        project_id: str,
        start_time: str,
        end_time: str,
        limit: int = 50,
    ) -> dict[str, Any]:
        return await observability_get_tool_analysis_tool(
            project_id, start_time, end_time, limit
        )

    @server.tool(
        description=(
            "Fetch content-free structural conformance facts and deterministic "
            "validation recommendations for a window of at most 31 days. The "
            "baseline is the dominant observed variant, not an intended workflow, "
            "and recommendations are hypotheses to test rather than causal claims."
        )
    )
    async def observability_get_analysis_insights(
        project_id: str,
        start_time: str,
        end_time: str,
        limit: int = 20,
    ) -> dict[str, Any]:
        return await observability_get_analysis_insights_tool(
            project_id, start_time, end_time, limit
        )

    @server.tool(
        description=(
            "Compare bounded reference and comparison trace cohorts over selected "
            "aggregate metrics. Each cohort requires an explicit window of at most "
            "31 days and permits only structured execution-context filters."
        )
    )
    async def observability_compare_cohorts(
        project_id: str,
        reference: dict[str, object],
        comparison: dict[str, object],
        metrics: list[str],
    ) -> dict[str, Any]:
        return await observability_compare_cohorts_tool(
            project_id, reference, comparison, metrics
        )

    @server.tool(
        description=(
            "Fetch content-free platform lineage related to a trace, including "
            "releases, revisions, configurations, experiments, and interventions. "
            "Relationships are provenance links, not causal attribution."
        )
    )
    async def observability_get_related_changes(
        project_id: str,
        trace_id: str,
    ) -> dict[str, Any]:
        return await observability_get_related_changes_tool(project_id, trace_id)

    @server.tool(
        description=(
            "Build a deterministic, privacy-bounded change brief for one trace. "
            "Composes structural analysis, a bounded content-free trace slice, "
            "lineage, aggregate tool outcomes, and an optional before/after cohort "
            "comparison. Hypotheses are templated and explicitly non-causal; the "
            "tool never mutates traces, issues, code, or configuration."
        )
    )
    async def observability_build_change_brief(
        project_id: str,
        trace_id: str,
        start_time: str,
        end_time: str,
        reference: dict[str, object] | None = None,
        comparison: dict[str, object] | None = None,
        metrics: list[str] | None = None,
        trace_limit: int = 200,
        tool_limit: int = 50,
        insights_limit: int = 20,
    ) -> dict[str, Any]:
        return await observability_build_change_brief_tool(
            project_id,
            trace_id,
            start_time,
            end_time,
            reference,
            comparison,
            metrics,
            trace_limit,
            tool_limit,
            insights_limit,
        )

    @server.tool(
        description=(
            "Open an advisory Director session (v0, ADVISORY ONLY -- never "
            "authorizes spend, promotion, or change). Requires an explicit "
            "project_id; workflow_kind is closed "
            f"({', '.join(DIRECTOR_WORKFLOW_KINDS)}); run_ids attaches at "
            "most one run at create time. No free-text field is accepted. "
            "Backend auth required."
        )
    )
    async def director_start(
        project_id: str,
        workflow_kind: str = "optimization_run_advisory",
        run_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        return await director_start_tool(project_id, workflow_kind, run_ids)

    @server.tool(
        description=(
            "Advance an advisory Director session by one turn (v0, ADVISORY "
            "ONLY). Requires session_id and session_revision (from the last "
            "state/turn read). intent is closed "
            f"({', '.join(DIRECTOR_INTENTS)}); the optional report block "
            "closes the instruction loop with {instruction_id, status "
            f"({', '.join(DIRECTOR_REPORT_STATUSES)}), run_id?}}. The "
            "optional client_report block reports validity checks as "
            "{validity_checks: [{check (scorer_discrimination | "
            "split_integrity), status (passed|failed|missing), "
            "confidence_label?}]} (at most 20) -- a failed/missing check "
            "deterministically blocks run_optimization/promote_winner before "
            "any model call. No free-text field is accepted anywhere on "
            "this call -- a 409 stale_revision is returned as a structured, "
            "recoverable result carrying the current revision to re-read "
            "state with. Backend auth required."
        )
    )
    async def director_turn(
        session_id: str,
        session_revision: int,
        intent: str = "ask_next_step",
        report: dict[str, Any] | None = None,
        client_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await director_turn_tool(
            session_id, session_revision, intent, report, client_report
        )

    @server.tool(
        description=(
            "Read the current state of an advisory Director session (v0, "
            "ADVISORY ONLY). Pure read: never advances revision, never calls "
            "the model. Requires session_id. Backend auth required."
        )
    )
    async def director_state(session_id: str) -> dict[str, Any]:
        return await director_state_tool(session_id)

    @server.tool(
        description=(
            "Ask whether Traigent has a question for the human about an agent "
            "(closed host-prompt decision). Requires agent_id and a project "
            "(project_id or TRAIGENT_PROJECT_ID; it is in the route path); "
            "adds a project-qualified agent_url. Returns {decision: null} when nothing "
            "applies, or the OPEN decision with its fixed prompt (question and "
            "options). Show that question and exactly those options to the "
            "human with the host's own question UI, then post their choice "
            "with agent_decision_answer. Never answer for the human. Backend "
            "auth required."
        )
    )
    async def agent_decision_ensure(
        agent_id: str, project_id: str | None = None
    ) -> dict[str, Any]:
        return await agent_decision_ensure_tool(agent_id, project_id)

    @server.tool(
        description=(
            "Read the latest host-prompt decision for an agent in any status "
            "(read-only). Requires agent_id and a project (project_id or "
            "TRAIGENT_PROJECT_ID). After a "
            "YES, execution_ref and next_action say what to do next: "
            "RUN_PREFLIGHT means run the dry run and cost estimate and get "
            "explicit paid-run approval. Backend auth required."
        )
    )
    async def agent_decision_latest(
        agent_id: str, project_id: str | None = None
    ) -> dict[str, Any]:
        return await agent_decision_latest_tool(agent_id, project_id)

    @server.tool(
        description=(
            "Post the human's closed answer to a host-prompt decision of an "
            "agent (requires agent_id and a project: project_id or "
            "TRAIGENT_PROJECT_ID). Send "
            f"exactly the option the human chose ({', '.join(AGENT_DECISION_ANSWERS)}); "
            "never choose for the human. YES means prepare/preflight the "
            "baseline evaluation -- it never authorises spend. Echo "
            "options_version, policy_version and basis_digest from the "
            "decision. retry_nonce is generated and returned when omitted; "
            "reuse it only to retry the same attempt. On RATE_LIMITED, an "
            "HTTP 503 or a network failure, wait retry_after_seconds (when "
            "given) and retry with the returned retry_nonce; never change "
            "the answer on a retry. No free text is accepted. Backend auth "
            "required."
        )
    )
    async def agent_decision_answer(
        agent_id: str,
        decision_id: str,
        answer: str,
        options_version: str,
        policy_version: str,
        basis_digest: str,
        retry_nonce: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        return await agent_decision_answer_tool(
            agent_id,
            decision_id,
            answer,
            options_version,
            policy_version,
            basis_digest,
            retry_nonce,
            project_id,
        )

    _quiet_http_loggers()
    return server


_HTTP_LOGGERS = ("httpx", "httpcore")


def _quiet_http_loggers() -> None:
    """Keep HTTP client loggers at WARNING or above.

    ``httpx`` logs every request URL at INFO, and request URLs here carry agent and decision
    ids. This holds regardless of the root logger level or ``TRAIGENT_LOG_LEVEL``.
    """
    for name in _HTTP_LOGGERS:
        logger = logging.getLogger(name)
        if logger.getEffectiveLevel() < logging.WARNING:
            logger.setLevel(logging.WARNING)


def run_stdio_server() -> None:
    """Run the Traigent analytics MCP server over stdio."""
    server = create_server()
    _quiet_http_loggers()  # after the MCP runtime has configured logging
    server.run("stdio")


def main() -> None:
    """Console entry point for ``traigent-analytics-mcp``."""
    try:
        run_stdio_server()
    except RuntimeError as exc:
        # Surface the optional-dependency hint cleanly rather than a traceback.
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":  # pragma: no cover - module CLI shim
    main()
