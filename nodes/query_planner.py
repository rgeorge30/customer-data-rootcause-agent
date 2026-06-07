"""
nodes/query_planner.py

Query Planner node — produces a QueryPlan from the current ProblemStatement.

Two code paths:
  A. NORMAL   — calls Claude claude-haiku-4-5 to select tools based on category/symptoms.
  B. UNKNOWN  — deterministic broad-sweep plan (5 tools, one per category) without
                an LLM call.  Spec §3.3.1.

On follow-up iterations (iteration > 1), the user message includes
synthesis_result.follow_up_hypothesis as an additional context signal.

The node increments `iteration` each time it runs.
"""

from __future__ import annotations

import uuid

import structlog

from graph.state import InvestigationState
from nodes.base import call_llm_with_retry, extract_json, make_error_record
from prompts.query_planner import QUERY_PLANNER_SYSTEM
from schemas.query_plan import QueryPlan, ToolCallSpec
from utils.audit_logger import set_context
from utils.config import get_config

log = structlog.get_logger(__name__)

_NODE = "query_planner"


async def query_planner(state: InvestigationState) -> dict:
    """
    LangGraph node: ProblemStatement (+ optional follow-up) → QueryPlan.

    Increments state['iteration'] before returning so the router can compare
    against AGENT_MAX_ITERATIONS after this node completes.
    """
    set_context(node=_NODE)
    config = get_config()
    new_iteration = state["iteration"] + 1
    ps = state.get("problem_statement")

    if ps is None:
        err = make_error_record(_NODE, ValueError("No ProblemStatement in state"), recoverable=False)
        return {"iteration": new_iteration, "errors": [err]}

    # ── UNKNOWN category → deterministic broad-sweep ──────────────────────────
    if ps.category == "UNKNOWN":
        plan = _broad_sweep_plan(new_iteration, config)
        log.info("query_planner_broad_sweep", iteration=new_iteration)
        return {"iteration": new_iteration, "query_plan": plan}

    # ── Normal path: call LLM ─────────────────────────────────────────────────
    user_msg = _build_user_message(ps, state)
    try:
        raw_text, model_record = await call_llm_with_retry(
            model=config.AGENT_PLANNER_MODEL,
            node=_NODE,
            system=QUERY_PLANNER_SYSTEM,
            user_message=user_msg,
            max_tokens=1024,
        )
    except Exception as exc:
        err = make_error_record(_NODE, exc, recoverable=False)
        log.error("query_planner_llm_failed", error=str(exc))
        return {"iteration": new_iteration, "errors": [err], "model_calls": []}

    try:
        data = extract_json(raw_text)
        plan = _build_query_plan(data, new_iteration, config)
    except Exception as exc:
        err = make_error_record(_NODE, exc, recoverable=False)
        log.error("query_planner_parse_failed", error=str(exc))
        return {"iteration": new_iteration, "errors": [err], "model_calls": [model_record]}

    log.info(
        "query_planner_complete",
        iteration=new_iteration,
        tool_count=len(plan.tool_calls),
    )
    return {
        "iteration": new_iteration,
        "query_plan": plan,
        "model_calls": [model_record],
    }


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_user_message(ps, state: InvestigationState) -> str:
    """Compose the user message, appending follow-up hypothesis on iteration > 1."""
    lines = [
        f"Category: {ps.category}",
        f"Severity: {ps.severity}",
        f"Ticket excerpt: {ps.raw_ticket_excerpt[:400]}",
    ]
    if ps.affected_datasets:
        ds = ps.affected_datasets[0]
        if ds.glue_table:
            lines.append(f"Primary table: {ds.glue_table}")
        if ds.s3_prefix:
            lines.append(f"S3 prefix: {ds.s3_prefix}")
        if ds.dynamodb_table:
            lines.append(f"DynamoDB table: {ds.dynamodb_table}")

    synthesis = state.get("synthesis_result")
    if synthesis and synthesis.follow_up_hypothesis:
        lines.append(f"\nFollow-up hypothesis (iteration {state['iteration']}):")
        lines.append(synthesis.follow_up_hypothesis)

    return "\n".join(lines)


def _build_query_plan(data: dict, iteration: int, config) -> QueryPlan:
    tool_calls = [
        ToolCallSpec(
            tool_call_id=tc.get("tool_call_id") or f"tc-{uuid.uuid4().hex[:8]}",
            tool_name=tc["tool_name"],
            parameters=tc.get("parameters") or {},
            expected_signal=tc.get("expected_signal", ""),
            priority=int(tc.get("priority", 1)),
        )
        for tc in (data.get("tool_calls") or [])
    ]
    return QueryPlan(
        iteration=iteration,
        tool_calls=tool_calls,
        rationale=data.get("rationale", ""),
        query_planner_model=config.AGENT_PLANNER_MODEL,
        query_planner_prompt_version=config.AGENT_PROMPT_VERSION,
    )


def _broad_sweep_plan(iteration: int, config) -> QueryPlan:
    """
    Spec §3.3.1 — deterministic 5-tool broad-sweep for UNKNOWN category.
    One tool per anomaly category; no LLM call required.
    """
    database = config.AGENT_ATHENA_DATABASE
    tool_calls = [
        ToolCallSpec(
            tool_call_id="bs-001",
            tool_name="query_glue_catalog_history",
            parameters={"database_name": database, "table_name": "ad_impressions", "max_versions": 10},
            expected_signal="Schema changes in recent versions (SCHEMA_DRIFT probe)",
            priority=1,
        ),
        ToolCallSpec(
            tool_call_id="bs-002",
            tool_name="query_athena",
            parameters={
                "sql": "SELECT COUNT(*) AS row_count, MAX(event_time) AS latest_event FROM ad_impressions",
                "iceberg_mode": False,
                "database": database,
            },
            expected_signal="Row count and freshness (DATA_FRESHNESS / DATA_QUALITY probe)",
            priority=2,
        ),
        ToolCallSpec(
            tool_call_id="bs-003",
            tool_name="query_s3_partitions",
            parameters={"bucket": "acme-datalake-prod", "prefix": "impressions/", "max_partitions": 50},
            expected_signal="Missing or sparse partitions (VOLUME_ANOMALY probe)",
            priority=3,
        ),
        ToolCallSpec(
            tool_call_id="bs-004",
            tool_name="query_dynamodb",
            parameters={
                "table_name": "pipeline_job_metadata",
                "pk_name": "job_name",
                "pk_value": "ad_impressions_ingest",
                "limit": 10,
            },
            expected_signal="Recent job run status (PIPELINE_FAILURE probe)",
            priority=4,
        ),
        ToolCallSpec(
            tool_call_id="bs-005",
            tool_name="query_cloudwatch",
            parameters={
                "log_group_name": "/aws/glue/ad-pipeline",
                "filter_pattern": "ERROR",
            },
            expected_signal="Error log events (PIPELINE_FAILURE / general probe)",
            priority=5,
        ),
    ]
    return QueryPlan(
        iteration=iteration,
        tool_calls=tool_calls,
        rationale=(
            "UNKNOWN category — broad-sweep fallback: one tool call per anomaly "
            "category to identify which area is affected."
        ),
        query_planner_model="deterministic",
        query_planner_prompt_version=config.AGENT_PROMPT_VERSION,
    )
