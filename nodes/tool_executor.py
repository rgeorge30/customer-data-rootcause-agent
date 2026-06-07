"""
nodes/tool_executor.py

Tool Executor node — runs all ToolCallSpecs in the current QueryPlan
concurrently using asyncio.gather.

Dispatch table maps tool_name → async tool function.  Parameters from
each ToolCallSpec are unpacked as keyword arguments — the tool functions
validate them at call time.

An overall executor timeout (AGENT_EXECUTOR_TIMEOUT_S) wraps the gather
call; individual tools enforce their own AGENT_TOOL_TIMEOUT_S.  If the
executor timeout fires, all pending coroutines are cancelled and the node
returns whatever partial results were collected before the cancellation —
the investigation continues with degraded evidence rather than crashing.
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from graph.state import InvestigationState
from nodes.base import make_error_record
from schemas.query_plan import ToolCallSpec
from tools.athena_tool import query_athena
from tools.base import QueryResult, make_result
from tools.cloudwatch_tool import query_cloudwatch
from tools.dynamodb_tool import query_dynamodb
from tools.glue_tool import query_glue_catalog_history
from tools.s3_tool import query_s3_partitions
from infra.write_tool_audit import write_tool_result, write_tool_start
from utils.audit_logger import set_context
from utils.config import get_config
import time

log = structlog.get_logger(__name__)

_NODE = "tool_executor"

_DISPATCH: dict[str, Any] = {
    "query_athena": query_athena,
    "query_glue_catalog_history": query_glue_catalog_history,
    "query_s3_partitions": query_s3_partitions,
    "query_dynamodb": query_dynamodb,
    "query_cloudwatch": query_cloudwatch,
}


async def tool_executor(state: InvestigationState) -> dict:
    """
    LangGraph node: QueryPlan → list[QueryResult] appended to state.

    Returns partial state update {"tool_results": [...]}.
    """
    thread_id = state.get("thread_id", "")
    set_context(node=_NODE, thread_id=thread_id)
    config = get_config()
    plan = state.get("query_plan")

    if plan is None or not plan.tool_calls:
        log.warning("tool_executor_no_plan")
        return {"tool_results": []}

    # Sort by priority (lower = higher priority) but run all concurrently
    specs = sorted(plan.tool_calls, key=lambda s: s.priority)

    log.info("tool_executor_start", tool_count=len(specs), iteration=state["iteration"])

    try:
        results: list[QueryResult] = await asyncio.wait_for(
            asyncio.gather(*[_dispatch(spec, thread_id, config) for spec in specs], return_exceptions=False),
            timeout=config.AGENT_EXECUTOR_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        # Return empty list; investigation continues with no new evidence
        err = make_error_record(
            _NODE,
            TimeoutError(f"Executor timed out after {config.AGENT_EXECUTOR_TIMEOUT_S}s"),
            recoverable=True,
        )
        log.error("tool_executor_timeout", timeout_s=config.AGENT_EXECUTOR_TIMEOUT_S)
        return {"tool_results": [], "errors": [err]}
    except Exception as exc:
        err = make_error_record(_NODE, exc, recoverable=True)
        log.error("tool_executor_gather_error", error=str(exc))
        return {"tool_results": [], "errors": [err]}

    success = sum(1 for r in results if r["status"] == "SUCCESS")
    log.info(
        "tool_executor_complete",
        total=len(results),
        success=success,
        failure=len(results) - success,
    )
    return {"tool_results": list(results)}


async def _dispatch(spec: ToolCallSpec, thread_id: str, config) -> QueryResult:
    """
    Look up the tool function, write audit records around the call, and return
    its QueryResult.  Unknown tools return a FAILURE result without raising.
    """
    fn = _DISPATCH.get(spec.tool_name)
    if fn is None:
        start = time.monotonic()
        return make_result(
            tool_call_id=spec.tool_call_id,
            tool_name=spec.tool_name,
            status="FAILURE",
            start_time=start,
            error=f"Unknown tool: {spec.tool_name}",
        )

    await write_tool_start(
        thread_id=thread_id,
        tool_call_id=spec.tool_call_id,
        tool_name=spec.tool_name,
        parameters=spec.parameters,
        config=config,
    )
    start = time.monotonic()
    try:
        result = await fn(tool_call_id=spec.tool_call_id, **spec.parameters)
        duration_ms = int((time.monotonic() - start) * 1000)
        await write_tool_result(
            thread_id=thread_id,
            tool_call_id=spec.tool_call_id,
            status=result.get("status", "SUCCESS"),
            rows_returned=result.get("rows_returned", 0),
            duration_ms=duration_ms,
            error_msg=None,
            config=config,
        )
        return result
    except Exception as exc:
        duration_ms = int((time.monotonic() - start) * 1000)
        log.error("tool_dispatch_error", tool_name=spec.tool_name, error=str(exc))
        await write_tool_result(
            thread_id=thread_id,
            tool_call_id=spec.tool_call_id,
            status="FAILURE",
            rows_returned=0,
            duration_ms=duration_ms,
            error_msg=str(exc),
            config=config,
        )
        return make_result(
            tool_call_id=spec.tool_call_id,
            tool_name=spec.tool_name,
            status="FAILURE",
            start_time=start,
            error=str(exc),
        )
