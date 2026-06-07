"""
infra/write_tool_audit.py

Best-effort async writers for the cdrca_tool_audit_log DynamoDB table.

Writes occur before and after each tool call in tool_executor.py:
  - write_tool_start  → called before the tool coroutine is awaited
  - write_tool_result → called once the tool returns (SUCCESS or FAILURE)

All writes are best-effort: boto3 errors are logged as warnings and
never re-raised, so the audit trail is allowed to lag without affecting
the investigation's correctness.

Phase 3 — Step 3 (TechSpec §7.4.3).
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Optional

import boto3
import structlog

log = structlog.get_logger(__name__)


def _ddb(region: str):
    return boto3.client("dynamodb", region_name=region)


# ── Internal sync helpers ─────────────────────────────────────────────────────

def _sync_write_start(
    table: str,
    region: str,
    thread_id: str,
    tool_call_id: str,
    tool_name: str,
    parameters_json: str,
    started_at: str,
    prompt_version: str,
) -> None:
    _ddb(region).put_item(
        TableName=table,
        Item={
            "thread_id": {"S": thread_id},
            "tool_call_id": {"S": tool_call_id},
            "tool_name": {"S": tool_name},
            "parameters_json": {"S": parameters_json},
            "status": {"S": "RUNNING"},
            "started_at": {"S": started_at},
            "prompt_version": {"S": prompt_version},
        },
    )


def _sync_write_result(
    table: str,
    region: str,
    thread_id: str,
    tool_call_id: str,
    status: str,
    rows_returned: int,
    duration_ms: int,
    completed_at: str,
    error_msg: Optional[str],
) -> None:
    update_expr_parts = [
        "#st = :status",
        "rows_returned = :rows",
        "duration_ms = :duration",
        "completed_at = :completed_at",
    ]
    expr_values: dict = {
        ":status": {"S": status},
        ":rows": {"N": str(rows_returned)},
        ":duration": {"N": str(duration_ms)},
        ":completed_at": {"S": completed_at},
    }
    expr_names = {"#st": "status"}

    if error_msg:
        update_expr_parts.append("error_msg = :error_msg")
        expr_values[":error_msg"] = {"S": error_msg[:1000]}  # truncate long errors

    _ddb(region).update_item(
        TableName=table,
        Key={
            "thread_id": {"S": thread_id},
            "tool_call_id": {"S": tool_call_id},
        },
        UpdateExpression="SET " + ", ".join(update_expr_parts),
        ExpressionAttributeValues=expr_values,
        ExpressionAttributeNames=expr_names,
    )


# ── Public async API ──────────────────────────────────────────────────────────

async def write_tool_start(
    thread_id: str,
    tool_call_id: str,
    tool_name: str,
    parameters: dict,
    config,
) -> None:
    """
    Write a RUNNING audit record for a tool call before it executes.

    Args:
        thread_id:    LangGraph thread ID.
        tool_call_id: Unique tool call identifier (from QueryPlan).
        tool_name:    Logical name of the tool (e.g. "query_dynamodb").
        parameters:   Tool parameters dict as passed to the tool function.
        config:       AgentConfig.
    """
    if not thread_id:
        return

    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        params_json = json.dumps(parameters, default=str)[:2000]
        await asyncio.to_thread(
            _sync_write_start,
            config.AGENT_AUDIT_TABLE,
            config.AGENT_AWS_REGION,
            thread_id,
            tool_call_id,
            tool_name,
            params_json,
            now_iso,
            config.AGENT_PROMPT_VERSION,
        )
        log.debug(
            "tool_audit_start",
            thread_id=thread_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
        )
    except Exception as exc:
        log.warning(
            "tool_audit_write_failed",
            thread_id=thread_id,
            tool_call_id=tool_call_id,
            audit_phase="start",
            error=str(exc),
        )


async def write_tool_result(
    thread_id: str,
    tool_call_id: str,
    status: str,
    rows_returned: int,
    duration_ms: int,
    error_msg: Optional[str],
    config,
) -> None:
    """
    Update the audit record for a tool call after it completes.

    Args:
        thread_id:    LangGraph thread ID.
        tool_call_id: Same ID used in write_tool_start.
        status:       "SUCCESS", "FAILURE", or "TIMEOUT".
        rows_returned: Number of rows returned (0 on failure).
        duration_ms:  Wall-clock duration of the tool call in milliseconds.
        error_msg:    Error message on failure, None on success.
        config:       AgentConfig.
    """
    if not thread_id:
        return

    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        await asyncio.to_thread(
            _sync_write_result,
            config.AGENT_AUDIT_TABLE,
            config.AGENT_AWS_REGION,
            thread_id,
            tool_call_id,
            status,
            rows_returned,
            duration_ms,
            now_iso,
            error_msg,
        )
        log.debug(
            "tool_audit_result",
            thread_id=thread_id,
            tool_call_id=tool_call_id,
            status=status,
            rows_returned=rows_returned,
            duration_ms=duration_ms,
        )
    except Exception as exc:
        log.warning(
            "tool_audit_write_failed",
            thread_id=thread_id,
            tool_call_id=tool_call_id,
            audit_phase="result",
            error=str(exc),
        )
