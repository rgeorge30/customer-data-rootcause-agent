"""
infra/write_investigation_index.py

Best-effort async writers for the cdrca_investigation_index DynamoDB table.

Each investigation thread gets one row in this table.  Writes are
fire-and-forget (errors are logged as warnings, not re-raised) so they
never block or fail the core agent pipeline.

Table key: thread_id (PK, S)  — no sort key
Status lifecycle per row:
  RUNNING  → written by intent_parser immediately after ticket is parsed
  COMPLETED / FAILED  → written by report_writer when the graph terminates

Phase 3 — Step 2 (TechSpec §7.4.3).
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
    """Return a new DynamoDB client for the given region."""
    return boto3.client("dynamodb", region_name=region)


# ── Internal sync helpers (wrapped by asyncio.to_thread) ─────────────────────

def _sync_write_running(
    table: str,
    region: str,
    thread_id: str,
    ticket_id: str,
    ticket_path: str,
    category: str,
    severity: str,
    prompt_version: str,
    started_at: str,
) -> None:
    _ddb(region).put_item(
        TableName=table,
        Item={
            "thread_id": {"S": thread_id},
            "ticket_id": {"S": ticket_id},
            "ticket_path": {"S": ticket_path},
            "status": {"S": "RUNNING"},
            "category": {"S": category},
            "severity": {"S": severity},
            "prompt_version": {"S": prompt_version},
            "started_at": {"S": started_at},
        },
    )


def _sync_write_terminal(
    table: str,
    region: str,
    thread_id: str,
    status: str,
    output_path: Optional[str],
    confidence: Optional[float],
    completed_at: str,
    error_summary: Optional[str],
) -> None:
    update_expr_parts = [
        "#st = :status",
        "completed_at = :completed_at",
    ]
    expr_values: dict = {
        ":status": {"S": status},
        ":completed_at": {"S": completed_at},
    }
    expr_names = {"#st": "status"}   # 'status' is a reserved word in DDB

    if output_path is not None:
        update_expr_parts.append("output_path = :output_path")
        expr_values[":output_path"] = {"S": output_path}
    if confidence is not None:
        update_expr_parts.append("confidence = :confidence")
        expr_values[":confidence"] = {"N": str(round(confidence, 4))}
    if error_summary is not None:
        update_expr_parts.append("error_summary = :error_summary")
        expr_values[":error_summary"] = {"S": error_summary}

    _ddb(region).update_item(
        TableName=table,
        Key={"thread_id": {"S": thread_id}},
        UpdateExpression="SET " + ", ".join(update_expr_parts),
        ExpressionAttributeValues=expr_values,
        ExpressionAttributeNames=expr_names,
    )


# ── Public async API ──────────────────────────────────────────────────────────

async def write_investigation_running(
    thread_id: str,
    ticket_id: str,
    ticket_path: str,
    category: str,
    severity: str,
    config,
) -> None:
    """
    Write RUNNING status to cdrca_investigation_index.

    Call from intent_parser immediately after the ProblemStatement is built.
    Silently swallows DDB errors — the investigation always continues.

    Args:
        thread_id:    LangGraph thread ID for this investigation.
        ticket_id:    Extracted ticket ID (e.g. "TKT-2024-001").
        ticket_path:  Original .docx path.
        category:     Ticket category (e.g. "PIPELINE_FAILURE").
        severity:     Ticket severity (e.g. "HIGH").
        config:       AgentConfig, used for table name, region, prompt version.
    """
    if not thread_id:
        return  # skip writes in test mode (thread_id = "")

    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        await asyncio.to_thread(
            _sync_write_running,
            config.AGENT_INVESTIGATION_TABLE,
            config.AGENT_AWS_REGION,
            thread_id,
            ticket_id or "UNKNOWN",
            ticket_path,
            category,
            severity,
            config.AGENT_PROMPT_VERSION,
            now_iso,
        )
        log.info(
            "investigation_index_running",
            thread_id=thread_id,
            ticket_id=ticket_id,
        )
    except Exception as exc:
        log.warning(
            "investigation_index_write_failed",
            thread_id=thread_id,
            status="RUNNING",
            error=str(exc),
        )


async def write_investigation_completed(
    thread_id: str,
    status: str,
    output_path: Optional[str],
    confidence: Optional[float],
    error_summary: Optional[str],
    config,
) -> None:
    """
    Write a terminal status (COMPLETED or FAILED) to cdrca_investigation_index.

    Call from report_writer after the output file is written (or on failure).
    Silently swallows DDB errors — the investigation output is unaffected.

    Args:
        thread_id:     LangGraph thread ID.
        status:        "COMPLETED" or "FAILED".
        output_path:   Path to the output .docx, or None if generation failed.
        confidence:    Final confidence value, or None.
        error_summary: Brief error description for FAILED status, or None.
        config:        AgentConfig.
    """
    if not thread_id:
        return

    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        await asyncio.to_thread(
            _sync_write_terminal,
            config.AGENT_INVESTIGATION_TABLE,
            config.AGENT_AWS_REGION,
            thread_id,
            status,
            output_path,
            confidence,
            now_iso,
            error_summary,
        )
        log.info(
            "investigation_index_terminal",
            thread_id=thread_id,
            status=status,
            confidence=confidence,
        )
    except Exception as exc:
        log.warning(
            "investigation_index_write_failed",
            thread_id=thread_id,
            status=status,
            error=str(exc),
        )
