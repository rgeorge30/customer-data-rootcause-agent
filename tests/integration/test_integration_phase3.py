"""
tests/integration/test_integration_phase3.py

Integration tests for Phase 3 — Integration & Hardening.

These tests run against real AWS services (DynamoDB) and a real Anthropic
API key.  They are skipped unless INTEGRATION_TESTS=true is set.

Pre-requisites:
  - AWS credentials with write access to the integration test tables
  - ANTHROPIC_API_KEY set in the environment
  - The integration tables must exist (created by conftest.py fixtures)

Run with:
    export INTEGRATION_TESTS=true
    .venv/Scripts/python -m pytest tests/integration/ -v -m integration
"""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import boto3
import pytest

from infra.write_investigation_index import (
    write_investigation_completed,
    write_investigation_running,
)
from infra.write_tool_audit import write_tool_result, write_tool_start
from graph.checkpoint import AsyncDynamoDBSaver


# ── Investigation Index integration tests ─────────────────────────────────────

@pytest.mark.integration
@pytest.mark.asyncio
async def test_integ_investigation_running_write_and_read(
    ddb_client, investigation_table, aws_region
):
    """write_investigation_running must create a readable DDB item in real AWS."""
    thread_id = f"integ-{uuid.uuid4().hex[:8]}"
    cfg = MagicMock()
    cfg.AGENT_INVESTIGATION_TABLE = investigation_table
    cfg.AGENT_AWS_REGION = aws_region
    cfg.AGENT_PROMPT_VERSION = "integ-v1"

    await write_investigation_running(
        thread_id=thread_id,
        ticket_id="INTEG-TKT-001",
        ticket_path="/tmp/integ_ticket.docx",
        category="PIPELINE_FAILURE",
        severity="HIGH",
        config=cfg,
    )

    resp = ddb_client.get_item(
        TableName=investigation_table,
        Key={"thread_id": {"S": thread_id}},
    )
    item = resp.get("Item")
    assert item is not None, "Item was not written to DynamoDB"
    assert item["status"]["S"] == "RUNNING"
    assert item["ticket_id"]["S"] == "INTEG-TKT-001"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_integ_investigation_completed_write(
    ddb_client, investigation_table, aws_region
):
    """write_investigation_completed must update an existing RUNNING item to COMPLETED."""
    thread_id = f"integ-{uuid.uuid4().hex[:8]}"
    cfg = MagicMock()
    cfg.AGENT_INVESTIGATION_TABLE = investigation_table
    cfg.AGENT_AWS_REGION = aws_region
    cfg.AGENT_PROMPT_VERSION = "integ-v1"

    await write_investigation_running(
        thread_id=thread_id,
        ticket_id="INTEG-TKT-002",
        ticket_path="/tmp/t.docx",
        category="SCHEMA_DRIFT",
        severity="MEDIUM",
        config=cfg,
    )
    await write_investigation_completed(
        thread_id=thread_id,
        status="COMPLETED",
        output_path="/tmp/integ_report.docx",
        confidence=0.91,
        error_summary=None,
        config=cfg,
    )

    resp = ddb_client.get_item(
        TableName=investigation_table,
        Key={"thread_id": {"S": thread_id}},
    )
    item = resp.get("Item")
    assert item is not None
    assert item["status"]["S"] == "COMPLETED"
    assert float(item["confidence"]["N"]) == pytest.approx(0.91, abs=1e-3)


# ── Tool Audit Log integration tests ─────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.asyncio
async def test_integ_tool_audit_start_and_result(ddb_client, audit_table, aws_region):
    """write_tool_start then write_tool_result must produce a SUCCESS record in real AWS."""
    thread_id = f"integ-{uuid.uuid4().hex[:8]}"
    tool_call_id = f"tc-integ-{uuid.uuid4().hex[:8]}"
    cfg = MagicMock()
    cfg.AGENT_AUDIT_TABLE = audit_table
    cfg.AGENT_AWS_REGION = aws_region
    cfg.AGENT_PROMPT_VERSION = "integ-v1"

    await write_tool_start(
        thread_id=thread_id,
        tool_call_id=tool_call_id,
        tool_name="query_dynamodb",
        parameters={"table_name": "pipeline_job_metadata"},
        config=cfg,
    )
    await write_tool_result(
        thread_id=thread_id,
        tool_call_id=tool_call_id,
        status="SUCCESS",
        rows_returned=15,
        duration_ms=420,
        error_msg=None,
        config=cfg,
    )

    resp = ddb_client.get_item(
        TableName=audit_table,
        Key={
            "thread_id": {"S": thread_id},
            "tool_call_id": {"S": tool_call_id},
        },
    )
    item = resp.get("Item")
    assert item is not None
    assert item["status"]["S"] == "SUCCESS"
    assert int(item["rows_returned"]["N"]) == 15
    assert int(item["duration_ms"]["N"]) == 420


# ── DynamoDB Checkpoint integration tests ─────────────────────────────────────

@pytest.mark.integration
@pytest.mark.asyncio
async def test_integ_checkpoint_put_and_get(checkpoint_table, aws_region):
    """AsyncDynamoDBSaver.aput then aget_tuple must roundtrip through real DynamoDB."""
    saver = AsyncDynamoDBSaver(checkpoint_table, aws_region)
    thread_id = f"integ-cp-{uuid.uuid4().hex[:8]}"
    ckpt = {
        "id": "integ-ckpt-001",
        "v": 1,
        "ts": "2024-01-15T00:00:00Z",
        "channel_values": {"step": 3},
        "channel_versions": {},
        "versions_seen": {},
    }
    meta = {"step": 3, "parents": {}, "source": "loop", "writes": {}}
    cfg = {"configurable": {"thread_id": thread_id}}

    await saver.aput(cfg, ckpt, meta, {})
    result = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})

    assert result is not None
    assert result.checkpoint["id"] == "integ-ckpt-001"
    assert result.checkpoint["channel_values"]["step"] == 3


@pytest.mark.integration
@pytest.mark.asyncio
async def test_integ_checkpoint_resume_returns_latest(checkpoint_table, aws_region):
    """aget_tuple for a thread with multiple checkpoints must return the latest one."""
    saver = AsyncDynamoDBSaver(checkpoint_table, aws_region)
    thread_id = f"integ-cp-{uuid.uuid4().hex[:8]}"
    cfg = {"configurable": {"thread_id": thread_id}}

    for i in range(3):
        ckpt = {
            "id": f"ckpt-{i:03d}",
            "v": 1,
            "ts": f"2024-01-15T0{i}:00:00Z",
            "channel_values": {"step": i},
            "channel_versions": {},
            "versions_seen": {},
        }
        await saver.aput(cfg, ckpt, {"step": i, "parents": {}, "source": "loop", "writes": {}}, {})

    result = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})
    assert result is not None
    # Must be the latest checkpoint (step=2), not the first (step=0)
    assert result.checkpoint["channel_values"]["step"] == 2
