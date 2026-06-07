"""
tests/unit/test_investigation_index.py

Unit tests for infra/write_investigation_index.py.

Uses moto to emulate DynamoDB without real AWS credentials.
All tests assert that DDB item contents are correct after write_investigation_running()
and write_investigation_completed() are called.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import boto3
import pytest
from moto import mock_aws

from infra.write_investigation_index import (
    write_investigation_completed,
    write_investigation_running,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────

TABLE = "cdrca_investigation_index"
REGION = "us-east-1"


@pytest.fixture()
def moto_index():
    """Create the investigation_index DynamoDB table inside a moto context."""
    with mock_aws():
        boto3.client("dynamodb", region_name=REGION).create_table(
            TableName=TABLE,
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[{"AttributeName": "thread_id", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "thread_id", "AttributeType": "S"}],
        )
        yield


def _config(table: str = TABLE, region: str = REGION) -> MagicMock:
    """Return a mock AgentConfig with the required table/region fields."""
    cfg = MagicMock()
    cfg.AGENT_INVESTIGATION_TABLE = table
    cfg.AGENT_AWS_REGION = region
    cfg.AGENT_PROMPT_VERSION = "test-v1"
    return cfg


def _get_item(thread_id: str) -> dict | None:
    client = boto3.client("dynamodb", region_name=REGION)
    resp = client.get_item(
        TableName=TABLE,
        Key={"thread_id": {"S": thread_id}},
    )
    return resp.get("Item")


# ── write_investigation_running tests ─────────────────────────────────────────

@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_running_creates_item(moto_index):
    """write_investigation_running must insert an item with status=RUNNING."""
    await write_investigation_running(
        thread_id="tid-001",
        ticket_id="TKT-100",
        ticket_path="/tmp/t.docx",
        category="PIPELINE_FAILURE",
        severity="HIGH",
        config=_config(),
    )
    item = _get_item("tid-001")
    assert item is not None
    assert item["status"]["S"] == "RUNNING"
    assert item["ticket_id"]["S"] == "TKT-100"
    assert item["category"]["S"] == "PIPELINE_FAILURE"
    assert item["severity"]["S"] == "HIGH"
    assert item["prompt_version"]["S"] == "test-v1"
    assert "started_at" in item


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_running_empty_thread_id_is_noop(moto_index):
    """write_investigation_running with thread_id='' must not write anything."""
    await write_investigation_running(
        thread_id="",
        ticket_id="TKT-SKIP",
        ticket_path="/tmp/skip.docx",
        category="UNKNOWN",
        severity="LOW",
        config=_config(),
    )
    # Nothing should be in the table
    client = boto3.client("dynamodb", region_name=REGION)
    resp = client.scan(TableName=TABLE)
    assert resp["Count"] == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_running_swallows_ddb_error():
    """write_investigation_running must not raise even if DDB is unavailable."""
    cfg = _config(table="nonexistent-table")
    # No moto context → real boto3 would fail; but we are not in moto so it raises
    # Under moto, non-existent table raises ResourceNotFoundException.
    # Without moto, EndpointResolutionError is raised.
    # Either way, the function must swallow it.
    with mock_aws():
        # Table doesn't exist inside this moto context → silently swallowed
        await write_investigation_running(
            thread_id="tid-err",
            ticket_id="TKT-ERR",
            ticket_path="/tmp/err.docx",
            category="UNKNOWN",
            severity="MEDIUM",
            config=cfg,
        )
        # No exception raised — test passes


# ── write_investigation_completed tests ───────────────────────────────────────

@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_completed_updates_item(moto_index):
    """write_investigation_completed must update status, output_path, confidence."""
    # First write RUNNING
    await write_investigation_running(
        thread_id="tid-002",
        ticket_id="TKT-200",
        ticket_path="/tmp/t.docx",
        category="PIPELINE_FAILURE",
        severity="HIGH",
        config=_config(),
    )
    # Then write COMPLETED
    await write_investigation_completed(
        thread_id="tid-002",
        status="COMPLETED",
        output_path="/tmp/report.docx",
        confidence=0.88,
        error_summary=None,
        config=_config(),
    )
    item = _get_item("tid-002")
    assert item["status"]["S"] == "COMPLETED"
    assert item["output_path"]["S"] == "/tmp/report.docx"
    assert float(item["confidence"]["N"]) == pytest.approx(0.88, abs=1e-4)
    assert "completed_at" in item


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_failed_sets_error_summary(moto_index):
    """FAILED status must store error_summary in the item."""
    await write_investigation_running(
        thread_id="tid-003",
        ticket_id="TKT-300",
        ticket_path="/tmp/t.docx",
        category="SCHEMA_DRIFT",
        severity="MEDIUM",
        config=_config(),
    )
    await write_investigation_completed(
        thread_id="tid-003",
        status="FAILED",
        output_path=None,
        confidence=None,
        error_summary="Docx parse error: ZIP bad file",
        config=_config(),
    )
    item = _get_item("tid-003")
    assert item["status"]["S"] == "FAILED"
    assert "error_summary" in item
    assert "Docx" in item["error_summary"]["S"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_completed_empty_thread_id_is_noop(moto_index):
    """write_investigation_completed with thread_id='' must not write anything."""
    await write_investigation_completed(
        thread_id="",
        status="COMPLETED",
        output_path="/tmp/r.docx",
        confidence=0.9,
        error_summary=None,
        config=_config(),
    )
    client = boto3.client("dynamodb", region_name=REGION)
    assert client.scan(TableName=TABLE)["Count"] == 0
