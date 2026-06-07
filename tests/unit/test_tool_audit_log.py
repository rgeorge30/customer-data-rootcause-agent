"""
tests/unit/test_tool_audit_log.py

Unit tests for infra/write_tool_audit.py.

Uses moto to emulate DynamoDB.  Tests verify that write_tool_start and
write_tool_result write the expected attributes and that DDB errors are
silently swallowed.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import boto3
import pytest
from moto import mock_aws

from infra.write_tool_audit import write_tool_result, write_tool_start


# ── Fixtures ───────────────────────────────────────────────────────────────────

TABLE = "cdrca_tool_audit_log"
REGION = "us-east-1"


@pytest.fixture()
def moto_audit():
    """Create the tool audit log DynamoDB table inside a moto context."""
    with mock_aws():
        boto3.client("dynamodb", region_name=REGION).create_table(
            TableName=TABLE,
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[
                {"AttributeName": "thread_id", "KeyType": "HASH"},
                {"AttributeName": "tool_call_id", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "thread_id", "AttributeType": "S"},
                {"AttributeName": "tool_call_id", "AttributeType": "S"},
            ],
        )
        yield


def _config(table: str = TABLE) -> MagicMock:
    cfg = MagicMock()
    cfg.AGENT_AUDIT_TABLE = table
    cfg.AGENT_AWS_REGION = REGION
    cfg.AGENT_PROMPT_VERSION = "test-v1"
    return cfg


def _get_item(thread_id: str, tool_call_id: str) -> dict | None:
    resp = boto3.client("dynamodb", region_name=REGION).get_item(
        TableName=TABLE,
        Key={
            "thread_id": {"S": thread_id},
            "tool_call_id": {"S": tool_call_id},
        },
    )
    return resp.get("Item")


# ── write_tool_start tests ────────────────────────────────────────────────────

@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_tool_start_creates_running_record(moto_audit):
    """write_tool_start must create a DDB item with status=RUNNING."""
    await write_tool_start(
        thread_id="tid-001",
        tool_call_id="tc-001",
        tool_name="query_dynamodb",
        parameters={"table_name": "pipeline_job_metadata"},
        config=_config(),
    )
    item = _get_item("tid-001", "tc-001")
    assert item is not None
    assert item["status"]["S"] == "RUNNING"
    assert item["tool_name"]["S"] == "query_dynamodb"
    assert item["prompt_version"]["S"] == "test-v1"
    assert "started_at" in item
    assert "parameters_json" in item


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_tool_start_empty_thread_id_is_noop(moto_audit):
    """write_tool_start with thread_id='' must not write anything."""
    await write_tool_start(
        thread_id="",
        tool_call_id="tc-skip",
        tool_name="query_athena",
        parameters={},
        config=_config(),
    )
    assert boto3.client("dynamodb", region_name=REGION).scan(TableName=TABLE)["Count"] == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_tool_start_swallows_ddb_error():
    """write_tool_start must not raise when DDB is unavailable."""
    with mock_aws():
        # Table does not exist in this context — error must be swallowed.
        await write_tool_start(
            thread_id="tid-err",
            tool_call_id="tc-err",
            tool_name="query_cloudwatch",
            parameters={},
            config=_config(table="nonexistent-table"),
        )


# ── write_tool_result tests ───────────────────────────────────────────────────

@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_tool_result_updates_to_success(moto_audit):
    """write_tool_result must update an existing item to SUCCESS."""
    # First create the RUNNING record
    await write_tool_start(
        thread_id="tid-002",
        tool_call_id="tc-002",
        tool_name="query_glue_catalog_history",
        parameters={"database_name": "ad_data"},
        config=_config(),
    )
    # Then write the SUCCESS result
    await write_tool_result(
        thread_id="tid-002",
        tool_call_id="tc-002",
        status="SUCCESS",
        rows_returned=42,
        duration_ms=350,
        error_msg=None,
        config=_config(),
    )
    item = _get_item("tid-002", "tc-002")
    assert item["status"]["S"] == "SUCCESS"
    assert int(item["rows_returned"]["N"]) == 42
    assert int(item["duration_ms"]["N"]) == 350
    assert "completed_at" in item


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_tool_result_stores_failure_error(moto_audit):
    """write_tool_result with status=FAILURE must store a truncated error_msg."""
    await write_tool_start(
        thread_id="tid-003",
        tool_call_id="tc-003",
        tool_name="query_athena",
        parameters={},
        config=_config(),
    )
    long_error = "AccessDenied: " + "X" * 2000
    await write_tool_result(
        thread_id="tid-003",
        tool_call_id="tc-003",
        status="FAILURE",
        rows_returned=0,
        duration_ms=120,
        error_msg=long_error,
        config=_config(),
    )
    item = _get_item("tid-003", "tc-003")
    assert item["status"]["S"] == "FAILURE"
    assert len(item["error_msg"]["S"]) <= 1000  # truncated at 1000 chars


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_tool_result_empty_thread_id_is_noop(moto_audit):
    """write_tool_result with thread_id='' must not write anything."""
    await write_tool_result(
        thread_id="",
        tool_call_id="tc-noop",
        status="SUCCESS",
        rows_returned=5,
        duration_ms=200,
        error_msg=None,
        config=_config(),
    )
    assert boto3.client("dynamodb", region_name=REGION).scan(TableName=TABLE)["Count"] == 0
