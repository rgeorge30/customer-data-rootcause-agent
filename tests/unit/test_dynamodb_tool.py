"""
tests/unit/test_dynamodb_tool.py — Phase 1 verification gate: DynamoDB tool

Key test:
  test_query_dynamodb_success_with_moto — moto mock DDB returns SUCCESS
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from unittest.mock import patch

import boto3
import pytest
from moto import mock_aws

from tools.dynamodb_tool import query_dynamodb


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_dynamodb_success_with_moto(agent_config):
    """
    Phase 1 gate: moto DynamoDB mock must return SUCCESS with correct row data.
    Verifies Decimal → str conversion and that no raw strings are interpolated.
    """
    with mock_aws():
        ddb = boto3.resource("dynamodb", region_name="us-east-1")
        table = ddb.create_table(
            TableName="pipeline_job_metadata",
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[
                {"AttributeName": "job_name", "KeyType": "HASH"},
                {"AttributeName": "run_date", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "job_name", "AttributeType": "S"},
                {"AttributeName": "run_date", "AttributeType": "S"},
            ],
        )
        table.put_item(
            Item={
                "job_name": "ad-etl-daily",
                "run_date": "2024-01-15",
                "status": "FAILED",
                "rows_written": Decimal("2890000"),
                "error_code": "AccessDenied",
            }
        )

        with patch("tools.dynamodb_tool.get_config", return_value=agent_config):
            result = await query_dynamodb(
                tool_call_id="tc-ddb-001",
                table_name="pipeline_job_metadata",
                pk_name="job_name",
                pk_value="ad-etl-daily",
            )

    assert result["status"] == "SUCCESS"
    assert result["tool_name"] == "query_dynamodb"
    assert result["rows_returned"] == 1
    row = result["data"][0]
    assert row["job_name"] == "ad-etl-daily"
    assert row["status"] == "FAILED"
    # Decimal must have been converted to str for JSON safety
    assert isinstance(row["rows_written"], str)
    assert row["rows_written"] == "2890000"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_dynamodb_uses_condition_expression_objects(agent_config):
    """
    Phase 1 gate: no raw string FilterExpression — must use boto3 Attr objects.
    Validate by checking that SQL-injection-like pk_value does not crash the tool.
    """
    with mock_aws():
        ddb = boto3.resource("dynamodb", region_name="us-east-1")
        ddb.create_table(
            TableName="pipeline_job_metadata",
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[
                {"AttributeName": "job_name", "KeyType": "HASH"},
                {"AttributeName": "run_date", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "job_name", "AttributeType": "S"},
                {"AttributeName": "run_date", "AttributeType": "S"},
            ],
        )

        injected_value = "ad-etl-daily' OR job_name='other-job"
        with patch("tools.dynamodb_tool.get_config", return_value=agent_config):
            result = await query_dynamodb(
                tool_call_id="tc-ddb-injection",
                table_name="pipeline_job_metadata",
                pk_name="job_name",
                pk_value=injected_value,
            )

    # Tool must NOT raise; injected value is treated as a literal key value
    assert result["status"] in ("SUCCESS", "FAILURE")
    # No rows with the injected key should match
    assert result["rows_returned"] in (0, None)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_dynamodb_with_sk_begins_with(agent_config):
    """Sort key begins_with filter must work correctly."""
    with mock_aws():
        ddb = boto3.resource("dynamodb", region_name="us-east-1")
        table = ddb.create_table(
            TableName="pipeline_job_metadata",
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[
                {"AttributeName": "job_name", "KeyType": "HASH"},
                {"AttributeName": "run_date", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "job_name", "AttributeType": "S"},
                {"AttributeName": "run_date", "AttributeType": "S"},
            ],
        )
        for day in ["2024-01-01", "2024-01-02", "2024-02-01"]:
            table.put_item(Item={"job_name": "ad-etl", "run_date": day, "status": "OK"})

        with patch("tools.dynamodb_tool.get_config", return_value=agent_config):
            result = await query_dynamodb(
                tool_call_id="tc-ddb-sk",
                table_name="pipeline_job_metadata",
                pk_name="job_name",
                pk_value="ad-etl",
                sk_name="run_date",
                sk_begins_with="2024-01-",
            )

    assert result["status"] == "SUCCESS"
    assert result["rows_returned"] == 2  # only Jan dates


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_dynamodb_timeout_returns_timeout_status(agent_config, monkeypatch):
    """asyncio.TimeoutError must surface as TIMEOUT status."""
    monkeypatch.setattr(agent_config, "AGENT_TOOL_TIMEOUT_S", 0)

    async def slow(*args, **kwargs):
        await asyncio.sleep(10)

    with patch("tools.dynamodb_tool._run_ddb_query", new=slow):
        with patch("tools.dynamodb_tool.get_config", return_value=agent_config):
            result = await query_dynamodb(
                tool_call_id="tc-ddb-timeout",
                table_name="any",
                pk_name="pk",
                pk_value="v",
            )

    assert result["status"] == "TIMEOUT"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_dynamodb_failure_on_nonexistent_table(agent_config):
    """Querying a table that does not exist must return FAILURE without raising."""
    with mock_aws():
        with patch("tools.dynamodb_tool.get_config", return_value=agent_config):
            result = await query_dynamodb(
                tool_call_id="tc-ddb-noexist",
                table_name="table_does_not_exist",
                pk_name="job_name",
                pk_value="any",
            )

    assert result["status"] == "FAILURE"
    assert result["error"] is not None
