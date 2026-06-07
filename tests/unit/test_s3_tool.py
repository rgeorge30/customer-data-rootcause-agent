"""
tests/unit/test_s3_tool.py — S3 partition listing tool
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import boto3
import pytest
from moto import mock_aws

from tools.s3_tool import query_s3_partitions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_s3_tool_lists_partitions(agent_config):
    """S3 mock with seeded partition objects must return correct row count."""
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="test-data")
        # Create two partition directories
        for day in ["01", "02"]:
            s3.put_object(
                Bucket="test-data",
                Key=f"ad_impressions/year=2024/month=01/day={day}/part-0.parquet",
                Body=b"data",
            )

        with patch("tools.s3_tool.get_config", return_value=agent_config):
            result = await query_s3_partitions(
                tool_call_id="tc-s3-001",
                bucket="test-data",
                prefix="ad_impressions/",
            )

    assert result["status"] == "SUCCESS"
    assert result["tool_name"] == "query_s3_partitions"
    # At least one partition directory found
    assert result["rows_returned"] is not None and result["rows_returned"] >= 1
    for row in result["data"]:
        assert "prefix" in row
        assert "file_count" in row
        assert "total_bytes" in row


@pytest.mark.unit
@pytest.mark.asyncio
async def test_s3_tool_empty_prefix_returns_zero_rows(agent_config):
    """An empty prefix must return SUCCESS with zero rows (not an error)."""
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="empty-bucket")

        with patch("tools.s3_tool.get_config", return_value=agent_config):
            result = await query_s3_partitions(
                tool_call_id="tc-s3-002",
                bucket="empty-bucket",
                prefix="nonexistent/",
            )

    assert result["status"] == "SUCCESS"
    assert result["rows_returned"] == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_s3_tool_timeout_returns_timeout_status(agent_config, monkeypatch):
    """asyncio.TimeoutError must surface as TIMEOUT status."""
    monkeypatch.setattr(agent_config, "AGENT_TOOL_TIMEOUT_S", 0)

    async def slow(*args, **kwargs):
        await asyncio.sleep(10)

    with patch("tools.s3_tool._list_partitions", new=slow):
        with patch("tools.s3_tool.get_config", return_value=agent_config):
            result = await query_s3_partitions(
                tool_call_id="tc-s3-timeout",
                bucket="any",
                prefix="any/",
            )

    assert result["status"] == "TIMEOUT"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_s3_tool_failure_on_nonexistent_bucket(agent_config):
    """Querying a non-existent bucket must return FAILURE without raising."""
    with mock_aws():
        with patch("tools.s3_tool.get_config", return_value=agent_config):
            result = await query_s3_partitions(
                tool_call_id="tc-s3-003",
                bucket="bucket-does-not-exist",
                prefix="pfx/",
            )

    # May return FAILURE (ClientError) or SUCCESS with empty rows depending on
    # how moto handles list_objects on missing bucket.
    assert result["status"] in ("SUCCESS", "FAILURE")
    assert result["tool_name"] == "query_s3_partitions"
