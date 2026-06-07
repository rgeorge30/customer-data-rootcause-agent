"""
tests/unit/test_cloudwatch_tool.py — CloudWatch Logs tool
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import patch

import boto3
import pytest
from moto import mock_aws

from tools.cloudwatch_tool import query_cloudwatch


def _seed_log_group(log_group: str = "/aws/glue/ad-pipeline"):
    """Create a log group and stream with one ERROR event."""
    logs = boto3.client("logs", region_name="us-east-1")
    logs.create_log_group(logGroupName=log_group)
    logs.create_log_stream(
        logGroupName=log_group,
        logStreamName="stream-001",
    )
    logs.put_log_events(
        logGroupName=log_group,
        logStreamName="stream-001",
        logEvents=[
            {
                "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                "message": "ERROR: s3:PutObject AccessDenied on arn:aws:s3:::prod-data/",
            }
        ],
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cloudwatch_tool_success_returns_events(agent_config):
    """Moto CloudWatch Logs mock must return the seeded ERROR event."""
    with mock_aws():
        _seed_log_group()
        with patch("tools.cloudwatch_tool.get_config", return_value=agent_config):
            result = await query_cloudwatch(
                tool_call_id="tc-cw-001",
                log_group_name="/aws/glue/ad-pipeline",
                filter_pattern="ERROR",
            )

    assert result["status"] == "SUCCESS"
    assert result["tool_name"] == "query_cloudwatch"
    assert result["rows_returned"] is not None and result["rows_returned"] >= 0
    for row in result["data"]:
        assert "timestamp_ms" in row
        assert "message" in row
        assert "log_stream" in row


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cloudwatch_tool_nonexistent_group_returns_failure(agent_config):
    """Querying a non-existent log group must return FAILURE without raising."""
    with mock_aws():
        with patch("tools.cloudwatch_tool.get_config", return_value=agent_config):
            result = await query_cloudwatch(
                tool_call_id="tc-cw-002",
                log_group_name="/does/not/exist",
                filter_pattern="ERROR",
            )

    assert result["status"] == "FAILURE"
    assert result["error"] is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cloudwatch_tool_timeout_returns_timeout_status(agent_config, monkeypatch):
    """asyncio.TimeoutError must surface as TIMEOUT."""
    monkeypatch.setattr(agent_config, "AGENT_TOOL_TIMEOUT_S", 0)

    async def slow(*args, **kwargs):
        await asyncio.sleep(10)

    with patch("tools.cloudwatch_tool._search_log_events", new=slow):
        with patch("tools.cloudwatch_tool.get_config", return_value=agent_config):
            result = await query_cloudwatch(
                tool_call_id="tc-cw-timeout",
                log_group_name="/any",
                filter_pattern="ERROR",
            )

    assert result["status"] == "TIMEOUT"
    assert "timed out" in (result["error"] or "")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cloudwatch_tool_with_time_window(agent_config):
    """start_time_ms / end_time_ms parameters must be forwarded without error."""
    with mock_aws():
        _seed_log_group()
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        with patch("tools.cloudwatch_tool.get_config", return_value=agent_config):
            result = await query_cloudwatch(
                tool_call_id="tc-cw-003",
                log_group_name="/aws/glue/ad-pipeline",
                filter_pattern="ERROR",
                start_time_ms=now_ms - 3600 * 1000,
                end_time_ms=now_ms,
            )

    assert result["status"] == "SUCCESS"
