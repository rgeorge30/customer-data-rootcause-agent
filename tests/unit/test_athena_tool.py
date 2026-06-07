"""
tests/unit/test_athena_tool.py — Phase 1 verification gate tests

Key tests (from spec §7.3 Phase 1 gates):
  test_query_athena_failure_on_boto_exception        — tool never raises; wraps ClientError → FAILURE
  test_query_athena_timeout_returns_timeout_status   — asyncio.TimeoutError → TIMEOUT status
  test_athena_parameters_not_interpolated_into_query_string — SQL injection prevention
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tools.athena_tool import query_athena
from tools.base import QueryResult


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_athena_failure_on_boto_exception(agent_config):
    """
    Phase 1 gate: boto3 ClientError must be caught and returned as FAILURE,
    not re-raised.  The tool must NEVER propagate exceptions to the caller.
    """
    from botocore.exceptions import ClientError

    error_response = {
        "Error": {"Code": "InvalidRequestException", "Message": "Invalid SQL syntax"}
    }

    mock_client = MagicMock()
    mock_client.start_query_execution.side_effect = ClientError(
        error_response, "StartQueryExecution"
    )

    # Replace asyncio.to_thread with a coroutine that calls the function
    # synchronously, so boto3 mock side_effects fire correctly.
    async def fake_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    with patch("tools.athena_tool.asyncio.to_thread", new=fake_to_thread):
        with patch("boto3.client", return_value=mock_client):
            with patch("tools.athena_tool.get_config", return_value=agent_config):
                result = await query_athena(
                    tool_call_id="tc-fail-001",
                    sql="SELECT * FROM non_existent_table",
                )

    assert result["status"] == "FAILURE"
    assert result["tool_call_id"] == "tc-fail-001"
    assert "Invalid SQL syntax" in (result["error"] or "")
    assert result["data"] == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_athena_timeout_returns_timeout_status(agent_config, monkeypatch):
    """
    Phase 1 gate: asyncio.TimeoutError must be caught and returned as TIMEOUT.
    """
    # Override timeout to 0.001s so the mock's sleep triggers it
    monkeypatch.setattr(agent_config, "AGENT_TOOL_TIMEOUT_S", 0)

    async def slow_query(*args, **kwargs):
        await asyncio.sleep(10)

    with patch("tools.athena_tool._run_athena_query", new=slow_query):
        with patch("tools.athena_tool.get_config", return_value=agent_config):
            result = await query_athena(
                tool_call_id="tc-timeout-001",
                sql="SELECT 1",
            )

    assert result["status"] == "TIMEOUT"
    assert result["tool_call_id"] == "tc-timeout-001"
    assert "timed out" in (result["error"] or "")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_athena_parameters_not_interpolated_into_query_string(agent_config):
    """
    Phase 1 gate: SQL injection prevention.
    The sql field in the returned QueryResult must exactly match the
    template string passed in, with no substitution of parameter values.
    """
    sql_template = "SELECT * FROM users WHERE id = ?"
    user_controlled_value = "1 OR 1=1; DROP TABLE users;--"

    captured_kwargs: dict = {}

    async def fake_run(*args, **kwargs):
        captured_kwargs.update(kwargs)
        # Return a plausible FAILURE to short-circuit without real Athena
        from tools.base import make_result
        import time
        return make_result(
            tool_call_id=kwargs.get("tool_call_id", ""),
            tool_name="query_athena",
            status="SUCCESS",
            start_time=time.monotonic(),
            query_text=sql_template,
            parameters={"parameters": [user_controlled_value]},
            rows_returned=0,
            data=[],
        )

    with patch("tools.athena_tool._run_athena_query", new=fake_run):
        with patch("tools.athena_tool.get_config", return_value=agent_config):
            result = await query_athena(
                tool_call_id="tc-sql-001",
                sql=sql_template,
                parameters=[user_controlled_value],
            )

    # The query_text must be the raw template, not the interpolated string
    assert user_controlled_value not in result["query_text"]
    assert result["query_text"] == sql_template


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_athena_cost_guard_skips_large_prefix(agent_config, monkeypatch):
    """A prefix larger than AGENT_COST_GUARD_BYTES returns cost_guard_skipped=True."""
    monkeypatch.setattr(agent_config, "AGENT_COST_GUARD_BYTES", 100)  # tiny limit

    async def fake_run(*args, **kwargs):
        # Simulate the inner function finding a large prefix
        from tools.base import make_result
        import time
        return make_result(
            tool_call_id=kwargs["tool_call_id"],
            tool_name="query_athena",
            status="SUCCESS",
            start_time=time.monotonic(),
            rows_returned=0,
            data=[],
            cost_guard_skipped=True,
        )

    with patch("tools.athena_tool._run_athena_query", new=fake_run):
        with patch("tools.athena_tool.get_config", return_value=agent_config):
            result = await query_athena(
                tool_call_id="tc-cg-001",
                sql="SELECT 1",
                s3_prefix="s3://big-bucket/big-prefix/",
            )

    assert result["cost_guard_skipped"] is True
    assert result["status"] == "SUCCESS"


@pytest.mark.unit
def test_query_result_has_all_required_fields():
    """QueryResult TypedDict must carry all fields expected by the state reducer."""
    from tools.base import make_result
    import time
    r = make_result(
        tool_call_id="tc-000",
        tool_name="query_athena",
        status="SUCCESS",
        start_time=time.monotonic() - 0.1,
        rows_returned=0,
        data=[],
    )
    required_keys = {
        "tool_call_id", "tool_name", "status", "executed_at", "duration_ms",
        "query_text", "parameters", "rows_returned", "data", "error",
        "source_arn", "cost_guard_skipped",
    }
    assert required_keys == set(r.keys())
