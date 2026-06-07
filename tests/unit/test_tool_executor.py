"""tests/unit/test_tool_executor.py — Tool Executor node"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import patch

import pytest

from graph.state import initial_state
from nodes.tool_executor import tool_executor
from schemas.query_plan import QueryPlan, ToolCallSpec
from tools.base import make_result


def _make_plan(specs: list[ToolCallSpec], iteration: int = 1) -> QueryPlan:
    return QueryPlan(
        iteration=iteration,
        tool_calls=specs,
        rationale="test plan",
        query_planner_model="claude-haiku-4-5",
        query_planner_prompt_version="v1",
    )


def _make_spec(tool_name: str, tc_id: str = "tc-001", priority: int = 1) -> ToolCallSpec:
    params: dict = {}
    if tool_name == "query_dynamodb":
        params = {"table_name": "t", "pk_name": "pk", "pk_value": "v"}
    elif tool_name == "query_cloudwatch":
        params = {"log_group_name": "/g", "filter_pattern": "ERROR"}
    elif tool_name == "query_athena":
        params = {"sql": "SELECT 1"}
    elif tool_name == "query_s3_partitions":
        params = {"bucket": "b", "prefix": "p/"}
    elif tool_name == "query_glue_catalog_history":
        params = {"database_name": "db", "table_name": "tbl"}
    return ToolCallSpec(
        tool_call_id=tc_id,
        tool_name=tool_name,
        parameters=params,
        expected_signal="rows",
        priority=priority,
    )


def _mock_tool_result(tc_id: str, tool_name: str, rows: int = 5):
    return make_result(
        tool_call_id=tc_id,
        tool_name=tool_name,
        status="SUCCESS",
        start_time=time.monotonic() - 0.1,
        rows_returned=rows,
        data=[{"x": i} for i in range(rows)],
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_executor_runs_all_specs(agent_config):
    """FR-03: tool_executor runs all specs and returns one QueryResult per spec."""
    specs = [
        _make_spec("query_dynamodb", "tc-001", priority=1),
        _make_spec("query_cloudwatch", "tc-002", priority=2),
    ]
    state = initial_state("t.docx")
    state["query_plan"] = _make_plan(specs)

    async def fake_ddb(*, tool_call_id, **kwargs):
        return _mock_tool_result(tool_call_id, "query_dynamodb")

    async def fake_cw(*, tool_call_id, **kwargs):
        return _mock_tool_result(tool_call_id, "query_cloudwatch")

    # Patch _DISPATCH dict entries so the already-bound references are replaced
    with patch.dict("nodes.tool_executor._DISPATCH", {
        "query_dynamodb": fake_ddb,
        "query_cloudwatch": fake_cw,
    }):
        with patch("nodes.tool_executor.get_config", return_value=agent_config):
            updates = await tool_executor(state)

    results = updates["tool_results"]
    assert len(results) == 2
    assert all(r["status"] == "SUCCESS" for r in results)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_executor_no_plan_returns_empty(agent_config):
    """tool_executor with no QueryPlan must return empty tool_results without error."""
    state = initial_state("t.docx")
    state["query_plan"] = None

    with patch("nodes.tool_executor.get_config", return_value=agent_config):
        updates = await tool_executor(state)

    assert updates["tool_results"] == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_executor_unknown_tool_returns_failure(agent_config):
    """Unknown tool_name must return FAILURE result, not raise."""
    state = initial_state("t.docx")
    state["query_plan"] = _make_plan([
        ToolCallSpec(
            tool_call_id="tc-bad",
            tool_name="query_redshift",  # not in _DISPATCH
            parameters={},
            expected_signal="",
            priority=1,
        )
    ])

    with patch("nodes.tool_executor.get_config", return_value=agent_config):
        updates = await tool_executor(state)

    results = updates["tool_results"]
    assert len(results) == 1
    assert results[0]["status"] == "FAILURE"
    assert "Unknown tool" in (results[0]["error"] or "")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_executor_timeout_returns_error_record(agent_config):
    """Executor-level timeout must return empty results + ErrorRecord, not raise."""
    # Create a copy of the config with a very short executor timeout
    tight_config = agent_config.model_copy(update={"AGENT_EXECUTOR_TIMEOUT_S": 0.01})

    async def slow_tool(*, tool_call_id, **kwargs):
        await asyncio.sleep(5)
        return _mock_tool_result(tool_call_id, "query_dynamodb")

    state = initial_state("t.docx")
    state["query_plan"] = _make_plan([_make_spec("query_dynamodb")])

    with patch.dict("nodes.tool_executor._DISPATCH", {"query_dynamodb": slow_tool}):
        with patch("nodes.tool_executor.get_config", return_value=tight_config):
            updates = await tool_executor(state)

    assert updates["tool_results"] == []
    assert len(updates.get("errors", [])) == 1
