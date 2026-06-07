"""tests/unit/test_query_planner.py — Query Planner node (LLM mocked)"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from graph.state import initial_state
from nodes.query_planner import query_planner
from schemas.problem_statement import ProblemStatement
from schemas.root_cause_report import ModelCallRecord


def _make_ps(category: str = "PIPELINE_FAILURE", severity: str = "HIGH") -> ProblemStatement:
    return ProblemStatement(
        ticket_id="TKT-001",
        reporter_email_hash="a" * 64,
        customer_id_hash="b" * 64,
        category=category,
        severity=severity,
        raw_ticket_excerpt="ETL job failed.",
        intent_parser_model="claude-sonnet-4-6",
        intent_parser_prompt_version="v1",
    )


def _model_record(node: str = "query_planner") -> ModelCallRecord:
    return ModelCallRecord(
        model="claude-haiku-4-5",
        node=node,
        prompt_version="v1",
        input_tokens=80,
        output_tokens=40,
        duration_ms=80,
        called_at=datetime.now(timezone.utc),
    )


_PLANNER_RESPONSE = json.dumps({
    "tool_calls": [
        {"tool_call_id": "tc-001", "tool_name": "query_dynamodb",
         "parameters": {"table_name": "pipeline_job_metadata", "pk_name": "job_name", "pk_value": "ad-etl"},
         "expected_signal": "FAILED job status", "priority": 1},
        {"tool_call_id": "tc-002", "tool_name": "query_cloudwatch",
         "parameters": {"log_group_name": "/aws/glue/ad-pipeline", "filter_pattern": "ERROR"},
         "expected_signal": "Error events", "priority": 2},
    ],
    "rationale": "Check job status then logs.",
})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_planner_normal_path(agent_config):
    """FR-02: Normal category → LLM-generated QueryPlan with valid ToolCallSpecs."""
    state = initial_state("t.docx")
    state["problem_statement"] = _make_ps("PIPELINE_FAILURE")

    with patch("nodes.query_planner.call_llm_with_retry",
               new=AsyncMock(return_value=(_PLANNER_RESPONSE, _model_record()))):
        with patch("nodes.query_planner.get_config", return_value=agent_config):
            updates = await query_planner(state)

    assert updates["iteration"] == 1
    plan = updates["query_plan"]
    assert plan is not None
    assert len(plan.tool_calls) == 2
    assert plan.tool_calls[0].tool_name == "query_dynamodb"
    assert len(updates.get("model_calls", [])) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_planner_unknown_broad_sweep(agent_config):
    """FR-07: UNKNOWN category → exactly 5 tool calls (broad-sweep), no LLM call."""
    state = initial_state("t.docx")
    state["problem_statement"] = _make_ps("UNKNOWN")

    mock_llm = AsyncMock()
    with patch("nodes.query_planner.call_llm_with_retry", new=mock_llm):
        with patch("nodes.query_planner.get_config", return_value=agent_config):
            updates = await query_planner(state)

    # LLM should NOT have been called for UNKNOWN category
    mock_llm.assert_not_awaited()
    plan = updates["query_plan"]
    assert len(plan.tool_calls) == 5
    tool_names = {tc.tool_name for tc in plan.tool_calls}
    assert "query_glue_catalog_history" in tool_names
    assert "query_athena" in tool_names
    assert "query_s3_partitions" in tool_names
    assert "query_dynamodb" in tool_names
    assert "query_cloudwatch" in tool_names


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_planner_increments_iteration(agent_config):
    """Iteration counter must increment each time query_planner runs."""
    state = initial_state("t.docx")
    state["problem_statement"] = _make_ps()
    state["iteration"] = 2  # simulate second replan

    with patch("nodes.query_planner.call_llm_with_retry",
               new=AsyncMock(return_value=(_PLANNER_RESPONSE, _model_record()))):
        with patch("nodes.query_planner.get_config", return_value=agent_config):
            updates = await query_planner(state)

    assert updates["iteration"] == 3


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_planner_no_problem_statement_returns_error(agent_config):
    """Missing ProblemStatement must return ErrorRecord without raising."""
    state = initial_state("t.docx")
    state["problem_statement"] = None

    with patch("nodes.query_planner.get_config", return_value=agent_config):
        updates = await query_planner(state)

    assert len(updates.get("errors", [])) == 1
    assert "query_plan" not in updates or updates.get("query_plan") is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_planner_llm_failure_returns_error(agent_config):
    """LLM failure in query_planner must return ErrorRecord, not raise."""
    import anthropic as _anthropic
    state = initial_state("t.docx")
    state["problem_statement"] = _make_ps("DATA_FRESHNESS")

    with patch("nodes.query_planner.call_llm_with_retry",
               new=AsyncMock(side_effect=_anthropic.APITimeoutError(request=MagicMock()))):
        with patch("nodes.query_planner.get_config", return_value=agent_config):
            updates = await query_planner(state)

    assert len(updates.get("errors", [])) == 1
