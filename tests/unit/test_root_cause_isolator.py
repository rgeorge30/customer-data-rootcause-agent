"""tests/unit/test_root_cause_isolator.py — Root Cause Isolator node (LLM mocked)"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from graph.state import initial_state
from nodes.root_cause_isolator import root_cause_isolator
from schemas.problem_statement import ProblemStatement
from schemas.root_cause_report import ModelCallRecord
from tools.base import make_result


def _make_ps(category: str = "PIPELINE_FAILURE", severity: str = "HIGH") -> ProblemStatement:
    return ProblemStatement(
        ticket_id="TKT-001",
        reporter_email_hash="a" * 64,
        customer_id_hash="b" * 64,
        category=category,
        severity=severity,
        raw_ticket_excerpt="ETL failed.",
        intent_parser_model="claude-sonnet-4-6",
        intent_parser_prompt_version="v1",
    )


def _model_record(node: str = "root_cause_isolator") -> ModelCallRecord:
    return ModelCallRecord(
        model="claude-sonnet-4-6",
        node=node,
        prompt_version="v1",
        input_tokens=200,
        output_tokens=100,
        duration_ms=200,
        called_at=datetime.now(timezone.utc),
    )


def _result(tc_id: str, rows: int = 15):
    return make_result(
        tool_call_id=tc_id,
        tool_name="query_dynamodb",
        status="SUCCESS",
        start_time=time.monotonic() - 0.1,
        rows_returned=rows,
        data=[{"x": i} for i in range(rows)],
    )


_ISOLATOR_RESPONSE = json.dumps({
    "root_cause_summary": "STS token expired mid-write causing AccessDenied on s3:PutObject.",
    "detailed_findings": "The ETL job read all 4.81M rows but failed at row 2,891,044 when the STS token expired.",
    "remediation_steps": [
        "Renew STS credentials for the Glue service role.",
        "Replay the failed S3 partition.",
        "Extend token TTL in IAM policy.",
    ],
    "confidence": 0.87,
})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_root_cause_isolator_produces_report(agent_config):
    """FR-05: root_cause_isolator returns a valid RootCauseReport."""
    state = initial_state("t.docx")
    state["problem_statement"] = _make_ps()
    state["iteration"] = 1
    state["tool_results"] = [_result("tc-001"), _result("tc-002")]

    with patch("nodes.root_cause_isolator.call_llm_with_retry",
               new=AsyncMock(return_value=(_ISOLATOR_RESPONSE, _model_record()))):
        with patch("nodes.root_cause_isolator.get_config", return_value=agent_config):
            updates = await root_cause_isolator(state)

    report = updates["root_cause_report"]
    assert report is not None
    assert "STS token" in report.root_cause_summary
    assert len(report.remediation_steps) == 3
    assert report.total_iterations == 1
    assert report.tool_calls_made == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_root_cause_isolator_confidence_guard_applied(agent_config):
    """Guard must cap confidence when evidence is thin (1 source < min=2)."""
    state = initial_state("t.docx")
    state["problem_statement"] = _make_ps()
    state["iteration"] = 1
    state["tool_results"] = [_result("tc-001", rows=3)]  # 1 source, 3 rows

    with patch("nodes.root_cause_isolator.call_llm_with_retry",
               new=AsyncMock(return_value=(_ISOLATOR_RESPONSE, _model_record()))):
        with patch("nodes.root_cause_isolator.get_config", return_value=agent_config):
            updates = await root_cause_isolator(state)

    report = updates["root_cause_report"]
    # LLM says 0.87 but guard should cap at 0.60 (< 2 sources)
    assert report.confidence <= agent_config.AGENT_GUARD_LOW_CAP


@pytest.mark.unit
@pytest.mark.asyncio
async def test_root_cause_isolator_llm_failure_returns_fallback(agent_config):
    """LLM failure must return a fallback RootCauseReport, not raise."""
    import anthropic as _anthropic
    state = initial_state("t.docx")
    state["problem_statement"] = _make_ps()
    state["iteration"] = 1
    state["tool_results"] = []

    with patch("nodes.root_cause_isolator.call_llm_with_retry",
               new=AsyncMock(side_effect=_anthropic.APITimeoutError(request=MagicMock()))):
        with patch("nodes.root_cause_isolator.get_config", return_value=agent_config):
            updates = await root_cause_isolator(state)

    report = updates["root_cause_report"]
    assert report is not None
    assert report.confidence == 0.0
    assert len(updates.get("errors", [])) == 1
