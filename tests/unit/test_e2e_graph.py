"""tests/unit/test_e2e_graph.py — End-to-end graph integration (all external calls mocked)

This is the Phase 2 verification gate. It exercises the full LangGraph pipeline
from ticket ingestion to report generation using mocked LLM and AWS tool calls.
"""
from __future__ import annotations

import json
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from docx import Document

from graph.builder import build_graph
from graph.state import initial_state
from schemas.root_cause_report import ModelCallRecord
from tools.base import make_result


# ── Helpers ─────────────────────────────────────────────────────────────────────

def _make_ticket_docx(tmp_dir: str, text: str) -> str:
    doc = Document()
    doc.add_paragraph(text)
    path = str(Path(tmp_dir) / "test_ticket.docx")
    doc.save(path)
    return path


def _model_record(node: str = "test") -> ModelCallRecord:
    return ModelCallRecord(
        model="claude-test",
        node=node,
        prompt_version="v1",
        input_tokens=100,
        output_tokens=60,
        duration_ms=100,
        called_at=datetime.now(timezone.utc),
    )


def _make_mock_tool_result(tc_id: str, tool: str, rows: int = 12) -> dict:
    return make_result(
        tool_call_id=tc_id,
        tool_name=tool,
        status="SUCCESS",
        start_time=time.monotonic() - 0.1,
        rows_returned=rows,
        data=[{"col": i} for i in range(rows)],
    )


# ── Canned LLM responses ─────────────────────────────────────────────────────────

_INTENT_JSON = json.dumps({
    "ticket_id": "TKT-E2E-001",
    "reporter_email": "alice@acme.com",
    "customer_id": "CUST-99",
    "category": "PIPELINE_FAILURE",
    "severity": "HIGH",
    "symptoms": [
        {"description": "ETL job dropped 40% rows", "first_observed_at": "2024-01-15T08:00:00Z",
         "metric_name": "row_count", "observed_value": 2890000, "expected_value": 4810000}
    ],
    "affected_datasets": [
        {"name": "ad_impressions", "s3_prefix": "s3://prod/impressions/",
         "glue_table": "ad_impressions", "dynamodb_table": "pipeline_job_metadata"}
    ],
    "time_window_start": "2024-01-15T00:00:00Z",
    "time_window_end": "2024-01-15T23:59:59Z",
})

_PLANNER_JSON = json.dumps({
    "tool_calls": [
        {"tool_call_id": "tc-001", "tool_name": "query_dynamodb",
         "parameters": {"table_name": "pipeline_job_metadata", "pk_name": "job_name", "pk_value": "ad-etl"},
         "expected_signal": "FAILED job", "priority": 1},
        {"tool_call_id": "tc-002", "tool_name": "query_cloudwatch",
         "parameters": {"log_group_name": "/aws/glue/ad-pipeline", "filter_pattern": "ERROR"},
         "expected_signal": "Error events", "priority": 2},
    ],
    "rationale": "Check job status then logs.",
})

_SYNTH_DONE = json.dumps({
    "evidence_items": [
        {"tool_call_id": "tc-001", "summary": "FAILED status at 02:37 UTC", "signal_strength": 0.9},
        {"tool_call_id": "tc-002", "summary": "AccessDenied on s3:PutObject", "signal_strength": 0.85},
    ],
    "needs_more_data": False,
    "follow_up_hypothesis": None,
    "raw_confidence": 0.88,
})

_SYNTH_MORE = json.dumps({
    "evidence_items": [{"tool_call_id": "tc-001", "summary": "partial", "signal_strength": 0.4}],
    "needs_more_data": True,
    "follow_up_hypothesis": "Need more data",
    "raw_confidence": 0.35,
})

_ISOLATOR_JSON = json.dumps({
    "root_cause_summary": "STS token expired mid-write causing AccessDenied on s3:PutObject.",
    "detailed_findings": "ETL read 4.81M rows but failed at 2,891,044 when STS token expired.",
    "remediation_steps": ["Renew STS credentials.", "Replay failed partition."],
    "confidence": 0.87,
})

_UNKNOWN_INTENT = json.dumps({
    "ticket_id": "TKT-UNK-002",
    "reporter_email": "",
    "customer_id": "",
    "category": "UNKNOWN",
    "severity": "MEDIUM",
    "symptoms": [],
    "affected_datasets": [],
    "time_window_start": None,
    "time_window_end": None,
})

_CRITICAL_INTENT = json.dumps({
    "ticket_id": "TKT-CRIT-E2E",
    "reporter_email": "oncall@acme.com",
    "customer_id": "CUST-VIP",
    "category": "PIPELINE_FAILURE",
    "severity": "CRITICAL",
    "symptoms": [],
    "affected_datasets": [],
    "time_window_start": None,
    "time_window_end": None,
})


# ── Async tool stubs ─────────────────────────────────────────────────────────────

async def _stub_ddb(*, tool_call_id, **kwargs):
    return _make_mock_tool_result(tool_call_id, "query_dynamodb")


async def _stub_cw(*, tool_call_id, **kwargs):
    return _make_mock_tool_result(tool_call_id, "query_cloudwatch")


async def _stub_athena(*, tool_call_id, **kwargs):
    return _make_mock_tool_result(tool_call_id, "query_athena")


async def _stub_s3(*, tool_call_id, **kwargs):
    return _make_mock_tool_result(tool_call_id, "query_s3_partitions")


async def _stub_glue(*, tool_call_id, **kwargs):
    return _make_mock_tool_result(tool_call_id, "query_glue_catalog_history")


_ALL_TOOL_STUBS = {
    "query_dynamodb": _stub_ddb,
    "query_cloudwatch": _stub_cw,
    "query_athena": _stub_athena,
    "query_s3_partitions": _stub_s3,
    "query_glue_catalog_history": _stub_glue,
}


# ── E2E tests ────────────────────────────────────────────────────────────────────

@pytest.mark.unit
@pytest.mark.asyncio
async def test_e2e_full_pipeline_produces_report(agent_config, tmp_path):
    """
    Verification gate: Run the full graph with mocked LLMs and tools.
    Asserts a valid .docx report is written to disk.
    """
    ticket_path = _make_ticket_docx(str(tmp_path), "Daily ETL job lost 40% impressions data.")

    with ExitStack() as stack:
        stack.enter_context(patch(
            "nodes.intent_parser.call_llm_with_retry",
            new=AsyncMock(return_value=(_INTENT_JSON, _model_record("intent_parser"))),
        ))
        stack.enter_context(patch(
            "nodes.query_planner.call_llm_with_retry",
            new=AsyncMock(return_value=(_PLANNER_JSON, _model_record("query_planner"))),
        ))
        stack.enter_context(patch(
            "nodes.synthesizer.call_llm_with_retry",
            new=AsyncMock(return_value=(_SYNTH_DONE, _model_record("synthesizer"))),
        ))
        stack.enter_context(patch(
            "nodes.root_cause_isolator.call_llm_with_retry",
            new=AsyncMock(return_value=(_ISOLATOR_JSON, _model_record("root_cause_isolator"))),
        ))
        stack.enter_context(patch.dict("nodes.tool_executor._DISPATCH", _ALL_TOOL_STUBS))

        graph = build_graph()
        final_state = await graph.ainvoke(
            initial_state(ticket_path),
            config={"configurable": {"thread_id": "test-001"}},
        )

    assert final_state["root_cause_report"] is not None
    output_path = final_state.get("output_path")
    assert output_path is not None
    assert Path(output_path).exists()

    doc = Document(output_path)
    all_text = " ".join(p.text for p in doc.paragraphs)
    assert "STS token" in all_text or "root cause" in all_text.lower()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_e2e_unknown_category_broad_sweep(agent_config, tmp_path):
    """
    Verification gate: UNKNOWN category → exactly 5 tool calls in QueryPlan (deterministic, no LLM).
    """
    ticket_path = _make_ticket_docx(str(tmp_path), "Something is wrong but unclear what.")

    with ExitStack() as stack:
        stack.enter_context(patch(
            "nodes.intent_parser.call_llm_with_retry",
            new=AsyncMock(return_value=(_UNKNOWN_INTENT, _model_record("intent_parser"))),
        ))
        # query_planner for UNKNOWN takes the deterministic path — no LLM call needed
        stack.enter_context(patch(
            "nodes.synthesizer.call_llm_with_retry",
            new=AsyncMock(return_value=(_SYNTH_DONE, _model_record("synthesizer"))),
        ))
        stack.enter_context(patch(
            "nodes.root_cause_isolator.call_llm_with_retry",
            new=AsyncMock(return_value=(_ISOLATOR_JSON, _model_record("root_cause_isolator"))),
        ))
        stack.enter_context(patch.dict("nodes.tool_executor._DISPATCH", _ALL_TOOL_STUBS))

        graph = build_graph()
        final_state = await graph.ainvoke(
            initial_state(ticket_path),
            config={"configurable": {"thread_id": "test-002"}},
        )

    query_plan = final_state.get("query_plan")
    assert query_plan is not None
    assert len(query_plan.tool_calls) == 5
    tool_names = {tc.tool_name for tc in query_plan.tool_calls}
    assert "query_glue_catalog_history" in tool_names
    assert "query_athena" in tool_names
    assert "query_s3_partitions" in tool_names
    assert "query_dynamodb" in tool_names
    assert "query_cloudwatch" in tool_names


@pytest.mark.unit
@pytest.mark.asyncio
async def test_e2e_critical_hitl_banner_in_report(agent_config, tmp_path):
    """
    Verification gate: CRITICAL severity → red HITL banner is first paragraph in output .docx.
    """
    ticket_path = _make_ticket_docx(
        str(tmp_path), "CRITICAL: total revenue loss due to missing impression data."
    )

    with ExitStack() as stack:
        stack.enter_context(patch(
            "nodes.intent_parser.call_llm_with_retry",
            new=AsyncMock(return_value=(_CRITICAL_INTENT, _model_record("intent_parser"))),
        ))
        stack.enter_context(patch(
            "nodes.query_planner.call_llm_with_retry",
            new=AsyncMock(return_value=(_PLANNER_JSON, _model_record("query_planner"))),
        ))
        stack.enter_context(patch(
            "nodes.synthesizer.call_llm_with_retry",
            new=AsyncMock(return_value=(_SYNTH_DONE, _model_record("synthesizer"))),
        ))
        stack.enter_context(patch(
            "nodes.root_cause_isolator.call_llm_with_retry",
            new=AsyncMock(return_value=(_ISOLATOR_JSON, _model_record("root_cause_isolator"))),
        ))
        stack.enter_context(patch.dict("nodes.tool_executor._DISPATCH", _ALL_TOOL_STUBS))

        graph = build_graph()
        final_state = await graph.ainvoke(
            initial_state(ticket_path),
            config={"configurable": {"thread_id": "test-003"}},
        )

    output_path = final_state.get("output_path")
    assert output_path is not None
    doc = Document(output_path)
    first_para = next(p for p in doc.paragraphs if p.text.strip())
    assert "HUMAN REVIEW REQUIRED" in first_para.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_e2e_confidence_routing_forced_resolution(agent_config, tmp_path):
    """
    Verification gate: iteration >= max_iterations → routes to finalize regardless of needs_more_data.
    Synthesizer always returns needs_more_data=True; graph must still terminate.
    """
    ticket_path = _make_ticket_docx(str(tmp_path), "Data freshness issue, unclear cause.")
    max_iters = agent_config.AGENT_MAX_ITERATIONS

    with ExitStack() as stack:
        stack.enter_context(patch(
            "nodes.intent_parser.call_llm_with_retry",
            new=AsyncMock(return_value=(_INTENT_JSON, _model_record("intent_parser"))),
        ))
        stack.enter_context(patch(
            "nodes.query_planner.call_llm_with_retry",
            new=AsyncMock(return_value=(_PLANNER_JSON, _model_record("query_planner"))),
        ))
        # Always says needs_more_data=True — graph must still terminate at max_iters
        stack.enter_context(patch(
            "nodes.synthesizer.call_llm_with_retry",
            new=AsyncMock(return_value=(_SYNTH_MORE, _model_record("synthesizer"))),
        ))
        stack.enter_context(patch(
            "nodes.root_cause_isolator.call_llm_with_retry",
            new=AsyncMock(return_value=(_ISOLATOR_JSON, _model_record("root_cause_isolator"))),
        ))
        stack.enter_context(patch.dict("nodes.tool_executor._DISPATCH", _ALL_TOOL_STUBS))

        graph = build_graph()
        final_state = await graph.ainvoke(
            initial_state(ticket_path),
            config={"configurable": {"thread_id": "test-004"}},
        )

    # Must have terminated at max iterations, not looped indefinitely
    assert final_state["iteration"] == max_iters
    assert final_state["root_cause_report"] is not None
    assert final_state.get("output_path") is not None
