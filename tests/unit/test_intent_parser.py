"""tests/unit/test_intent_parser.py — Intent Parser node (LLM mocked)"""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from docx import Document

from graph.state import initial_state
from nodes.intent_parser import intent_parser
from schemas.root_cause_report import ModelCallRecord


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_ticket_docx(text: str) -> str:
    doc = Document()
    doc.add_paragraph(text)
    tmp = tempfile.NamedTemporaryFile(suffix=".docx", delete=False)
    doc.save(tmp.name)
    return tmp.name


def _model_record(node: str = "intent_parser") -> ModelCallRecord:
    return ModelCallRecord(
        model="claude-sonnet-4-6",
        node=node,
        prompt_version="v1",
        input_tokens=100,
        output_tokens=50,
        duration_ms=100,
        called_at=datetime.now(timezone.utc),
    )


_GOOD_RESPONSE = json.dumps({
    "ticket_id": "TKT-2024-001",
    "reporter_email": "alice@acme.com",
    "customer_id": "CUST-99",
    "category": "PIPELINE_FAILURE",
    "severity": "HIGH",
    "symptoms": [
        {"description": "ETL job failed", "first_observed_at": "2024-01-15T08:00:00Z",
         "metric_name": "row_count", "observed_value": 2890000, "expected_value": 4810000}
    ],
    "affected_datasets": [
        {"name": "ad_impressions", "s3_prefix": "s3://prod/impressions/",
         "glue_table": "ad_impressions", "dynamodb_table": "pipeline_job_metadata"}
    ],
    "time_window_start": "2024-01-15T00:00:00Z",
    "time_window_end": "2024-01-15T23:59:59Z",
})

_CRITICAL_RESPONSE = json.dumps({
    "ticket_id": "TKT-CRIT-001",
    "reporter_email": "bob@acme.com",
    "customer_id": "CUST-88",
    "category": "PIPELINE_FAILURE",
    "severity": "CRITICAL",
    "symptoms": [],
    "affected_datasets": [],
    "time_window_start": None,
    "time_window_end": None,
})

_UNKNOWN_RESPONSE = json.dumps({
    "ticket_id": "TKT-UNK-001",
    "reporter_email": "",
    "customer_id": "",
    "category": "UNKNOWN",
    "severity": "MEDIUM",
    "symptoms": [],
    "affected_datasets": [],
    "time_window_start": None,
    "time_window_end": None,
})


# ── Tests ──────────────────────────────────────────────────────────────────────

@pytest.mark.unit
@pytest.mark.asyncio
async def test_intent_parser_happy_path(agent_config):
    """FR-01: intent_parser reads .docx and returns a valid ProblemStatement."""
    ticket = _make_ticket_docx("Daily ETL job failed with AccessDenied on s3:PutObject.")
    state = initial_state(ticket)

    with patch("nodes.intent_parser.call_llm_with_retry",
               new=AsyncMock(return_value=(_GOOD_RESPONSE, _model_record()))):
        with patch("nodes.intent_parser.get_config", return_value=agent_config):
            updates = await intent_parser(state)

    ps = updates.get("problem_statement")
    assert ps is not None
    assert ps.category == "PIPELINE_FAILURE"
    assert ps.severity == "HIGH"
    assert ps.ticket_id == "TKT-2024-001"
    # PII must be hashed, not stored raw
    assert ps.reporter_email_hash != "alice@acme.com"
    assert len(ps.reporter_email_hash) == 64
    assert len(updates.get("model_calls", [])) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_intent_parser_critical_creates_hitl_notice(agent_config):
    """CRITICAL severity must append a HitlNotice (non-blocking)."""
    ticket = _make_ticket_docx("CRITICAL: total ad revenue loss due to missing data.")
    state = initial_state(ticket)

    with patch("nodes.intent_parser.call_llm_with_retry",
               new=AsyncMock(return_value=(_CRITICAL_RESPONSE, _model_record()))):
        with patch("nodes.intent_parser.get_config", return_value=agent_config):
            updates = await intent_parser(state)

    ps = updates.get("problem_statement")
    assert ps is not None
    assert ps.severity == "CRITICAL"
    hitl = updates.get("hitl_notices", [])
    assert len(hitl) == 1
    assert "CRITICAL" in hitl[0].reason


@pytest.mark.unit
@pytest.mark.asyncio
async def test_intent_parser_non_critical_no_hitl_notice(agent_config):
    """Non-CRITICAL tickets must NOT create a HitlNotice."""
    ticket = _make_ticket_docx("Minor data quality issue detected in impressions table.")
    state = initial_state(ticket)

    with patch("nodes.intent_parser.call_llm_with_retry",
               new=AsyncMock(return_value=(_GOOD_RESPONSE, _model_record()))):
        with patch("nodes.intent_parser.get_config", return_value=agent_config):
            updates = await intent_parser(state)

    assert updates.get("hitl_notices", []) == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_intent_parser_missing_file_returns_error(agent_config):
    """Non-existent ticket path must return an ErrorRecord, not raise."""
    state = initial_state("/nonexistent/path/ticket.docx")

    with patch("nodes.intent_parser.get_config", return_value=agent_config):
        updates = await intent_parser(state)

    assert updates.get("problem_statement") is None
    assert len(updates.get("errors", [])) == 1
    assert updates["errors"][0].node == "intent_parser"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_intent_parser_llm_failure_returns_error(agent_config):
    """LLM failure must return an ErrorRecord, not raise."""
    import anthropic as _anthropic
    ticket = _make_ticket_docx("Some ticket text.")
    state = initial_state(ticket)

    with patch("nodes.intent_parser.call_llm_with_retry",
               new=AsyncMock(side_effect=_anthropic.APITimeoutError(request=MagicMock()))):
        with patch("nodes.intent_parser.get_config", return_value=agent_config):
            updates = await intent_parser(state)

    assert updates.get("problem_statement") is None
    assert len(updates.get("errors", [])) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_intent_parser_unknown_category_passes_through(agent_config):
    """UNKNOWN category must be accepted without error."""
    ticket = _make_ticket_docx("Something is wrong but unclear what.")
    state = initial_state(ticket)

    with patch("nodes.intent_parser.call_llm_with_retry",
               new=AsyncMock(return_value=(_UNKNOWN_RESPONSE, _model_record()))):
        with patch("nodes.intent_parser.get_config", return_value=agent_config):
            updates = await intent_parser(state)

    assert updates["problem_statement"].category == "UNKNOWN"
