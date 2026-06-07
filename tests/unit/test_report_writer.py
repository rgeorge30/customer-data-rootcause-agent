"""tests/unit/test_report_writer.py — Report Writer node"""
from __future__ import annotations

import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from docx import Document

from graph.state import initial_state
from nodes.report_writer import report_writer
from schemas.problem_statement import ProblemStatement
from schemas.root_cause_report import HitlNotice, RootCauseReport
from tools.base import make_result


def _make_report(severity: str = "HIGH", confidence: float = 0.87) -> RootCauseReport:
    return RootCauseReport(
        thread_id="thread-001",
        ticket_id="TKT-001",
        category="PIPELINE_FAILURE",
        severity=severity,
        root_cause_summary="STS token expired mid-write.",
        detailed_findings="The ETL job failed at row 2,891,044.",
        remediation_steps=["Renew STS credentials.", "Replay partition."],
        confidence=confidence,
        total_iterations=1,
        tool_calls_made=2,
        generated_at=datetime.now(timezone.utc),
        isolator_model="claude-sonnet-4-6",
        isolator_prompt_version="v1",
    )


def _base_state(tmp_dir: str, report: RootCauseReport) -> dict:
    state = initial_state(str(Path(tmp_dir) / "ticket.docx"))
    state["root_cause_report"] = report
    state["tool_results"] = [
        make_result(
            tool_call_id="tc-001",
            tool_name="query_dynamodb",
            status="SUCCESS",
            start_time=time.monotonic() - 0.2,
            rows_returned=5,
            data=[],
        )
    ]
    return state


@pytest.mark.unit
@pytest.mark.asyncio
async def test_report_writer_produces_docx(agent_config, tmp_path):
    """FR-06: report_writer must produce a valid .docx file."""
    report = _make_report()
    state = _base_state(str(tmp_path), report)

    with patch("nodes.report_writer.get_config", return_value=agent_config):
        updates = await report_writer(state)

    output_path = updates.get("output_path")
    assert output_path is not None
    assert Path(output_path).exists()
    # Verify it is a valid Word document
    doc = Document(output_path)
    assert len(doc.paragraphs) > 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_report_writer_hitl_banner_in_docx(agent_config, tmp_path):
    """CRITICAL ticket: report must contain the HITL banner as the first paragraph."""
    report = _make_report(severity="CRITICAL", confidence=0.75)
    state = _base_state(str(tmp_path), report)
    state["hitl_notices"] = [
        HitlNotice(
            thread_id="t1",
            ticket_id="TKT-001",
            reason="CRITICAL severity ticket detected",
            created_at=datetime.now(timezone.utc),
        )
    ]

    with patch("nodes.report_writer.get_config", return_value=agent_config):
        updates = await report_writer(state)

    doc = Document(updates["output_path"])
    # First non-empty paragraph must be the HITL banner
    first_para = next(p for p in doc.paragraphs if p.text.strip())
    assert "HUMAN REVIEW REQUIRED" in first_para.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_report_writer_no_hitl_banner_for_non_critical(agent_config, tmp_path):
    """Non-CRITICAL tickets must NOT have the HITL banner."""
    report = _make_report(severity="HIGH")
    state = _base_state(str(tmp_path), report)
    state["hitl_notices"] = []

    with patch("nodes.report_writer.get_config", return_value=agent_config):
        updates = await report_writer(state)

    doc = Document(updates["output_path"])
    all_text = " ".join(p.text for p in doc.paragraphs)
    assert "HUMAN REVIEW REQUIRED" not in all_text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_report_writer_no_report_returns_error(agent_config, tmp_path):
    """Missing RootCauseReport must return ErrorRecord, not raise."""
    state = initial_state(str(tmp_path / "ticket.docx"))
    state["root_cause_report"] = None

    with patch("nodes.report_writer.get_config", return_value=agent_config):
        updates = await report_writer(state)

    assert updates.get("output_path") is None
    assert len(updates.get("errors", [])) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_report_writer_includes_remediation_steps(agent_config, tmp_path):
    """Output .docx must list all remediation steps from the report."""
    report = _make_report()
    state = _base_state(str(tmp_path), report)

    with patch("nodes.report_writer.get_config", return_value=agent_config):
        updates = await report_writer(state)

    doc = Document(updates["output_path"])
    all_text = " ".join(p.text for p in doc.paragraphs)
    assert "Renew STS credentials" in all_text
    assert "Replay partition" in all_text
