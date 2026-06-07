"""
tests/unit/test_schemas.py — Pydantic schema validation
"""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from schemas.problem_statement import AffectedDataset, ProblemStatement, Symptom
from schemas.query_plan import QueryPlan, ToolCallSpec
from schemas.root_cause_report import HitlNotice, ModelCallRecord, RootCauseReport
from schemas.synthesis_result import EvidenceItem, SynthesisResult


@pytest.mark.unit
def test_problem_statement_valid():
    ps = ProblemStatement(
        ticket_id="TKT-001",
        reporter_email_hash="a" * 64,
        customer_id_hash="b" * 64,
        category="DATA_FRESHNESS",
        severity="HIGH",
        raw_ticket_excerpt="Data is stale.",
        intent_parser_model="claude-sonnet-4-6",
        intent_parser_prompt_version="intent-parser-v1.0",
    )
    assert ps.category == "DATA_FRESHNESS"
    assert ps.severity == "HIGH"


@pytest.mark.unit
def test_problem_statement_invalid_category():
    with pytest.raises(ValidationError) as exc_info:
        ProblemStatement(
            ticket_id="TKT-002",
            reporter_email_hash="a" * 64,
            customer_id_hash="b" * 64,
            category="REDSHIFT_FAILURE",   # not in Literal
            severity="LOW",
            raw_ticket_excerpt="x",
            intent_parser_model="m",
            intent_parser_prompt_version="v1",
        )
    assert "category" in str(exc_info.value)


@pytest.mark.unit
def test_problem_statement_unknown_category_allowed():
    ps = ProblemStatement(
        ticket_id="TKT-003",
        reporter_email_hash="a" * 64,
        customer_id_hash="b" * 64,
        category="UNKNOWN",
        severity="LOW",
        raw_ticket_excerpt="unclear",
        intent_parser_model="m",
        intent_parser_prompt_version="v1",
    )
    assert ps.category == "UNKNOWN"


@pytest.mark.unit
def test_tool_call_spec_priority_ge_1():
    with pytest.raises(ValidationError):
        ToolCallSpec(
            tool_call_id="t1",
            tool_name="query_athena",
            parameters={},
            expected_signal="rows",
            priority=0,  # must be >= 1
        )


@pytest.mark.unit
def test_query_plan_valid():
    plan = QueryPlan(
        iteration=1,
        tool_calls=[
            ToolCallSpec(
                tool_call_id="tc-001",
                tool_name="query_athena",
                parameters={"sql": "SELECT 1"},
                expected_signal="row count",
                priority=1,
            )
        ],
        rationale="Initial probe.",
        query_planner_model="claude-haiku-4-5",
        query_planner_prompt_version="v1.0",
    )
    assert plan.iteration == 1
    assert plan.tool_calls[0].tool_call_id == "tc-001"


@pytest.mark.unit
def test_synthesis_result_raw_confidence_range():
    with pytest.raises(ValidationError):
        SynthesisResult(
            iteration=1,
            evidence_items=[],
            needs_more_data=False,
            raw_confidence=1.5,  # > 1.0
            synthesizer_model="m",
            synthesizer_prompt_version="v1",
        )


@pytest.mark.unit
def test_root_cause_report_valid():
    now = datetime.now(timezone.utc)
    report = RootCauseReport(
        thread_id="thread-001",
        ticket_id="TKT-001",
        category="PIPELINE_FAILURE",
        severity="CRITICAL",
        root_cause_summary="STS token expired mid-write.",
        detailed_findings="ETL job failed at 02:15 UTC.",
        remediation_steps=["Renew STS credentials", "Replay the failed partition"],
        confidence=0.87,
        total_iterations=2,
        tool_calls_made=6,
        generated_at=now,
        isolator_model="claude-sonnet-4-6",
        isolator_prompt_version="isolator-v1.0",
    )
    assert report.confidence == 0.87
    assert len(report.remediation_steps) == 2


@pytest.mark.unit
def test_root_cause_report_confidence_out_of_range():
    with pytest.raises(ValidationError):
        RootCauseReport(
            thread_id="t",
            ticket_id="k",
            category="DATA_QUALITY",
            severity="LOW",
            root_cause_summary="x",
            detailed_findings="y",
            confidence=2.0,  # > 1.0
            total_iterations=1,
            tool_calls_made=1,
            generated_at=datetime.now(timezone.utc),
            isolator_model="m",
            isolator_prompt_version="v1",
        )


@pytest.mark.unit
def test_hitl_notice_fields():
    n = HitlNotice(
        thread_id="t1",
        ticket_id="TKT-999",
        reason="CRITICAL severity",
        created_at=datetime.now(timezone.utc),
    )
    assert n.reason == "CRITICAL severity"
