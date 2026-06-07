"""
nodes/root_cause_isolator.py

Root Cause Isolator — final LLM-backed node.

Receives the complete evidence trail (all tool_results + synthesis_result)
and produces a RootCauseReport with an actionable root-cause summary,
detailed findings, remediation steps, and confidence score.

The deterministic confidence guard is applied to the LLM-reported confidence
before the final value is stored in RootCauseReport.  This is the only place
where the guard-capped value becomes authoritative.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import structlog

from graph.state import InvestigationState
from nodes.base import call_llm_with_retry, extract_json, make_error_record
from prompts.root_cause_isolator import ROOT_CAUSE_ISOLATOR_SYSTEM
from schemas.root_cause_report import RootCauseReport
from utils.audit_logger import set_context
from utils.confidence_guard import apply_confidence_guard
from utils.config import get_config

log = structlog.get_logger(__name__)

_NODE = "root_cause_isolator"


async def root_cause_isolator(state: InvestigationState) -> dict:
    """
    LangGraph node: full evidence → RootCauseReport.

    Returns partial state update {"root_cause_report": ..., "model_calls": [...]}.
    """
    set_context(node=_NODE)
    config = get_config()
    ps = state.get("problem_statement")

    user_msg = _build_user_message(state)
    try:
        raw_text, model_record = await call_llm_with_retry(
            model=config.AGENT_ISOLATOR_MODEL,
            node=_NODE,
            system=ROOT_CAUSE_ISOLATOR_SYSTEM,
            user_message=user_msg,
            max_tokens=2048,
        )
    except Exception as exc:
        err = make_error_record(_NODE, exc, recoverable=False)
        log.error("root_cause_isolator_llm_failed", error=str(exc))
        report = _error_fallback_report(state, config)
        return {"root_cause_report": report, "errors": [err]}

    try:
        data = extract_json(raw_text)
        report = _build_report(data, state, config)
    except Exception as exc:
        err = make_error_record(_NODE, exc, recoverable=False)
        log.error("root_cause_isolator_parse_failed", error=str(exc))
        report = _error_fallback_report(state, config)
        return {"root_cause_report": report, "errors": [err], "model_calls": [model_record]}

    log.info(
        "root_cause_isolator_complete",
        ticket_id=report.ticket_id,
        confidence=report.confidence,
        category=report.category,
    )
    return {"root_cause_report": report, "model_calls": [model_record]}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_user_message(state: InvestigationState) -> str:
    """Compose full evidence context for the LLM."""
    ps = state.get("problem_statement")
    synthesis = state.get("synthesis_result")
    tool_results = state.get("tool_results") or []

    lines = []
    if ps:
        lines += [
            f"Category: {ps.category}",
            f"Severity: {ps.severity}",
            f"Ticket: {ps.raw_ticket_excerpt[:400]}",
        ]

    lines.append(f"\nTotal tool results: {len(tool_results)}")
    for r in tool_results:
        status = r.get("status", "UNKNOWN")
        name = r.get("tool_name", "")
        rows = r.get("rows_returned", 0)
        if status == "SUCCESS":
            preview = json.dumps(r.get("data", [])[:5], default=str)[:800]
            lines.append(f"  {name} [{r['tool_call_id']}] → {rows} rows: {preview}")
        else:
            lines.append(f"  {name} [{r['tool_call_id']}] → {status}: {r.get('error')}")

    if synthesis:
        lines.append(f"\nSynthesis confidence: {synthesis.raw_confidence}")
        for ev in (synthesis.evidence_items or []):
            lines.append(f"  Evidence [{ev.tool_call_id}]: {ev.summary} (strength={ev.signal_strength})")

    return "\n".join(lines)


def _build_report(data: dict, state: InvestigationState, config) -> RootCauseReport:
    """Construct a validated RootCauseReport, applying the confidence guard."""
    ps = state.get("problem_statement")
    tool_results = state.get("tool_results") or []

    raw_confidence = float(data.get("confidence", 0.0))
    guarded_confidence = apply_confidence_guard(raw_confidence, tool_results, config)

    return RootCauseReport(
        thread_id="",  # bound by caller in main.py
        ticket_id=ps.ticket_id if ps else "UNKNOWN",
        category=ps.category if ps else "UNKNOWN",
        severity=ps.severity if ps else "MEDIUM",
        root_cause_summary=data.get("root_cause_summary", "Root cause could not be determined."),
        detailed_findings=data.get("detailed_findings", ""),
        remediation_steps=data.get("remediation_steps") or [],
        confidence=guarded_confidence,
        total_iterations=state["iteration"],
        tool_calls_made=len(tool_results),
        model_calls=list(state.get("model_calls") or []),
        errors=list(state.get("errors") or []),
        hitl_notices=list(state.get("hitl_notices") or []),
        generated_at=datetime.now(timezone.utc),
        isolator_model=config.AGENT_ISOLATOR_MODEL,
        isolator_prompt_version=config.AGENT_PROMPT_VERSION,
    )


def _error_fallback_report(state: InvestigationState, config) -> RootCauseReport:
    """Return a minimal RootCauseReport when the LLM call fails entirely."""
    ps = state.get("problem_statement")
    return RootCauseReport(
        thread_id="",
        ticket_id=ps.ticket_id if ps else "UNKNOWN",
        category=ps.category if ps else "UNKNOWN",
        severity=ps.severity if ps else "MEDIUM",
        root_cause_summary="Root cause analysis failed — see errors list for details.",
        detailed_findings="The Root Cause Isolator node encountered an error and could not complete analysis.",
        remediation_steps=["Review agent error log", "Re-run investigation after resolving the error"],
        confidence=0.0,
        total_iterations=state["iteration"],
        tool_calls_made=len(state.get("tool_results") or []),
        model_calls=list(state.get("model_calls") or []),
        errors=list(state.get("errors") or []),
        hitl_notices=list(state.get("hitl_notices") or []),
        generated_at=datetime.now(timezone.utc),
        isolator_model=config.AGENT_ISOLATOR_MODEL,
        isolator_prompt_version=config.AGENT_PROMPT_VERSION,
    )
