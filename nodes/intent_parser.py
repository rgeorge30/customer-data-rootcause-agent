"""
nodes/intent_parser.py

Intent Parser node — first node in the LangGraph pipeline.

Responsibilities:
  1. Read the ticket .docx with python-docx.
  2. Call Claude claude-sonnet-4-6 to extract structured fields.
  3. Hash reporter_email and customer_id (SHA-256) before storing in state.
  4. Append HitlNotice for CRITICAL-severity tickets (non-blocking).
  5. Return partial state update: problem_statement + optional hitl_notices.

Security:
  - Raw email and customer_id are hashed immediately; never stored in state.
  - PII values are never logged.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import structlog
from docx import Document

from graph.state import InvestigationState
from nodes.base import call_llm_with_retry, extract_json, get_anthropic_client, make_error_record
from prompts.intent_parser import INTENT_PARSER_SYSTEM
from schemas.problem_statement import AffectedDataset, ProblemStatement, Symptom
from schemas.root_cause_report import HitlNotice
from infra.write_investigation_index import write_investigation_running
from utils.audit_logger import set_context, sha256_hash
from utils.config import get_config

log = structlog.get_logger(__name__)

_NODE = "intent_parser"
_MAX_TICKET_CHARS = 8_000   # keep context window manageable
_EXCERPT_CHARS = 500


async def intent_parser(state: InvestigationState) -> dict:
    """
    LangGraph node: ticket .docx → ProblemStatement.

    Returns a partial state update dict.  On unrecoverable error, returns
    an ErrorRecord and leaves problem_statement=None so downstream nodes
    can detect the failure.
    """
    thread_id = state.get("thread_id", "")
    set_context(node=_NODE, thread_id=thread_id)
    config = get_config()

    # ── 1. Read ticket ────────────────────────────────────────────────────────
    ticket_text, excerpt = _read_ticket(state["ticket_path"])
    if ticket_text is None:
        err = make_error_record(
            _NODE,
            FileNotFoundError(f"Cannot read ticket: {state['ticket_path']}"),
            recoverable=False,
        )
        log.error("ticket_read_failed", path=state["ticket_path"])
        return {"errors": [err]}

    # ── 2. Call LLM ───────────────────────────────────────────────────────────
    user_msg = f"Customer support ticket:\n\n{ticket_text}"
    try:
        raw_text, model_record = await call_llm_with_retry(
            model=config.AGENT_PARSER_MODEL,
            node=_NODE,
            system=INTENT_PARSER_SYSTEM,
            user_message=user_msg,
            max_tokens=1024,
        )
    except Exception as exc:
        err = make_error_record(_NODE, exc, recoverable=False)
        log.error("intent_parser_llm_failed", error=str(exc))
        return {"errors": [err], "model_calls": []}

    # ── 3. Parse & validate ────────────────────────────────────────────────────
    try:
        data = extract_json(raw_text)
        ps = _build_problem_statement(data, excerpt, config)
    except Exception as exc:
        err = make_error_record(_NODE, exc, recoverable=False)
        log.error("intent_parser_parse_failed", error=str(exc))
        return {"errors": [err], "model_calls": [model_record]}

    log.info(
        "intent_parser_complete",
        ticket_id=ps.ticket_id,
        category=ps.category,
        severity=ps.severity,
    )

    # ── 4. Write RUNNING status to investigation index (best-effort) ──────────
    await write_investigation_running(
        thread_id=thread_id,
        ticket_id=ps.ticket_id,
        ticket_path=state["ticket_path"],
        category=ps.category,
        severity=ps.severity,
        config=config,
    )

    updates: dict = {
        "problem_statement": ps,
        "model_calls": [model_record],
    }

    # ── 5. HITL notice for CRITICAL tickets (non-blocking) ────────────────────
    if ps.severity == "CRITICAL":
        notice = HitlNotice(
            thread_id="",  # thread_id bound in builder via config
            ticket_id=ps.ticket_id,
            reason=f"CRITICAL severity ticket detected — category={ps.category}",
            created_at=datetime.now(timezone.utc),
        )
        updates["hitl_notices"] = [notice]
        log.warning("hitl_notice_created", ticket_id=ps.ticket_id)

    return updates


# ── Helpers ───────────────────────────────────────────────────────────────────

def _read_ticket(path: str) -> tuple[str | None, str]:
    """Read all paragraph text from a .docx file.  Returns (full_text, excerpt)."""
    try:
        doc = Document(Path(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        full_text = "\n".join(paragraphs)[:_MAX_TICKET_CHARS]
        excerpt = full_text[:_EXCERPT_CHARS]
        return full_text, excerpt
    except Exception as exc:
        log.error("docx_read_error", path=path, error=str(exc))
        return None, ""


def _build_problem_statement(
    data: dict,
    excerpt: str,
    config,
) -> ProblemStatement:
    """Construct a validated ProblemStatement from the LLM JSON payload."""
    # Hash PII fields immediately; raw values are discarded
    raw_email = data.get("reporter_email") or ""
    raw_cust = data.get("customer_id") or ""

    symptoms = [
        Symptom(
            description=s.get("description", ""),
            first_observed_at=s.get("first_observed_at"),
            metric_name=s.get("metric_name"),
            observed_value=s.get("observed_value"),
            expected_value=s.get("expected_value"),
        )
        for s in (data.get("symptoms") or [])
    ]

    datasets = [
        AffectedDataset(
            name=d.get("name", ""),
            s3_prefix=d.get("s3_prefix"),
            glue_table=d.get("glue_table"),
            dynamodb_table=d.get("dynamodb_table"),
        )
        for d in (data.get("affected_datasets") or [])
    ]

    return ProblemStatement(
        ticket_id=data.get("ticket_id") or _generate_ticket_id(),
        reporter_email_hash=sha256_hash(raw_email) if raw_email else sha256_hash(""),
        customer_id_hash=sha256_hash(raw_cust) if raw_cust else sha256_hash(""),
        category=data.get("category", "UNKNOWN"),
        severity=data.get("severity", "MEDIUM"),
        symptoms=symptoms,
        affected_datasets=datasets,
        time_window_start=data.get("time_window_start"),
        time_window_end=data.get("time_window_end"),
        raw_ticket_excerpt=excerpt,
        intent_parser_model=config.AGENT_PARSER_MODEL,
        intent_parser_prompt_version=config.AGENT_PROMPT_VERSION,
    )


def _generate_ticket_id() -> str:
    """Fallback ticket ID when the LLM cannot extract one."""
    return f"TKT-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
