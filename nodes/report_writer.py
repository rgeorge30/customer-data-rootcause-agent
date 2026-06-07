"""
nodes/report_writer.py

Report Writer node — final node in the graph.

Consumes RootCauseReport + state metadata and produces a Microsoft Word
.docx file.  The output path is stored in state['output_path'].

Document structure:
  1. HITL banner (red highlighted paragraph) — ONLY when hitl_notices present
  2. Title + metadata table
  3. Executive Summary
  4. Root Cause
  5. Detailed Findings
  6. Remediation Steps
  7. Evidence Summary (tool results)
  8. Technical Appendix (model calls, errors)

Confidence tier determines the section header colour:
  >= AGENT_CONFIDENCE_THRESHOLD  → GREEN (high confidence)
  >= 0.50                        → AMBER (medium confidence)
  < 0.50                         → RED   (low confidence)
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import structlog
from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

from graph.state import InvestigationState
from nodes.base import make_error_record
from schemas.root_cause_report import RootCauseReport
from infra.write_investigation_index import write_investigation_completed
from utils.audit_logger import set_context
from utils.config import get_config

log = structlog.get_logger(__name__)

_NODE = "report_writer"


async def report_writer(state: InvestigationState) -> dict:
    """
    LangGraph node: RootCauseReport → .docx file on disk.

    Returns {"output_path": str} on success, {"errors": [...]} on failure.
    The output file is written to the same directory as the input ticket
    with a timestamped filename.
    """
    set_context(node=_NODE)
    config = get_config()
    report = state.get("root_cause_report")

    if report is None:
        err = make_error_record(_NODE, ValueError("No RootCauseReport in state"), recoverable=False)
        log.error("report_writer_no_report")
        return {"errors": [err]}

    thread_id = state.get("thread_id", "")
    output_path = _derive_output_path(state["ticket_path"], report.ticket_id)

    try:
        doc = _build_document(report, state, config)
        doc.save(output_path)
        log.info("report_writer_complete", output_path=output_path)
        await write_investigation_completed(
            thread_id=thread_id,
            status="COMPLETED",
            output_path=output_path,
            confidence=report.confidence,
            error_summary=None,
            config=config,
        )
        return {"output_path": output_path}
    except Exception as exc:
        err = make_error_record(_NODE, exc, recoverable=False)
        log.error("report_writer_save_failed", error=str(exc))
        await write_investigation_completed(
            thread_id=thread_id,
            status="FAILED",
            output_path=None,
            confidence=None,
            error_summary=str(exc)[:500],
            config=config,
        )
        return {"errors": [err]}


# ── Document construction ─────────────────────────────────────────────────────

def _build_document(
    report: RootCauseReport,
    state: InvestigationState,
    config,
) -> Document:
    doc = Document()
    _set_default_style(doc)

    # 1. HITL banner (must be first paragraph)
    hitl_notices = state.get("hitl_notices") or []
    if hitl_notices:
        for notice in hitl_notices:
            _add_hitl_banner(doc, notice.reason)

    # 2. Title
    title = doc.add_heading("Root Cause Investigation Report", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 3. Metadata table
    _add_metadata_table(doc, report)

    # 4. Confidence tier notice
    _add_confidence_notice(doc, report.confidence, config)

    # 5. Executive Summary
    doc.add_heading("Executive Summary", level=1)
    doc.add_paragraph(report.root_cause_summary)

    # 6. Detailed Findings
    doc.add_heading("Detailed Findings", level=1)
    doc.add_paragraph(report.detailed_findings)

    # 7. Remediation Steps
    doc.add_heading("Remediation Steps", level=1)
    if report.remediation_steps:
        for i, step in enumerate(report.remediation_steps, 1):
            doc.add_paragraph(f"{i}. {step}")
    else:
        doc.add_paragraph("No specific remediation steps identified.")

    # 8. Evidence Summary
    tool_results = state.get("tool_results") or []
    if tool_results:
        doc.add_heading("Evidence Summary", level=1)
        _add_evidence_table(doc, tool_results)

    # 9. Technical Appendix
    doc.add_heading("Technical Appendix", level=1)
    _add_appendix(doc, report)

    return doc


def _add_hitl_banner(doc: Document, reason: str) -> None:
    """Render a red highlighted paragraph as the HITL notice banner."""
    para = doc.add_paragraph()
    run = para.add_run(f"⚠ HUMAN REVIEW REQUIRED — {reason}")
    run.bold = True
    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    run.font.size = Pt(12)
    # Red paragraph background via XML shading
    pPr = para._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "C00000")
    pPr.append(shd)


def _add_metadata_table(doc: Document, report: RootCauseReport) -> None:
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    rows = [
        ("Ticket ID", report.ticket_id),
        ("Category", report.category),
        ("Severity", report.severity),
        ("Confidence", f"{report.confidence:.0%}"),
        ("Iterations", str(report.total_iterations)),
        ("Tool Calls", str(report.tool_calls_made)),
        ("Generated At", report.generated_at.strftime("%Y-%m-%d %H:%M UTC")),
        ("Isolator Model", report.isolator_model),
        ("Prompt Version", report.isolator_prompt_version),
    ]
    hdr = table.rows[0].cells
    hdr[0].text = "Field"
    hdr[1].text = "Value"
    for label, value in rows:
        row = table.add_row()
        row.cells[0].text = label
        row.cells[1].text = value
    doc.add_paragraph()  # spacing


def _add_confidence_notice(doc: Document, confidence: float, config) -> None:
    threshold = config.AGENT_CONFIDENCE_THRESHOLD
    if confidence >= threshold:
        tier, colour = "HIGH", "green"
    elif confidence >= 0.50:
        tier, colour = "MEDIUM", "amber"
    else:
        tier, colour = "LOW", "red"
    para = doc.add_paragraph()
    run = para.add_run(f"Confidence: {confidence:.0%} ({tier})")
    run.bold = True
    if colour == "green":
        run.font.color.rgb = RGBColor(0x00, 0x70, 0x00)
    elif colour == "amber":
        run.font.color.rgb = RGBColor(0xC0, 0x80, 0x00)
    else:
        run.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)


def _add_evidence_table(doc: Document, tool_results: list) -> None:
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "Tool"
    hdr[1].text = "Status"
    hdr[2].text = "Rows"
    hdr[3].text = "Duration (ms)"
    for r in tool_results:
        row = table.add_row()
        row.cells[0].text = r.get("tool_name", "")
        row.cells[1].text = r.get("status", "")
        row.cells[2].text = str(r.get("rows_returned") or 0)
        row.cells[3].text = str(r.get("duration_ms") or 0)
    doc.add_paragraph()


def _add_appendix(doc: Document, report: RootCauseReport) -> None:
    # Model calls
    doc.add_heading("Model Calls", level=2)
    if report.model_calls:
        for mc in report.model_calls:
            doc.add_paragraph(
                f"  {mc.node} | {mc.model} | in={mc.input_tokens} out={mc.output_tokens} "
                f"| {mc.duration_ms}ms | {mc.called_at.strftime('%H:%M:%S UTC')}"
            )
    else:
        doc.add_paragraph("  No model calls recorded.")

    # Errors
    if report.errors:
        doc.add_heading("Errors Encountered", level=2)
        for e in report.errors:
            doc.add_paragraph(
                f"  [{e.node}] {e.error_type}: {e.message} "
                f"(recoverable={e.recoverable})"
            )


def _set_default_style(doc: Document) -> None:
    """Set readable font defaults for the document body."""
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)


def _derive_output_path(ticket_path: str, ticket_id: str) -> str:
    """Build the output .docx path next to the input ticket file."""
    ticket_dir = Path(ticket_path).parent
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_id = ticket_id.replace("/", "-").replace("\\", "-")
    return str(ticket_dir / f"CDRCA_Report_{safe_id}_{ts}.docx")
