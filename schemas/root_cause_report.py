"""
schemas/root_cause_report.py

Final output of the Root Cause Isolator node.  One RootCauseReport per
investigation thread.  Written as a Word .docx by the Report Writer node.

HitlNotice is appended whenever a CRITICAL-severity ticket is processed;
the Report Writer renders all notices as a red banner at the top of the doc.
The agent does NOT pause — it continues generating the report.

ModelCallRecord provides token-level traceability because LangSmith is not
used in v1.0 (see §4.7 of the TechSpec for the 6 debugging gaps this creates).
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HitlNotice(BaseModel):
    """Rendered as a red banner; does not pause agent execution."""

    thread_id: str
    ticket_id: str
    reason: str
    created_at: datetime


class ModelCallRecord(BaseModel):
    """Token-level audit trail replacing LangSmith call logging."""

    model: str
    node: str                  # e.g. "intent_parser", "query_planner"
    prompt_version: str
    input_tokens: int
    output_tokens: int
    duration_ms: int
    called_at: datetime


class ErrorRecord(BaseModel):
    node: str
    error_type: str
    message: str
    recoverable: bool
    occurred_at: datetime


class RootCauseReport(BaseModel):
    thread_id: str
    ticket_id: str
    category: Literal[
        "DATA_FRESHNESS",
        "DATA_QUALITY",
        "SCHEMA_DRIFT",
        "PIPELINE_FAILURE",
        "VOLUME_ANOMALY",
        "UNKNOWN",
    ]
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]

    # Root cause headline — one concise sentence.
    root_cause_summary: str

    # Detailed narrative including evidence chain and timeline.
    detailed_findings: str

    # Actionable steps for the on-call engineer.
    remediation_steps: list[str] = Field(default_factory=list)

    # Post-guard confidence value (after deterministic caps applied).
    confidence: float = Field(ge=0.0, le=1.0)

    # Metadata
    total_iterations: int = Field(ge=0)
    tool_calls_made: int = Field(ge=0)
    model_calls: list[ModelCallRecord] = Field(default_factory=list)
    errors: list[ErrorRecord] = Field(default_factory=list)
    hitl_notices: list[HitlNotice] = Field(default_factory=list)
    generated_at: datetime
    isolator_model: str
    isolator_prompt_version: str
