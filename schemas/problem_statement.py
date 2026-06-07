"""
schemas/problem_statement.py

Output of the Intent Parser node.  Represents the structured interpretation
of a raw customer support ticket, ready to be handed to the Query Planner.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class Symptom(BaseModel):
    description: str
    first_observed_at: datetime | None = None
    metric_name: str | None = None
    observed_value: float | None = None
    expected_value: float | None = None


class AffectedDataset(BaseModel):
    name: str
    s3_prefix: str | None = None
    glue_table: str | None = None
    dynamodb_table: str | None = None


class ProblemStatement(BaseModel):
    """Structured root of the investigation produced from the raw ticket text."""

    ticket_id: str
    reporter_email_hash: str = Field(
        description="SHA-256 hex digest of the reporter's email; raw value is never stored."
    )
    customer_id_hash: str = Field(
        description="SHA-256 hex digest of customer_id; raw value is never stored."
    )
    # One of the five data pipeline anomaly categories, or UNKNOWN when the
    # Intent Parser cannot map the ticket to a known category.
    category: Literal[
        "DATA_FRESHNESS",
        "DATA_QUALITY",
        "SCHEMA_DRIFT",
        "PIPELINE_FAILURE",
        "VOLUME_ANOMALY",
        "UNKNOWN",
    ]
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    symptoms: list[Symptom] = Field(default_factory=list)
    affected_datasets: list[AffectedDataset] = Field(default_factory=list)
    time_window_start: datetime | None = None
    time_window_end: datetime | None = None
    raw_ticket_excerpt: str = Field(
        description="First 500 chars of the ticket body; used in the output doc header."
    )
    intent_parser_model: str
    intent_parser_prompt_version: str
