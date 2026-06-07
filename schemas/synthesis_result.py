"""
schemas/synthesis_result.py

Output of the Synthesizer node.  The Synthesizer reviews all QueryResults
collected so far and decides whether to continue investigating (needs_more_data=True)
or hand off to the Root Cause Isolator.

confidence is the raw LLM-reported value BEFORE the deterministic
confidence guard is applied; the guard caps it in post-processing.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    tool_call_id: str
    summary: str = Field(description="One-sentence synopsis of what this result contributed.")
    signal_strength: float = Field(ge=0.0, le=1.0)


class SynthesisResult(BaseModel):
    iteration: int = Field(ge=1)
    evidence_items: list[EvidenceItem]
    needs_more_data: bool
    follow_up_hypothesis: str | None = Field(
        default=None,
        description="Present only when needs_more_data=True; seeds the next QueryPlan.",
    )
    # Raw LLM confidence before the guard caps it.
    raw_confidence: float = Field(ge=0.0, le=1.0)
    synthesizer_model: str
    synthesizer_prompt_version: str
