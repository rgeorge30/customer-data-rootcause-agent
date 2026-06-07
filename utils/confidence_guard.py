"""
utils/confidence_guard.py

Deterministic post-LLM confidence adjustment.

The LLM reports a raw confidence value; this module applies two hard caps
based on observable evidence quality rather than the model's self-assessment:

  1. Source count cap  — fewer than AGENT_GUARD_MIN_SOURCES successful tool
     results means the evidence base is too thin; cap at AGENT_GUARD_LOW_CAP.
  2. Row count cap     — fewer than AGENT_GUARD_MIN_ROWS total rows across all
     successful results means there is insufficient data to be confident;
     cap at AGENT_GUARD_ROW_CAP.

Both caps can apply; the minimum of all applicable caps is returned.
The guard NEVER raises the confidence above the raw value — it only lowers it.
"""

from __future__ import annotations

import structlog

from tools.base import QueryResult
from utils.config import AgentConfig

log = structlog.get_logger(__name__)


def apply_confidence_guard(
    raw_confidence: float,
    tool_results: list[QueryResult],
    config: AgentConfig,
) -> float:
    """
    Apply deterministic caps and return the adjusted confidence score.

    Args:
        raw_confidence: Value in [0, 1] reported by the Synthesizer LLM.
        tool_results:   All QueryResult objects collected in this thread.
        config:         AgentConfig with guard thresholds.

    Returns:
        Adjusted confidence in [0, 1].  Never higher than raw_confidence.
    """
    successful = [r for r in tool_results if r["status"] == "SUCCESS"]
    source_count = len(successful)
    total_rows = sum(r["rows_returned"] or 0 for r in successful)

    capped = raw_confidence
    reasons: list[str] = []

    if source_count < config.AGENT_GUARD_MIN_SOURCES:
        if capped > config.AGENT_GUARD_LOW_CAP:
            capped = config.AGENT_GUARD_LOW_CAP
            reasons.append(
                f"source_count={source_count} < min={config.AGENT_GUARD_MIN_SOURCES}"
            )

    if total_rows < config.AGENT_GUARD_MIN_ROWS:
        if capped > config.AGENT_GUARD_ROW_CAP:
            capped = config.AGENT_GUARD_ROW_CAP
            reasons.append(
                f"total_rows={total_rows} < min={config.AGENT_GUARD_MIN_ROWS}"
            )

    if reasons:
        log.info(
            "confidence_guard_applied",
            raw_confidence=raw_confidence,
            adjusted_confidence=capped,
            reasons=reasons,
        )

    return capped
