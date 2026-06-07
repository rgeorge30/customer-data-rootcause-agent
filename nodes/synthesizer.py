"""
nodes/synthesizer.py

Synthesizer node — reviews ALL tool results collected so far and decides
whether to continue investigating (needs_more_data) or hand off to the
Root Cause Isolator.

The confidence guard is applied to raw_confidence AFTER the LLM responds.
The guard-capped value is NOT stored in SynthesisResult (transparency:
raw_confidence stays raw); it is only used to log a warning and inform
the RootCauseIsolator via state context.

On error, the node returns needs_more_data=False to ensure the graph
always reaches a terminal state rather than looping indefinitely.
"""

from __future__ import annotations

import json

import structlog

from graph.state import InvestigationState
from nodes.base import call_llm_with_retry, extract_json, make_error_record
from prompts.synthesizer import SYNTHESIZER_SYSTEM
from schemas.synthesis_result import EvidenceItem, SynthesisResult
from utils.audit_logger import set_context
from utils.confidence_guard import apply_confidence_guard
from utils.config import get_config

log = structlog.get_logger(__name__)

_NODE = "synthesizer"


async def synthesizer(state: InvestigationState) -> dict:
    """
    LangGraph node: tool_results → SynthesisResult.

    Returns partial state update {"synthesis_result": ..., "model_calls": [...]}.
    On error: {"synthesis_result": <safe fallback>, "errors": [...]}.
    """
    set_context(node=_NODE)
    config = get_config()

    tool_results = state.get("tool_results") or []
    user_msg = _build_user_message(tool_results, state["iteration"])

    try:
        raw_text, model_record = await call_llm_with_retry(
            model=config.AGENT_SYNTHESIZER_MODEL,
            node=_NODE,
            system=SYNTHESIZER_SYSTEM,
            user_message=user_msg,
            max_tokens=1024,
        )
    except Exception as exc:
        err = make_error_record(_NODE, exc, recoverable=True)
        log.error("synthesizer_llm_failed", error=str(exc))
        # Safe fallback: finalize with low confidence
        fallback = _safe_fallback(state["iteration"], config)
        return {"synthesis_result": fallback, "errors": [err]}

    try:
        data = extract_json(raw_text)
        synthesis = _build_synthesis_result(data, state["iteration"], config)
    except Exception as exc:
        err = make_error_record(_NODE, exc, recoverable=True)
        log.error("synthesizer_parse_failed", error=str(exc))
        fallback = _safe_fallback(state["iteration"], config)
        return {"synthesis_result": fallback, "errors": [err], "model_calls": [model_record]}

    # Apply confidence guard (log only; raw_confidence stored as-is)
    guarded = apply_confidence_guard(synthesis.raw_confidence, tool_results, config)
    if guarded < synthesis.raw_confidence:
        log.info(
            "synthesizer_confidence_guarded",
            raw=synthesis.raw_confidence,
            guarded=guarded,
        )

    log.info(
        "synthesizer_complete",
        iteration=state["iteration"],
        needs_more_data=synthesis.needs_more_data,
        raw_confidence=synthesis.raw_confidence,
    )
    return {"synthesis_result": synthesis, "model_calls": [model_record]}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_user_message(tool_results: list, iteration: int) -> str:
    """Summarise tool results for the LLM; cap payload size."""
    lines = [f"Investigation iteration: {iteration}", "Tool results:"]
    for r in tool_results:
        status = r.get("status", "UNKNOWN")
        name = r.get("tool_name", "")
        rows = r.get("rows_returned", 0)
        err = r.get("error")
        if status == "SUCCESS":
            # Include first 3 data rows to keep context window bounded
            preview = json.dumps(r.get("data", [])[:3], default=str)[:500]
            lines.append(f"  [{r['tool_call_id']}] {name} → {rows} rows: {preview}")
        else:
            lines.append(f"  [{r['tool_call_id']}] {name} → {status}: {err}")
    return "\n".join(lines)


def _build_synthesis_result(data: dict, iteration: int, config) -> SynthesisResult:
    evidence_items = [
        EvidenceItem(
            tool_call_id=e.get("tool_call_id", ""),
            summary=e.get("summary", ""),
            signal_strength=float(e.get("signal_strength", 0.0)),
        )
        for e in (data.get("evidence_items") or [])
    ]
    return SynthesisResult(
        iteration=iteration,
        evidence_items=evidence_items,
        needs_more_data=bool(data.get("needs_more_data", False)),
        follow_up_hypothesis=data.get("follow_up_hypothesis") or None,
        raw_confidence=float(data.get("raw_confidence", 0.0)),
        synthesizer_model=config.AGENT_SYNTHESIZER_MODEL,
        synthesizer_prompt_version=config.AGENT_PROMPT_VERSION,
    )


def _safe_fallback(iteration: int, config) -> SynthesisResult:
    """Safe fallback when the LLM call or parsing fails."""
    return SynthesisResult(
        iteration=iteration,
        evidence_items=[],
        needs_more_data=False,
        follow_up_hypothesis=None,
        raw_confidence=0.0,
        synthesizer_model=config.AGENT_SYNTHESIZER_MODEL,
        synthesizer_prompt_version=config.AGENT_PROMPT_VERSION,
    )
