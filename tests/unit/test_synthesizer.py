"""tests/unit/test_synthesizer.py — Synthesizer node (LLM mocked)"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from graph.state import initial_state
from nodes.synthesizer import synthesizer
from schemas.root_cause_report import ModelCallRecord
from tools.base import make_result


def _model_record(node: str = "synthesizer") -> ModelCallRecord:
    return ModelCallRecord(
        model="claude-haiku-4-5",
        node=node,
        prompt_version="v1",
        input_tokens=80,
        output_tokens=40,
        duration_ms=80,
        called_at=datetime.now(timezone.utc),
    )


def _result(tc_id: str, rows: int = 10) -> dict:
    return make_result(
        tool_call_id=tc_id,
        tool_name="query_dynamodb",
        status="SUCCESS",
        start_time=time.monotonic() - 0.1,
        rows_returned=rows,
        data=[{"x": i} for i in range(rows)],
    )


_NEEDS_MORE = json.dumps({
    "evidence_items": [{"tool_call_id": "tc-001", "summary": "partial data", "signal_strength": 0.5}],
    "needs_more_data": True,
    "follow_up_hypothesis": "Check CloudWatch for errors",
    "raw_confidence": 0.55,
})

_FINALIZE = json.dumps({
    "evidence_items": [{"tool_call_id": "tc-001", "summary": "job failed with AccessDenied", "signal_strength": 0.9}],
    "needs_more_data": False,
    "follow_up_hypothesis": None,
    "raw_confidence": 0.88,
})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_synthesizer_needs_more_data(agent_config):
    """Synthesizer returns needs_more_data=True with follow-up hypothesis."""
    state = initial_state("t.docx")
    state["iteration"] = 1
    state["tool_results"] = [_result("tc-001")]

    with patch("nodes.synthesizer.call_llm_with_retry",
               new=AsyncMock(return_value=(_NEEDS_MORE, _model_record()))):
        with patch("nodes.synthesizer.get_config", return_value=agent_config):
            updates = await synthesizer(state)

    sr = updates["synthesis_result"]
    assert sr.needs_more_data is True
    assert sr.follow_up_hypothesis == "Check CloudWatch for errors"
    assert sr.raw_confidence == 0.55


@pytest.mark.unit
@pytest.mark.asyncio
async def test_synthesizer_finalize(agent_config):
    """Synthesizer returns needs_more_data=False when evidence is sufficient."""
    state = initial_state("t.docx")
    state["iteration"] = 1
    state["tool_results"] = [_result("tc-001", rows=15), _result("tc-002", rows=20)]

    with patch("nodes.synthesizer.call_llm_with_retry",
               new=AsyncMock(return_value=(_FINALIZE, _model_record()))):
        with patch("nodes.synthesizer.get_config", return_value=agent_config):
            updates = await synthesizer(state)

    sr = updates["synthesis_result"]
    assert sr.needs_more_data is False
    assert sr.raw_confidence == 0.88


@pytest.mark.unit
@pytest.mark.asyncio
async def test_synthesizer_llm_failure_returns_safe_fallback(agent_config):
    """LLM failure must return a safe SynthesisResult (needs_more_data=False), not raise."""
    import anthropic as _anthropic
    state = initial_state("t.docx")
    state["iteration"] = 1
    state["tool_results"] = [_result("tc-001")]

    with patch("nodes.synthesizer.call_llm_with_retry",
               new=AsyncMock(side_effect=_anthropic.APITimeoutError(request=MagicMock()))):
        with patch("nodes.synthesizer.get_config", return_value=agent_config):
            updates = await synthesizer(state)

    sr = updates["synthesis_result"]
    # Fallback must finalize (not loop forever)
    assert sr.needs_more_data is False
    assert sr.raw_confidence == 0.0
    assert len(updates.get("errors", [])) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_synthesizer_confidence_guard_applied(agent_config):
    """With only 1 successful source and 3 rows, guard logs a warning (raw stored as-is)."""
    high_conf = json.dumps({
        "evidence_items": [{"tool_call_id": "tc-001", "summary": "strong signal", "signal_strength": 0.95}],
        "needs_more_data": False,
        "follow_up_hypothesis": None,
        "raw_confidence": 0.95,
    })
    state = initial_state("t.docx")
    state["iteration"] = 1
    state["tool_results"] = [_result("tc-001", rows=3)]  # 1 source, 3 rows — both guards fire

    with patch("nodes.synthesizer.call_llm_with_retry",
               new=AsyncMock(return_value=(high_conf, _model_record()))):
        with patch("nodes.synthesizer.get_config", return_value=agent_config):
            updates = await synthesizer(state)

    sr = updates["synthesis_result"]
    # raw_confidence stored as-is in SynthesisResult; guard is log-only at this stage
    assert sr.raw_confidence == 0.95
