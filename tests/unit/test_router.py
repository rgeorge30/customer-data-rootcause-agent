"""tests/unit/test_router.py — confidence_router routing logic"""
from __future__ import annotations

import pytest

from graph.router import confidence_router
from graph.state import initial_state
from schemas.synthesis_result import SynthesisResult


def _make_synthesis(needs_more_data: bool, raw_confidence: float = 0.5) -> SynthesisResult:
    return SynthesisResult(
        iteration=1,
        evidence_items=[],
        needs_more_data=needs_more_data,
        follow_up_hypothesis="dig deeper" if needs_more_data else None,
        raw_confidence=raw_confidence,
        synthesizer_model="claude-haiku-4-5",
        synthesizer_prompt_version="v1",
    )


@pytest.mark.unit
def test_router_continues_when_needs_more_data(agent_config):
    state = initial_state("t.docx")
    state["iteration"] = 1
    state["synthesis_result"] = _make_synthesis(needs_more_data=True)
    assert confidence_router(state) == "continue"


@pytest.mark.unit
def test_router_finalizes_when_satisfied(agent_config):
    state = initial_state("t.docx")
    state["iteration"] = 1
    state["synthesis_result"] = _make_synthesis(needs_more_data=False)
    assert confidence_router(state) == "finalize"


@pytest.mark.unit
def test_router_finalizes_at_max_iterations(agent_config):
    """Even with needs_more_data=True, forced resolution at max iterations."""
    state = initial_state("t.docx")
    state["iteration"] = agent_config.AGENT_MAX_ITERATIONS  # == 3
    state["synthesis_result"] = _make_synthesis(needs_more_data=True)
    assert confidence_router(state) == "finalize"


@pytest.mark.unit
def test_router_finalizes_when_synthesis_none(agent_config):
    """Missing synthesis_result (node error) → safe finalize, never loops."""
    state = initial_state("t.docx")
    state["iteration"] = 1
    state["synthesis_result"] = None
    assert confidence_router(state) == "finalize"


@pytest.mark.unit
def test_router_below_max_iterations_can_continue(agent_config):
    state = initial_state("t.docx")
    state["iteration"] = agent_config.AGENT_MAX_ITERATIONS - 1
    state["synthesis_result"] = _make_synthesis(needs_more_data=True)
    assert confidence_router(state) == "continue"
