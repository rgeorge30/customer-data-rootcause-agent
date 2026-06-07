"""tests/unit/test_graph_state.py — InvestigationState and initial_state()"""
from __future__ import annotations

import pytest

from graph.state import InvestigationState, initial_state


@pytest.mark.unit
def test_initial_state_has_required_keys():
    """initial_state must populate all TypedDict keys."""
    state = initial_state("tickets/sample.docx")
    required = {
        "ticket_path", "thread_id", "problem_statement", "query_plan",
        "synthesis_result", "root_cause_report", "output_path",
        "iteration", "tool_results", "hitl_notices", "model_calls", "errors",
    }
    assert required.issubset(state.keys())


@pytest.mark.unit
def test_initial_state_defaults():
    """All nullable fields default to None; lists to empty; iteration to 0."""
    state = initial_state("tickets/sample.docx")
    assert state["ticket_path"] == "tickets/sample.docx"
    assert state["thread_id"] == ""
    assert state["problem_statement"] is None
    assert state["query_plan"] is None
    assert state["synthesis_result"] is None
    assert state["root_cause_report"] is None
    assert state["output_path"] is None
    assert state["iteration"] == 0
    assert state["tool_results"] == []
    assert state["hitl_notices"] == []
    assert state["model_calls"] == []
    assert state["errors"] == []


@pytest.mark.unit
def test_initial_state_different_paths():
    """Two separate calls must not share mutable state."""
    s1 = initial_state("a.docx")
    s2 = initial_state("b.docx")
    s1["tool_results"].append({"x": 1})
    assert s2["tool_results"] == []
    assert s1["ticket_path"] != s2["ticket_path"]


@pytest.mark.unit
def test_state_is_dict_subtype():
    """initial_state returns a plain dict (TypedDict at runtime)."""
    state = initial_state("t.docx")
    assert isinstance(state, dict)
