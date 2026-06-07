"""
graph/state.py

InvestigationState is the single shared context that flows through every
LangGraph node.  All fields are either plain values (replaced on update)
or list fields annotated with operator.add (accumulated across iterations).

Reducer semantics:
  - Annotated[list[X], add]  → returned lists are CONCATENATED with existing
  - All other fields          → returned value REPLACES the existing value

InvestigationState is passed as a read-only snapshot into each node; nodes
return a dict of partial updates, never the full state.
"""

from __future__ import annotations

from operator import add
from typing import Annotated

from typing_extensions import TypedDict

from schemas.problem_statement import ProblemStatement
from schemas.query_plan import QueryPlan
from schemas.root_cause_report import ErrorRecord, HitlNotice, ModelCallRecord, RootCauseReport
from schemas.synthesis_result import SynthesisResult
from tools.base import QueryResult


class InvestigationState(TypedDict):
    # ── Inputs ────────────────────────────────────────────────────────────────
    ticket_path: str
    thread_id: str   # LangGraph thread ID; "" in test mode (skips all DDB writes)

    # ── Node outputs (replaced each update) ──────────────────────────────────
    problem_statement: ProblemStatement | None
    query_plan: QueryPlan | None
    synthesis_result: SynthesisResult | None
    root_cause_report: RootCauseReport | None
    output_path: str | None

    # ── Loop control ──────────────────────────────────────────────────────────
    # Incremented by query_planner each time a plan is issued.
    iteration: int

    # ── Accumulated across iterations (add reducer = list concat) ─────────────
    tool_results: Annotated[list[QueryResult], add]
    hitl_notices: Annotated[list[HitlNotice], add]
    model_calls: Annotated[list[ModelCallRecord], add]
    errors: Annotated[list[ErrorRecord], add]


def initial_state(ticket_path: str, thread_id: str = "") -> InvestigationState:
    """Return a zeroed-out state for a fresh investigation thread."""
    return InvestigationState(
        ticket_path=ticket_path,
        thread_id=thread_id,
        problem_statement=None,
        query_plan=None,
        synthesis_result=None,
        root_cause_report=None,
        output_path=None,
        iteration=0,
        tool_results=[],
        hitl_notices=[],
        model_calls=[],
        errors=[],
    )
