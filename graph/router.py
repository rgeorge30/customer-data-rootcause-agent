"""
graph/router.py

Conditional edge logic that runs after the Synthesizer node.
Encapsulated here so builder.py stays declarative and routing logic
can be unit-tested independently of the graph assembly.

Routing outcomes:
  "continue"  → back to query_planner for another iteration (replan)
  "finalize"  → forward to root_cause_isolator (produce final answer)

Three conditions force "finalize":
  1. needs_more_data is False      — Synthesizer is satisfied
  2. iteration >= max_iterations   — Hard ceiling reached; forced resolution
  3. synthesis_result is None      — Synthesizer node failed; safe exit
"""

from __future__ import annotations

from graph.state import InvestigationState
from utils.config import get_config


def confidence_router(state: InvestigationState) -> str:
    """
    Return "continue" or "finalize" based on synthesis result and iteration.

    This function is registered as a conditional edge in graph/builder.py.
    It is called synchronously by LangGraph after the synthesizer node completes.
    """
    config = get_config()
    synthesis = state.get("synthesis_result")

    # Guard: if synthesis is missing (node errored), exit safely
    if synthesis is None:
        return "finalize"

    # Force-resolve when the iteration ceiling is reached
    if state["iteration"] >= config.AGENT_MAX_ITERATIONS:
        return "finalize"

    # Normal routing: respect the Synthesizer's recommendation
    return "continue" if synthesis.needs_more_data else "finalize"
