"""
graph/builder.py

Assembles the LangGraph StateGraph for the Customer Data Root Cause Agent.

Graph topology:
  START → intent_parser → query_planner → tool_executor → synthesizer
                                 ↑                              ↓
                         (continue)           confidence_router()
                                 ↑                              ↓
                          query_planner ←── "continue"       "finalize"
                                                                ↓
                                                    root_cause_isolator → report_writer → END

Separation of concerns:
  - builder.py   declares WHAT nodes exist and HOW they connect
  - router.py    decides WHICH edge to follow after synthesizer
  - nodes/*.py   implement WHAT each node does

The checkpointer parameter accepts any LangGraph checkpointer (MemorySaver
for dev, DynamoDBSaver for prod). Passing None disables checkpointing.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from graph.router import confidence_router
from utils.config import get_config
from graph.state import InvestigationState
from nodes.intent_parser import intent_parser
from nodes.query_planner import query_planner
from nodes.report_writer import report_writer
from nodes.root_cause_isolator import root_cause_isolator
from nodes.synthesizer import synthesizer
from nodes.tool_executor import tool_executor


def build_graph(checkpointer: Any = None):
    """
    Build and compile the investigation graph.

    Args:
        checkpointer: LangGraph checkpointer for state persistence.
                      Defaults to MemorySaver() (in-memory, dev-only).

    Returns:
        A compiled LangGraph graph ready for ainvoke().
    """
    builder = StateGraph(InvestigationState)

    # ── Register nodes ─────────────────────────────────────────────────────────
    builder.add_node("intent_parser", intent_parser)
    builder.add_node("query_planner", query_planner)
    builder.add_node("tool_executor", tool_executor)
    builder.add_node("synthesizer", synthesizer)
    builder.add_node("root_cause_isolator", root_cause_isolator)
    builder.add_node("report_writer", report_writer)

    # ── Fixed edges ────────────────────────────────────────────────────────────
    builder.add_edge(START, "intent_parser")
    builder.add_edge("intent_parser", "query_planner")
    builder.add_edge("query_planner", "tool_executor")
    builder.add_edge("tool_executor", "synthesizer")
    builder.add_edge("root_cause_isolator", "report_writer")
    builder.add_edge("report_writer", END)

    # ── Conditional edge after synthesizer ────────────────────────────────────
    builder.add_conditional_edges(
        "synthesizer",
        confidence_router,
        {
            "continue": "query_planner",   # replanning loop
            "finalize": "root_cause_isolator",
        },
    )

    if checkpointer is not None:
        cp = checkpointer
    else:
        config = get_config()
        if config.AGENT_USE_DDB_CHECKPOINT:
            from graph.checkpoint import build_checkpointer
            cp = build_checkpointer(config.AGENT_CHECKPOINT_TABLE, config.AGENT_AWS_REGION)
        else:
            cp = MemorySaver()
    return builder.compile(checkpointer=cp)
