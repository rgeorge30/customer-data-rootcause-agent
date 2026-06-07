"""
main.py — CLI entry point for Customer_Data_RootCause_Agent.

Usage:
    python main.py <path/to/ticket.docx> [--thread-id <id>]
    python main.py --resume <thread-id>          # resume a previously started run

Exit codes:
    0  investigation completed; confidence >= AGENT_CONFIDENCE_THRESHOLD
    1  investigation failed (unrecoverable error; see stderr)
    2  bad arguments (missing file, invalid path)
    3  investigation completed but confidence < AGENT_CONFIDENCE_THRESHOLD (LOW)
    4  resume failed — thread not found or checkpoint corrupt
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

import structlog

from graph.builder import build_graph
from graph.state import initial_state
from utils.audit_logger import configure_logging, set_context
from utils.config import get_config


async def run_investigation(ticket_path: str, thread_id: str) -> int:
    """
    Start a fresh investigation for the given ticket.

    Returns:
        0  success, confidence above threshold
        1  failure (unrecoverable pipeline error)
        3  success but confidence is LOW (below AGENT_CONFIDENCE_THRESHOLD)
    """
    config = get_config()
    set_context(thread_id=thread_id, node="main")
    log = structlog.get_logger(__name__)

    graph = build_graph()
    state = initial_state(ticket_path, thread_id=thread_id)

    log.info(
        "investigation_start",
        ticket_path=ticket_path,
        thread_id=thread_id,
        prompt_version=config.AGENT_PROMPT_VERSION,
    )

    try:
        final_state = await graph.ainvoke(
            state,
            config={"configurable": {"thread_id": thread_id}},
        )
    except Exception as exc:
        log.error("graph_invoke_failed", error=str(exc))
        print(f"ERROR: Graph execution failed — {exc}", file=sys.stderr)
        return 1

    return _report_outcome(final_state, config)


async def resume_investigation(thread_id: str) -> int:
    """
    Resume a previously started investigation by replaying from the last checkpoint.

    Returns:
        0  success (resumed and completed)
        1  pipeline error during resumed run
        3  completed but LOW confidence
        4  thread not found or checkpoint unreadable
    """
    config = get_config()
    set_context(thread_id=thread_id, node="main")
    log = structlog.get_logger(__name__)

    log.info("investigation_resume_attempt", thread_id=thread_id)

    if not config.AGENT_USE_DDB_CHECKPOINT:
        print(
            "ERROR: --resume requires AGENT_USE_DDB_CHECKPOINT=True "
            "(DynamoDB checkpointing is not enabled).",
            file=sys.stderr,
        )
        return 4

    try:
        graph = build_graph()
        # ainvoke with the existing thread_id will replay from last checkpoint
        final_state = await graph.ainvoke(
            None,  # LangGraph loads from checkpoint when state=None
            config={"configurable": {"thread_id": thread_id}},
        )
    except Exception as exc:
        log.error("resume_failed", thread_id=thread_id, error=str(exc))
        print(f"ERROR: Resume failed — {exc}", file=sys.stderr)
        return 4

    if final_state is None:
        print(f"ERROR: Thread not found in checkpoint store: {thread_id}", file=sys.stderr)
        return 4

    return _report_outcome(final_state, config)


def _report_outcome(final_state: dict, config) -> int:
    """Print investigation outcome and return the appropriate exit code."""
    log = structlog.get_logger(__name__)
    errors = final_state.get("errors") or []
    output_path = final_state.get("output_path")
    report = final_state.get("root_cause_report")

    if errors:
        log.warning("investigation_completed_with_errors", error_count=len(errors))
        for e in errors:
            print(f"  [{e.node}] {e.error_type}: {e.message}", file=sys.stderr)

    if output_path:
        print(f"Report written: {output_path}")
        if report:
            print(f"Root cause:    {report.root_cause_summary}")
            confidence_pct = f"{report.confidence:.0%}"
            print(f"Confidence:    {confidence_pct}")
        log.info(
            "investigation_complete",
            output_path=output_path,
            confidence=report.confidence if report else None,
            iterations=final_state.get("iteration", 0),
        )

        # Exit code 3 when confidence is below the configured threshold
        if report and report.confidence < config.AGENT_CONFIDENCE_THRESHOLD:
            print(
                f"WARNING: Confidence {confidence_pct} is below threshold "
                f"{config.AGENT_CONFIDENCE_THRESHOLD:.0%} — manual review recommended.",
                file=sys.stderr,
            )
            return 3
        return 0

    print("ERROR: No output report was generated.", file=sys.stderr)
    return 1


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Customer Data Root Cause Agent — diagnose data pipeline anomalies."
    )
    # Ticket path is positional but optional so --resume can omit it
    parser.add_argument(
        "ticket",
        nargs="?",
        default=None,
        help="Path to the customer support ticket (.docx). Omit when using --resume.",
    )
    parser.add_argument(
        "--thread-id",
        default=None,
        help="Investigation thread ID for checkpointing (default: random UUID).",
    )
    parser.add_argument(
        "--resume",
        metavar="THREAD_ID",
        default=None,
        help="Resume a previously interrupted investigation by its thread ID.",
    )
    args = parser.parse_args()

    # ── Resume mode ────────────────────────────────────────────────────────────
    if args.resume:
        exit_code = asyncio.run(resume_investigation(args.resume))
        sys.exit(exit_code)

    # ── New investigation mode ─────────────────────────────────────────────────
    if not args.ticket:
        parser.error("ticket path is required unless --resume is specified.")

    ticket_path = Path(args.ticket)
    if not ticket_path.exists():
        print(f"ERROR: Ticket file not found: {ticket_path}", file=sys.stderr)
        sys.exit(2)
    if ticket_path.suffix.lower() != ".docx":
        print(f"ERROR: Expected a .docx file, got: {ticket_path.suffix}", file=sys.stderr)
        sys.exit(2)

    thread_id = args.thread_id or str(uuid.uuid4())
    exit_code = asyncio.run(run_investigation(str(ticket_path), thread_id))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
