"""
tools/base.py

Uniform contract for every AWS tool.  All five tool functions return a
QueryResult TypedDict so the LangGraph state reducer can merge results
from parallel branches without special-casing individual tools.

Canonical result lifecycle:
  1. Tool is called with a ToolCallSpec parameters dict.
  2. Tool wraps its work in asyncio.wait_for() using AGENT_TOOL_TIMEOUT_S.
  3. On success  → status="SUCCESS", data=[...rows...]
  4. On boto3 ClientError → status="FAILURE", error=<message>
  5. On asyncio.TimeoutError → status="TIMEOUT", error="timed out after Ns"

make_result() is the single factory for building a QueryResult so all
fields stay consistent regardless of which tool produced the result.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from typing_extensions import TypedDict


class QueryResult(TypedDict):
    tool_call_id: str
    tool_name: str
    status: Literal["SUCCESS", "FAILURE", "TIMEOUT"]
    executed_at: str           # ISO-8601 UTC
    duration_ms: int
    query_text: str            # human-readable SQL or API description
    parameters: dict[str, Any] # echoed back for audit; never interpolated
    rows_returned: int | None
    data: list[dict[str, Any]]
    error: str | None
    source_arn: str | None     # ARN of the AWS resource queried
    cost_guard_skipped: bool | None  # True when scan estimate exceeded threshold


def make_result(
    *,
    tool_call_id: str | None = None,
    tool_name: str,
    status: Literal["SUCCESS", "FAILURE", "TIMEOUT"],
    start_time: float,
    query_text: str = "",
    parameters: dict[str, Any] | None = None,
    rows_returned: int | None = None,
    data: list[dict[str, Any]] | None = None,
    error: str | None = None,
    source_arn: str | None = None,
    cost_guard_skipped: bool | None = None,
) -> QueryResult:
    """Build a complete QueryResult from tool execution context."""
    return QueryResult(
        tool_call_id=tool_call_id or str(uuid.uuid4()),
        tool_name=tool_name,
        status=status,
        executed_at=datetime.now(timezone.utc).isoformat(),
        duration_ms=int((time.monotonic() - start_time) * 1000),
        query_text=query_text,
        parameters=parameters or {},
        rows_returned=rows_returned,
        data=data or [],
        error=error,
        source_arn=source_arn,
        cost_guard_skipped=cost_guard_skipped,
    )
