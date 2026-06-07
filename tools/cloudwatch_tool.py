"""
tools/cloudwatch_tool.py

Searches CloudWatch Logs for error patterns in pipeline job log groups.

IAM policy: logs:FilterLogEvents, logs:DescribeLogGroups (read-only).

The tool uses filter_log_events with a filterPattern string (a CloudWatch
filter expression, not user SQL).  Results are limited to MAX_EVENTS to
avoid returning multi-MB log streams into agent state.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import boto3
from botocore.exceptions import ClientError

from tools.base import QueryResult, make_result
from utils.audit_logger import get_logger
from utils.config import get_config

MAX_EVENTS = 200

log = get_logger(__name__)


async def query_cloudwatch(
    *,
    tool_call_id: str,
    log_group_name: str,
    filter_pattern: str,
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
    log_stream_name_prefix: str | None = None,
) -> QueryResult:
    """
    Search CloudWatch Logs using a filter pattern.

    Args:
        tool_call_id:            Caller-supplied ID for correlation.
        log_group_name:          CloudWatch Log Group to search.
        filter_pattern:          CloudWatch filter syntax (e.g. "ERROR", "[t, l=ERROR, ...]").
        start_time_ms:           Epoch milliseconds for start of search window.
        end_time_ms:             Epoch milliseconds for end of search window.
        log_stream_name_prefix:  Optional prefix to narrow which log streams are searched.

    Returns:
        QueryResult.  Each row in data:
          {timestamp_ms, log_stream, message, ingestion_time_ms}
    """
    config = get_config()
    start = time.monotonic()
    log.tool_start(
        "query_cloudwatch",
        tool_call_id,
        {
            "log_group_name": log_group_name,
            "filter_pattern": filter_pattern[:100],
        },
    )

    try:
        result = await asyncio.wait_for(
            _search_log_events(
                tool_call_id=tool_call_id,
                log_group_name=log_group_name,
                filter_pattern=filter_pattern,
                start_time_ms=start_time_ms,
                end_time_ms=end_time_ms,
                log_stream_name_prefix=log_stream_name_prefix,
                start=start,
            ),
            timeout=config.AGENT_TOOL_TIMEOUT_S,
        )
        return result
    except asyncio.TimeoutError:
        log.tool_timeout("query_cloudwatch", tool_call_id, config.AGENT_TOOL_TIMEOUT_S)
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_cloudwatch",
            status="TIMEOUT",
            start_time=start,
            query_text=f"FilterLogEvents {log_group_name} pattern={filter_pattern[:80]}",
            parameters={"log_group_name": log_group_name},
            error=f"timed out after {config.AGENT_TOOL_TIMEOUT_S}s",
        )


async def _search_log_events(
    *,
    tool_call_id: str,
    log_group_name: str,
    filter_pattern: str,
    start_time_ms: int | None,
    end_time_ms: int | None,
    log_stream_name_prefix: str | None,
    start: float,
) -> QueryResult:
    cw_logs = await asyncio.to_thread(boto3.client, "logs")
    query_text = f"FilterLogEvents {log_group_name} pattern={filter_pattern[:80]}"

    kwargs: dict[str, Any] = {
        "logGroupName": log_group_name,
        "filterPattern": filter_pattern,
        "limit": MAX_EVENTS,
    }
    if start_time_ms is not None:
        kwargs["startTime"] = start_time_ms
    if end_time_ms is not None:
        kwargs["endTime"] = end_time_ms
    if log_stream_name_prefix:
        kwargs["logStreamNamePrefix"] = log_stream_name_prefix

    try:
        resp = await asyncio.to_thread(cw_logs.filter_log_events, **kwargs)
        events = resp.get("events", [])
        rows = [
            {
                "timestamp_ms": e.get("timestamp"),
                "log_stream": e.get("logStreamName"),
                "message": e.get("message", "").strip(),
                "ingestion_time_ms": e.get("ingestionTime"),
            }
            for e in events
        ]

        log.tool_success(
            "query_cloudwatch",
            tool_call_id,
            len(rows),
            int((time.monotonic() - start) * 1000),
        )
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_cloudwatch",
            status="SUCCESS",
            start_time=start,
            query_text=query_text,
            parameters={
                "log_group_name": log_group_name,
                "filter_pattern": filter_pattern,
            },
            rows_returned=len(rows),
            data=rows,
        )

    except ClientError as exc:
        error_msg = exc.response["Error"]["Message"]
        log.tool_failure(
            "query_cloudwatch",
            tool_call_id,
            error_msg,
            int((time.monotonic() - start) * 1000),
        )
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_cloudwatch",
            status="FAILURE",
            start_time=start,
            query_text=query_text,
            parameters={"log_group_name": log_group_name},
            error=error_msg,
        )
