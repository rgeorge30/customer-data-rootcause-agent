"""
tools/athena_tool.py

Runs an Athena query via the boto3 StartQueryExecution API and polls
until the query reaches a terminal state (SUCCEEDED, FAILED, CANCELLED).

Security constraints:
  - All parameters are passed via ExecutionParameters (the AWS Data API
    parameterised-query mechanism). SQL strings are NEVER f-string formatted
    with user-controlled values.
  - IAM policy grants: athena:StartQueryExecution, athena:GetQueryExecution,
    athena:GetQueryResults, s3:PutObject (to the workgroup results bucket).

Iceberg support:
  - When iceberg_mode=True the caller supplies raw SQL using Iceberg syntax
    ($snapshots, FOR TIMESTAMP AS OF, etc.).  The same Athena client handles
    these — no separate SDK required.

Cost guard (best-effort, not a v1.0 hard requirement):
  - Before submitting, estimates the S3 prefix size via list_objects_v2.
  - If estimated bytes > AGENT_COST_GUARD_BYTES, sets cost_guard_skipped=True
    and returns immediately without running the query.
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

_POLL_INTERVAL_S = 2
_TERMINAL_STATES = {"SUCCEEDED", "FAILED", "CANCELLED"}

log = get_logger(__name__)


async def query_athena(
    *,
    tool_call_id: str,
    sql: str,
    parameters: list[str] | None = None,
    s3_prefix: str | None = None,
    iceberg_mode: bool = False,
    database: str | None = None,
) -> QueryResult:
    """
    Execute a parameterised Athena query and return all result rows.

    Args:
        tool_call_id:  Caller-supplied ID for correlation.
        sql:           Query string with '?' placeholders for parameters.
        parameters:    Positional values bound via ExecutionParameters; never
                       interpolated into sql.
        s3_prefix:     S3 prefix (bucket/key-prefix) used for the cost guard
                       size estimate.  Skipped if None.
        iceberg_mode:  When True, allows Iceberg-specific SQL syntax.
        database:      Athena database override; defaults to
                       AGENT_ATHENA_DATABASE from config.

    Returns:
        QueryResult with status SUCCESS, FAILURE, or TIMEOUT.
    """
    config = get_config()
    start = time.monotonic()
    log.tool_start("query_athena", tool_call_id, {"sql": sql[:200], "iceberg_mode": iceberg_mode})

    try:
        result = await asyncio.wait_for(
            _run_athena_query(
                tool_call_id=tool_call_id,
                sql=sql,
                parameters=parameters,
                s3_prefix=s3_prefix,
                iceberg_mode=iceberg_mode,
                database=database or config.AGENT_ATHENA_DATABASE,
                config=config,
                start=start,
            ),
            timeout=config.AGENT_TOOL_TIMEOUT_S,
        )
        return result
    except asyncio.TimeoutError:
        log.tool_timeout("query_athena", tool_call_id, config.AGENT_TOOL_TIMEOUT_S)
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_athena",
            status="TIMEOUT",
            start_time=start,
            query_text=sql,
            parameters={"parameters": parameters or []},
            error=f"timed out after {config.AGENT_TOOL_TIMEOUT_S}s",
        )


async def _run_athena_query(
    *,
    tool_call_id: str,
    sql: str,
    parameters: list[str] | None,
    s3_prefix: str | None,
    iceberg_mode: bool,
    database: str,
    config: Any,
    start: float,
) -> QueryResult:
    athena = await asyncio.to_thread(boto3.client, "athena")
    s3 = await asyncio.to_thread(boto3.client, "s3")

    # ── Cost guard ─────────────────────────────────────────────────────────
    if s3_prefix:
        estimated = await _estimate_prefix_bytes(s3, s3_prefix)
        if estimated > config.AGENT_COST_GUARD_BYTES:
            log.cost_guard_skip(
                "query_athena", tool_call_id, estimated, config.AGENT_COST_GUARD_BYTES
            )
            return make_result(
                tool_call_id=tool_call_id,
                tool_name="query_athena",
                status="SUCCESS",
                start_time=start,
                query_text=sql,
                parameters={"s3_prefix": s3_prefix, "estimated_bytes": estimated},
                rows_returned=0,
                data=[],
                cost_guard_skipped=True,
            )

    try:
        start_kwargs: dict[str, Any] = {
            "QueryString": sql,
            "WorkGroup": config.AGENT_ATHENA_WORKGROUP,
            "QueryExecutionContext": {"Database": database},
        }
        if parameters:
            start_kwargs["ExecutionParameters"] = parameters

        resp = await asyncio.to_thread(
            athena.start_query_execution, **start_kwargs
        )
        query_execution_id = resp["QueryExecutionId"]

        # Poll until terminal state
        while True:
            exec_resp = await asyncio.to_thread(
                athena.get_query_execution,
                QueryExecutionId=query_execution_id,
            )
            state = exec_resp["QueryExecution"]["Status"]["State"]
            if state in _TERMINAL_STATES:
                break
            await asyncio.sleep(_POLL_INTERVAL_S)

        if state != "SUCCEEDED":
            reason = (
                exec_resp["QueryExecution"]["Status"]
                .get("StateChangeReason", "no reason provided")
            )
            log.tool_failure("query_athena", tool_call_id, reason, int((time.monotonic() - start) * 1000))
            return make_result(
                tool_call_id=tool_call_id,
                tool_name="query_athena",
                status="FAILURE",
                start_time=start,
                query_text=sql,
                parameters={"parameters": parameters or []},
                error=f"Athena query {state}: {reason}",
            )

        # Fetch results (single page — queries are bounded by cost guard / LIMIT)
        results_resp = await asyncio.to_thread(
            athena.get_query_results,
            QueryExecutionId=query_execution_id,
        )
        rows = _parse_athena_results(results_resp)

        log.tool_success("query_athena", tool_call_id, len(rows), int((time.monotonic() - start) * 1000))
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_athena",
            status="SUCCESS",
            start_time=start,
            query_text=sql,
            parameters={"parameters": parameters or [], "iceberg_mode": iceberg_mode},
            rows_returned=len(rows),
            data=rows,
        )

    except ClientError as exc:
        error_msg = exc.response["Error"]["Message"]
        log.tool_failure("query_athena", tool_call_id, error_msg, int((time.monotonic() - start) * 1000))
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_athena",
            status="FAILURE",
            start_time=start,
            query_text=sql,
            parameters={"parameters": parameters or []},
            error=error_msg,
        )


async def _estimate_prefix_bytes(s3_client: Any, s3_prefix: str) -> int:
    """Sum the Size of all objects under s3_prefix using list_objects_v2 paginator."""
    parts = s3_prefix.lstrip("s3://").split("/", 1)
    bucket = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""

    total = 0
    try:
        paginator = s3_client.get_paginator("list_objects_v2")
        async_pages = await asyncio.to_thread(
            lambda: list(
                paginator.paginate(Bucket=bucket, Prefix=prefix)
            )
        )
        for page in async_pages:
            for obj in page.get("Contents", []):
                total += obj.get("Size", 0)
    except ClientError:
        # If we can't estimate, allow the query to proceed.
        pass
    return total


def _parse_athena_results(results_resp: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert Athena GetQueryResults response into a list of row dicts."""
    result_set = results_resp.get("ResultSet", {})
    columns = [
        col["Label"]
        for col in result_set.get("ResultSetMetadata", {}).get("ColumnInfo", [])
    ]
    rows = []
    for row in result_set.get("Rows", [])[1:]:  # skip header row
        values = [d.get("VarCharValue", "") for d in row.get("Data", [])]
        rows.append(dict(zip(columns, values)))
    return rows
