"""
tools/dynamodb_tool.py

Queries DynamoDB pipeline job metadata tables to surface failed runs,
missing checkpoints, and SLA breach evidence.

Security constraints:
  - All filter values are bound via boto3 Key() and Attr() ConditionExpression
    objects.  Raw filter strings are NEVER constructed via string formatting.
  - IAM policy: dynamodb:Query, dynamodb:GetItem (read-only).

The tool performs a DynamoDB Query (not Scan) so access patterns must
align with PK/SK structure.  Pass index_name to target a GSI.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import boto3
from boto3.dynamodb.conditions import Attr, Key
from botocore.exceptions import ClientError

from tools.base import QueryResult, make_result
from utils.audit_logger import get_logger
from utils.config import get_config

log = get_logger(__name__)


async def query_dynamodb(
    *,
    tool_call_id: str,
    table_name: str,
    pk_name: str,
    pk_value: str,
    sk_name: str | None = None,
    sk_begins_with: str | None = None,
    filter_attr: str | None = None,
    filter_value: Any = None,
    index_name: str | None = None,
    limit: int = 100,
) -> QueryResult:
    """
    Execute a DynamoDB Query using ConditionExpression objects (no raw strings).

    Args:
        tool_call_id:    Caller-supplied ID for correlation.
        table_name:      DynamoDB table name.
        pk_name:         Partition key attribute name.
        pk_value:        Partition key value (string).
        sk_name:         Sort key attribute name (optional).
        sk_begins_with:  begins_with condition for sort key (optional).
        filter_attr:     Attribute name for an additional filter (optional).
        filter_value:    Value for the filter; any DynamoDB-compatible type.
        index_name:      GSI or LSI name (optional).
        limit:           Maximum items to return.

    Returns:
        QueryResult with status SUCCESS, FAILURE, or TIMEOUT.
    """
    config = get_config()
    start = time.monotonic()
    log.tool_start(
        "query_dynamodb",
        tool_call_id,
        {
            "table_name": table_name,
            "pk_name": pk_name,
            "pk_value": pk_value,
            "index_name": index_name,
        },
    )

    try:
        result = await asyncio.wait_for(
            _run_ddb_query(
                tool_call_id=tool_call_id,
                table_name=table_name,
                pk_name=pk_name,
                pk_value=pk_value,
                sk_name=sk_name,
                sk_begins_with=sk_begins_with,
                filter_attr=filter_attr,
                filter_value=filter_value,
                index_name=index_name,
                limit=limit,
                start=start,
            ),
            timeout=config.AGENT_TOOL_TIMEOUT_S,
        )
        return result
    except asyncio.TimeoutError:
        log.tool_timeout("query_dynamodb", tool_call_id, config.AGENT_TOOL_TIMEOUT_S)
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_dynamodb",
            status="TIMEOUT",
            start_time=start,
            query_text=f"DDB Query {table_name} PK={pk_name}",
            parameters={"table_name": table_name, "pk_name": pk_name},
            error=f"timed out after {config.AGENT_TOOL_TIMEOUT_S}s",
        )


async def _run_ddb_query(
    *,
    tool_call_id: str,
    table_name: str,
    pk_name: str,
    pk_value: str,
    sk_name: str | None,
    sk_begins_with: str | None,
    filter_attr: str | None,
    filter_value: Any,
    index_name: str | None,
    limit: int,
    start: float,
) -> QueryResult:
    dynamodb = await asyncio.to_thread(boto3.resource, "dynamodb")
    table = await asyncio.to_thread(lambda: dynamodb.Table(table_name))
    query_text = f"DDB Query {table_name} PK={pk_name}={pk_value}"

    # Build KeyConditionExpression using typed objects — no string interpolation.
    key_condition = Key(pk_name).eq(pk_value)
    if sk_name and sk_begins_with:
        key_condition = key_condition & Key(sk_name).begins_with(sk_begins_with)

    kwargs: dict[str, Any] = {
        "KeyConditionExpression": key_condition,
        "Limit": limit,
    }
    if index_name:
        kwargs["IndexName"] = index_name
    if filter_attr is not None and filter_value is not None:
        kwargs["FilterExpression"] = Attr(filter_attr).eq(filter_value)

    try:
        resp = await asyncio.to_thread(table.query, **kwargs)
        items = resp.get("Items", [])
        # Boto3 returns Decimal for numbers; convert to str for JSON safety.
        rows = [_decimals_to_str(item) for item in items]

        log.tool_success(
            "query_dynamodb",
            tool_call_id,
            len(rows),
            int((time.monotonic() - start) * 1000),
        )
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_dynamodb",
            status="SUCCESS",
            start_time=start,
            query_text=query_text,
            parameters={
                "table_name": table_name,
                "pk_name": pk_name,
                "pk_value": pk_value,
            },
            rows_returned=len(rows),
            data=rows,
        )

    except ClientError as exc:
        error_msg = exc.response["Error"]["Message"]
        log.tool_failure(
            "query_dynamodb",
            tool_call_id,
            error_msg,
            int((time.monotonic() - start) * 1000),
        )
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_dynamodb",
            status="FAILURE",
            start_time=start,
            query_text=query_text,
            parameters={"table_name": table_name, "pk_name": pk_name},
            error=error_msg,
        )


def _decimals_to_str(item: dict[str, Any]) -> dict[str, Any]:
    """Recursively convert Decimal values to str so the dict is JSON-serialisable."""
    from decimal import Decimal

    result: dict[str, Any] = {}
    for k, v in item.items():
        if isinstance(v, Decimal):
            result[k] = str(v)
        elif isinstance(v, dict):
            result[k] = _decimals_to_str(v)
        elif isinstance(v, list):
            result[k] = [
                _decimals_to_str(i) if isinstance(i, dict) else (str(i) if isinstance(i, Decimal) else i)
                for i in v
            ]
        else:
            result[k] = v
    return result
