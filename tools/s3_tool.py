"""
tools/s3_tool.py

Inspects S3 partition structure to detect volume anomalies and missing partitions.

IAM policy: s3:ListBucket, s3:GetObject (read-only).

Uses list_objects_v2 with Delimiter='/' to traverse partition directories
(e.g. year=2024/month=01/day=15/) and returns per-partition file counts
and total byte sizes.  A missing partition appears as a gap in the returned
dates rather than an error.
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

log = get_logger(__name__)


async def query_s3_partitions(
    *,
    tool_call_id: str,
    bucket: str,
    prefix: str,
    max_partitions: int = 200,
) -> QueryResult:
    """
    List S3 partition prefixes under bucket/prefix and return per-partition stats.

    Args:
        tool_call_id:    Caller-supplied ID for correlation.
        bucket:          S3 bucket name.
        prefix:          Key prefix to list (must end with '/').
        max_partitions:  Maximum number of partition directories to return.

    Returns:
        QueryResult.  Each row in data:
          {prefix, file_count, total_bytes, last_modified}
    """
    config = get_config()
    start = time.monotonic()
    log.tool_start(
        "query_s3_partitions",
        tool_call_id,
        {"bucket": bucket, "prefix": prefix},
    )

    try:
        result = await asyncio.wait_for(
            _list_partitions(
                tool_call_id=tool_call_id,
                bucket=bucket,
                prefix=prefix,
                max_partitions=max_partitions,
                start=start,
            ),
            timeout=config.AGENT_TOOL_TIMEOUT_S,
        )
        return result
    except asyncio.TimeoutError:
        log.tool_timeout("query_s3_partitions", tool_call_id, config.AGENT_TOOL_TIMEOUT_S)
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_s3_partitions",
            status="TIMEOUT",
            start_time=start,
            query_text=f"s3://{bucket}/{prefix}",
            parameters={"bucket": bucket, "prefix": prefix},
            error=f"timed out after {config.AGENT_TOOL_TIMEOUT_S}s",
        )


async def _list_partitions(
    *,
    tool_call_id: str,
    bucket: str,
    prefix: str,
    max_partitions: int,
    start: float,
) -> QueryResult:
    s3 = await asyncio.to_thread(boto3.client, "s3")
    query_text = f"s3://{bucket}/{prefix}"

    try:
        # First pass: list top-level partition directories
        common_prefixes = await _list_common_prefixes(s3, bucket, prefix)

        rows: list[dict[str, Any]] = []
        for part_prefix in common_prefixes[:max_partitions]:
            stats = await _stat_prefix(s3, bucket, part_prefix)
            rows.append(
                {
                    "prefix": part_prefix,
                    "file_count": stats["file_count"],
                    "total_bytes": stats["total_bytes"],
                    "last_modified": stats["last_modified"],
                }
            )

        log.tool_success(
            "query_s3_partitions",
            tool_call_id,
            len(rows),
            int((time.monotonic() - start) * 1000),
        )
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_s3_partitions",
            status="SUCCESS",
            start_time=start,
            query_text=query_text,
            parameters={"bucket": bucket, "prefix": prefix},
            rows_returned=len(rows),
            data=rows,
            source_arn=f"arn:aws:s3:::{bucket}",
        )

    except ClientError as exc:
        error_msg = exc.response["Error"]["Message"]
        log.tool_failure(
            "query_s3_partitions",
            tool_call_id,
            error_msg,
            int((time.monotonic() - start) * 1000),
        )
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_s3_partitions",
            status="FAILURE",
            start_time=start,
            query_text=query_text,
            parameters={"bucket": bucket, "prefix": prefix},
            error=error_msg,
        )


async def _list_common_prefixes(s3_client: Any, bucket: str, prefix: str) -> list[str]:
    """Return all CommonPrefixes (partition dirs) under bucket/prefix."""
    prefixes: list[str] = []
    paginator = s3_client.get_paginator("list_objects_v2")
    pages = await asyncio.to_thread(
        lambda: list(
            paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter="/")
        )
    )
    for page in pages:
        for cp in page.get("CommonPrefixes", []):
            prefixes.append(cp["Prefix"])
    return prefixes


async def _stat_prefix(s3_client: Any, bucket: str, prefix: str) -> dict[str, Any]:
    """Return file count, total bytes, and latest LastModified for a prefix."""
    file_count = 0
    total_bytes = 0
    last_modified = ""
    paginator = s3_client.get_paginator("list_objects_v2")
    pages = await asyncio.to_thread(
        lambda: list(paginator.paginate(Bucket=bucket, Prefix=prefix))
    )
    for page in pages:
        for obj in page.get("Contents", []):
            file_count += 1
            total_bytes += obj.get("Size", 0)
            ts = str(obj.get("LastModified", ""))
            if ts > last_modified:
                last_modified = ts
    return {"file_count": file_count, "total_bytes": total_bytes, "last_modified": last_modified}
