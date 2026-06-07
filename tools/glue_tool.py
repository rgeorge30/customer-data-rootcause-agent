"""
tools/glue_tool.py

Retrieves schema version history for a Glue table to detect schema drift.

IAM policy: glue:GetTable, glue:GetTableVersions (read-only).

The tool fetches up to 20 table versions (Glue's maximum per page) and
returns each version's column list so the caller can diff successive versions.
"""

from __future__ import annotations

import asyncio
import time

import boto3
from botocore.exceptions import ClientError

from tools.base import QueryResult, make_result
from utils.audit_logger import get_logger
from utils.config import get_config

log = get_logger(__name__)


async def query_glue_catalog_history(
    *,
    tool_call_id: str,
    database_name: str,
    table_name: str,
    max_versions: int = 20,
) -> QueryResult:
    """
    Retrieve Glue table version history for schema drift detection.

    Args:
        tool_call_id:   Caller-supplied ID for correlation.
        database_name:  Glue database containing the table.
        table_name:     Glue table name.
        max_versions:   Maximum number of historical versions to return.

    Returns:
        QueryResult with status SUCCESS, FAILURE, or TIMEOUT.
        Each row in data is a dict with keys:
          version_id, created_time, columns (list[{name, type}])
    """
    config = get_config()
    start = time.monotonic()
    log.tool_start(
        "query_glue_catalog_history",
        tool_call_id,
        {"database_name": database_name, "table_name": table_name},
    )

    try:
        result = await asyncio.wait_for(
            _fetch_glue_versions(
                tool_call_id=tool_call_id,
                database_name=database_name,
                table_name=table_name,
                max_versions=max_versions,
                start=start,
            ),
            timeout=config.AGENT_TOOL_TIMEOUT_S,
        )
        return result
    except asyncio.TimeoutError:
        log.tool_timeout(
            "query_glue_catalog_history", tool_call_id, config.AGENT_TOOL_TIMEOUT_S
        )
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_glue_catalog_history",
            status="TIMEOUT",
            start_time=start,
            query_text=f"GetTableVersions {database_name}.{table_name}",
            parameters={"database_name": database_name, "table_name": table_name},
            error=f"timed out after {config.AGENT_TOOL_TIMEOUT_S}s",
        )


async def _fetch_glue_versions(
    *,
    tool_call_id: str,
    database_name: str,
    table_name: str,
    max_versions: int,
    start: float,
) -> QueryResult:
    glue = await asyncio.to_thread(boto3.client, "glue")
    query_text = f"GetTableVersions {database_name}.{table_name}"

    try:
        resp = await asyncio.to_thread(
            glue.get_table_versions,
            DatabaseName=database_name,
            TableName=table_name,
            MaxResults=min(max_versions, 100),
        )
        versions = resp.get("TableVersions", [])
        rows = []
        for v in versions:
            table = v.get("Table", {})
            storage_desc = table.get("StorageDescriptor", {})
            columns = [
                {"name": c["Name"], "type": c["Type"]}
                for c in storage_desc.get("Columns", [])
            ]
            rows.append(
                {
                    "version_id": v.get("VersionId", ""),
                    "created_time": str(table.get("CreateTime", "")),
                    "updated_time": str(table.get("UpdateTime", "")),
                    "columns": columns,
                }
            )

        log.tool_success(
            "query_glue_catalog_history",
            tool_call_id,
            len(rows),
            int((time.monotonic() - start) * 1000),
        )
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_glue_catalog_history",
            status="SUCCESS",
            start_time=start,
            query_text=query_text,
            parameters={"database_name": database_name, "table_name": table_name},
            rows_returned=len(rows),
            data=rows,
        )

    except ClientError as exc:
        error_msg = exc.response["Error"]["Message"]
        log.tool_failure(
            "query_glue_catalog_history",
            tool_call_id,
            error_msg,
            int((time.monotonic() - start) * 1000),
        )
        return make_result(
            tool_call_id=tool_call_id,
            tool_name="query_glue_catalog_history",
            status="FAILURE",
            start_time=start,
            query_text=query_text,
            parameters={"database_name": database_name, "table_name": table_name},
            error=error_msg,
        )
