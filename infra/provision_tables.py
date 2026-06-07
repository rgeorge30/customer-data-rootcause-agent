"""
infra/provision_tables.py

Idempotent DynamoDB table provisioner for the three CDRCA-owned tables.
Run once per environment; safe to re-run (uses create_table with a
ResourceInUseException guard rather than checking describe_table first).

Tables created:
  cdrca_investigation_index   — one row per investigation thread
  cdrca_tool_audit_log        — one row per tool call
  cdrca_checkpoints           — LangGraph MemorySaver checkpoint storage

The pre-existing pipeline_job_metadata table is read-only; this script
does NOT create or modify it.

Usage:
    python -m infra.provision_tables [--region us-east-1] [--dry-run]
"""

from __future__ import annotations

import argparse
import logging

import boto3
from botocore.exceptions import ClientError

from utils.config import get_config

log = logging.getLogger(__name__)

# TTL attribute name used across all three tables.
_TTL_ATTR = "ttl_epoch"


def _table_definitions(retention_days: int) -> list[dict]:
    """Return create_table kwargs for each CDRCA-owned table."""
    return [
        {
            # One row per investigation thread.  thread_id is the PK so
            # RUNNING→COMPLETED updates are single-key writes (no SK needed).
            "TableName": "cdrca_investigation_index",
            "BillingMode": "PAY_PER_REQUEST",
            "KeySchema": [
                {"AttributeName": "thread_id", "KeyType": "HASH"},
            ],
            "AttributeDefinitions": [
                {"AttributeName": "thread_id", "AttributeType": "S"},
                {"AttributeName": "ticket_id", "AttributeType": "S"},
                {"AttributeName": "started_at", "AttributeType": "S"},
            ],
            "GlobalSecondaryIndexes": [
                {
                    # Allows querying all investigations for a given ticket.
                    "IndexName": "ticket_id-started_at-index",
                    "KeySchema": [
                        {"AttributeName": "ticket_id", "KeyType": "HASH"},
                        {"AttributeName": "started_at", "KeyType": "RANGE"},
                    ],
                    "Projection": {"ProjectionType": "ALL"},
                }
            ],
        },
        {
            "TableName": "cdrca_tool_audit_log",
            "BillingMode": "PAY_PER_REQUEST",
            "KeySchema": [
                {"AttributeName": "thread_id", "KeyType": "HASH"},
                {"AttributeName": "tool_call_id", "KeyType": "RANGE"},
            ],
            "AttributeDefinitions": [
                {"AttributeName": "thread_id", "AttributeType": "S"},
                {"AttributeName": "tool_call_id", "AttributeType": "S"},
                {"AttributeName": "tool_name", "AttributeType": "S"},
                {"AttributeName": "executed_at", "AttributeType": "S"},
            ],
            "GlobalSecondaryIndexes": [
                {
                    "IndexName": "tool_name-executed_at-index",
                    "KeySchema": [
                        {"AttributeName": "tool_name", "KeyType": "HASH"},
                        {"AttributeName": "executed_at", "KeyType": "RANGE"},
                    ],
                    "Projection": {"ProjectionType": "ALL"},
                }
            ],
        },
        {
            "TableName": "cdrca_checkpoints",
            "BillingMode": "PAY_PER_REQUEST",
            "KeySchema": [
                {"AttributeName": "thread_id", "KeyType": "HASH"},
                {"AttributeName": "checkpoint_id", "KeyType": "RANGE"},
            ],
            "AttributeDefinitions": [
                {"AttributeName": "thread_id", "AttributeType": "S"},
                {"AttributeName": "checkpoint_id", "AttributeType": "S"},
            ],
        },
    ]


def _enable_ttl(ddb_client, table_name: str) -> None:
    """Enable TTL on the given table; idempotent."""
    try:
        ddb_client.update_time_to_live(
            TableName=table_name,
            TimeToLiveSpecification={"Enabled": True, "AttributeName": _TTL_ATTR},
        )
        log.info("TTL enabled on %s", table_name)
    except ClientError as exc:
        # TTL already enabled raises ValidationException; ignore it.
        if exc.response["Error"]["Code"] not in (
            "ValidationException",
            "ResourceInUseException",
        ):
            raise


def provision_all_tables(region: str | None = None, dry_run: bool = False) -> None:
    """
    Create all CDRCA DynamoDB tables if they do not already exist.

    Args:
        region:  AWS region override; defaults to AWS_DEFAULT_REGION env var.
        dry_run: If True, print table definitions without creating them.
    """
    config = get_config()
    client_kwargs = {}
    if region:
        client_kwargs["region_name"] = region

    ddb = boto3.client("dynamodb", **client_kwargs)
    definitions = _table_definitions(config.AGENT_LOG_RETENTION_DAYS)

    for table_def in definitions:
        table_name = table_def["TableName"]
        if dry_run:
            print(f"[DRY RUN] Would create table: {table_name}")
            continue

        try:
            ddb.create_table(**table_def)
            log.info("Created table %s", table_name)
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ResourceInUseException":
                log.info("Table already exists, skipping: %s", table_name)
            else:
                raise

        # Enable TTL after creation (or verify it is already set)
        _enable_ttl(ddb, table_name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Provision CDRCA DynamoDB tables")
    parser.add_argument("--region", default=None, help="AWS region override")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print table definitions without creating them",
    )
    args = parser.parse_args()
    provision_all_tables(region=args.region, dry_run=args.dry_run)
