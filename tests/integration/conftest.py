"""
tests/integration/conftest.py

Pytest fixtures for integration tests.

Integration tests run against real AWS services (DynamoDB, S3, Athena, etc.)
using a dedicated test environment account.  They are skipped automatically
when AWS credentials are not available or when INTEGRATION_TESTS env var is
not set to "true".

To run integration tests:
    export INTEGRATION_TESTS=true
    export AWS_PROFILE=<your-test-profile>
    export ANTHROPIC_API_KEY=<real-key>
    .venv/Scripts/python -m pytest tests/integration/ -v -m integration
"""
from __future__ import annotations

import os

import boto3
import pytest


def pytest_collection_modifyitems(config, items):
    """Skip all integration tests unless INTEGRATION_TESTS=true."""
    if os.environ.get("INTEGRATION_TESTS", "").lower() != "true":
        skip_marker = pytest.mark.skip(
            reason="Set INTEGRATION_TESTS=true to run integration tests."
        )
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip_marker)


@pytest.fixture(scope="session")
def aws_region() -> str:
    return os.environ.get("AWS_DEFAULT_REGION", "us-east-1")


@pytest.fixture(scope="session")
def ddb_client(aws_region):
    return boto3.client("dynamodb", region_name=aws_region)


@pytest.fixture(scope="session")
def integration_table_prefix() -> str:
    """Prefix for integration test table names to avoid colliding with prod."""
    return os.environ.get("INTEGRATION_TABLE_PREFIX", "cdrca_integ_test_")


@pytest.fixture(scope="session")
def investigation_table(ddb_client, integration_table_prefix) -> str:
    """Create (or reuse) the integration investigation_index table; return its name."""
    table_name = f"{integration_table_prefix}investigation_index"
    _ensure_table(
        ddb_client,
        table_name=table_name,
        key_schema=[{"AttributeName": "thread_id", "KeyType": "HASH"}],
        attr_defs=[{"AttributeName": "thread_id", "AttributeType": "S"}],
    )
    return table_name


@pytest.fixture(scope="session")
def audit_table(ddb_client, integration_table_prefix) -> str:
    table_name = f"{integration_table_prefix}tool_audit_log"
    _ensure_table(
        ddb_client,
        table_name=table_name,
        key_schema=[
            {"AttributeName": "thread_id", "KeyType": "HASH"},
            {"AttributeName": "tool_call_id", "KeyType": "RANGE"},
        ],
        attr_defs=[
            {"AttributeName": "thread_id", "AttributeType": "S"},
            {"AttributeName": "tool_call_id", "AttributeType": "S"},
        ],
    )
    return table_name


@pytest.fixture(scope="session")
def checkpoint_table(ddb_client, integration_table_prefix) -> str:
    table_name = f"{integration_table_prefix}checkpoints"
    _ensure_table(
        ddb_client,
        table_name=table_name,
        key_schema=[
            {"AttributeName": "thread_id", "KeyType": "HASH"},
            {"AttributeName": "checkpoint_id", "KeyType": "RANGE"},
        ],
        attr_defs=[
            {"AttributeName": "thread_id", "AttributeType": "S"},
            {"AttributeName": "checkpoint_id", "AttributeType": "S"},
        ],
    )
    return table_name


def _ensure_table(
    client,
    table_name: str,
    key_schema: list,
    attr_defs: list,
) -> None:
    """Create a DynamoDB table if it does not already exist."""
    from botocore.exceptions import ClientError

    try:
        client.create_table(
            TableName=table_name,
            BillingMode="PAY_PER_REQUEST",
            KeySchema=key_schema,
            AttributeDefinitions=attr_defs,
        )
        # Wait up to 20 s for the table to become ACTIVE
        waiter = client.get_waiter("table_exists")
        waiter.wait(TableName=table_name, WaiterConfig={"MaxAttempts": 10, "Delay": 2})
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceInUseException":
            raise
