"""
tests/conftest.py

Shared pytest fixtures for all unit tests.

Fixtures provided:
  agent_config        — fully-populated AgentConfig with mocked env vars
  mock_aws_creds      — sets dummy AWS credentials so boto3 doesn't hit real AWS
  moto_dynamodb       — in-process DynamoDB mock (moto 5+)
  moto_s3             — in-process S3 mock
  moto_glue           — in-process Glue mock
  moto_logs           — in-process CloudWatch Logs mock
  sample_query_result — pre-built SUCCESS QueryResult for helper tests
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Generator

import boto3
import pytest
from moto import mock_aws

from tools.base import QueryResult, make_result
from utils.config import AgentConfig, get_config


# ── Environment ─────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_aws_creds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set fake AWS credentials so boto3 never calls real AWS in unit tests."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_SECURITY_TOKEN", "testing")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")


@pytest.fixture
def agent_config(monkeypatch: pytest.MonkeyPatch) -> AgentConfig:
    """Return a fully-populated AgentConfig with test values."""
    env_vars = {
        "ANTHROPIC_API_KEY": "sk-ant-test-key",
        "AGENT_S3_AUDIT_BUCKET": "test-audit-bucket",
        "AGENT_PROMPT_VERSION": "intent-parser-v1.0",
        "AGENT_CONFIDENCE_THRESHOLD": "0.80",
        "AGENT_GUARD_MIN_SOURCES": "2",
        "AGENT_GUARD_MIN_ROWS": "10",
        "AGENT_GUARD_LOW_CAP": "0.60",
        "AGENT_GUARD_ROW_CAP": "0.70",
        "AGENT_MAX_ITERATIONS": "3",
        "AGENT_TOOL_TIMEOUT_S": "30",
        "AGENT_EXECUTOR_TIMEOUT_S": "90",
        "AGENT_COST_GUARD_BYTES": "10737418240",
        "AGENT_ATHENA_WORKGROUP": "primary",
        "AGENT_ATHENA_DATABASE": "ad_data",
        "AGENT_LOG_RETENTION_DAYS": "90",
        "AGENT_PARSER_MODEL": "claude-sonnet-4-6",
        "AGENT_PLANNER_MODEL": "claude-haiku-4-5",
        "AGENT_SYNTHESIZER_MODEL": "claude-haiku-4-5",
        "AGENT_ISOLATOR_MODEL": "claude-sonnet-4-6",
        "AGENT_LLM_MAX_RETRIES": "4",
        "AGENT_LLM_RETRY_BASE_S": "1.0",
    }
    for k, v in env_vars.items():
        monkeypatch.setenv(k, v)
    # Clear lru_cache so each test gets a fresh config from these env vars
    get_config.cache_clear()
    config = AgentConfig()  # type: ignore[call-arg]
    return config


# ── Moto AWS mocks ───────────────────────────────────────────────────────────

@pytest.fixture
def moto_dynamodb(agent_config: AgentConfig) -> Generator[None, None, None]:
    """Spin up an in-process DynamoDB mock via moto."""
    with mock_aws():
        ddb = boto3.client("dynamodb", region_name="us-east-1")
        ddb.create_table(
            TableName="cdrca_tool_audit_log",
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[
                {"AttributeName": "thread_id", "KeyType": "HASH"},
                {"AttributeName": "tool_call_id", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "thread_id", "AttributeType": "S"},
                {"AttributeName": "tool_call_id", "AttributeType": "S"},
            ],
        )
        ddb.create_table(
            TableName="pipeline_job_metadata",
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[
                {"AttributeName": "job_name", "KeyType": "HASH"},
                {"AttributeName": "run_date", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "job_name", "AttributeType": "S"},
                {"AttributeName": "run_date", "AttributeType": "S"},
            ],
        )
        yield


@pytest.fixture
def moto_s3() -> Generator[None, None, None]:
    """Spin up an in-process S3 mock via moto."""
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="test-data-bucket")
        yield


@pytest.fixture
def moto_glue() -> Generator[None, None, None]:
    """Spin up an in-process Glue mock via moto."""
    with mock_aws():
        glue = boto3.client("glue", region_name="us-east-1")
        glue.create_database(DatabaseInput={"Name": "ad_data"})
        glue.create_table(
            DatabaseName="ad_data",
            TableInput={
                "Name": "ad_impressions",
                "StorageDescriptor": {
                    "Columns": [
                        {"Name": "impression_id", "Type": "string"},
                        {"Name": "campaign_id", "Type": "string"},
                        {"Name": "event_time", "Type": "timestamp"},
                    ],
                    "Location": "s3://test-data-bucket/ad_impressions/",
                    "InputFormat": "org.apache.hadoop.mapred.TextInputFormat",
                    "OutputFormat": "org.apache.hadoop.hive.ql.io.HiveIgnoreKeyTextOutputFormat",
                    "SerdeInfo": {"SerializationLibrary": "org.apache.hadoop.hive.serde2.lazy.LazySimpleSerDe"},
                },
                "PartitionKeys": [],
            },
        )
        yield


@pytest.fixture
def moto_logs() -> Generator[None, None, None]:
    """Spin up an in-process CloudWatch Logs mock via moto."""
    with mock_aws():
        logs = boto3.client("logs", region_name="us-east-1")
        logs.create_log_group(logGroupName="/aws/glue/ad-pipeline")
        logs.create_log_stream(
            logGroupName="/aws/glue/ad-pipeline",
            logStreamName="ad-pipeline-run-001",
        )
        # Seed a sample error log event
        logs.put_log_events(
            logGroupName="/aws/glue/ad-pipeline",
            logStreamName="ad-pipeline-run-001",
            logEvents=[
                {
                    "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                    "message": "ERROR: AccessDenied calling s3:PutObject on arn:aws:s3:::prod-data/ad_impressions/",
                }
            ],
        )
        yield


# ── Sample data ──────────────────────────────────────────────────────────────

@pytest.fixture
def sample_query_result() -> QueryResult:
    """Pre-built SUCCESS QueryResult for use in confidence guard / audit tests."""
    start = time.monotonic() - 0.1  # simulate 100 ms elapsed
    return make_result(
        tool_call_id="test-tool-call-001",
        tool_name="query_athena",
        status="SUCCESS",
        start_time=start,
        query_text="SELECT * FROM ad_impressions LIMIT 10",
        parameters={"parameters": []},
        rows_returned=10,
        data=[{"impression_id": str(i), "campaign_id": "c1"} for i in range(10)],
    )
