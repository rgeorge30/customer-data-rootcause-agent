"""
tests/unit/test_checkpoint.py

Unit tests for graph/checkpoint.py (AsyncDynamoDBSaver).

All DynamoDB calls are mocked via moto's mock_aws context manager so no
real AWS credentials are required.  Each test creates a fresh DynamoDB
table (cdrca_checkpoints) inside a moto context.
"""
from __future__ import annotations

import asyncio
import uuid
from typing import Any
from unittest.mock import patch

import boto3
import pytest
from moto import mock_aws

from graph.checkpoint import AsyncDynamoDBSaver, _dump, _load


# ── Fixtures ───────────────────────────────────────────────────────────────────

TABLE = "cdrca_checkpoints"
REGION = "us-east-1"


@pytest.fixture()
def moto_ddb():
    """Start moto mock, create the checkpoints table, yield, stop mock."""
    with mock_aws():
        boto3.client("dynamodb", region_name=REGION).create_table(
            TableName=TABLE,
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[
                {"AttributeName": "thread_id", "KeyType": "HASH"},
                {"AttributeName": "checkpoint_id", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "thread_id", "AttributeType": "S"},
                {"AttributeName": "checkpoint_id", "AttributeType": "S"},
            ],
        )
        yield


def _make_checkpoint(ckpt_id: str = None) -> dict:
    """Build a minimal Checkpoint-like dict."""
    return {
        "id": ckpt_id or str(uuid.uuid4()),
        "v": 1,
        "ts": "2024-01-15T00:00:00Z",
        "channel_values": {"x": 1},
        "channel_versions": {},
        "versions_seen": {},
    }


def _make_metadata() -> dict:
    return {"step": 1, "parents": {}, "source": "loop", "writes": {}}


# ── Serialization tests ────────────────────────────────────────────────────────

@pytest.mark.unit
def test_dump_load_roundtrip():
    """_dump then _load must produce an equal object."""
    obj = {"key": [1, 2, 3], "nested": {"a": True}}
    assert _load(_dump(obj)) == obj


@pytest.mark.unit
def test_dump_produces_ascii_string():
    """_dump output must be a base64 ASCII string (safe for DynamoDB S type)."""
    result = _dump({"x": 1})
    assert isinstance(result, str)
    result.encode("ascii")  # raises UnicodeEncodeError if not ASCII


# ── put / get_tuple sync tests ─────────────────────────────────────────────────

@pytest.mark.unit
def test_put_and_get_tuple_sync(moto_ddb):
    """put() should store and get_tuple() should retrieve a checkpoint."""
    saver = AsyncDynamoDBSaver(TABLE, REGION)
    ckpt = _make_checkpoint("ckpt-001")
    meta = _make_metadata()

    config = {"configurable": {"thread_id": "thread-1"}}
    returned_config = saver.put(config, ckpt, meta, {})

    # The returned config must contain the checkpoint_id
    assert returned_config["configurable"]["checkpoint_id"] == "ckpt-001"

    # get_tuple without checkpoint_id returns the latest
    result = saver.get_tuple({"configurable": {"thread_id": "thread-1"}})
    assert result is not None
    assert result.checkpoint["id"] == "ckpt-001"


@pytest.mark.unit
def test_get_tuple_missing_thread_returns_none(moto_ddb):
    """get_tuple for a non-existent thread must return None."""
    saver = AsyncDynamoDBSaver(TABLE, REGION)
    result = saver.get_tuple({"configurable": {"thread_id": "no-such-thread"}})
    assert result is None


@pytest.mark.unit
def test_get_tuple_by_specific_checkpoint_id(moto_ddb):
    """get_tuple with a specific checkpoint_id must return exactly that checkpoint."""
    saver = AsyncDynamoDBSaver(TABLE, REGION)
    ckpt1 = _make_checkpoint("ckpt-aaa")
    ckpt2 = _make_checkpoint("ckpt-bbb")
    meta = _make_metadata()
    cfg = {"configurable": {"thread_id": "thread-2"}}
    saver.put(cfg, ckpt1, meta, {})
    saver.put(cfg, ckpt2, meta, {})

    # Ask for the older checkpoint explicitly
    result = saver.get_tuple({"configurable": {"thread_id": "thread-2", "checkpoint_id": "ckpt-aaa"}})
    assert result is not None
    assert result.checkpoint["id"] == "ckpt-aaa"


# ── list() tests ───────────────────────────────────────────────────────────────

@pytest.mark.unit
def test_list_returns_all_checkpoints(moto_ddb):
    """list() must yield all checkpoints for a thread."""
    saver = AsyncDynamoDBSaver(TABLE, REGION)
    cfg = {"configurable": {"thread_id": "thread-3"}}
    for i in range(3):
        saver.put(cfg, _make_checkpoint(f"ckpt-{i:03d}"), _make_metadata(), {})

    results = list(saver.list(cfg))
    assert len(results) == 3


@pytest.mark.unit
def test_list_none_config_yields_nothing(moto_ddb):
    """list(None) must yield nothing without raising."""
    saver = AsyncDynamoDBSaver(TABLE, REGION)
    results = list(saver.list(None))
    assert results == []


# ── Async put / get tests ──────────────────────────────────────────────────────

@pytest.mark.unit
@pytest.mark.asyncio
async def test_aput_and_aget_tuple(moto_ddb):
    """aput then aget_tuple must work in an async context."""
    saver = AsyncDynamoDBSaver(TABLE, REGION)
    ckpt = _make_checkpoint("async-ckpt-001")
    meta = _make_metadata()
    cfg = {"configurable": {"thread_id": "async-thread-1"}}

    returned = await saver.aput(cfg, ckpt, meta, {})
    assert returned["configurable"]["checkpoint_id"] == "async-ckpt-001"

    result = await saver.aget_tuple({"configurable": {"thread_id": "async-thread-1"}})
    assert result is not None
    assert result.checkpoint["id"] == "async-ckpt-001"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_alist_yields_all(moto_ddb):
    """alist must yield all checkpoints for a thread."""
    saver = AsyncDynamoDBSaver(TABLE, REGION)
    cfg = {"configurable": {"thread_id": "async-thread-2"}}
    for i in range(4):
        await saver.aput(cfg, _make_checkpoint(f"ac-{i}"), _make_metadata(), {})

    results = [t async for t in saver.alist(cfg)]
    assert len(results) == 4
