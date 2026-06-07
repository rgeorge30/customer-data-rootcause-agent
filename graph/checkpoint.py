"""
graph/checkpoint.py

DynamoDB-backed LangGraph checkpoint store.

Replaces the in-memory MemorySaver used during development with a
durable, crash-safe store.  Each investigation checkpoint is serialised
with pickle (protocol 2, base64-encoded) and written as a single
DynamoDB item so the investigation can be resumed after any failure.

Table layout (cdrca_checkpoints):
  PK   thread_id      (S)  — LangGraph thread ID
  SK   checkpoint_id  (S)  — LangGraph checkpoint UUID
  Attrs:
    checkpoint_blob       base64(pickle(Checkpoint))
    metadata_blob         base64(pickle(CheckpointMetadata))
    parent_checkpoint_id  parent UUID; empty string if root
    written_at            ISO-8601 UTC timestamp (for ordering)

Phase 3 — Step 1 (TechSpec §7.4.3).
"""

from __future__ import annotations

import asyncio
import base64
import pickle
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Iterator, Optional, Sequence

import boto3
import structlog

log = structlog.get_logger(__name__)

# ── LangGraph checkpoint imports ──────────────────────────────────────────────
try:
    from langgraph.checkpoint.base import (
        BaseCheckpointSaver,
        Checkpoint,
        CheckpointMetadata,
        CheckpointTuple,
        ChannelVersions,
    )
    from langchain_core.runnables.config import RunnableConfig
except ImportError as _exc:
    raise ImportError(
        "langgraph>=0.2.0 and langchain-core are required for AsyncDynamoDBSaver."
    ) from _exc


# ── Serialization helpers ─────────────────────────────────────────────────────

def _dump(obj: Any) -> str:
    """Pickle → base64-encode → UTF-8 string (safe for DynamoDB S type)."""
    return base64.b64encode(pickle.dumps(obj, protocol=2)).decode("ascii")


def _load(data: str) -> Any:
    """Reverse of _dump."""
    return pickle.loads(base64.b64decode(data.encode("ascii")))


# ── AsyncDynamoDBSaver ────────────────────────────────────────────────────────

class AsyncDynamoDBSaver(BaseCheckpointSaver):
    """
    LangGraph checkpoint backend backed by an Amazon DynamoDB table.

    Uses asyncio.to_thread to wrap all blocking boto3 calls, keeping
    the asyncio event loop free during I/O.

    Usage::

        saver = AsyncDynamoDBSaver(table_name="cdrca_checkpoints", region="us-east-1")
        graph = build_graph(checkpointer=saver)
    """

    def __init__(self, table_name: str, region: str = "us-east-1") -> None:
        super().__init__()
        self.table_name = table_name
        self.region = region

    # ── Private sync helpers (called via asyncio.to_thread) ──────────────────

    def _ddb(self):
        """Return a boto3 DynamoDB client.  Not cached — to_thread spawns threads."""
        return boto3.client("dynamodb", region_name=self.region)

    def _sync_put(
        self,
        thread_id: str,
        checkpoint_id: str,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        parent_checkpoint_id: str,
    ) -> None:
        """Write a single checkpoint item to DynamoDB."""
        self._ddb().put_item(
            TableName=self.table_name,
            Item={
                "thread_id": {"S": thread_id},
                "checkpoint_id": {"S": checkpoint_id},
                "checkpoint_blob": {"S": _dump(checkpoint)},
                "metadata_blob": {"S": _dump(metadata)},
                "parent_checkpoint_id": {"S": parent_checkpoint_id},
                "written_at": {"S": datetime.now(timezone.utc).isoformat()},
            },
        )

    def _sync_query(self, thread_id: str) -> list[dict]:
        """Return all checkpoint items for thread_id, newest first."""
        resp = self._ddb().query(
            TableName=self.table_name,
            KeyConditionExpression="thread_id = :tid",
            ExpressionAttributeValues={":tid": {"S": thread_id}},
        )
        items = resp.get("Items", [])
        # Sort by written_at descending (ISO-8601 sorts lexicographically)
        items.sort(key=lambda x: x.get("written_at", {}).get("S", ""), reverse=True)
        return items

    def _sync_get_item(self, thread_id: str, checkpoint_id: str) -> Optional[dict]:
        """Return a specific checkpoint item, or None if not found."""
        resp = self._ddb().get_item(
            TableName=self.table_name,
            Key={
                "thread_id": {"S": thread_id},
                "checkpoint_id": {"S": checkpoint_id},
            },
        )
        return resp.get("Item")

    def _item_to_tuple(self, item: dict, thread_id: str) -> CheckpointTuple:
        """Convert a raw DynamoDB item to a CheckpointTuple."""
        ckpt_id = item["checkpoint_id"]["S"]
        parent_id = item.get("parent_checkpoint_id", {}).get("S", "")

        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": ckpt_id,
            }
        }
        parent_config: Optional[RunnableConfig] = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_id": parent_id,
                }
            }
            if parent_id
            else None
        )
        try:
            return CheckpointTuple(
                config=config,
                checkpoint=_load(item["checkpoint_blob"]["S"]),
                metadata=_load(item["metadata_blob"]["S"]),
                parent_config=parent_config,
                pending_writes=[],
            )
        except TypeError:
            # Older LangGraph version without pending_writes field
            return CheckpointTuple(
                config=config,
                checkpoint=_load(item["checkpoint_blob"]["S"]),
                metadata=_load(item["metadata_blob"]["S"]),
                parent_config=parent_config,
            )

    # ── BaseCheckpointSaver sync interface (required abstract methods) ────────

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """Return the checkpoint specified by config (or the latest if none given)."""
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_id: Optional[str] = config["configurable"].get("checkpoint_id")

        if checkpoint_id:
            item = self._sync_get_item(thread_id, checkpoint_id)
            return self._item_to_tuple(item, thread_id) if item else None
        else:
            items = self._sync_query(thread_id)
            return self._item_to_tuple(items[0], thread_id) if items else None

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Persist checkpoint and return updated config containing its ID."""
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_id: str = checkpoint["id"]
        parent_checkpoint_id: str = config["configurable"].get("checkpoint_id", "")

        self._sync_put(thread_id, checkpoint_id, checkpoint, metadata, parent_checkpoint_id)
        log.debug(
            "checkpoint_written",
            thread_id=thread_id,
            checkpoint_id=checkpoint_id,
        )
        return {
            "configurable": {
                **config["configurable"],
                "checkpoint_id": checkpoint_id,
            }
        }

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """Yield checkpoints for the given thread, newest first."""
        if config is None:
            return
        thread_id: str = config["configurable"]["thread_id"]
        items = self._sync_query(thread_id)
        for i, item in enumerate(items):
            if limit is not None and i >= limit:
                break
            yield self._item_to_tuple(item, thread_id)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
    ) -> None:
        """No-op — intermediate writes not required for this use case."""

    # ── Async overrides (use asyncio.to_thread for non-blocking DDB I/O) ──────

    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        return await asyncio.to_thread(self.get_tuple, config)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def alist(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        if config is None:
            return
        thread_id: str = config["configurable"]["thread_id"]
        items = await asyncio.to_thread(self._sync_query, thread_id)
        for i, item in enumerate(items):
            if limit is not None and i >= limit:
                break
            yield self._item_to_tuple(item, thread_id)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
    ) -> None:
        """No-op — intermediate writes not required for this use case."""


def build_checkpointer(
    table_name: str,
    region: str = "us-east-1",
) -> AsyncDynamoDBSaver:
    """
    Factory that constructs and returns an AsyncDynamoDBSaver.
    Separated from the class to allow mocking in tests.
    """
    return AsyncDynamoDBSaver(table_name=table_name, region=region)
