"""
utils/config.py

Single source of truth for all agent configuration.
All thresholds and model choices are configurable via environment variables
so they can be tuned in staging without code changes.

Required env vars (no defaults — startup fails if absent):
  AGENT_PROMPT_VERSION   monotonically incrementing label, e.g. "intent-parser-v1.0"
  AGENT_S3_AUDIT_BUCKET  S3 bucket that receives tool-result payloads
  ANTHROPIC_API_KEY      loaded here so pydantic-settings validates it at startup
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ── Anthropic API ────────────────────────────────────────────────────────
    # Validated at startup; never logged (structlog redacts via _redact_key).
    ANTHROPIC_API_KEY: str = Field(..., repr=False)

    # ── Model selection ──────────────────────────────────────────────────────
    AGENT_PARSER_MODEL: str = Field(default="claude-sonnet-4-6")
    AGENT_PLANNER_MODEL: str = Field(default="claude-haiku-4-5")
    AGENT_SYNTHESIZER_MODEL: str = Field(default="claude-haiku-4-5")
    AGENT_ISOLATOR_MODEL: str = Field(default="claude-sonnet-4-6")

    # ── LLM retry/back-off ───────────────────────────────────────────────────
    AGENT_LLM_MAX_RETRIES: Annotated[int, Field(ge=0)] = Field(default=4)
    AGENT_LLM_RETRY_BASE_S: Annotated[float, Field(gt=0.0)] = Field(default=1.0)

    # ── Confidence thresholds ────────────────────────────────────────────────
    AGENT_CONFIDENCE_THRESHOLD: Annotated[float, Field(ge=0.0, le=1.0)] = Field(default=0.80)
    AGENT_GUARD_MIN_SOURCES: Annotated[int, Field(ge=1)] = Field(default=2)
    AGENT_GUARD_MIN_ROWS: Annotated[int, Field(ge=0)] = Field(default=10)
    # Cap applied when source count < AGENT_GUARD_MIN_SOURCES
    AGENT_GUARD_LOW_CAP: Annotated[float, Field(ge=0.0, le=1.0)] = Field(default=0.60)
    # Cap applied when total rows returned < AGENT_GUARD_MIN_ROWS
    AGENT_GUARD_ROW_CAP: Annotated[float, Field(ge=0.0, le=1.0)] = Field(default=0.70)

    # ── Execution limits ─────────────────────────────────────────────────────
    AGENT_MAX_ITERATIONS: Annotated[int, Field(ge=1)] = Field(default=3)
    AGENT_TOOL_TIMEOUT_S: Annotated[int, Field(ge=1)] = Field(default=30)
    AGENT_EXECUTOR_TIMEOUT_S: Annotated[int, Field(ge=1)] = Field(default=90)

    # ── Cost guard (best-effort, not a hard v1.0 requirement) ───────────────
    # Queries whose estimated S3 scan exceeds this byte count are skipped.
    AGENT_COST_GUARD_BYTES: Annotated[int, Field(ge=0)] = Field(default=10_737_418_240)

    # ── Athena ───────────────────────────────────────────────────────────────
    AGENT_ATHENA_WORKGROUP: str = Field(default="primary")
    AGENT_ATHENA_DATABASE: str = Field(default="ad_data")

    # ── Audit / observability ────────────────────────────────────────────────
    AGENT_S3_AUDIT_BUCKET: str = Field(...)   # required
    AGENT_LOG_RETENTION_DAYS: Annotated[int, Field(ge=1)] = Field(default=90)

    # ── Prompt versioning ────────────────────────────────────────────────────
    # Required so every structlog event carries the active prompt revision.
    # CI gate blocks merge if this is changed without a corresponding evaluation run.
    AGENT_PROMPT_VERSION: str = Field(...)    # required

    # ── Phase 3: DynamoDB persistence ─────────────────────────────────────────
    # Table names must match what infra/provision_tables.py creates.
    AGENT_INVESTIGATION_TABLE: str = Field(default="cdrca_investigation_index")
    AGENT_AUDIT_TABLE: str = Field(default="cdrca_tool_audit_log")
    AGENT_CHECKPOINT_TABLE: str = Field(default="cdrca_checkpoints")
    AGENT_AWS_REGION: str = Field(default="us-east-1")

    # Set True in production to use DynamoDB-backed checkpointing (AsyncDynamoDBSaver).
    # Defaults to False so tests use MemorySaver without any AWS credentials.
    AGENT_USE_DDB_CHECKPOINT: bool = Field(default=False)


@lru_cache(maxsize=1)
def get_config() -> AgentConfig:
    """Return the singleton AgentConfig, validated at first call."""
    return AgentConfig()  # type: ignore[call-arg]
