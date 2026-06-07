"""
utils/audit_logger.py

Structured JSON logging via structlog 24+.

Design constraints (from §4.7 of the TechSpec):
  - Every log event carries thread_id and node via a contextvars-based
    processor so individual tool calls are traceable without LangSmith.
  - ANTHROPIC_API_KEY is never logged; _redact_sensitive strips it from
    every event at bind time.
  - reporter_email and customer_id are stored as SHA-256 hashes only;
    the raw values are never passed to this module.

Debugging gap (§4.7): structlog does not capture per-token latency or
LLM prompt payloads; those require a separate ModelCallRecord written
into InvestigationState by each LLM node.
"""

from __future__ import annotations

import contextvars
import hashlib
import logging
import sys
from typing import Any

import structlog

# ContextVars propagate through asyncio.Task boundaries automatically.
_thread_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "thread_id", default=""
)
_node_var: contextvars.ContextVar[str] = contextvars.ContextVar("node", default="")

_SENSITIVE_KEYS = frozenset({"ANTHROPIC_API_KEY", "api_key", "secret_access_key"})


def _inject_context(
    logger: Any,  # noqa: ANN401
    method: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Inject thread_id and node from ContextVars into every log event."""
    if thread_id := _thread_id_var.get():
        event_dict["thread_id"] = thread_id
    if node := _node_var.get():
        event_dict["node"] = node
    return event_dict


def _redact_sensitive(
    logger: Any,  # noqa: ANN401
    method: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Replace any sensitive key values with '[REDACTED]'."""
    for key in _SENSITIVE_KEYS:
        if key in event_dict:
            event_dict[key] = "[REDACTED]"
    return event_dict


def _enforce_prompt_version_field(
    logger: Any,  # noqa: ANN401
    method: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """
    Inject AGENT_PROMPT_VERSION into every event that lacks it.

    Prevents silent omission of the prompt_version field, which breaks
    per-prompt latency dashboards in Grafana.  Config is read lazily to
    avoid import cycles during startup.
    """
    if "prompt_version" not in event_dict:
        try:
            from utils.config import get_config  # local import to avoid cycle
            event_dict["prompt_version"] = get_config().AGENT_PROMPT_VERSION
        except Exception:
            event_dict["prompt_version"] = "UNKNOWN"
    return event_dict


def configure_logging(level: str = "INFO") -> None:
    """
    Configure structlog with JSON renderer for production.
    Call once at application startup before any logging occurs.
    """
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            _inject_context,
            _redact_sensitive,
            _enforce_prompt_version_field,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.ExceptionRenderer(),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelName(level.upper())
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )


def set_context(thread_id: str = "", node: str = "") -> None:
    """Bind thread_id and node into the current async task's context."""
    if thread_id:
        _thread_id_var.set(thread_id)
    if node:
        _node_var.set(node)


def sha256_hash(value: str) -> str:
    """Return the hex SHA-256 digest of value. Used for PII fields."""
    return hashlib.sha256(value.encode()).hexdigest()


class AuditLogger:
    """
    Thin wrapper around structlog providing a domain-aware interface.
    Instantiate once per module; pass thread_id at event time.
    """

    def __init__(self, module_name: str) -> None:
        self._log = structlog.get_logger(module_name)

    def tool_start(self, tool_name: str, tool_call_id: str, params: dict[str, Any]) -> None:
        self._log.info("tool_start", tool_name=tool_name, tool_call_id=tool_call_id, params=params)

    def tool_success(
        self,
        tool_name: str,
        tool_call_id: str,
        rows_returned: int,
        duration_ms: int,
    ) -> None:
        self._log.info(
            "tool_success",
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            rows_returned=rows_returned,
            duration_ms=duration_ms,
        )

    def tool_failure(
        self,
        tool_name: str,
        tool_call_id: str,
        error: str,
        duration_ms: int,
    ) -> None:
        self._log.warning(
            "tool_failure",
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            error=error,
            duration_ms=duration_ms,
        )

    def tool_timeout(self, tool_name: str, tool_call_id: str, timeout_s: int) -> None:
        self._log.warning(
            "tool_timeout",
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            timeout_s=timeout_s,
        )

    def cost_guard_skip(
        self, tool_name: str, tool_call_id: str, estimated_bytes: int, limit_bytes: int
    ) -> None:
        self._log.warning(
            "cost_guard_skip",
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            estimated_bytes=estimated_bytes,
            limit_bytes=limit_bytes,
        )


def get_logger(module_name: str) -> AuditLogger:
    """Factory so callers don't import AuditLogger directly."""
    return AuditLogger(module_name)
