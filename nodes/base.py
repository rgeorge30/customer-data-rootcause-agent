"""
nodes/base.py

Shared LLM-call infrastructure used by all five LLM-backed nodes.

Responsibilities:
  - Lazy singleton Anthropic async client (patchable in tests)
  - Retry loop with exponential back-off (AGENT_LLM_MAX_RETRIES, AGENT_LLM_RETRY_BASE_S)
  - ModelCallRecord construction (token-level audit replacing LangSmith)
  - JSON extraction from Claude text responses
  - ErrorRecord factory

Security: ANTHROPIC_API_KEY is read from config, never logged.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

import anthropic
import structlog

from schemas.root_cause_report import ErrorRecord, ModelCallRecord
from utils.config import get_config

log = structlog.get_logger(__name__)


@lru_cache(maxsize=1)
def get_anthropic_client() -> anthropic.AsyncAnthropic:
    """Return the singleton Anthropic async client.  Patchable in tests."""
    config = get_config()
    return anthropic.AsyncAnthropic(
        api_key=config.ANTHROPIC_API_KEY,
        max_retries=0,  # we implement our own retry loop
    )


async def call_llm_with_retry(
    *,
    model: str,
    node: str,
    system: str,
    user_message: str,
    max_tokens: int = 2048,
) -> tuple[str, ModelCallRecord]:
    """
    Call Claude with exponential back-off retry on rate-limit errors.

    Returns:
        (response_text, ModelCallRecord) on success.

    Raises:
        The last exception when all retries are exhausted.
    """
    config = get_config()
    client = get_anthropic_client()
    start = time.monotonic()
    last_exc: Exception | None = None

    for attempt in range(config.AGENT_LLM_MAX_RETRIES + 1):
        try:
            response = await client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user_message}],
            )
            duration_ms = int((time.monotonic() - start) * 1000)
            record = ModelCallRecord(
                model=model,
                node=node,
                prompt_version=config.AGENT_PROMPT_VERSION,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                duration_ms=duration_ms,
                called_at=datetime.now(timezone.utc),
            )
            log.info(
                "llm_call_success",
                node=node,
                model=model,
                attempt=attempt,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                duration_ms=duration_ms,
            )
            return response.content[0].text, record

        except anthropic.RateLimitError as exc:
            last_exc = exc
            if attempt == config.AGENT_LLM_MAX_RETRIES:
                break
            wait_s = config.AGENT_LLM_RETRY_BASE_S * (2**attempt)
            log.warning(
                "llm_rate_limit_retry",
                node=node,
                attempt=attempt,
                wait_s=wait_s,
            )
            await asyncio.sleep(wait_s)

        except (anthropic.APIError, anthropic.APITimeoutError) as exc:
            last_exc = exc
            log.error("llm_api_error", node=node, error=str(exc))
            break

    raise last_exc or RuntimeError(f"LLM call failed for node={node}")


def extract_json(text: str) -> dict[str, Any]:
    """
    Parse the first JSON object from a Claude text response.

    Claude sometimes wraps JSON in markdown fences despite being told not to;
    this strips fences before parsing.
    """
    stripped = text.strip()
    # Strip markdown code fences if present
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        # drop the first fence line and the last fence line
        inner_lines = []
        for line in lines[1:]:
            if line.strip() == "```":
                break
            inner_lines.append(line)
        stripped = "\n".join(inner_lines)
    return json.loads(stripped)


def make_error_record(node: str, exc: Exception, recoverable: bool = False) -> ErrorRecord:
    """Build an ErrorRecord from an exception for inclusion in state['errors']."""
    return ErrorRecord(
        node=node,
        error_type=type(exc).__name__,
        message=str(exc),
        recoverable=recoverable,
        occurred_at=datetime.now(timezone.utc),
    )
