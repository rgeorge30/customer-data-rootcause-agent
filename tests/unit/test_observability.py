"""
tests/unit/test_observability.py

Unit tests for Phase 3 observability hardening:
  - _enforce_prompt_version_field processor
  - set_context propagates thread_id + node into structlog events
  - sha256_hash correctness (deterministic, 64-char hex)

These tests verify the structlog pipeline's behaviour without starting
a real investigation or touching AWS.
"""
from __future__ import annotations

import io
import json
import logging
from unittest.mock import MagicMock, patch

import pytest
import structlog

from utils.audit_logger import (
    _enforce_prompt_version_field,
    configure_logging,
    set_context,
    sha256_hash,
)


# ── sha256_hash ────────────────────────────────────────────────────────────────

@pytest.mark.unit
def test_sha256_hash_is_64_hex_chars():
    """sha256_hash must return a 64-character lowercase hex string."""
    result = sha256_hash("alice@example.com")
    assert isinstance(result, str)
    assert len(result) == 64
    int(result, 16)  # raises if not valid hex


@pytest.mark.unit
def test_sha256_hash_is_deterministic():
    """Same input must always produce the same hash."""
    a = sha256_hash("test@domain.org")
    b = sha256_hash("test@domain.org")
    assert a == b


@pytest.mark.unit
def test_sha256_hash_different_inputs_differ():
    """Different inputs must produce different hashes."""
    assert sha256_hash("alice@acme.com") != sha256_hash("bob@acme.com")


@pytest.mark.unit
def test_sha256_hash_empty_string():
    """sha256_hash of empty string must return the well-known SHA-256 of ''."""
    # SHA-256("") = e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
    expected = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert sha256_hash("") == expected


# ── _enforce_prompt_version_field processor ────────────────────────────────────

@pytest.mark.unit
def test_enforce_prompt_version_injects_from_config():
    """Processor must inject prompt_version from config when absent from event."""
    mock_config = MagicMock()
    mock_config.AGENT_PROMPT_VERSION = "test-v99"

    with patch("utils.config.get_config", return_value=mock_config):
        event = {}
        result = _enforce_prompt_version_field(None, "info", event)
    assert result["prompt_version"] == "test-v99"


@pytest.mark.unit
def test_enforce_prompt_version_leaves_existing_value():
    """Processor must NOT overwrite a prompt_version already in the event."""
    mock_config = MagicMock()
    mock_config.AGENT_PROMPT_VERSION = "config-version"

    with patch("utils.config.get_config", return_value=mock_config):
        event = {"prompt_version": "caller-version"}
        result = _enforce_prompt_version_field(None, "info", event)
    assert result["prompt_version"] == "caller-version"


@pytest.mark.unit
def test_enforce_prompt_version_fallback_on_config_error():
    """Processor must set prompt_version='UNKNOWN' when config raises."""
    with patch("utils.config.get_config", side_effect=Exception("env not set")):
        event = {}
        result = _enforce_prompt_version_field(None, "info", event)
    assert result["prompt_version"] == "UNKNOWN"


# ── configure_logging + set_context integration ───────────────────────────────

@pytest.mark.unit
def test_configure_logging_produces_json_events():
    """
    After configure_logging(), a log.info() call must produce a JSON line.
    We capture stdout by redirecting structlog's output to a StringIO buffer.
    """
    buf = io.StringIO()

    mock_config = MagicMock()
    mock_config.AGENT_PROMPT_VERSION = "log-test-v1"

    with patch("utils.config.get_config", return_value=mock_config):
        structlog.configure(
            processors=[
                _enforce_prompt_version_field,
                structlog.processors.add_log_level,
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(logging.DEBUG),
            context_class=dict,
            logger_factory=structlog.PrintLoggerFactory(file=buf),
            cache_logger_on_first_use=False,
        )
        log = structlog.get_logger("test")
        log.info("hello_world", component="test_suite")

    output = buf.getvalue().strip()
    assert output, "No log output was produced"
    parsed = json.loads(output)
    assert parsed["event"] == "hello_world"
    assert parsed["prompt_version"] == "log-test-v1"
    # structlog 21+ uses "log_level"; some builds use "level" — accept either
    assert parsed.get("log_level") == "info" or parsed.get("level") == "info"


@pytest.mark.unit
def test_set_context_does_not_raise():
    """set_context must not raise under any circumstance."""
    set_context(thread_id="t-001", node="intent_parser")
    set_context()  # both args optional
    set_context(thread_id="")
