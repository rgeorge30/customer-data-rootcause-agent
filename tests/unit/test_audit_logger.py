"""
tests/unit/test_audit_logger.py — AuditLogger and structlog helper functions
"""

import pytest

from utils.audit_logger import AuditLogger, get_logger, set_context, sha256_hash


@pytest.mark.unit
def test_sha256_hash_returns_64_char_hex():
    h = sha256_hash("user@example.com")
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


@pytest.mark.unit
def test_sha256_hash_deterministic():
    assert sha256_hash("same") == sha256_hash("same")


@pytest.mark.unit
def test_sha256_hash_different_inputs_produce_different_hashes():
    assert sha256_hash("a") != sha256_hash("b")


@pytest.mark.unit
def test_get_logger_returns_audit_logger_instance():
    logger = get_logger("test_module")
    assert isinstance(logger, AuditLogger)


@pytest.mark.unit
def test_set_context_does_not_raise():
    """set_context must not raise even if called repeatedly."""
    set_context(thread_id="thread-001", node="intent_parser")
    set_context(thread_id="thread-002", node="query_planner")


@pytest.mark.unit
def test_audit_logger_tool_start_does_not_raise():
    logger = get_logger("test")
    logger.tool_start("query_athena", "tc-001", {"sql": "SELECT 1"})


@pytest.mark.unit
def test_audit_logger_tool_success_does_not_raise():
    logger = get_logger("test")
    logger.tool_success("query_athena", "tc-001", rows_returned=5, duration_ms=120)


@pytest.mark.unit
def test_audit_logger_tool_failure_does_not_raise():
    logger = get_logger("test")
    logger.tool_failure("query_athena", "tc-001", error="AccessDenied", duration_ms=50)


@pytest.mark.unit
def test_audit_logger_tool_timeout_does_not_raise():
    logger = get_logger("test")
    logger.tool_timeout("query_athena", "tc-001", timeout_s=30)


@pytest.mark.unit
def test_audit_logger_cost_guard_skip_does_not_raise():
    logger = get_logger("test")
    logger.cost_guard_skip(
        "query_athena",
        "tc-001",
        estimated_bytes=20_000_000_000,
        limit_bytes=10_737_418_240,
    )
