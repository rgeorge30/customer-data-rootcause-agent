"""
tests/unit/test_confidence_guard.py — Phase 1 verification gate tests
"""

import time

import pytest

from tools.base import make_result
from utils.confidence_guard import apply_confidence_guard


def _make_success(rows: int, idx: int = 0):
    start = time.monotonic() - 0.01
    return make_result(
        tool_call_id=f"tc-{idx}",
        tool_name="query_athena",
        status="SUCCESS",
        start_time=start,
        rows_returned=rows,
        data=[{"x": i} for i in range(rows)],
    )


def _make_failure(idx: int = 99):
    start = time.monotonic() - 0.01
    return make_result(
        tool_call_id=f"tc-{idx}",
        tool_name="query_glue_catalog_history",
        status="FAILURE",
        start_time=start,
        error="AccessDenied",
    )


@pytest.mark.unit
def test_confidence_guard_caps_when_fewer_than_two_sources(agent_config):
    """
    Phase 1 gate: fewer than 2 successful sources must cap confidence at 0.60.
    """
    results = [_make_success(50, 0)]  # only 1 source
    adjusted = apply_confidence_guard(0.90, results, agent_config)
    assert adjusted == agent_config.AGENT_GUARD_LOW_CAP


@pytest.mark.unit
def test_confidence_guard_caps_when_fewer_than_ten_rows(agent_config):
    """
    Phase 1 gate: fewer than 10 total rows must cap confidence at 0.70.
    """
    results = [_make_success(3, 0), _make_success(2, 1)]  # 2 sources but only 5 rows
    adjusted = apply_confidence_guard(0.90, results, agent_config)
    assert adjusted == agent_config.AGENT_GUARD_ROW_CAP


@pytest.mark.unit
def test_confidence_guard_does_not_raise_confidence(agent_config):
    """
    Phase 1 gate: guard must never increase confidence above the raw value.
    """
    results = [_make_success(100, 0), _make_success(100, 1)]
    # raw = 0.40; sources and rows are sufficient so no cap applies
    adjusted = apply_confidence_guard(0.40, results, agent_config)
    assert adjusted == 0.40


@pytest.mark.unit
def test_confidence_guard_both_caps_apply_minimum_wins(agent_config):
    """When both source and row caps apply, the more restrictive (lower) cap wins."""
    results = [_make_success(5, 0)]  # 1 source (< 2), 5 rows (< 10)
    adjusted = apply_confidence_guard(0.95, results, agent_config)
    # GUARD_LOW_CAP=0.60 < GUARD_ROW_CAP=0.70, so 0.60 applies
    assert adjusted == agent_config.AGENT_GUARD_LOW_CAP


@pytest.mark.unit
def test_confidence_guard_ignores_failed_results_in_source_count(agent_config):
    """FAILURE results must not count toward source_count for the guard."""
    results = [_make_failure(0), _make_success(100, 1)]  # 1 success, 1 failure
    adjusted = apply_confidence_guard(0.90, results, agent_config)
    # Only 1 successful source → cap at GUARD_LOW_CAP
    assert adjusted == agent_config.AGENT_GUARD_LOW_CAP


@pytest.mark.unit
def test_confidence_guard_no_adjustment_when_sufficient_evidence(agent_config):
    """With >= 2 sources and >= 10 rows, raw confidence must pass through unchanged."""
    results = [_make_success(50, i) for i in range(3)]
    adjusted = apply_confidence_guard(0.85, results, agent_config)
    assert adjusted == 0.85


@pytest.mark.unit
def test_confidence_guard_empty_results(agent_config):
    """Empty tool_results (e.g., UNKNOWN broad-sweep not yet run) caps at 0.60."""
    adjusted = apply_confidence_guard(0.95, [], agent_config)
    assert adjusted == agent_config.AGENT_GUARD_LOW_CAP
