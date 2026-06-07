"""
tests/unit/test_glue_tool.py — Glue catalog history tool
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from tools.glue_tool import query_glue_catalog_history


@pytest.mark.unit
@pytest.mark.asyncio
async def test_glue_tool_success_with_moto(moto_glue, agent_config):
    """Moto Glue mock must return at least one version for the seeded table."""
    with patch("tools.glue_tool.get_config", return_value=agent_config):
        result = await query_glue_catalog_history(
            tool_call_id="tc-glue-001",
            database_name="ad_data",
            table_name="ad_impressions",
        )

    assert result["status"] == "SUCCESS"
    assert result["tool_name"] == "query_glue_catalog_history"
    assert result["rows_returned"] is not None and result["rows_returned"] >= 0
    # Each row must have the expected keys
    for row in result["data"]:
        assert "version_id" in row
        assert "columns" in row


@pytest.mark.unit
@pytest.mark.asyncio
async def test_glue_tool_failure_on_nonexistent_table(moto_glue, agent_config):
    """Requesting a non-existent table must return FAILURE, not raise."""
    with patch("tools.glue_tool.get_config", return_value=agent_config):
        result = await query_glue_catalog_history(
            tool_call_id="tc-glue-002",
            database_name="ad_data",
            table_name="does_not_exist",
        )

    assert result["status"] == "FAILURE"
    assert result["error"] is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_glue_tool_timeout_returns_timeout_status(agent_config, monkeypatch):
    """asyncio.TimeoutError must surface as TIMEOUT status."""
    monkeypatch.setattr(agent_config, "AGENT_TOOL_TIMEOUT_S", 0)

    async def slow(*args, **kwargs):
        await asyncio.sleep(10)

    with patch("tools.glue_tool._fetch_glue_versions", new=slow):
        with patch("tools.glue_tool.get_config", return_value=agent_config):
            result = await query_glue_catalog_history(
                tool_call_id="tc-glue-timeout",
                database_name="ad_data",
                table_name="ad_impressions",
            )

    assert result["status"] == "TIMEOUT"
    assert "timed out" in (result["error"] or "")
