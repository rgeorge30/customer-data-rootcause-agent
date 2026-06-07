"""
tests/unit/test_config.py — AgentConfig validation (Phase 1 verification gate)
"""

import pytest
from pydantic import ValidationError

from utils.config import AgentConfig, get_config


@pytest.mark.unit
def test_agent_config_prompt_version_is_required(monkeypatch):
    """Startup must fail when AGENT_PROMPT_VERSION is not set."""
    env = {
        "ANTHROPIC_API_KEY": "sk-ant-x",
        "AGENT_S3_AUDIT_BUCKET": "bucket",
        # AGENT_PROMPT_VERSION deliberately omitted
    }
    for k in list(monkeypatch._env_patches if hasattr(monkeypatch, "_env_patches") else []):
        pass
    import os
    saved = os.environ.copy()
    try:
        for k in ["AGENT_PROMPT_VERSION", "AGENT_S3_AUDIT_BUCKET", "ANTHROPIC_API_KEY"]:
            os.environ.pop(k, None)
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-x"
        os.environ["AGENT_S3_AUDIT_BUCKET"] = "bucket"
        with pytest.raises(ValidationError) as exc_info:
            AgentConfig()  # type: ignore[call-arg]
        errors = exc_info.value.errors()
        fields = {e["loc"][0] for e in errors}
        assert "AGENT_PROMPT_VERSION" in fields
    finally:
        os.environ.clear()
        os.environ.update(saved)


@pytest.mark.unit
def test_agent_config_s3_bucket_is_required(monkeypatch):
    """Startup must fail when AGENT_S3_AUDIT_BUCKET is not set."""
    import os
    saved = os.environ.copy()
    try:
        for k in ["AGENT_PROMPT_VERSION", "AGENT_S3_AUDIT_BUCKET", "ANTHROPIC_API_KEY"]:
            os.environ.pop(k, None)
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-x"
        os.environ["AGENT_PROMPT_VERSION"] = "v1"
        with pytest.raises(ValidationError) as exc_info:
            AgentConfig()  # type: ignore[call-arg]
        errors = exc_info.value.errors()
        fields = {e["loc"][0] for e in errors}
        assert "AGENT_S3_AUDIT_BUCKET" in fields
    finally:
        os.environ.clear()
        os.environ.update(saved)


@pytest.mark.unit
def test_agent_config_confidence_threshold_range(agent_config):
    """AGENT_CONFIDENCE_THRESHOLD must be in [0, 1]."""
    import os
    saved = os.environ.copy()
    try:
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-x"
        os.environ["AGENT_S3_AUDIT_BUCKET"] = "bucket"
        os.environ["AGENT_PROMPT_VERSION"] = "v1"
        os.environ["AGENT_CONFIDENCE_THRESHOLD"] = "1.5"  # out of range
        with pytest.raises(ValidationError) as exc_info:
            AgentConfig()  # type: ignore[call-arg]
        errors = exc_info.value.errors()
        fields = {e["loc"][0] for e in errors}
        assert "AGENT_CONFIDENCE_THRESHOLD" in fields
    finally:
        os.environ.clear()
        os.environ.update(saved)


@pytest.mark.unit
def test_agent_config_defaults_applied(agent_config):
    """Verify known defaults are set correctly when not overridden."""
    assert agent_config.AGENT_PARSER_MODEL == "claude-sonnet-4-6"
    assert agent_config.AGENT_PLANNER_MODEL == "claude-haiku-4-5"
    assert agent_config.AGENT_MAX_ITERATIONS == 3
    assert agent_config.AGENT_TOOL_TIMEOUT_S == 30


@pytest.mark.unit
def test_agent_config_api_key_not_in_repr(agent_config):
    """ANTHROPIC_API_KEY must not appear in repr (Field has repr=False)."""
    assert "sk-ant" not in repr(agent_config)


@pytest.mark.unit
def test_get_config_returns_same_instance(agent_config):
    """get_config() is cached; two calls must return the same object."""
    get_config.cache_clear()
    import os
    saved = os.environ.copy()
    try:
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-x"
        os.environ["AGENT_S3_AUDIT_BUCKET"] = "bucket"
        os.environ["AGENT_PROMPT_VERSION"] = "v1"
        c1 = get_config()
        c2 = get_config()
        assert c1 is c2
    finally:
        get_config.cache_clear()
        os.environ.clear()
        os.environ.update(saved)
