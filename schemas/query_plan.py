"""
schemas/query_plan.py

Output of the Query Planner node.  Describes which AWS tools to call and
in what order (priority) to gather evidence for the current iteration.

tool_name is a closed Literal so the tool-dispatch router can validate
at parse time that the LLM has not invented a non-existent tool.
iceberg_mode=True in the parameters dict signals query_athena() to
use Iceberg-specific SQL ($snapshots, FOR TIMESTAMP AS OF).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ToolCallSpec(BaseModel):
    tool_call_id: str
    tool_name: str = Field(
        description=(
            "One of: query_glue_catalog_history, query_athena, "
            "query_s3_partitions, query_dynamodb, query_cloudwatch"
        )
    )
    parameters: dict[str, str | int | list | bool] = Field(
        description=(
            "Free-form parameters forwarded verbatim to the tool. "
            "Never interpolated into SQL strings — always passed via "
            "Athena ExecutionParameters or DynamoDB ConditionExpression."
        )
    )
    expected_signal: str = Field(
        description="Human-readable description of what a positive result would look like."
    )
    priority: int = Field(
        ge=1,
        description="Lower value = higher priority; determines fan-out ordering.",
    )


class QueryPlan(BaseModel):
    iteration: int = Field(ge=1)
    tool_calls: list[ToolCallSpec]
    rationale: str = Field(
        description="One-paragraph explanation of why these tools were selected."
    )
    query_planner_model: str
    query_planner_prompt_version: str
