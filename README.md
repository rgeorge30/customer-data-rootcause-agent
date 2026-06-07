# Customer Data RootCause Agent (CDRCA)

## License and Usage
Copyright (c) 2026 [Cupid Equations LLC]. All rights reserved. 

This software and its source code are strictly proprietary. Anyone may view the source 
code on GitHub, but you are not permitted to download, use, modify, or distribute 
this software for any purpose without explicit written permission from the author.

An AI-powered agentic system that diagnoses data pipeline anomalies from customer support tickets. It reads an unstructured ticket (.docx), queries AWS data sources (Athena, Glue, S3, DynamoDB, CloudWatch), and produces a structured root cause report (.docx).

## Architecture

```
ticket.docx
    │
    ▼
[intent_parser]  ── claude-sonnet-4-6 ──► ProblemStatement (PII hashed)
    │
    ▼
[query_planner]  ── claude-haiku-4-5 ───► QueryPlan  (UNKNOWN → deterministic broad-sweep)
    │
    ▼
[tool_executor]  ── asyncio.gather ─────► tool_results[]  (Athena/Glue/S3/DDB/CW)
    │
    ▼
[synthesizer]    ── claude-haiku-4-5 ───► SynthesisResult
    │
    ├── needs_more_data=True  AND  iteration < MAX  ──► [query_planner]  (loop)
    │
    └── finalize ──────────────────────────────────────► [root_cause_isolator]
                                                               │  claude-sonnet-4-6
                                                               ▼
                                                        [report_writer]
                                                               │  python-docx
                                                               ▼
                                                        CDRCA_Report_*.docx
```

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.12 (required — 3.14 crashes native extensions) |
| uv | latest |
| AWS credentials | boto3 default credential chain (IAM role preferred) |
| Anthropic API key | `ANTHROPIC_API_KEY` environment variable |

## Setup

### 1. Install uv (if not installed)

```powershell
pip install uv
```

### 2. Create the virtual environment with Python 3.12

```powershell
uv python install 3.12
uv venv .venv --python 3.12
```

### 3. Activate the virtual environment

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Windows CMD
.venv\Scripts\activate.bat
```

### 4. Install dependencies

```powershell
uv pip install -r requirements.txt
```

### 5. Configure environment variables

Copy the example file and fill in your values:

```powershell
Copy-Item .env.example .env.local
```

Required variables (see `.env.example` for the full list):

```
ANTHROPIC_API_KEY=sk-ant-...
AGENT_S3_AUDIT_BUCKET=your-audit-bucket
AGENT_PROMPT_VERSION=v1
```

AWS credentials use the boto3 default chain — set `AWS_PROFILE` or configure an IAM role. Never hardcode keys.

### 6. (Optional) Provision DynamoDB tables for local testing

```powershell
.venv\Scripts\python.exe -m infra.provision_tables
```

## Running the Agent

```powershell
.venv\Scripts\python.exe main.py --ticket path/to/ticket.docx
```

### Options

```
--ticket  PATH   Path to the customer support ticket (.docx)  [required]
--output  DIR    Directory for the output report (default: same as ticket)
--debug          Enable verbose structlog JSON output
```

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Report produced successfully |
| 1 | Agent error (LLM failure, tool failure) — partial report may exist |
| 2 | Invalid arguments or ticket file not found |

### Example

```powershell
.venv\Scripts\python.exe main.py --ticket "tickets\TKT-2024-001.docx" --output "reports\"
```

Output: `reports\CDRCA_Report_TKT-2024-001_20240115T143022Z.docx`

## Running Tests

All 60+ unit tests run without AWS credentials (all external calls are mocked).

### Run all tests

```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
```

### Run only Phase 1 (tool/infra) tests

```powershell
.venv\Scripts\python.exe -m pytest tests/ -v -m "not unit or unit" -k "tool or config or audit or confidence or infra"
```

### Run only Phase 2 (graph/node) tests

```powershell
.venv\Scripts\python.exe -m pytest tests/unit/ -v
```

### Run a single test file

```powershell
.venv\Scripts\python.exe -m pytest tests/unit/test_e2e_graph.py -v
```

### Run a single test by name

```powershell
.venv\Scripts\python.exe -m pytest tests/unit/test_router.py::test_router_finalizes_at_max_iterations -v
```

### Run with coverage

```powershell
.venv\Scripts\python.exe -m pytest tests/ --cov=. --cov-report=term-missing
```

## Test Instructions with Mock Data

The E2E test (`tests/unit/test_e2e_graph.py`) is the primary verification gate. It:

1. Creates a temporary `.docx` ticket using python-docx
2. Mocks all Anthropic LLM calls with pre-canned JSON responses
3. Mocks all 5 AWS tool functions to return synthetic `QueryResult` dicts
4. Runs the full `build_graph().ainvoke(...)` pipeline
5. Asserts a valid output `.docx` is produced on disk

To run just the E2E verification gates:

```powershell
.venv\Scripts\python.exe -m pytest tests/unit/test_e2e_graph.py -v
```

Expected output:
```
tests/unit/test_e2e_graph.py::test_e2e_full_pipeline_produces_report     PASSED
tests/unit/test_e2e_graph.py::test_e2e_unknown_category_broad_sweep      PASSED
tests/unit/test_e2e_graph.py::test_e2e_critical_hitl_banner_in_report    PASSED
tests/unit/test_e2e_graph.py::test_e2e_confidence_routing_forced_resolution PASSED
```

## File Tree

```
Customer_Data_RootCause_Agent/
├── main.py                          # CLI entry point
├── requirements.txt                 # Runtime + test dependencies
├── pyproject.toml                   # Build config (requires Python >=3.12)
├── pytest.ini                       # asyncio_mode=auto, pythonpath=.
├── conftest.py                      # Root sys.path fix for test discovery
├── .env.example                     # All environment variable documentation
│
├── schemas/                         # Pydantic v2 data models
│   ├── problem_statement.py
│   ├── query_plan.py
│   ├── synthesis_result.py
│   └── root_cause_report.py
│
├── tools/                           # AWS tool wrappers (read-only IAM)
│   ├── base.py                      # QueryResult TypedDict + make_result()
│   ├── athena_tool.py               # Athena (parameterised, Iceberg support)
│   ├── glue_tool.py                 # Glue catalog version history
│   ├── s3_tool.py                   # S3 partition listing
│   ├── dynamodb_tool.py             # DynamoDB (Key/Attr ConditionExpression)
│   └── cloudwatch_tool.py           # CloudWatch Logs filter_log_events
│
├── utils/                           # Cross-cutting concerns
│   ├── config.py                    # AgentConfig (pydantic-settings)
│   ├── audit_logger.py              # structlog JSON, PII hashing
│   └── confidence_guard.py          # Deterministic confidence caps
│
├── prompts/                         # System prompt strings (versioned)
│   ├── intent_parser.py
│   ├── query_planner.py
│   ├── synthesizer.py
│   └── root_cause_isolator.py
│
├── nodes/                           # LangGraph node functions
│   ├── base.py                      # Anthropic client, retry, JSON extract
│   ├── intent_parser.py             # Reads .docx → ProblemStatement
│   ├── query_planner.py             # LLM → QueryPlan (UNKNOWN → broad-sweep)
│   ├── tool_executor.py             # asyncio.gather over tool specs
│   ├── synthesizer.py               # LLM → SynthesisResult
│   ├── root_cause_isolator.py       # LLM → RootCauseReport
│   └── report_writer.py             # python-docx output
│
├── graph/                           # LangGraph plumbing
│   ├── state.py                     # InvestigationState TypedDict + initial_state()
│   ├── router.py                    # confidence_router() conditional edge
│   └── builder.py                   # build_graph() — StateGraph compilation
│
├── infra/
│   └── provision_tables.py          # Idempotent DynamoDB provisioner
│
└── tests/
    ├── conftest.py                  # Fixtures: agent_config, moto_* mocks
    └── unit/
        ├── test_graph_state.py
        ├── test_router.py
        ├── test_intent_parser.py
        ├── test_query_planner.py
        ├── test_tool_executor.py
        ├── test_synthesizer.py
        ├── test_root_cause_isolator.py
        ├── test_report_writer.py
        ├── test_e2e_graph.py        # Verification gate (all external mocked)
        ├── test_tools_athena.py
        ├── test_tools_glue.py
        ├── test_tools_s3.py
        ├── test_tools_dynamodb.py
        ├── test_tools_cloudwatch.py
        ├── test_config.py
        ├── test_audit_logger.py
        ├── test_confidence_guard.py
        └── test_provision_tables.py
```

## Verifying the Build

```powershell
# 1. Confirm Python version
.venv\Scripts\python.exe --version
# Expected: Python 3.12.x

# 2. Run full test suite
.venv\Scripts\python.exe -m pytest tests/ -v --tb=short
# Expected: all tests PASSED, 0 errors

# 3. Verify the E2E gate specifically
.venv\Scripts\python.exe -m pytest tests/unit/test_e2e_graph.py -v
# Expected: 4 PASSED

# 4. Confirm imports resolve (no missing dependencies)
.venv\Scripts\python.exe -c "from graph.builder import build_graph; print('OK')"
```

## Rolling Back

### Roll back a dependency change

```powershell
# Restore requirements from git
git checkout requirements.txt
uv pip install -r requirements.txt
```

### Roll back source changes

```powershell
# View changed files
git status

# Discard a specific file
git checkout -- nodes/intent_parser.py

# Discard all uncommitted changes
git checkout -- .
```

### Remove the virtual environment and start fresh

```powershell
Remove-Item -Recurse -Force .venv
uv venv .venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

## Security Notes

- **No hardcoded credentials.** AWS access uses the boto3 default credential chain (IAM role → environment → `~/.aws`).
- **ANTHROPIC_API_KEY** is loaded exclusively from the environment; it is never logged.
- **PII hashing.** `reporter_email` and `customer_id` are SHA-256 hashed immediately in `intent_parser.py` before any logging or state storage.
- **Parameterised queries.** All Athena queries use the `Parameters` field. All DynamoDB queries use `Key()` / `Attr()` ConditionExpression objects — never raw string interpolation.
- **Read-only IAM.** Required tool permissions: `s3:GetObject`, `s3:ListBucket`, `athena:StartQueryExecution`, `athena:GetQueryExecution`, `athena:GetQueryResults`, `glue:GetTableVersions`, `dynamodb:Query`, `logs:FilterLogEvents`.
