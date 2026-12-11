# Analyst Agent

An analyst assistant that answers questions over the Olist e-commerce dataset.
It uses LangGraph for its reasoning loop, PostgreSQL-backed MCP tools for data
access, and offers Streamlit and GitHub Copilot front ends.

## Project layout

```text
agent/                 LangGraph workflow, model setup, MCP and Copilot SDK clients
config/pricing.json    Token prices used by run instrumentation
data/                  Olist CSV data loaded into PostgreSQL
eval/tasks.yaml        Benchmark task definitions and expected SQL
frontend/              Streamlit UI and its analysis service
mcp-server/server.py   PostgreSQL, Python, and report MCP tools
scripts/load_data.py   CSV-to-PostgreSQL loader
tests/                 Graph and instrumentation tests
```

The Streamlit UI and Copilot integrations call the same graph and analyst tools.
The benchmark questions are data only; this repository does not currently
include a benchmark runner.

## Agent variants

Each request selects one cumulative variant. Adjacent variants add one feature:

| Variant | Behavior |
| --- | --- |
| V0 | Basic ReAct loop |
| V1 | V0 plus tool-error feedback, with at most three retries per tool and arguments |
| V2 | V1 plus a numbered plan injected into each agent step |
| V3 | V2 plus a 12-step limit, one verifier correction, JSON output validation/retry, and abstention |

V0–V2 return plain text. V3 returns a JSON object with a string `answer` and a
string-array `evidence`, then verifies the answer against successful tool output.

All variants use one LangChain model configuration: `AGENT_PROVIDER` (default
`google`), `AGENT_MODEL`, temperature `0`, and a 2048-token output limit.
The default model is `gemini-2.5-flash`; Anthropic is also supported.

## Requirements and installation

Use Python and PostgreSQL. From the repository root, install the base
dependencies and the optional dependencies for the front end(s) you plan to use:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-gemini.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
```

Optional integrations are kept separate:

| Requirement file | Purpose |
| --- | --- |
| `requirements-streamlit.txt` | Streamlit demo |
| `requirements-copilot.txt` | GitHub Copilot SDK CLI |
| `requirements-gemini.txt` | Google Gemini model provider |
| `requirements-dev.txt` | Pytest test runner |

Install `requirements-gemini.txt` after the base requirements. If using both
Gemini and the Copilot SDK, install the Copilot requirements first and Gemini
last; the Gemini file pins a compatible `tenacity` version.

## Configuration

Create a `.env` file in the repository root. Do not commit it. The required
values depend on the interfaces and model provider you use:

```dotenv
# Runtime analyst tools; use a PostgreSQL role with read-only access.
AGENT_DATABASE_URL=postgresql://analyst:password@localhost:5432/olist

# Required only when loading or refreshing the CSV data.
ADMIN_DATABASE_URL=postgresql://loader:password@localhost:5432/olist

# Gemini is the default provider.
GOOGLE_API_KEY=your-google-api-key
# AGENT_PROVIDER=google
# AGENT_MODEL=gemini-2.5-flash

# To use Anthropic instead, set AGENT_PROVIDER=anthropic and provide:
# ANTHROPIC_API_KEY=your-anthropic-api-key
# AGENT_MODEL=claude-sonnet-4-6
```

The runtime MCP tools read `AGENT_DATABASE_URL` and connect in read-only mode.
The data loader uses `ADMIN_DATABASE_URL`; its role needs permission to create
or replace tables in the `olist` schema. The schema must already exist, for
example:

```sql
CREATE SCHEMA IF NOT EXISTS olist;
```

To use LangSmith tracing, also set `LANGSMITH_TRACING=true` and
`LANGSMITH_API_KEY`; `LANGSMITH_PROJECT` is optional. The Copilot SDK uses
`COPILOT_MODEL` to select the Copilot model, separately from the LangChain
analyst model configured above.

## Load the data

The repository includes Olist CSV files in `data/`. Run the loader from the
repository root after setting `ADMIN_DATABASE_URL` and creating the schema:

```powershell
.\.venv\Scripts\python.exe scripts\load_data.py
```

The script loads each `data/*.csv` file into the `olist` schema. It uses
`if_exists="replace"`, so running it again replaces the corresponding tables.
The runtime tools inspect tables in this schema and limit SQL results to 50 rows.

## Streamlit demo

Install the base and Streamlit requirements, configure the model and database,
then launch from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
.\.venv\Scripts\python.exe -m streamlit run frontend\streamlit_app.py
```

The sidebar selects V0–V3 and accepts a task ID and run number. Submit a
question to display the answer; V3 also displays its evidence. Successful and
failed invocations are recorded by the shared graph instrumentation.

## GitHub Copilot Chat via MCP

The workspace configuration at `.vscode/mcp.json` registers the `analyze` MCP
tool. Start `agent-variants` from VS Code's MCP controls if it does not start
automatically, then ask Copilot Chat to use `analyze` with a question and a
variant (`V0`, `V1`, `V2`, or `V3`). The server requires the model credentials
and database configuration described above.

## GitHub Copilot SDK CLI

Install the Copilot SDK requirements, authenticate the Copilot CLI, then run a
question from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-copilot.txt
.\.venv\Scripts\python.exe -m copilot download-runtime --in-process
.\.venv\Scripts\python.exe -m agent.copilot_sdk --variant V3 "Which product category has the most orders?"
```

The SDK client is a Copilot-compatible front end that calls the same MCP graph;
it is not a LangChain model provider. `COPILOT_MODEL` controls the Copilot
client model. The analyst graph still uses `AGENT_PROVIDER`, `AGENT_MODEL`, and
the corresponding model credentials.

## PostgreSQL and Python analyst tools

`mcp-server/server.py` exposes these tools to the graph:

- `list_tables` and `describe_table` inspect the `olist` schema.
- `run_sql` permits one read-only PostgreSQL `SELECT`, rejects writes and
  system-table access, enforces query and execution limits, and returns at most
  50 rows.
- `run_python` executes analysis code in a time-limited subprocess without
  inheriting database credentials or API keys.
- `write_report` saves Markdown reports under `reports/`.

Configure PostgreSQL access and treat questions and analysis code as untrusted
input. The SQL checks and subprocess isolation are safeguards, not a substitute
for least-privilege database credentials or operating-system sandboxing.

## Tests

Install the development requirements and run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

The tests cover variant progression, retry behavior, V3 validation and
verification, step limits, model settings, and run instrumentation. They do not
require a live model or PostgreSQL connection.

## Instrumentation, evaluation IDs, and pricing

Every `run_question` invocation appends one JSON record to
`logs/runs.jsonl` by default. Records include the task ID, variant, run number,
model-call steps, tool calls/errors, available token usage, estimated cost,
latency, failure tag, and trace ID. Set `AGENT_RUN_LOG` to change the log path.
Unknown token usage or an unpriced model is recorded as `null`.

Pass a task ID and run number through the Copilot MCP tool or the SDK CLI:

```powershell
.\.venv\Scripts\python.exe -m agent.copilot_sdk --variant V2 --task-id medium-01 --run 2 "Which product category has the most orders?"
```

`eval/tasks.yaml` contains easy, medium, hard, and adversarial benchmark
definitions with expected SQL, verification SQL, answer types, tolerances, and
step budgets. Run the benchmark from the repository root after configuring
`AGENT_DATABASE_URL` and the model credentials:

```powershell
.\.venv\Scripts\python.exe -m agent.evaluate --output logs\benchmark-results.json
```

By default this runs every task against V0–V3 once. Narrow a run with
`--tier easy`, select tasks with `--task-id easy-01 easy-02`, choose variants
with `--variants V2 V3`, or repeat each case with `--runs 3`. The runner checks
ground-truth SQL against the independent verification SQL before evaluation,
scores answers using each task's tolerance, prints per-run and per-variant
accuracy, and optionally writes the detailed report to the path passed to
`--output`. Agent run instrumentation is still appended to `logs/runs.jsonl`.

`config/pricing.json` contains the token rates used for estimates (USD per
million tokens). Check provider pricing before relying on estimates; unknown
model prices intentionally remain `null`.

For LangSmith traces, set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`;
optionally set `LANGSMITH_PROJECT`. The run UUID is used as the root LangChain
run ID and is written as `trace_id` in the JSONL record.
