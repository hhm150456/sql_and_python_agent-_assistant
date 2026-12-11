import os, re, json, sys, subprocess, tempfile, logging
from pathlib import Path

import psycopg
from psycopg import sql
import sqlglot
from sqlglot import exp
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# stdout is the MCP protocol channel: log to stderr only, never print()
logging.basicConfig(stream=sys.stderr, level=logging.INFO)
log = logging.getLogger("analyst-tools")

mcp = FastMCP("analyst-tools")

DSN = os.environ["AGENT_DATABASE_URL"]
SCHEMA = "olist"
MAX_ROWS = 50
MAX_QUERY_CHARS = 5000
STATEMENT_TIMEOUT_MS = 30_000
REPORTS = ROOT / "reports"
SCRATCH = ROOT / "scratch"
REPORTS.mkdir(exist_ok=True)
SCRATCH.mkdir(exist_ok=True)

IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")

# ---------- SQL validation (layer 3) ----------

_FORBIDDEN_NAMES = [
    "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter",
    "Command", "Into", "Lock", "Set", "Copy", "TruncateTable", "Grant"
]
FORBIDDEN_NODES = tuple(getattr(exp, n) for n in _FORBIDDEN_NAMES if hasattr(exp, n))

BLOCKED_FUNCS = {
    "set_config", "dblink", "dblink_exec", "dblink_connect", "lo_import",
    "lo_export", "query_to_xml", "table_to_xml", "database_to_xml",
    "current_setting", "txid_current", "version"
}
BLOCKED_FUNC_PREFIXES = ("pg_", "lo_", "dblink")

def validate_sql(query: str) -> str | None:
    """Return an error message if the query is not allowed, else None."""
    if not query or not query.strip():
        return "empty query"
    if len(query) > MAX_QUERY_CHARS:
        return f"query too long (max {MAX_QUERY_CHARS} characters)"

    try:
        statements = [s for s in sqlglot.parse(query, dialect="postgres") if s is not None]
    except sqlglot.errors.SqlglotError as e:
        return f"could not parse query: {e}"

    if len(statements) != 1:
        return "exactly one statement is allowed"

    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union)):
        return "only SELECT queries (optionally with WITH) are allowed"

    # No writes hiding in CTEs or subqueries, no SELECT INTO, no FOR UPDATE
    for node in tree.find_all(exp.Expression):
        if isinstance(node, FORBIDDEN_NODES):
            return f"{type(node).__name__} is not allowed"

    # Only tables in the olist schema; no catalogs or system tables
    for t in tree.find_all(exp.Table):
        name, schema, catalog = t.name.lower(), t.db.lower(), t.catalog
        if catalog:
            return "cross-database references are not allowed"
        if schema and schema != SCHEMA:
            return f"only the '{SCHEMA}' schema may be queried"
        if name.startswith("pg_") or name == "information_schema":
            return "system tables are not allowed"

    # Dangerous functions
    for f in tree.find_all(exp.Func):
        fname = (f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower()
        if fname in BLOCKED_FUNCS or fname.startswith(BLOCKED_FUNC_PREFIXES):
            return f"function '{fname}' is not allowed"

    return None

# ---------- connection (layer 2) ----------

def connect():
    conn = psycopg.connect(DSN, connect_timeout=10)
    conn.read_only = True          # every transaction is BEGIN READ ONLY
    return conn

def _error(kind: str, message: str) -> str:
    return json.dumps({"error": message, "error_type": kind})

# ---------- tools ----------

@mcp.tool()
def list_tables() -> str:
    """List all tables available for analysis."""
    try:
        with connect() as c:
            rows = c.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = %s AND table_type = 'BASE TABLE' ORDER BY 1",
                (SCHEMA,),
            ).fetchall()
        return json.dumps([r[0] for r in rows])
    except Exception as e:
        log.exception("list_tables failed")
        return _error("execution", str(e))

@mcp.tool()
def describe_table(table: str) -> str:
    """Return the columns and 3 sample rows for a table."""
    if not IDENT_RE.match(table or ""):
        return _error("blocked", "invalid table name")
    try:
        with connect() as c:
            cols = c.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position",
                (SCHEMA, table),
            ).fetchall()
            if not cols:
                return _error("not_found", f"table '{table}' not found")
            q = sql.SQL("SELECT * FROM {}.{} LIMIT 3").format(
                sql.Identifier(SCHEMA), sql.Identifier(table))
            sample = c.execute(q).fetchall()
        return json.dumps({"columns": cols,
                           "sample": [[str(v) for v in r] for r in sample]})
    except Exception as e:
        log.exception("describe_table failed")
        return _error("execution", str(e))

@mcp.tool()
def run_sql(query: str) -> str:
    """Run ONE read-only PostgreSQL SELECT query against the olist schema.
    Returns at most 50 rows. Writes, DDL, multiple statements and system tables are rejected."""
    problem = validate_sql(query)
    if problem:
        log.warning("blocked query: %s | %.200s", problem, query)
        return _error("blocked", problem)
    try:
        with connect() as c:
            c.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
            c.execute("SET LOCAL lock_timeout = 5000")
            cur = c.execute(query)
            if cur.description is None:
                return _error("execution", "query returned no result set")
            rows = cur.fetchmany(MAX_ROWS + 1)
            truncated = len(rows) > MAX_ROWS
            rows = rows[:MAX_ROWS]
            c.rollback()           # nothing is ever committed
        return json.dumps({
            "columns": [d.name for d in cur.description],
            "rows": [[str(v) for v in r] for r in rows],
            "truncated": truncated,
        })
    except Exception as e:
        return _error("execution", str(e))

@mcp.tool()
def run_python(code: str) -> str:
    """Run Python (pandas, matplotlib available) with a 20s timeout.
    Save charts into the current working directory."""
    if len(code) > 20_000:
        return _error("blocked", "code too long")
    # Clean environment: the subprocess must NOT inherit DB credentials or API keys
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "MPLBACKEND": "Agg",
        "PYTHONIOENCODING": "utf-8",
    }
    with tempfile.TemporaryDirectory(dir=SCRATCH) as workdir:
        script = Path(workdir) / "job.py"
        script.write_text(code)
        try:
            p = subprocess.run(
                [sys.executable, "-I", str(script)],    # -I = isolated mode
                capture_output=True, text=True, timeout=20,
                cwd=workdir, env=clean_env,
            )
            return json.dumps({"stdout": p.stdout[-3000:], "stderr": p.stderr[-1500:]})
        except subprocess.TimeoutExpired:
            return _error("timeout", "execution exceeded 20s")

@mcp.tool()
def write_report(title: str, markdown: str) -> str:
    """Save the final report as a markdown file."""
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_")[:80] or "report"
    path = (REPORTS / f"{safe}.md").resolve()
    if REPORTS.resolve() not in path.parents:      # path traversal guard
        return _error("blocked", "invalid report title")
    if len(markdown) > 200_000:
        return _error("blocked", "report too large")
    path.write_text(markdown, encoding="utf-8")
    return json.dumps({"saved": str(path.relative_to(ROOT))})

if __name__ == "__main__":
    mcp.run(transport="stdio")