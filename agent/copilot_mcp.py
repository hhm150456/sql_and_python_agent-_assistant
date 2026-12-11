from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.server.fastmcp import FastMCP

from agent.graph import build_graph, create_model, run_question

ROOT = Path(__file__).resolve().parents[1]
ANALYST_SERVER = ROOT / "mcp-server" / "server.py"
load_dotenv(ROOT / ".env")

mcp = FastMCP("agent-variants")
_graph = None
_graph_lock = asyncio.Lock()


async def create_graph():
    client = MultiServerMCPClient(
        {
            "analyst": {
                "command": sys.executable,
                "args": [str(ANALYST_SERVER)],
                "transport": "stdio",
            }
        }
    )
    tools = await client.get_tools()
    return build_graph(create_model(), tools)


async def _load_graph():
    global _graph
    if _graph is None:
        async with _graph_lock:
            if _graph is None:
                _graph = await create_graph()
    return _graph


@mcp.tool()
async def analyze(
    question: str,
    variant: Literal["V0", "V1", "V2", "V3"] = "V0",
    task_id: str = "interactive",
    run: int = 1,
) -> str:
    """Answer a data question using one of the V0-V3 analyst graph variants."""
    graph = await _load_graph()
    return await run_question(
        graph, question, variant, task_id=task_id, run=run
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
