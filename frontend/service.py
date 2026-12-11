from __future__ import annotations

from agent.copilot_mcp import create_graph
from agent.graph import run_question


async def analyze_question(
    question: str, variant: str, task_id: str, run: int
) -> str:
    graph = await create_graph()
    return await run_question(
        graph, question, variant, task_id=task_id, run=run
    )
