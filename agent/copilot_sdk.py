from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from copilot import CopilotClient
from copilot.session import PermissionHandler
from copilot.session_events import AssistantMessageData

ROOT = Path(__file__).resolve().parents[1]


async def ask_copilot(
    question: str, variant: str, task_id: str, run: int
) -> str:
    async with CopilotClient(mode="empty") as client:
        async with await client.create_session(
            model=os.getenv("COPILOT_MODEL", "gpt-5"),
            mcp={
                "servers": {
                    "agent-variants": {
                        "type": "local",
                        "command": sys.executable,
                        "args": ["-m", "agent.copilot_mcp"],
                        "working_directory": str(ROOT),
                        "tools": ["analyze"],
                    }
                }
            },
            tools={"available_tools": ["mcp:agent-variants-analyze"]},
            permissions={"on_request": PermissionHandler.approve_all},
        ) as session:
            response = await session.send_and_wait(
                "Use the agent-variants-analyze MCP tool exactly once with "
                f"variant {variant}, task_id {task_id}, and run {run}; "
                f"this question: {question}"
            )
            if response is None or not isinstance(response.data, AssistantMessageData):
                raise RuntimeError("Copilot completed without an assistant response.")
            return response.data.content


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a Copilot-backed analyst agent.")
    parser.add_argument("--variant", choices=("V0", "V1", "V2", "V3"), default="V0")
    parser.add_argument("--task-id", default="interactive")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("question")
    args = parser.parse_args()
    print(
        asyncio.run(
            ask_copilot(args.question, args.variant, args.task_id, args.run)
        )
    )


if __name__ == "__main__":
    main()
