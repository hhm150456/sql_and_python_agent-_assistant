import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from agent import graph as graph_module
from agent.graph import (
    VARIANTS,
    build_graph,
    run_question,
)


class ScriptedModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.inputs = []
        self.bound_tools = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    async def ainvoke(self, messages):
        self.inputs.append(messages)
        return self.responses.pop(0)


def tool_call(call_id: str, name: str = "probe", args: dict | None = None) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args or {"column": "missing"},
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


@pytest.mark.asyncio
async def test_adjacent_variants_add_exactly_one_feature():
    names = ("retries", "planning", "guardrails")
    variants = [VARIANTS[name] for name in ("V0", "V1", "V2", "V3")]

    for previous, current in zip(variants, variants[1:]):
        assert sum(
            getattr(previous, name) != getattr(current, name) for name in names
        ) == 1


def test_gemini_model_uses_shared_sampling_settings(monkeypatch):
    monkeypatch.setattr(graph_module, "MODEL_PROVIDER", "google")
    monkeypatch.setenv("AGENT_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

    model = graph_module.create_model()

    assert model.model == "gemini-2.5-flash"
    assert model.temperature == graph_module.MODEL_TEMPERATURE
    assert model.max_output_tokens == graph_module.MODEL_MAX_TOKENS


def test_anthropic_model_uses_same_sampling_settings(monkeypatch):
    monkeypatch.setattr(graph_module, "MODEL_PROVIDER", "anthropic")
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    model = graph_module.create_model()

    assert model.model == graph_module.DEFAULT_MODELS["anthropic"]
    assert model.temperature == graph_module.MODEL_TEMPERATURE
    assert model.max_tokens == graph_module.MODEL_MAX_TOKENS


@pytest.mark.asyncio
async def test_retry_limit_allows_three_retries_after_initial_tool_call():
    calls = 0

    @tool
    async def probe(column: str) -> str:
        """Return a deterministic missing-column error for retry testing."""
        nonlocal calls
        calls += 1
        return json.dumps({"error": f"no such column {column}"})

    model = ScriptedModel(
        [
            tool_call("call-0"),
            tool_call("call-1"),
            tool_call("call-2"),
            tool_call("call-3"),
            tool_call("call-4"),
            AIMessage(content="The requested column is not available."),
        ]
    )
    graph = build_graph(model, [probe])

    answer = await run_question(graph, "Find the missing column.", "V1")

    assert calls == 4
    assert answer == "The requested column is not available."
    assert any(
        isinstance(message, ToolMessage) and "describe_table" in message.content
        for message in model.inputs[1]
    )
    tool_feedback = [
        message
        for message in model.inputs[-1]
        if isinstance(message, ToolMessage)
    ]
    assert "retry limit reached" in tool_feedback[-1].content


@pytest.mark.asyncio
async def test_v3_retries_invalid_json_and_verifies_final_answer():
    @tool
    async def run_sql(query: str) -> str:
        """Return a deterministic one-row SQL result for verifier testing."""
        assert query
        return json.dumps({"columns": ["count"], "rows": [["3"]]})

    model = ScriptedModel(
        [
            AIMessage(content="1. Inspect the schema\n2. Query the data"),
            tool_call("sql-0", "run_sql", {"query": "SELECT COUNT(*) FROM orders"}),
            AIMessage(content="not JSON"),
            AIMessage(
                content=json.dumps(
                    {"answer": "There are 3 orders.", "evidence": ["run_sql returned 3"]}
                )
            ),
            AIMessage(
                content=json.dumps(
                    {"supported": False, "reason": "Cite the actual SQL result."}
                )
            ),
            AIMessage(
                content=json.dumps(
                    {
                        "answer": "There are 3 orders.",
                        "evidence": ["The run_sql output row contains 3."],
                    }
                )
            ),
        ]
    )
    graph = build_graph(model, [run_sql])

    answer = await run_question(graph, "How many orders are there?", "V3")

    assert json.loads(answer) == {
        "answer": "There are 3 orders.",
        "evidence": ["The run_sql output row contains 3."],
    }
    assert any(
        isinstance(message, HumanMessage) and "required JSON schema" in message.content
        for message in model.inputs[3]
    )
    assert any(
        isinstance(message, HumanMessage) and "Tool results:" in message.content
        and "run_sql" in message.content
        for message in model.inputs[4]
    )
    assert sum(
        isinstance(message, HumanMessage) and message.content.startswith("Check whether")
        for messages in model.inputs
        for message in messages
    ) == 1


@pytest.mark.asyncio
async def test_v3_step_budget_stops_before_an_over_budget_tool_call(monkeypatch):
    monkeypatch.setattr(graph_module, "MAX_STEPS", 2)
    model = ScriptedModel(
        [
            AIMessage(content="1. Inspect schema"),
            tool_call("step-1"),
            tool_call("step-2"),
        ]
    )
    graph = build_graph(model, [])

    answer = await run_question(graph, "Find the missing column.", "V3")

    assert answer.startswith("Stopped after reaching the V3 step budget of 2")
    assert len(model.inputs) == 3
