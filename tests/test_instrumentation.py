import json
from uuid import uuid4

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult, LLMResult
from langchain_core.tools import tool

from agent import graph as graph_module
from agent.graph import build_graph, run_question
from agent.instrumentation import estimate_cost_usd


class MetricsGraph:
    async def ainvoke(self, _state, config):
        metrics = config["callbacks"][0]
        metrics.on_chat_model_start({}, [[]], run_id=uuid4())
        metrics.on_tool_end('{"error": "missing column"}', run_id=uuid4())
        metrics.on_llm_end(
            LLMResult(
                generations=[
                    [
                        ChatGeneration(
                            message=AIMessage(
                                content="done",
                                tool_calls=[
                                    {
                                        "name": "probe",
                                        "args": {"item": "column"},
                                        "id": "probe-1",
                                        "type": "tool_call",
                                    }
                                ],
                                usage_metadata={
                                    "input_tokens": 100,
                                    "output_tokens": 20,
                                    "total_tokens": 120,
                                },
                            )
                        )
                    ]
                ]
            ),
            run_id=uuid4(),
        )
        self.config = config
        return {"messages": [AIMessage(content="done")], "final_text": ""}


class CallbackChatModel(BaseChatModel):
    responses: list[AIMessage]

    def bind_tools(self, _tools, **_kwargs):
        return self

    @property
    def _llm_type(self):
        return "callback-test"

    def _generate(self, _messages, stop=None, run_manager=None, **_kwargs):
        return ChatResult(
            generations=[ChatGeneration(message=self.responses.pop(0))]
        )


def test_cost_is_estimated_only_for_configured_rates():
    assert (
        estimate_cost_usd(
            "google", "gemini-3.5-flash-lite", 1_000_000, 1_000_000
        )
        == 2.8
    )
    assert (
        estimate_cost_usd("google", "gemini-2.5-flash", 1_000_000, 1_000_000)
        is None
    )


@pytest.mark.asyncio
async def test_run_question_writes_metrics_and_uses_root_trace_id(
    monkeypatch, tmp_path
):
    log_path = tmp_path / "runs.jsonl"
    monkeypatch.setenv("AGENT_RUN_LOG", str(log_path))
    monkeypatch.setattr(graph_module, "MODEL_PROVIDER", "anthropic")
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    graph = MetricsGraph()

    answer = await run_question(
        graph, "Count rows.", "V2", task_id="medium-01", run=2
    )

    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert answer == "done"
    assert len(records) == 1
    assert records[0] == {
        "task_id": "medium-01",
        "variant": "V2",
        "run": 2,
        "success": True,
        "steps": 1,
        "tool_calls": 1,
        "tool_errors": 1,
        "input_tokens": 100,
        "output_tokens": 20,
        "cost_usd": 0.0006,
        "latency_s": records[0]["latency_s"],
        "failure_tag": None,
        "trace_id": str(graph.config["run_id"]),
    }
    assert graph.config["metadata"] == {
        "task_id": "medium-01",
        "variant": "V2",
        "run": 2,
    }


@pytest.mark.asyncio
async def test_graph_callbacks_count_model_and_tool_runs(monkeypatch, tmp_path):
    log_path = tmp_path / "runs.jsonl"
    monkeypatch.setenv("AGENT_RUN_LOG", str(log_path))

    @tool
    def probe(item: str) -> str:
        """Return a known tool error."""
        return json.dumps({"error": f"missing {item}"})

    model = CallbackChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "probe",
                        "args": {"item": "column"},
                        "id": "probe-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The column is unavailable."),
        ]
    )
    graph = build_graph(model, [probe])

    answer = await run_question(graph, "Find the missing column.", "V0")

    record = json.loads(log_path.read_text().splitlines()[0])
    assert answer == "The column is unavailable."
    assert record["steps"] == 2
    assert record["tool_calls"] == 1
    assert record["tool_errors"] == 1


@pytest.mark.asyncio
async def test_run_question_logs_failed_execution_and_reraises(
    monkeypatch, tmp_path
):
    log_path = tmp_path / "runs.jsonl"
    monkeypatch.setenv("AGENT_RUN_LOG", str(log_path))

    class FailedGraph:
        async def ainvoke(self, _state, config):
            raise RuntimeError("model failed")

    with pytest.raises(RuntimeError, match="model failed"):
        await run_question(FailedGraph(), "Count rows.", "V0")

    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["success"] is False
    assert records[0]["failure_tag"] == "RuntimeError"
    assert records[0]["task_id"] == "interactive"
