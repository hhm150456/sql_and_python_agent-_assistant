from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, ValidationError

from agent.instrumentation import RunMetrics, new_trace_id, write_run_record

MODEL_PROVIDER = os.getenv("AGENT_PROVIDER", "google").lower()
MODEL_TEMPERATURE = 0.0
MODEL_MAX_TOKENS = 2048
DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-6",
    "google": "gemini-2.5-flash",
}
MAX_TOOL_RETRIES = 3
MAX_OUTPUT_RETRIES = 1
MAX_STEPS = 12


@dataclass(frozen=True)
class AgentFeatures:
    retries: bool = False
    planning: bool = False
    guardrails: bool = False


VARIANTS: dict[str, AgentFeatures] = {
    "V0": AgentFeatures(),
    "V1": AgentFeatures(retries=True),
    "V2": AgentFeatures(retries=True, planning=True),
    "V3": AgentFeatures(retries=True, planning=True, guardrails=True),
}

BASE_PROMPT = (
    "You are a data analysis assistant. Answer questions using the available "
    "analyst tools, inspect the schema before writing SQL, and do not invent results."
)
GUARDRAIL_PROMPT = (
    "If the question cannot be answered from the available schema and tool results, "
    "say so clearly. Do not guess. Return the final answer as one JSON object with "
    "a string 'answer' and an array of string 'evidence' fields."
)


class FinalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    evidence: list[str]


class VerificationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supported: bool
    reason: str


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    features: AgentFeatures
    plan: str
    steps: int
    retry_counts: dict[str, int]
    exhausted_retries: list[str]
    verification_attempts: int
    output_attempts: int
    verified: bool
    final_text: str
    error: str


class OutputValidationError(ValueError):
    """Raised when the model does not produce the required V3 output."""


def create_model() -> BaseChatModel:
    model_name = os.getenv("AGENT_MODEL", DEFAULT_MODELS.get(MODEL_PROVIDER, ""))
    if MODEL_PROVIDER == "anthropic":
        return ChatAnthropic(
            model_name=model_name,
            temperature=MODEL_TEMPERATURE,
            max_tokens_to_sample=MODEL_MAX_TOKENS,
        )
    if MODEL_PROVIDER == "google":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError(
                "Gemini support requires langchain-google-genai. "
                "Install it with: python -m pip install -r requirements-gemini.txt"
            ) from exc
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=MODEL_TEMPERATURE,
            max_tokens=MODEL_MAX_TOKENS,
        )
    raise ValueError(
        f"Unsupported AGENT_PROVIDER {MODEL_PROVIDER!r}; choose 'anthropic' or 'google'."
    )


def _text_content(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return ""


def _tool_key(name: str, args: object) -> str:
    return f"{name}:{json.dumps(args, sort_keys=True, separators=(',', ':'), default=str)}"


def _result_text(result: object) -> str:
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False, default=str)


def _tool_error(result: object) -> str | None:
    if isinstance(result, str):
        try:
            payload = json.loads(result)
        except json.JSONDecodeError:
            return None
    elif isinstance(result, dict):
        payload = result
    else:
        return None
    if isinstance(payload, dict) and isinstance(payload.get("error"), str):
        return payload["error"]
    return None


def build_graph(model: BaseChatModel, tools: list[BaseTool]):
    tool_model = model.bind_tools(tools)
    tools_by_name = {tool.name: tool for tool in tools}
    workflow = StateGraph(AgentState)

    async def planner_node(state: AgentState) -> dict[str, str]:
        response = await model.ainvoke(
            [
                SystemMessage(
                    content=(
                        "Write a concise numbered plan for answering the user's data "
                        "question. Include which tables to inspect, likely queries, and "
                        "whether Python is needed. Do not answer the question yet."
                    )
                ),
                *state["messages"],
            ]
        )
        return {"plan": _text_content(response)}

    async def agent_node(state: AgentState) -> dict[str, object]:
        features = state["features"]
        prompt = BASE_PROMPT
        if features.guardrails:
            prompt = f"{prompt}\n\n{GUARDRAIL_PROMPT}"
        if features.planning and state.get("plan"):
            prompt = (
                f"{prompt}\n\nFollow this plan, updating it only when tool results "
                f"require it:\n{state['plan']}"
            )
        response = await tool_model.ainvoke(
            [SystemMessage(content=prompt), *state["messages"]]
        )
        return {
            "messages": [response],
            "steps": state.get("steps", 0) + 1,
            "final_text": "",
        }

    async def tool_node(state: AgentState) -> dict[str, object]:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            raise TypeError("Tool execution requires an assistant tool-call message.")

        retry_counts = dict(state.get("retry_counts", {}))
        exhausted_retries = list(state.get("exhausted_retries", []))
        tool_messages: list[ToolMessage] = []

        for call in last_message.tool_calls:
            tool_name = call["name"]
            tool_call_id = call["id"]
            args = call["args"]
            key = _tool_key(tool_name, args)
            if key in exhausted_retries:
                tool_messages.append(
                    ToolMessage(
                        content=(
                            "Error: retry limit reached for this tool and arguments. "
                            "Use the available schema information or explain the blocker."
                        ),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                        status="error",
                    )
                )
                continue

            tool = tools_by_name.get(tool_name)
            if tool is None:
                error = f"Unknown tool: {tool_name}"
                result: object = {"error": error}
            else:
                try:
                    result = await tool.ainvoke(args)
                except Exception as exc:
                    result = {"error": f"{type(exc).__name__}: {exc}"}

            error = _tool_error(result)
            if error is not None and state["features"].retries:
                retries_used = retry_counts.get(key, 0)
                if retries_used < MAX_TOOL_RETRIES:
                    retries_used += 1
                    retry_counts[key] = retries_used
                    hint = (
                        f"Error: {error}. Re-check the schema with describe_table, "
                        "correct the tool arguments, and retry. "
                        f"Retry {retries_used} of {MAX_TOOL_RETRIES}."
                    )
                else:
                    exhausted_retries.append(key)
                    hint = (
                        f"Error: {error}. The limit of {MAX_TOOL_RETRIES} retries "
                        "for this tool and arguments has been reached."
                    )
                tool_messages.append(
                    ToolMessage(
                        content=hint,
                        tool_call_id=tool_call_id,
                        name=tool_name,
                        status="error",
                    )
                )
            elif error is not None:
                tool_messages.append(
                    ToolMessage(
                        content=f"Error: {error}",
                        tool_call_id=tool_call_id,
                        name=tool_name,
                        status="error",
                    )
                )
            else:
                tool_messages.append(
                    ToolMessage(
                        content=_result_text(result),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                )

        return {
            "messages": tool_messages,
            "retry_counts": retry_counts,
            "exhausted_retries": exhausted_retries,
        }

    async def output_validation_node(state: AgentState) -> dict[str, object]:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            raise TypeError("Output validation requires an assistant message.")
        content = _text_content(last_message)
        attempts = state.get("output_attempts", 0)
        try:
            FinalAnswer.model_validate_json(content)
        except (ValidationError, ValueError) as exc:
            if attempts < MAX_OUTPUT_RETRIES and state.get("steps", 0) < MAX_STEPS:
                return {
                    "messages": [
                        HumanMessage(
                            content=(
                                "Your previous response did not match the required JSON "
                                "schema. Return exactly one JSON object with string "
                                "'answer' and array-of-strings 'evidence' fields. "
                                f"Validation issue: {exc}"
                            )
                        )
                    ],
                    "output_attempts": attempts + 1,
                }
            return {
                "error": (
                    "V3 output is not valid JSON matching "
                    "{answer: string, evidence: string[]} after one retry."
                )
            }
        return {"final_text": content}

    async def verifier_node(state: AgentState) -> dict[str, object]:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            raise TypeError("Verification requires an assistant message.")
        answer = FinalAnswer.model_validate_json(_text_content(last_message))
        tool_results = [
            f"{message.name or 'tool'}: {_result_text(message.content)}"
            for message in state["messages"]
            if isinstance(message, ToolMessage) and message.status == "success"
        ]
        evidence = "\n".join(tool_results) or "No successful tool results are available."
        verification_prompt = (
            "Check whether the proposed answer is supported by the tool results. "
            "For numerical claims, confirm they appear in the relevant SQL output. "
            "Do not treat the answer's own evidence field as proof. Return only JSON "
            'with boolean "supported" and string "reason".\n\n'
            f"Question: {state['question']}\n"
            f"Proposed answer: {answer.answer}\n"
            f"Claimed evidence: {json.dumps(answer.evidence)}\n"
            f"Tool results:\n{evidence}"
        )
        response = await model.ainvoke([HumanMessage(content=verification_prompt)])
        try:
            decision = VerificationDecision.model_validate_json(_text_content(response))
        except (ValidationError, ValueError):
            decision = VerificationDecision(
                supported=False,
                reason="The verifier returned malformed JSON and could not confirm the claims.",
            )
        if decision.supported:
            return {"verified": True, "final_text": _text_content(last_message)}
        attempts = state.get("verification_attempts", 0)
        if attempts == 0 and state.get("steps", 0) < MAX_STEPS:
            return {
                "messages": [
                    HumanMessage(
                        content=(
                            "The verifier could not confirm the previous answer. "
                            f"Revise it using tool results, or state that it cannot be "
                            f"answered from the available evidence. Reason: {decision.reason}"
                        )
                    )
                ],
                "verification_attempts": attempts + 1,
                "verified": False,
            }
        return {
            "error": f"V3 answer failed verification: {decision.reason}",
            "verified": False,
        }

    def initial_route(state: AgentState) -> str:
        return "planner" if state["features"].planning else "agent"

    def after_agent(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            raise TypeError("The agent must produce an assistant message.")
        if last_message.tool_calls:
            if state["features"].guardrails and state.get("steps", 0) >= MAX_STEPS:
                return "step_limit"
            return "tools"
        return "validate" if state["features"].guardrails else "finish"

    def after_validation(state: AgentState) -> str:
        if state.get("error"):
            return "finish"
        last_message = state["messages"][-1]
        if isinstance(last_message, HumanMessage):
            return "agent"
        if state.get("verification_attempts", 0) == 0:
            return "verifier"
        return "finish"

    def after_verifier(state: AgentState) -> str:
        if state.get("error"):
            return "finish"
        if state.get("verified"):
            return "finish"
        return "agent" if state.get("verification_attempts", 0) == 1 else "finish"

    def step_limit_node(_state: AgentState) -> dict[str, str]:
        return {
            "final_text": (
                f"Stopped after reaching the V3 step budget of {MAX_STEPS}; "
                f"no further tools were run (completed {_state.get('steps', 0)} "
                "agent steps)."
            )
        }

    workflow.add_node("planner", planner_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)
    workflow.add_node("validate", output_validation_node)
    workflow.add_node("verifier", verifier_node)
    workflow.add_node("step_limit", step_limit_node)
    workflow.add_conditional_edges(
        START,
        initial_route,
        {"planner": "planner", "agent": "agent"},
    )
    workflow.add_edge("planner", "agent")
    workflow.add_conditional_edges(
        "agent",
        after_agent,
        {
            "tools": "tools",
            "validate": "validate",
            "finish": END,
            "step_limit": "step_limit",
        },
    )
    workflow.add_edge("tools", "agent")
    workflow.add_conditional_edges(
        "validate",
        after_validation,
        {"agent": "agent", "verifier": "verifier", "finish": END},
    )
    workflow.add_conditional_edges(
        "verifier",
        after_verifier,
        {"agent": "agent", "finish": END},
    )
    workflow.add_edge("step_limit", END)
    return workflow.compile()


def validate_variant(variant: str) -> AgentFeatures:
    try:
        return VARIANTS[variant.upper()]
    except KeyError as exc:
        options = ", ".join(VARIANTS)
        raise ValueError(f"Unknown variant {variant!r}; choose one of {options}.") from exc


async def run_question(
    graph,
    question: str,
    variant: str,
    *,
    task_id: str = "interactive",
    run: int = 1,
) -> str:
    if not question.strip():
        raise ValueError("Question must not be empty.")
    if not task_id.strip():
        raise ValueError("Task ID must not be empty.")
    if run < 1:
        raise ValueError("Run number must be positive.")
    features = validate_variant(variant)
    metrics = RunMetrics()
    trace_id = new_trace_id()
    provider = MODEL_PROVIDER
    model_name = os.getenv("AGENT_MODEL", DEFAULT_MODELS.get(provider, ""))
    invocation_config = {
        "recursion_limit": MAX_STEPS * 4 + 10,
        "run_id": trace_id,
        "callbacks": [metrics],
        "tags": ["agent-variants", variant.upper()],
        "metadata": {
            "task_id": task_id,
            "variant": variant.upper(),
            "run": run,
        },
    }
    if not features.guardrails:
        invocation_config.pop("recursion_limit")
    started_at = time.perf_counter()
    success = False
    failure_tag = None
    try:
        state = await graph.ainvoke(
            {
                "messages": [HumanMessage(content=question)],
                "question": question,
                "features": features,
                "plan": "",
                "steps": 0,
                "retry_counts": {},
                "exhausted_retries": [],
                "verification_attempts": 0,
                "output_attempts": 0,
                "verified": False,
                "final_text": "",
                "error": "",
            },
            config=invocation_config,
        )
        if state.get("error"):
            raise OutputValidationError(state["error"])
        final_text = state.get("final_text")
        if final_text:
            success = True
            return final_text
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage):
            success = True
            return _text_content(last_message)
        raise RuntimeError("The agent completed without producing a final answer.")
    except BaseException as exc:
        failure_tag = type(exc).__name__
        raise
    finally:
        write_run_record(
            task_id=task_id,
            variant=variant.upper(),
            run=run,
            success=success,
            metrics=metrics,
            latency_s=time.perf_counter() - started_at,
            failure_tag=failure_tag,
            trace_id=trace_id,
            provider=provider,
            model=model_name,
        )
