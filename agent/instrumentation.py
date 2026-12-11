from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

ROOT = Path(__file__).resolve().parents[1]
PRICING_FILE = ROOT / "config" / "pricing.json"
DEFAULT_RUN_LOG = ROOT / "logs" / "runs.jsonl"
_write_lock = threading.Lock()


class RunMetrics(BaseCallbackHandler):
    def __init__(self) -> None:
        self.steps = 0
        self.tool_calls = 0
        self.tool_errors = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._has_input_tokens = False
        self._has_output_tokens = False

    def on_chat_model_start(self, serialized: dict[str, Any], messages: list[list[Any]], **kwargs: Any) -> None:
        self.steps += 1

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> None:
        self.steps += 1

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        if _contains_error(output):
            self.tool_errors += 1

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        self.tool_errors += 1

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generation_list in response.generations:
            for generation in generation_list:
                message = getattr(generation, "message", None)
                self.tool_calls += len(getattr(message, "tool_calls", []))
        usage = _usage_from_result(response)
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        if input_tokens is not None:
            self.input_tokens += input_tokens
            self._has_input_tokens = True
        if output_tokens is not None:
            self.output_tokens += output_tokens
            self._has_output_tokens = True

    def token_counts(self) -> tuple[int | None, int | None]:
        return (
            self.input_tokens if self._has_input_tokens else None,
            self.output_tokens if self._has_output_tokens else None,
        )


def _usage_from_result(response: LLMResult) -> dict[str, int]:
    totals: dict[str, int] = {}
    for generation_list in response.generations:
        for generation in generation_list:
            message = getattr(generation, "message", None)
            usage = getattr(message, "usage_metadata", None)
            if isinstance(usage, dict):
                _add_usage(totals, usage)
    if totals:
        return totals

    llm_output = response.llm_output or {}
    usage = llm_output.get("token_usage") or llm_output.get("usage")
    if isinstance(usage, dict):
        _add_usage(totals, usage)
    return totals


def _add_usage(totals: dict[str, int], usage: dict[str, Any]) -> None:
    for output_key, input_keys in (
        ("input_tokens", ("input_tokens", "prompt_tokens")),
        ("output_tokens", ("output_tokens", "completion_tokens")),
    ):
        for input_key in input_keys:
            value = usage.get(input_key)
            if isinstance(value, int) and not isinstance(value, bool):
                totals[output_key] = value
                break


def _contains_error(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            str(key).lower() == "error" or _contains_error(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_error(item) for item in value)
    if isinstance(value, str):
        try:
            return _contains_error(json.loads(value))
        except json.JSONDecodeError:
            return "error" in value.lower()
    return False


def estimate_cost_usd(
    provider: str,
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
) -> float | None:
    if input_tokens is None or output_tokens is None:
        return None

    with PRICING_FILE.open(encoding="utf-8") as pricing_file:
        pricing = json.load(pricing_file)
    model_pricing = pricing["models"].get(provider.lower(), {}).get(model)
    if not isinstance(model_pricing, dict):
        return None

    input_rate = model_pricing.get("input_usd_per_million")
    output_rate = model_pricing.get("output_usd_per_million")
    if not isinstance(input_rate, (int, float)) or not isinstance(
        output_rate, (int, float)
    ):
        return None
    cost = (
        input_tokens * input_rate + output_tokens * output_rate
    ) / 1_000_000
    return round(cost, 9)


def write_run_record(
    *,
    task_id: str,
    variant: str,
    run: int,
    success: bool,
    metrics: RunMetrics,
    latency_s: float,
    failure_tag: str | None,
    trace_id: UUID,
    provider: str,
    model: str,
) -> None:
    input_tokens, output_tokens = metrics.token_counts()
    record = {
        "task_id": task_id,
        "variant": variant,
        "run": run,
        "success": success,
        "steps": metrics.steps,
        "tool_calls": metrics.tool_calls,
        "tool_errors": metrics.tool_errors,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": estimate_cost_usd(
            provider, model, input_tokens, output_tokens
        ),
        "latency_s": round(latency_s, 3),
        "failure_tag": failure_tag,
        "trace_id": str(trace_id),
    }
    path = Path(os.getenv("AGENT_RUN_LOG", str(DEFAULT_RUN_LOG)))
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    with _write_lock, path.open("a", encoding="utf-8") as log_file:
        log_file.write(line)
        log_file.flush()


def new_trace_id() -> UUID:
    return uuid4()
