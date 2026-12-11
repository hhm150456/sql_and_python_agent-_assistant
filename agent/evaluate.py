from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import psycopg
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = ROOT / "eval" / "tasks.yaml"
VARIANTS = ("V0", "V1", "V2", "V3")
TIERS = ("easy", "medium", "hard", "adversarial")
NUMBER_PATTERN = re.compile(
    r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.])"
)

load_dotenv(ROOT / ".env")

from agent.copilot_mcp import create_graph
from agent.graph import run_question


def load_tasks(path: Path = TASKS_PATH) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as task_file:
        tasks = yaml.safe_load(task_file)

    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"Benchmark file {path} must contain a non-empty task list.")

    seen_ids: set[str] = set()
    required = {
        "id",
        "tier",
        "question",
        "ground_truth_sql",
        "verification_sql",
        "answer_type",
        "tolerance",
    }
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError(f"Every benchmark entry in {path} must be a mapping.")
        missing = required - task.keys()
        if missing:
            raise ValueError(
                f"Benchmark task is missing required fields: {', '.join(sorted(missing))}."
            )
        task_id = task["id"]
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Every benchmark task must have a non-empty string ID.")
        if task_id in seen_ids:
            raise ValueError(f"Duplicate benchmark task ID: {task_id}.")
        seen_ids.add(task_id)
        if task["tier"] not in TIERS:
            raise ValueError(f"Task {task_id} has unknown tier {task['tier']!r}.")
        if task["answer_type"] not in {"integer", "decimal", "percent", "text"}:
            raise ValueError(
                f"Task {task_id} has unknown answer type {task['answer_type']!r}."
            )
        if task["answer_type"] != "text":
            tolerance = _decimal(task["tolerance"])
            if tolerance < 0:
                raise ValueError(f"Task {task_id} cannot have a negative tolerance.")
    return tasks


def _normalize_text(value: str) -> str:
    return re.sub(r"[\s_-]+", " ", value.casefold()).strip()


def _decimal(value: Any) -> Decimal:
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"Expected a numeric SQL result, got {value!r}.") from exc


def _query_scalar(connection: psycopg.Connection, query: str, task_id: str) -> Any:
    with connection.cursor() as cursor:
        cursor.execute(query)
        row = cursor.fetchone()
    if row is None or row[0] is None:
        raise ValueError(f"Task {task_id} SQL returned no scalar value.")
    return row[0]


def expected_values(
    connection: psycopg.Connection, tasks: list[dict[str, Any]]
) -> dict[str, Any]:
    values = {}
    for task in tasks:
        task_id = task["id"]
        expected = _query_scalar(connection, task["ground_truth_sql"], task_id)
        verification = _query_scalar(
            connection, task["verification_sql"], task_id
        )
        if task["answer_type"] == "text":
            agrees = _normalize_text(str(expected)) == _normalize_text(
                str(verification)
            )
        else:
            tolerance = Decimal(str(task["tolerance"]))
            agrees = abs(_decimal(expected) - _decimal(verification)) <= tolerance
        if not agrees:
            raise ValueError(
                f"Task {task_id} ground-truth and verification SQL disagree: "
                f"{expected!r} vs {verification!r}."
            )
        values[task_id] = expected
    return values


def _answer_text(response: str) -> str:
    try:
        payload = json.loads(response)
    except json.JSONDecodeError:
        return response
    if isinstance(payload, dict) and isinstance(payload.get("answer"), str):
        return payload["answer"]
    return response


def score_answer(
    response: str, expected: Any, answer_type: str, tolerance: Any
) -> tuple[bool, float | str | None]:
    answer = _answer_text(response)
    if answer_type == "text":
        expected_text = _normalize_text(str(expected))
        return expected_text in _normalize_text(answer), answer.strip()

    numbers = NUMBER_PATTERN.findall(answer)
    if not numbers:
        return False, None
    actual = _decimal(numbers[-1].replace(",", ""))
    passed = abs(actual - _decimal(expected)) <= Decimal(str(tolerance))
    return passed, float(actual)


async def run_benchmark(
    tasks: list[dict[str, Any]],
    expected: dict[str, Any],
    graph: Any,
    variants: list[str],
    runs: int,
) -> list[dict[str, Any]]:
    results = []
    for task in tasks:
        for variant in variants:
            for run in range(1, runs + 1):
                result: dict[str, Any] = {
                    "task_id": task["id"],
                    "tier": task["tier"],
                    "variant": variant,
                    "run": run,
                    "expected": (
                        float(_decimal(expected[task["id"]]))
                        if task["answer_type"] != "text"
                        else str(expected[task["id"]])
                    ),
                    "actual": None,
                    "passed": False,
                }
                try:
                    answer = await run_question(
                        graph,
                        task["question"],
                        variant,
                        task_id=task["id"],
                        run=run,
                    )
                    passed, actual = score_answer(
                        answer,
                        expected[task["id"]],
                        task["answer_type"],
                        task["tolerance"],
                    )
                    result.update(
                        {"actual": actual, "passed": passed, "answer": answer}
                    )
                except Exception as exc:
                    result["error"] = f"{type(exc).__name__}: {exc}"
                results.append(result)
                state = "PASS" if result["passed"] else "FAIL"
                actual_text = result.get("actual", result.get("error", "unparseable"))
                print(
                    f"[{state}] {task['id']} {variant} run={run} "
                    f"expected={result['expected']} actual={actual_text}"
                )
    return results


def _select_tasks(
    tasks: list[dict[str, Any]], tiers: list[str] | None, task_ids: list[str] | None
) -> list[dict[str, Any]]:
    selected = [
        task
        for task in tasks
        if (tiers is None or task["tier"] in tiers)
        and (task_ids is None or task["id"] in task_ids)
    ]
    missing_ids = set(task_ids or ()) - {task["id"] for task in selected}
    if missing_ids:
        raise ValueError(
            f"Unknown or filtered benchmark task IDs: {', '.join(sorted(missing_ids))}."
        )
    if not selected:
        raise ValueError("The selected benchmark filters matched no tasks.")
    return selected


def _summary(
    results: list[dict[str, Any]], variants: list[str]
) -> dict[str, dict[str, int | float]]:
    summary = {}
    for variant in variants:
        variant_results = [row for row in results if row["variant"] == variant]
        passed = sum(row["passed"] for row in variant_results)
        total = len(variant_results)
        summary[variant] = {
            "passed": passed,
            "total": total,
            "accuracy": passed / total if total else 0.0,
        }
    return summary


async def _run(args: argparse.Namespace) -> int:
    tasks = _select_tasks(load_tasks(), args.tier, args.task_id)
    if args.runs < 1:
        raise ValueError("--runs must be at least 1.")

    dsn = os.getenv("AGENT_DATABASE_URL")
    if not dsn:
        raise RuntimeError("Set AGENT_DATABASE_URL in the environment or .env file.")
    with psycopg.connect(dsn) as connection:
        connection.read_only = True
        expected = expected_values(connection, tasks)

    graph = await create_graph()
    results = await run_benchmark(tasks, expected, graph, args.variants, args.runs)
    summary = _summary(results, args.variants)
    print("\nBenchmark summary")
    for variant, values in summary.items():
        print(
            f"{variant}: {values['passed']}/{values['total']} "
            f"({values['accuracy']:.1%})"
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {"summary": summary, "results": results},
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\nDetailed results saved to {args.output}")
    return int(any("error" in row for row in results))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and score the SQL/Python analyst benchmark."
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=list(VARIANTS),
        help="Agent variants to evaluate (default: all).",
    )
    parser.add_argument(
        "--tier",
        nargs="+",
        choices=TIERS,
        help="Benchmark tiers to include (default: all).",
    )
    parser.add_argument(
        "--task-id",
        nargs="+",
        help="Specific task IDs to include (default: all selected tiers).",
    )
    parser.add_argument(
        "--runs", type=int, default=1, help="Runs per task and variant (default: 1)."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for a JSON report containing answers and scores.",
    )
    args = parser.parse_args()
    try:
        exit_code = asyncio.run(_run(args))
    except (OSError, ValueError, RuntimeError, psycopg.Error) as exc:
        print(f"Benchmark could not run: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
