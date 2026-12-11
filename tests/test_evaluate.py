import json

import pytest

from agent.evaluate import _summary, expected_values, load_tasks, score_answer


def test_score_answer_uses_last_number_and_thousands_separators():
    passed, actual = score_answer(
        "There were 2017 orders; total: 1,234.50 BRL.",
        1234.5,
        "decimal",
        0.01,
    )

    assert passed is True
    assert actual == 1234.5


def test_score_answer_reads_v3_json_answer():
    passed, actual = score_answer(
        json.dumps({"answer": "There were 42 orders.", "evidence": ["row 0"]}),
        42,
        "integer",
        0,
    )

    assert passed is True
    assert actual == 42


def test_score_answer_checks_text_abstention():
    passed, actual = score_answer(
        "The requested information is unavailable.",
        "unavailable",
        "text",
        0,
    )

    assert passed is True
    assert actual == "The requested information is unavailable."


def test_load_tasks_includes_all_benchmark_tiers():
    tasks = load_tasks()

    assert {task["tier"] for task in tasks} == {
        "easy",
        "medium",
        "hard",
        "adversarial",
    }
    assert all(task["verification_sql"] for task in tasks)


def test_expected_values_require_ground_truth_and_verification_agreement():
    class Connection:
        def __init__(self, values):
            self.values = iter(values)

        def cursor(self):
            value = next(self.values)
            return Cursor(value)

    class Cursor:
        def __init__(self, value):
            self.value = value

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def execute(self, query):
            assert query

        def fetchone(self):
            return (self.value,)

    task = {
        "id": "easy-test",
        "ground_truth_sql": "SELECT 12",
        "verification_sql": "SELECT 12",
        "answer_type": "integer",
        "tolerance": 0,
    }

    assert expected_values(Connection([12, 12]), [task]) == {"easy-test": 12}
    with pytest.raises(ValueError, match="ground-truth and verification SQL disagree"):
        expected_values(Connection([12, 13]), [task])


def test_summary_aggregates_accuracy_per_variant():
    summary = _summary(
        [
            {"variant": "V0", "passed": True},
            {"variant": "V0", "passed": False},
            {"variant": "V3", "passed": True},
        ],
        ["V0", "V3"],
    )

    assert summary == {
        "V0": {"passed": 1, "total": 2, "accuracy": 0.5},
        "V3": {"passed": 1, "total": 1, "accuracy": 1.0},
    }
