from __future__ import annotations

import asyncio
import json
import os

import streamlit as st

from agent.graph import DEFAULT_MODELS, MODEL_PROVIDER
from frontend.service import analyze_question

VARIANT_DESCRIPTIONS = {
    "V0": "Basic ReAct loop",
    "V1": "Tool-error feedback and retries",
    "V2": "Retries plus a numbered plan",
    "V3": "Planning, output checks, answer verification, and step limit",
}


def _render_sidebar() -> tuple[str, str, int]:
    with st.sidebar:
        st.header("Agent settings")
        variant = st.selectbox(
            "Variant",
            options=list(VARIANT_DESCRIPTIONS),
            format_func=lambda value: f"{value} — {VARIANT_DESCRIPTIONS[value]}",
        )
        task_id = st.text_input("Task ID", value="interactive")
        run_number = st.number_input("Run number", min_value=1, value=1, step=1)
        model = os.getenv("AGENT_MODEL", DEFAULT_MODELS.get(MODEL_PROVIDER, "unknown"))
        st.caption(f"Provider: `{MODEL_PROVIDER}` · Model: `{model}`")
    return variant, task_id, int(run_number)


def _render_question_form() -> tuple[str, bool]:
    with st.form("question_form"):
        question = st.text_area(
            "Your question",
            placeholder="Which product category has the most orders?",
            height=120,
        )
        submitted = st.form_submit_button("Analyze", type="primary")
    return question, submitted


def _handle_submission(
    question: str, submitted: bool, variant: str, task_id: str, run_number: int
) -> None:
    if not submitted:
        return

    st.session_state.pop("analysis_result", None)
    if not question.strip():
        st.warning("Enter a question to analyze.")
        return
    if not task_id.strip():
        st.warning("Task ID must not be empty.")
        return

    with st.spinner(f"Analyzing with {variant}..."):
        answer = asyncio.run(
            analyze_question(
                question.strip(),
                variant,
                task_id.strip(),
                run_number,
            )
        )
    st.session_state["analysis_result"] = {
        "question": question.strip(),
        "variant": variant,
        "answer": answer,
    }


def _render_result() -> None:
    result = st.session_state.get("analysis_result")
    if not result:
        return

    st.subheader(f"Result · {result['variant']}")
    st.markdown(f"**Question:** {result['question']}")
    if result["variant"] == "V3":
        payload = json.loads(result["answer"])
        st.markdown(payload["answer"])
        if payload["evidence"]:
            st.markdown("**Evidence**")
            for item in payload["evidence"]:
                st.markdown(f"- {item}")
    else:
        st.markdown(result["answer"])


def main() -> None:
    st.set_page_config(page_title="Analyst Agent Demo")
    st.title("Analyst Agent Demo")
    st.caption("Ask questions about the Olist data using the analyst tools.")

    variant, task_id, run_number = _render_sidebar()
    question, submitted = _render_question_form()
    _handle_submission(question, submitted, variant, task_id, run_number)
    _render_result()


if __name__ == "__main__":
    main()
