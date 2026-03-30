from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st

DEFAULT_API_BASE_URL = os.getenv("COOK_AGENT_API_BASE_URL", "http://127.0.0.1:8000")
SESSION_HISTORY_KEY = "cook_agent_history"
LAST_RUN_KEY = "cook_agent_last_run"


def parse_sse_line(raw: str) -> dict[str, Any] | None:
    if not raw.startswith("data:"):
        return None
    payload = raw[5:].strip()
    if not payload:
        return None
    return json.loads(payload)


def _new_run_record(user_input: str) -> dict[str, Any]:
    return {
        "user_input": user_input,
        "meal_plan_markdown": "",
        "constraints": None,
        "retrieval_updates": [],
        "debug_context": None,
        "final_structured": None,
        "errors": [],
    }


def _ensure_state() -> None:
    st.session_state.setdefault(SESSION_HISTORY_KEY, [])
    st.session_state.setdefault(LAST_RUN_KEY, None)


def _render_history() -> None:
    history = st.session_state[SESSION_HISTORY_KEY]
    st.subheader("Session History")
    if not history:
        st.caption("No completed runs yet.")
        return

    for index, entry in enumerate(reversed(history), start=1):
        label = entry["user_input"].strip() or "Untitled request"
        summary = (
            entry.get("final_structured", {}).get("plan_summary")
            or entry.get("constraints", {}).get("global_requests")
            or "No summary yet"
        )
        with st.expander(f"{index}. {label}", expanded=False):
            st.caption(summary)
            if entry.get("meal_plan_markdown"):
                st.markdown(entry["meal_plan_markdown"])
            if entry.get("errors"):
                for error in entry["errors"]:
                    st.error(error)


def _render_node_1(record: dict[str, Any], container) -> None:
    with container:
        st.subheader("Node 1 Planning")
        constraints = record.get("constraints")
        if not constraints:
            st.caption("Waiting for planning output.")
            return

        st.markdown("**Extracted JSON**")
        st.json(constraints)
        queries = constraints.get("search_queries") or []
        st.markdown("**Keywords / Search Queries**")
        if queries:
            for query in queries:
                st.code(query, language=None)
        else:
            st.caption("No search queries emitted.")


def _render_retrieval_update(update: dict[str, Any]) -> None:
    title = update.get("title") or "(no title)"
    source_url = update.get("source_url")
    if source_url:
        st.markdown(f"[{title}]({source_url})")
    else:
        st.markdown(title)
    st.caption(
        f"Query: {update.get('query', '')} | Strategy: {update.get('strategy', '')} | Status: {update.get('status', '')}"
    )
    if update.get("duplicate_skipped"):
        st.warning(f"Duplicate skipped: {update.get('note') or title}")
    elif update.get("note"):
        st.info(update["note"])
    if update.get("body"):
        st.write(update["body"])
    elif update.get("snippet"):
        st.write(update["snippet"])


def _render_debug_cards(record: dict[str, Any]) -> None:
    context = record.get("debug_context") or {}
    cards = context.get("retrieved_cards") or []
    if not cards:
        st.caption("No retrieved cards recorded.")
        return

    st.markdown("**Retrieved Cards Passed Forward**")
    for card in cards:
        title = card.get("title") or "(untitled card)"
        source_url = card.get("source_url")
        if source_url:
            st.markdown(f"[{title}]({source_url})")
        else:
            st.markdown(title)
        meta = " | ".join(
            part
            for part in [
                f"Query: {card.get('source_query')}" if card.get("source_query") else "",
                f"Strategy: {card.get('source_strategy')}" if card.get("source_strategy") else "",
            ]
            if part
        )
        if meta:
            st.caption(meta)
        content = card.get("body") or card.get("snippet")
        if content:
            st.write(content)


def _render_node_2(record: dict[str, Any], container) -> None:
    with container:
        st.subheader("Node 2 Retrieval")
        updates = record.get("retrieval_updates") or []
        if not updates:
            st.caption("Waiting for retrieval updates.")
        else:
            for update in updates:
                with st.container(border=True):
                    _render_retrieval_update(update)
        _render_debug_cards(record)


def _build_final_model_input(context: dict[str, Any]) -> dict[str, Any]:
    cards = context.get("retrieved_cards") or []
    references = []
    for card in cards:
        references.append(
            {
                "title": card.get("title"),
                "source_url": card.get("source_url"),
                "source_query": card.get("source_query"),
                "source_strategy": card.get("source_strategy"),
                "content": card.get("body") or card.get("snippet"),
            }
        )
    return {
        "user_input": context.get("user_input"),
        "planner_summary": context.get("planner_summary"),
        "inventory_snapshot": context.get("inventory_snapshot") or [],
        "notes": context.get("notes") or [],
        "reference_cards": references,
    }


def _render_node_3(record: dict[str, Any], container) -> None:
    with container:
        st.subheader("Node 3 Model Context")
        context = record.get("debug_context")
        if not context:
            st.caption("Waiting for final model context.")
            return

        st.markdown("**Final Model Input**")
        st.json(_build_final_model_input(context))

        if context.get("planner_summary"):
            st.markdown("**Planner Summary**")
            st.write(context["planner_summary"])
        if context.get("inventory_snapshot"):
            st.markdown("**Inventory Snapshot**")
            for item in context["inventory_snapshot"]:
                st.write(f"- {item}")
        if context.get("notes"):
            st.markdown("**Debug Notes**")
            for note in context["notes"]:
                st.write(f"- {note}")


def _render_debug_panel(record: dict[str, Any]) -> None:
    with st.expander("Structured Result & Debug", expanded=False):
        if record.get("final_structured"):
            st.markdown("**Final Structured Result**")
            st.json(record["final_structured"])
        else:
            st.caption("No structured result emitted.")

        st.markdown("**Raw Session Record**")
        st.json(record)


def _consume_sse(user_input: str, api_base_url: str, record: dict[str, Any], node_placeholders: dict[str, Any]) -> Iterator[str]:
    stream_url = f"{api_base_url.rstrip('/')}/api/v1/stream_meal_plan"
    pending_event: str | None = None

    with httpx.stream("POST", stream_url, json={"user_input": user_input}, timeout=None) as response:
        response.raise_for_status()
        for raw_line in response.iter_lines():
            if not raw_line:
                continue
            if raw_line.startswith("event:"):
                pending_event = raw_line.split(":", 1)[1].strip()
                continue

            payload = parse_sse_line(raw_line)
            if payload is None:
                continue

            event_name = pending_event or payload.get("event")
            data = payload.get("data", payload)
            pending_event = None

            if event_name == "planning_done":
                record["constraints"] = data.get("constraints")
                _render_node_1(record, node_placeholders["node1"])
            elif event_name == "retrieval_update":
                record["retrieval_updates"].append(data)
                _render_node_2(record, node_placeholders["node2"])
            elif event_name == "debug_context":
                record["debug_context"] = data.get("context")
                _render_node_2(record, node_placeholders["node2"])
                _render_node_3(record, node_placeholders["node3"])
            elif event_name == "recipe_stream":
                chunk = data.get("chunk", "")
                if chunk:
                    record["meal_plan_markdown"] += chunk
                    yield chunk
            elif event_name == "final_structured":
                record["final_structured"] = data.get("final_meal_plan")
            elif event_name == "error":
                message = data.get("message") or "Unknown backend error"
                record["errors"].append(message)
                st.error(message)
            elif event_name == "done":
                break


def main() -> None:
    st.set_page_config(page_title="Cook Agent", layout="wide")
    _ensure_state()

    st.title("Cook Agent")
    st.caption("Debug-friendly Streamlit frontend for the FastAPI SSE meal-plan pipeline.")

    with st.sidebar:
        st.header("Backend")
        api_base_url = st.text_input("API base URL", value=DEFAULT_API_BASE_URL)
        st.divider()
        _render_history()

    with st.form("cook-agent-form"):
        user_input = st.text_area(
            "Describe your ingredients and constraints",
            placeholder="Example: I have tofu, potatoes, and tomatoes. Make two dishes and one soup.",
            height=140,
        )
        submitted = st.form_submit_button("Generate Meal Plan")

    output_container = st.container()
    planning_container = st.expander("Node 1 Planning", expanded=True)
    retrieval_container = st.expander("Node 2 Retrieval", expanded=True)
    model_input_container = st.expander("Node 3 Model Context", expanded=True)

    last_run = st.session_state[LAST_RUN_KEY]
    if last_run and not submitted:
        with output_container:
            st.subheader("Meal Plan")
            if last_run.get("meal_plan_markdown"):
                st.markdown(last_run["meal_plan_markdown"])
            else:
                st.caption("No streamed meal plan yet.")
        _render_node_1(last_run, planning_container)
        _render_node_2(last_run, retrieval_container)
        _render_node_3(last_run, model_input_container)
        _render_debug_panel(last_run)

    if not submitted:
        return

    trimmed_input = user_input.strip()
    if not trimmed_input:
        st.warning("Enter some ingredients or constraints before submitting.")
        return

    record = _new_run_record(trimmed_input)
    node_placeholders = {
        "node1": planning_container.empty(),
        "node2": retrieval_container.empty(),
        "node3": model_input_container.empty(),
    }

    with output_container:
        st.subheader("Meal Plan")
        try:
            streamed_markdown = st.write_stream(_consume_sse(trimmed_input, api_base_url, record, node_placeholders))
            if isinstance(streamed_markdown, str):
                record["meal_plan_markdown"] = streamed_markdown
        except httpx.HTTPError as exc:
            message = f"Backend request failed: {exc}"
            record["errors"].append(message)
            st.error(message)

    _render_node_1(record, node_placeholders["node1"])
    _render_node_2(record, node_placeholders["node2"])
    _render_node_3(record, node_placeholders["node3"])
    _render_debug_panel(record)

    st.session_state[LAST_RUN_KEY] = record
    st.session_state[SESSION_HISTORY_KEY].append(record)


if __name__ == "__main__":
    main()
