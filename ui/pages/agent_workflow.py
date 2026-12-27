"""Agent Workflow visualization and live execution trace page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from graph.workflow import DEFAULT_MERMAID_PATH
from ui.components import (
    render_empty_state,
    render_execution_strip,
    render_kpi_row,
    render_mermaid_diagram,
    render_page_header,
    render_section_header,
    status_badge_html,
)
from ui.data_access import (
    get_current_system_status,
    get_observability_records,
    get_workflow_runner,
)
from ui.styles import safe_html

NODE_ARCHITECTURE: tuple[tuple[str, str, str, str], ...] = (
    (
        "dispatcher",
        "Router",
        "badge-blue",
        "Classifies incoming events (start_call, menu_response, customer_message, "
        "detail_response, no_answer, customer_question, reschedule_acceptance) and routes "
        "to the responsible agent while preventing duplicate call initialization.",
    ),
    (
        "calling_agent",
        "Deterministic IVR",
        "badge-teal",
        "Executes deterministic keypad handling (Confirm, Cancel, Reschedule, Invalid Key, "
        "No Answer), Do-Not-Call enforcement, and natural-language routing via CallService.",
    ),
    (
        "detail_agent",
        "Structured LLM",
        "badge-blue",
        "Extracts appliance problem, service address/landmark, and preferred time across "
        "English, Hindi, and Hinglish turns while detecting urgent safety hazards.",
    ),
    (
        "rag_agent",
        "Grounded RAG",
        "badge-teal",
        "Answers customer FAQ and mock-pricing questions strictly from ChromaDB-retrieved "
        "context, rejecting ungrounded prices and escalating unsupported questions.",
    ),
    (
        "decision_agent",
        "Rule Engine",
        "badge-green",
        "Applies deterministic business rules via DecisionService and services/scheduler.py "
        "for PostgreSQL-locked confirmation, waiting-list promotion, and rescheduling.",
    ),
    (
        "human_handoff",
        "HITL Interrupt",
        "badge-amber",
        "Persists an idempotent MongoDB escalation record and pauses execution via LangGraph "
        "interrupt() until an operator resumes the exact thread with Command(resume=...).",
    ),
    (
        "end_node",
        "Terminal",
        "badge-slate",
        "Finalizes InteractionStatus (awaiting_customer, completed, blocked, or failed) and "
        "exits cleanly to END.",
    ),
)

CONDITIONAL_ROUTES: list[dict[str, str]] = [
    {
        "Source Node": "dispatcher",
        "Routing Condition": "start_call / menu_response / no_answer / change-of-mind",
        "Target Node": "calling_agent",
    },
    {
        "Source Node": "dispatcher",
        "Routing Condition": "detail_response / customer_message during detail collection",
        "Target Node": "detail_agent",
    },
    {
        "Source Node": "dispatcher",
        "Routing Condition": "customer_question (FAQ / pricing intent)",
        "Target Node": "rag_agent",
    },
    {
        "Source Node": "dispatcher",
        "Routing Condition": "reschedule_acceptance (explicit slot selection)",
        "Target Node": "decision_agent",
    },
    {
        "Source Node": "calling_agent",
        "Routing Condition": "Press 1 confirmed → open appliance detail collection",
        "Target Node": "detail_agent",
    },
    {
        "Source Node": "calling_agent",
        "Routing Condition": "Cancel / Reschedule / DNC / No Answer rule decision",
        "Target Node": "decision_agent",
    },
    {
        "Source Node": "detail_agent / rag_agent",
        "Routing Condition": "Complete details, safety hazard, or unsupported RAG question",
        "Target Node": "decision_agent",
    },
    {
        "Source Node": "decision_agent",
        "Routing Condition": "requires_human = True (urgent safety, unsupported RAG, full slots)",
        "Target Node": "human_handoff",
    },
    {
        "Source Node": "human_handoff",
        "Routing Condition": "Resumed via Command(resume=HumanResolutionInput)",
        "Target Node": "end_node",
    },
]


def render_agent_workflow_page() -> None:
    """Render the compiled LangGraph Mermaid diagram, node architecture, and live thread trace."""
    status = get_current_system_status()
    pg_ok = status["postgres"]["connected"]
    obs = get_observability_records(limit=25) if pg_ok else {"checkpoint_threads": [], "totals": {}}
    checkpoint_threads = obs.get("checkpoint_threads") or []
    totals = obs.get("totals") or {}

    render_page_header(
        "Agent Workflow",
        "Compiled LangGraph StateGraph topology, conditional routing, and live checkpoint traces.",
        breadcrumb="AI Operations / Agent Workflow",
        right_badges=[
            ("LangGraph StateGraph", "badge-blue"),
            (
                "PostgresSaver: Connection Verified" if pg_ok else "PostgresSaver: Unavailable",
                "badge-teal" if pg_ok else "badge-red",
            ),
        ],
    )

    render_kpi_row(
        [
            {
                "label": "Compiled Nodes",
                "value": len(NODE_ARCHITECTURE),
                "sub": "Dispatcher + 4 Agents + HITL + End",
                "accent": "blue",
            },
            {
                "label": "Checkpointer",
                "value": "PostgresSaver" if pg_ok else "Unavailable",
                "sub": "Durable PostgreSQL state",
                "accent": "teal" if pg_ok else "red",
            },
            {
                "label": "Persisted Threads",
                "value": int(totals.get("checkpoint_threads", len(checkpoint_threads))),
                "sub": f"Showing latest {len(checkpoint_threads)} threads",
                "accent": "green",
            },
            {
                "label": "Conditional Paths",
                "value": len(CONDITIONAL_ROUTES),
                "sub": "Deterministic + HITL transitions",
                "accent": "amber",
            },
        ]
    )

    # 1. Compiled Mermaid Topology
    render_section_header(
        "Compiled Multi-Agent Graph",
        "Authoritative graph exported from LangGraph StateGraph (docs/agent_workflow.mmd)",
    )
    if DEFAULT_MERMAID_PATH.exists():
        mermaid_source = DEFAULT_MERMAID_PATH.read_text(encoding="utf-8")
        with st.container(border=True):
            render_mermaid_diagram(mermaid_source, height=620)
        with st.expander("View Raw Mermaid Graph Source (Offline Fallback)", expanded=False):
            st.code(mermaid_source, language="mermaid")
    else:
        render_empty_state(
            "Mermaid Diagram File Not Found",
            "Expected docs/agent_workflow.mmd. Run python -m graph.runner --export-mermaid "
            "to export the compiled StateGraph diagram.",
        )

    # 2. Node Architecture & Conditional Routing
    render_section_header(
        "Node Responsibilities & Conditional Routing",
        "Each node encapsulates a single responsibility within the shared AgentState schema",
    )
    cols = st.columns(2, gap="medium")
    for idx, (node_name, role_label, role_cls, desc) in enumerate(NODE_ARCHITECTURE):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="shramii-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;
                                gap:0.5rem;margin-bottom:0.35rem;">
                        <div class="shramii-card-title" style="margin-bottom:0;">
                            <code>{safe_html(node_name)}</code>
                        </div>
                        <span class="shramii-badge {role_cls}">{safe_html(role_label)}</span>
                    </div>
                    <div class="shramii-card-meta">{safe_html(desc)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("Conditional Routing Matrix", expanded=False):
        st.dataframe(
            pd.DataFrame(CONDITIONAL_ROUTES),
            width="stretch",
            hide_index=True,
        )

    # 3. Persisted Workflow Execution Inspector
    render_section_header(
        "Live Workflow Execution & Checkpoint Inspector",
        "Inspect actual persisted state, executed agent pipeline, and event audit trail",
    )

    if not pg_ok:
        st.warning("PostgreSQL is offline; persisted workflow checkpoints cannot be inspected.")
        return

    active_tid = st.session_state.get("active_sim_thread_id")
    thread_meta: dict[str, str] = {}
    thread_options: list[str] = []

    if active_tid:
        tid_str = str(active_tid)
        thread_options.append(tid_str)
        thread_meta[tid_str] = f"{tid_str} (Active Call Simulator Session)"

    for item in checkpoint_threads:
        tid = str(item["thread_id"])
        ts = item.get("last_updated_ist") or "—"
        cnt = item.get("checkpoint_count", 0)
        if tid not in thread_options:
            thread_options.append(tid)
            thread_meta[tid] = f"{tid} · {cnt} checkpoints · {ts}"

    if not thread_options:
        render_empty_state(
            "No Persisted Workflow Threads Recorded",
            "Start an outbound call in Call Simulator to create a checkpointed LangGraph thread "
            "and inspect its state transitions here.",
        )
        return

    chosen_thread = st.selectbox(
        "Select Persisted Thread",
        options=thread_options,
        format_func=lambda t: thread_meta.get(t, t),
        key="workflow_thread_inspector_select",
    )
    runner = get_workflow_runner()
    state = runner.get_thread_state(chosen_thread)

    if not state:
        render_empty_state(
            "Empty Thread State",
            f"No state snapshot values were found for thread {chosen_thread}.",
        )
        return

    snap = runner.graph.get_state({"configurable": {"thread_id": chosen_thread}})
    paused_at = list(snap.next) if snap and snap.next else []

    status_pill = status_badge_html(
        "awaiting_human_review" if paused_at else state.get("interaction_status", "unknown")
    )
    handoff_pill = status_badge_html(state.get("human_review_status", "not_required"))
    flow_html = render_execution_strip(state.get("agent_execution_history") or [])

    st.markdown(
        f"""
        <div class="shramii-card-elevated">
            <div style="display:flex;justify-content:space-between;align-items:center;
                        flex-wrap:wrap;gap:0.5rem;">
                <div class="shramii-card-title" style="margin-bottom:0;">
                    Thread <code>{safe_html(chosen_thread)}</code>
                </div>
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                    {status_pill} {handoff_pill}
                </div>
            </div>
            <div class="shramii-kv-grid" style="grid-template-columns:repeat(4,minmax(0,1fr));
                 margin-top:0.65rem;">
                <div class="shramii-kv-item">
                    <div class="shramii-kv-label">Customer / Visit</div>
                    <div class="shramii-kv-val">
                        #{safe_html(state.get('customer_id'))} · Visit
                        #{safe_html(state.get('visit_id'))}
                    </div>
                </div>
                <div class="shramii-kv-item">
                    <div class="shramii-kv-label">Current Stage</div>
                    <div class="shramii-kv-val">
                        <code>{safe_html(state.get('current_stage', '—'))}</code>
                    </div>
                </div>
                <div class="shramii-kv-item">
                    <div class="shramii-kv-label">Next Action</div>
                    <div class="shramii-kv-val">
                        <code>{safe_html(state.get('next_action', '—'))}</code>
                    </div>
                </div>
                <div class="shramii-kv-item">
                    <div class="shramii-kv-label">Paused Nodes</div>
                    <div class="shramii-kv-val">
                        <code>{safe_html(', '.join(paused_at) if paused_at else 'None')}</code>
                    </div>
                </div>
            </div>
            <div style="margin-top:0.75rem;">
                <div class="shramii-kv-label">Actual Execution Timeline</div>
                {flow_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    events = state.get("event_history") or []
    if events:
        render_section_header(
            "Recorded Event Audit Trail",
            f"{len(events)} chronological workflow events recorded on this thread",
        )
        st.dataframe(events, width="stretch", hide_index=True)
