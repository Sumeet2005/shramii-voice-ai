"""System Observability page for MongoDB activity, LangGraph threads, and LangSmith."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.components import (
    render_empty_state,
    render_kpi_row,
    render_page_header,
    render_section_header,
    status_badge_html,
)
from ui.data_access import get_current_system_status, get_observability_records
from ui.styles import safe_html


def render_observability_page() -> None:
    """Render live MongoDB collections, checkpoint threads, LangSmith, and DB health."""
    status = get_current_system_status()
    env = status["env"]
    obs = get_observability_records(limit=30)

    ls_status = env.get(
        "langsmith_status",
        "configured" if env["langsmith_active"] else "disabled",
    )
    groq_status = env.get(
        "groq_status",
        "configured" if env["groq_configured"] else "disabled",
    )
    ls_header_label = (
        f"LangSmith: {ls_status.replace('_', ' ').title()} ({env['langsmith_project']})"
    )
    ls_header_cls = (
        "badge-blue"
        if ls_status == "configured"
        else "badge-red"
        if ls_status == "unavailable"
        else "badge-slate"
    )

    render_page_header(
        "Observability & Diagnostics",
        "Live infrastructure checks, MongoDB audit logs, and LangGraph checkpoint telemetry.",
        breadcrumb="Supervision / Observability",
        right_badges=[
            (ls_header_label, ls_header_cls),
            (
                f"Groq LLM: {groq_status.replace('_', ' ').title()} ({env['groq_model']})",
                "badge-blue" if groq_status == "configured" else "badge-slate",
            ),
        ],
    )

    # 1. Infrastructure & External Service Status
    render_section_header(
        "Infrastructure & Tracing Status",
        "Databases perform live runtime probes; external APIs report honest configuration state",
    )
    pg = status["postgres"]
    mongo = status["mongodb"]
    chroma = status["chroma"]

    pg_badge = status_badge_html("connection_verified" if pg["connected"] else "unavailable")
    chroma_badge = status_badge_html(
        "connection_verified" if chroma["connected"] else "unavailable"
    )
    mongo_ok = mongo["connected"] and mongo["authenticated"]
    mongo_badge = status_badge_html("connection_verified" if mongo_ok else "unavailable")

    h1, h2, h3, h4, h5 = st.columns(5, gap="small")
    with h1:
        st.markdown(
            f"""
            <div class="shramii-card" style="min-height:112px;">
                <div class="shramii-card-title">PostgreSQL</div>
                <div style="margin-bottom:0.45rem;">{pg_badge}</div>
                <div class="shramii-card-meta">
                    DB: <code>{safe_html(pg.get("database") or "—")}</code><br/>
                    TZ: <code>{safe_html(pg.get("timezone") or "—")}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown(
            f"""
            <div class="shramii-card" style="min-height:112px;">
                <div class="shramii-card-title">MongoDB</div>
                <div style="margin-bottom:0.45rem;">{mongo_badge}</div>
                <div class="shramii-card-meta">
                    DB: <code>{safe_html(mongo.get("database") or "—")}</code><br/>
                    Auth: <code>{safe_html("verified" if mongo_ok else "unavailable")}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h3:
        st.markdown(
            f"""
            <div class="shramii-card" style="min-height:112px;">
                <div class="shramii-card-title">ChromaDB</div>
                <div style="margin-bottom:0.45rem;">{chroma_badge}</div>
                <div class="shramii-card-meta">
                    Store: <code>{safe_html(chroma["collection_name"])}</code><br/>
                    Chunks: <code>{safe_html(chroma["document_count"])}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h4:
        st.markdown(
            f"""
            <div class="shramii-card" style="min-height:112px;">
                <div class="shramii-card-title">Groq LLM</div>
                <div style="margin-bottom:0.45rem;">{status_badge_html(groq_status)}</div>
                <div class="shramii-card-meta">
                    Model: <code>{safe_html(env["groq_model"])}</code><br/>
                    Check: <code>config-only</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h5:
        ls_key_type = env.get("langsmith_key_type", "none")
        st.markdown(
            f"""
            <div class="shramii-card" style="min-height:112px;">
                <div class="shramii-card-title">LangSmith</div>
                <div style="margin-bottom:0.45rem;">{status_badge_html(ls_status)}</div>
                <div class="shramii-card-meta">
                    Project: <code>{safe_html(env["langsmith_project"])}</code><br/>
                    Key: <code>{safe_html(ls_key_type)}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not env["langsmith_active"]:
        st.info(
            "LangSmith cloud tracing is currently disabled or missing credentials "
            "(`LANGSMITH_TRACING=false` or `LANGSMITH_API_KEY` not set). Set both in `.env` "
            f"to upload live graph traces to project `{env['langsmith_project']}`."
        )
    elif env.get("langsmith_key_type") == "tracing_only":
        st.caption(
            "LangSmith is configured with a tracing-only upload key (`tracing_only`). "
            "Read APIs are intentionally not queried on Streamlit reruns."
        )

    # 2. MongoDB & Checkpointer Activity Explorer
    render_section_header(
        "Persisted Activity & Checkpoint Telemetry",
        "Exact database totals paired with the latest 30 records per collection",
    )
    mongo_data = obs["mongo"]
    totals = obs.get("totals") or {}
    if mongo_data["error"]:
        st.warning(mongo_data["error"])
        return

    transcripts = mongo_data["transcripts"]
    extracted = mongo_data["extracted_details"]
    decisions = mongo_data["decision_logs"]
    cp_threads = obs["checkpoint_threads"]

    total_t = int(totals.get("transcripts", len(transcripts)))
    total_e = int(totals.get("extracted_details", len(extracted)))
    total_d = int(totals.get("decision_logs", len(decisions)))
    total_cp = int(totals.get("checkpoint_threads", len(cp_threads)))

    render_kpi_row(
        [
            {
                "label": "Call Transcripts",
                "value": total_t,
                "sub": f"Showing latest {len(transcripts)} of {total_t}",
                "accent": "blue",
            },
            {
                "label": "Extracted Details",
                "value": total_e,
                "sub": f"Showing latest {len(extracted)} of {total_e}",
                "accent": "teal",
            },
            {
                "label": "Agent Decision Logs",
                "value": total_d,
                "sub": f"Showing latest {len(decisions)} of {total_d}",
                "accent": "amber",
            },
            {
                "label": "Persisted Graph Threads",
                "value": total_cp,
                "sub": f"Showing latest {len(cp_threads)} of {total_cp}",
                "accent": "green",
            },
        ]
    )

    tab_t, tab_e, tab_d, tab_cp = st.tabs(
        [
            f"Call Transcripts ({len(transcripts)} / {total_t})",
            f"Extracted Details ({len(extracted)} / {total_e})",
            f"Decision Logs ({len(decisions)} / {total_d})",
            f"LangGraph Checkpoints ({len(cp_threads)} / {total_cp})",
        ]
    )

    with tab_t:
        if transcripts:
            rows = [
                {
                    "Customer ID": d.get("customer_id"),
                    "Visit ID": d.get("visit_id"),
                    "Language": str(d.get("language") or "—").upper(),
                    "Channel": d.get("channel") or "—",
                    "Turns": len(d.get("messages") or []),
                    "Trace ID": d.get("langsmith_trace_id") or "—",
                    "Timestamp": str(d.get("timestamp"))[:19],
                }
                for d in transcripts
            ]
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Customer ID": st.column_config.NumberColumn(width="small"),
                    "Visit ID": st.column_config.NumberColumn(width="small"),
                    "Turns": st.column_config.NumberColumn(width="small"),
                },
            )
            with st.expander("Inspect Latest Call Transcript Payload", expanded=False):
                st.json(transcripts[0])
        else:
            render_empty_state(
                "No Call Transcripts Recorded",
                "Initiate a call in Call Simulator to persist transcripts into MongoDB.",
            )

    with tab_e:
        if extracted:
            rows = [
                {
                    "Customer ID": d.get("customer_id"),
                    "Visit ID": d.get("visit_id"),
                    "Problem": d.get("appliance_problem") or "—",
                    "Landmark": d.get("address_landmark") or "—",
                    "Preferred Time": d.get("preferred_time") or "—",
                    "Urgency": (d.get("extracted_json") or {}).get("urgency_level", "low"),
                    "Timestamp": str(d.get("timestamp"))[:19],
                }
                for d in extracted
            ]
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Customer ID": st.column_config.NumberColumn(width="small"),
                    "Visit ID": st.column_config.NumberColumn(width="small"),
                    "Problem": st.column_config.TextColumn(width="large"),
                },
            )
        else:
            render_empty_state(
                "No Extracted Visit Details Recorded",
                "Complete a detail collection turn in Call Simulator to inspect extractions here.",
            )

    with tab_d:
        if decisions:
            rows = [
                {
                    "Agent": d.get("agent_name"),
                    "Customer ID": d.get("customer_id"),
                    "Visit ID": d.get("visit_id"),
                    "Decision": d.get("decision"),
                    "Requires Human": bool(d.get("requires_human")),
                    "Review Status": (d.get("decision_metadata") or {}).get(
                        "human_review_status",
                        "pending" if d.get("requires_human") else "not_required",
                    ),
                    "Urgency": d.get("urgency_level"),
                    "Reason": d.get("reason"),
                }
                for d in decisions
            ]
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Customer ID": st.column_config.NumberColumn(width="small"),
                    "Visit ID": st.column_config.NumberColumn(width="small"),
                    "Reason": st.column_config.TextColumn(width="large"),
                },
            )
            with st.expander("Inspect Latest Decision Log Payload", expanded=False):
                st.json(decisions[0])
        else:
            render_empty_state(
                "No Agent Decision Logs Recorded",
                "Agent decisions and escalations will appear here as calls progress.",
            )

    with tab_cp:
        if obs["checkpoint_error"]:
            st.warning(obs["checkpoint_error"])
        elif cp_threads:
            cp_rows = [
                {
                    "Thread ID": item.get("thread_id"),
                    "Saved Checkpoints": item.get("checkpoint_count"),
                    "Last Updated (IST)": item.get("last_updated_ist") or "—",
                }
                for item in cp_threads
            ]
            st.dataframe(
                pd.DataFrame(cp_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Thread ID": st.column_config.TextColumn(width="large"),
                    "Saved Checkpoints": st.column_config.NumberColumn(width="small"),
                },
            )
        else:
            render_empty_state(
                "No Persisted LangGraph Checkpoints Found",
                "Run any Call Simulator workflow to populate PostgreSQL checkpoints.",
            )
