"""Executive Operations Overview command center for Shramii Voice AI."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from database.connection import now_ist
from ui.components import (
    render_empty_state,
    render_kpi_row,
    render_page_header,
    render_section_header,
    status_badge_html,
    urgency_badge_html,
)
from ui.data_access import (
    default_tomorrow_ist,
    get_current_system_status,
    get_human_review_queue,
    get_overview_metrics,
)
from ui.styles import safe_html


def _style_chart(chart: alt.Chart) -> alt.Chart:
    """Apply consistent dark enterprise surface styling to Altair charts."""
    return (
        chart.configure(background="transparent")
        .configure_axis(
            labelColor="#CBD5E1",
            titleColor="#94A3B8",
            gridColor="#1E293B",
            domainColor="#283650",
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
            titleFontSize=11,
        )
        .configure_legend(
            labelColor="#CBD5E1",
            titleColor="#94A3B8",
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            orient="top",
        )
        .configure_view(strokeWidth=0)
    )


def render_overview_page() -> None:
    """Render the executive Operations Overview command center."""
    status = get_current_system_status()
    env = status["env"]
    pg_ok = status["postgres"]["connected"]
    mongo_ok = status["mongodb"]["connected"] and status["mongodb"]["authenticated"]
    today_ist = now_ist().date()
    groq_status = env.get("groq_status", "configured" if env["groq_configured"] else "disabled")

    health_ok = pg_ok and mongo_ok
    badges = [
        (f"IST Date: {today_ist.isoformat()}", "badge-slate"),
        (
            "Core Stores: Healthy" if health_ok else "Core Stores: Degraded",
            "badge-teal" if health_ok else "badge-amber",
        ),
        (
            f"Env: {env['app_env']}",
            "badge-blue",
        ),
    ]

    render_page_header(
        "Operations Overview",
        "Monitor repair visit confirmations, technician capacity, and AI agent operations.",
        breadcrumb="Workspace / Overview",
        right_badges=badges,
    )

    if not pg_ok:
        st.error(
            status["postgres"].get("error")
            or "PostgreSQL is unreachable. Start Docker containers before viewing operational data."
        )
        return

    if not mongo_ok:
        st.warning(
            status["mongodb"].get("error")
            or "MongoDB is unavailable. Relational metrics remain active."
        )

    if not env["groq_configured"]:
        st.info(
            "GROQ_API_KEY is not configured in `.env`. Deterministic calling, scheduling, "
            "decision rules, and local multilingual ChromaDB retrieval work fully; configure "
            "GROQ_API_KEY to enable live Groq detail extraction and RAG answer generation."
        )

    # Top operational toolbar
    tb_date, tb_spacer, tb_refresh = st.columns([1.4, 3.6, 0.8])
    with tb_date:
        service_date = st.date_input(
            "Service Date (Asia/Kolkata)",
            value=default_tomorrow_ist(),
            key="overview_service_date",
        )
    with tb_refresh:
        st.markdown('<div style="height:1.68rem;"></div>', unsafe_allow_html=True)
        if st.button("Refresh", width="stretch", key="overview_refresh_btn"):
            st.rerun()

    metrics = get_overview_metrics(service_date)
    if not metrics.get("ok"):
        st.error(metrics.get("error") or "Unable to load operational metrics.")
        return

    if metrics.get("mongo_warning"):
        st.warning(metrics["mongo_warning"])

    total_slots = metrics["available_slots"] + metrics["booked_slots"]
    util_pct = int(round((metrics["booked_slots"] / total_slots) * 100)) if total_slots else 0
    cancelled_rescheduled = metrics["cancelled_visits"] + metrics["rescheduled_visits"]

    # Primary KPI Grid (2 rows of 4 equal-height cards)
    render_kpi_row(
        [
            {
                "label": "Total Appointments",
                "value": metrics["total_appointments"],
                "sub": f"Scheduled for {service_date.isoformat()}",
                "accent": "blue",
            },
            {
                "label": "Confirmed Visits",
                "value": metrics["confirmed_visits"],
                "sub": "Customer confirmed",
                "accent": "green",
            },
            {
                "label": "Pending Confirmations",
                "value": metrics["pending_confirmations"],
                "sub": "Awaiting customer response",
                "accent": "amber",
            },
            {
                "label": "Cancelled / Rescheduled",
                "value": cancelled_rescheduled,
                "sub": (
                    f"{metrics['cancelled_visits']} cancelled · "
                    f"{metrics['rescheduled_visits']} rescheduled"
                ),
                "accent": "slate",
            },
        ]
    )

    render_kpi_row(
        [
            {
                "label": "Available Slots",
                "value": metrics["available_slots"],
                "sub": f"Of {total_slots} total slots ({util_pct}% booked)",
                "accent": "teal",
            },
            {
                "label": "Waiting-List Customers",
                "value": metrics["waiting_list_count"],
                "sub": f"Active queue for {service_date.isoformat()}",
                "accent": "blue",
            },
            {
                "label": "Pending Human Escalations",
                "value": metrics["human_escalations"],
                "sub": (
                    f"Awaiting review ({metrics.get('resolved_human_escalations', 0)} resolved)"
                ),
                "accent": "red" if metrics["human_escalations"] > 0 else "teal",
            },
            {
                "label": "Active Technicians",
                "value": metrics["active_technicians"],
                "sub": (
                    f"Of {metrics['total_technicians']} total · "
                    f"{metrics['total_customers']} registered customers"
                ),
                "accent": "teal",
            },
        ]
    )

    # Main Analytics Section
    render_section_header(
        "Operational Analytics",
        f"Live PostgreSQL aggregations for {service_date.isoformat()} (Asia/Kolkata)",
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="shramii-chart-title">Appointment Status Distribution</div>
                <div class="shramii-chart-sub">
                    Visit lifecycle breakdown across scheduled appointments
                </div>
                """,
                unsafe_allow_html=True,
            )
            if metrics["status_distribution"]:
                df_status = pd.DataFrame(metrics["status_distribution"])
                df_status["status_label"] = (
                    df_status["status"].str.replace("_", " ").str.title()
                )
                chart_status = (
                    alt.Chart(df_status)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=36)
                    .encode(
                        x=alt.X(
                            "status_label:N",
                            title=None,
                            axis=alt.Axis(
                                labelAngle=-18,
                                labelLimit=200,
                                labelOverlap=False,
                            ),
                        ),
                        y=alt.Y("count:Q", title="Visits", axis=alt.Axis(tickMinStep=1)),
                        color=alt.Color(
                            "status:N",
                            scale=alt.Scale(
                                domain=[
                                    "confirmed",
                                    "pending_confirmation",
                                    "rescheduled",
                                    "reschedule_requested",
                                    "cancelled",
                                    "escalated",
                                ],
                                range=[
                                    "#10B981",
                                    "#F59E0B",
                                    "#3B82F6",
                                    "#60A5FA",
                                    "#64748B",
                                    "#EF4444",
                                ],
                            ),
                            legend=None,
                        ),
                        tooltip=[
                            alt.Tooltip("status_label:N", title="Status"),
                            alt.Tooltip("count:Q", title="Visits"),
                        ],
                    )
                    .properties(height=235)
                )
                st.altair_chart(_style_chart(chart_status), width="stretch")
            else:
                render_empty_state(
                    "No Appointments Found",
                    f"No visits are currently scheduled for {service_date.isoformat()}.",
                )

    with c2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="shramii-chart-title">Technician Workload Distribution</div>
                <div class="shramii-chart-sub">Booked vs. open slots per technician</div>
                """,
                unsafe_allow_html=True,
            )
            if metrics["technician_workload"]:
                rows = []
                for item in metrics["technician_workload"]:
                    rows.append(
                        {
                            "Technician": item["technician"],
                            "Slot State": "Booked",
                            "Slots": item["booked_slots"],
                        }
                    )
                    rows.append(
                        {
                            "Technician": item["technician"],
                            "Slot State": "Available",
                            "Slots": item["available_slots"],
                        }
                    )
                df_wl = pd.DataFrame(rows)
                chart_wl = (
                    alt.Chart(df_wl)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=32)
                    .encode(
                        x=alt.X(
                            "Technician:N",
                            title=None,
                            axis=alt.Axis(
                                labelAngle=-12,
                                labelLimit=200,
                                labelOverlap=False,
                            ),
                        ),
                        y=alt.Y("Slots:Q", title="Time Slots", axis=alt.Axis(tickMinStep=1)),
                        color=alt.Color(
                            "Slot State:N",
                            title=None,
                            scale=alt.Scale(
                                domain=["Booked", "Available"],
                                range=["#3B82F6", "#14B8A6"],
                            ),
                        ),
                        tooltip=["Technician:N", "Slot State:N", "Slots:Q"],
                    )
                    .properties(height=235)
                )
                st.altair_chart(_style_chart(chart_wl), width="stretch")
            else:
                render_empty_state(
                    "No Technicians Found",
                    "No technician records were returned from PostgreSQL.",
                )

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(border=True):
            st.markdown(
                """
                <div class="shramii-chart-title">Slot Utilization Breakdown</div>
                <div class="shramii-chart-sub">
                    Capacity ratio across all active technician windows
                </div>
                """,
                unsafe_allow_html=True,
            )
            if total_slots > 0:
                df_slots = pd.DataFrame(metrics["slot_breakdown"])
                chart_slots = (
                    alt.Chart(df_slots)
                    .mark_arc(innerRadius=56, outerRadius=92, padAngle=0.03)
                    .encode(
                        theta=alt.Theta("count:Q"),
                        color=alt.Color(
                            "slot_state:N",
                            title=None,
                            scale=alt.Scale(
                                domain=["Booked", "Available"],
                                range=["#3B82F6", "#14B8A6"],
                            ),
                        ),
                        tooltip=[
                            alt.Tooltip("slot_state:N", title="Slot State"),
                            alt.Tooltip("count:Q", title="Slots"),
                        ],
                    )
                    .properties(height=215)
                )
                st.altair_chart(_style_chart(chart_slots), width="stretch")
            else:
                render_empty_state(
                    "No Technician Slots",
                    f"No slots exist in PostgreSQL for {service_date.isoformat()}.",
                )

    with c4:
        with st.container(border=True):
            st.markdown(
                """
                <div class="shramii-chart-title">Customer Call Response Activity</div>
                <div class="shramii-chart-sub">
                    Recorded IVR keypad and natural-language outcomes (all-time)
                </div>
                """,
                unsafe_allow_html=True,
            )
            if metrics["response_distribution"]:
                df_resp = pd.DataFrame(metrics["response_distribution"])
                df_resp["response_label"] = (
                    df_resp["response_type"].str.replace("_", " ").str.title()
                )
                chart_resp = (
                    alt.Chart(df_resp)
                    .mark_bar(
                        cornerRadiusTopLeft=5,
                        cornerRadiusTopRight=5,
                        size=34,
                        color="#38BDF8",
                    )
                    .encode(
                        x=alt.X(
                            "response_label:N",
                            title=None,
                            axis=alt.Axis(
                                labelAngle=-22,
                                labelLimit=200,
                                labelOverlap=False,
                            ),
                        ),
                        y=alt.Y("count:Q", title="Responses", axis=alt.Axis(tickMinStep=1)),
                        tooltip=[
                            alt.Tooltip("response_label:N", title="Response"),
                            alt.Tooltip("count:Q", title="Count"),
                        ],
                    )
                    .properties(height=215)
                )
                st.altair_chart(_style_chart(chart_resp), width="stretch")
            else:
                render_empty_state(
                    "No Customer Responses Yet",
                    "Run a simulated confirmation call in Call Simulator to capture live "
                    "responses.",
                )

    # Secondary Section: Escalation Snapshot + Multi-Agent Readiness
    render_section_header(
        "Operational Queue & Multi-Agent Readiness",
        "Pending operator items alongside live agent subsystem status",
    )

    s_left, s_right = st.columns([1.25, 1.0], gap="medium")
    with s_left:
        st.markdown(
            '<div class="shramii-card-title">Pending Human Escalations</div>',
            unsafe_allow_html=True,
        )
        pending_items: list[dict[str, object]] = []
        if mongo_ok:
            all_cases, q_err = get_human_review_queue()
            if not q_err:
                pending_items = [c for c in all_cases if c["review_status"] == "pending"]

        if pending_items:
            for item in pending_items[:4]:
                is_crit = str(item.get("urgency_level", "")).lower() == "critical"
                cls = "shramii-card-critical" if is_crit else "shramii-card"
                urg_pill = urgency_badge_html(str(item.get("urgency_level", "medium")))
                cat_pill = status_badge_html(
                    str(item.get("escalation_category", "MANUAL_REVIEW"))
                )
                st.markdown(
                    f"""
                    <div class="{cls}" style="padding:0.75rem 0.95rem;">
                        <div style="display:flex;justify-content:space-between;
                                    align-items:center;gap:0.5rem;flex-wrap:wrap;">
                            <strong style="font-size:0.86rem;color:#F8FAFC;">
                                {safe_html(item['customer_name'])} ·
                                Visit #{safe_html(item['visit_id'])}
                            </strong>
                            <div>{urg_pill} {cat_pill}</div>
                        </div>
                        <div class="shramii-card-meta" style="margin-top:0.3rem;">
                            {safe_html(item.get('reason', ''))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if len(pending_items) > 4:
                st.caption(
                    f"+ {len(pending_items) - 4} more pending case(s). Open **Human Review** "
                    "to manage all escalations."
                )
        else:
            render_empty_state(
                "No Pending Escalations",
                "All customer safety hazards, unsupported RAG questions, and scheduling "
                "conflicts are currently clear.",
            )

    with s_right:
        st.markdown(
            '<div class="shramii-card-title">AI Agent Subsystems</div>',
            unsafe_allow_html=True,
        )
        calling_badge = status_badge_html("connection_verified" if pg_ok else "unavailable")
        detail_badge = status_badge_html(groq_status)
        dec_badge = status_badge_html("connection_verified" if pg_ok else "unavailable")
        detail_note = (
            f"Model: {safe_html(env['groq_model'])} (config-only; not probed on rerun)"
            if groq_status == "configured"
            else "GROQ_API_KEY not configured; deterministic safety & time rules active."
        )
        st.markdown(
            f"""
            <div class="shramii-card" style="padding:0.75rem 0.95rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong style="font-size:0.86rem;color:#F8FAFC;">Calling Agent</strong>
                    {calling_badge}
                </div>
                <div class="shramii-card-meta" style="margin-top:0.25rem;">
                    Deterministic IVR keypad (1/2/3/7/No Answer), DNC enforcement,
                    EN/HI/Hinglish transcripts.
                </div>
            </div>
            <div class="shramii-card" style="padding:0.75rem 0.95rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong style="font-size:0.86rem;color:#F8FAFC;">Detail Agent</strong>
                    {detail_badge}
                </div>
                <div class="shramii-card-meta" style="margin-top:0.25rem;">
                    Multilingual structured extraction, missing-field follow-up,
                    critical safety detection.<br/>
                    <em>{detail_note}</em>
                </div>
            </div>
            <div class="shramii-card" style="padding:0.75rem 0.95rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong style="font-size:0.86rem;color:#F8FAFC;">Decision Agent</strong>
                    {dec_badge}
                </div>
                <div class="shramii-card-meta" style="margin-top:0.25rem;">
                    PostgreSQL row-locked scheduling, GiST overlap guard, priority
                    waiting-list promotion, HITL handoff.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
