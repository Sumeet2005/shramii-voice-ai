"""Enterprise Appointments management directory backed by live PostgreSQL."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.enums import VisitStatus
from ui.components import (
    render_empty_state,
    render_kpi_row,
    render_page_header,
    render_section_header,
    status_badge_html,
)
from ui.data_access import (
    default_tomorrow_ist,
    filter_appointments_rows,
    get_appointments_table,
    get_current_system_status,
)
from ui.styles import safe_html


def render_appointments_page() -> None:
    """Render the filterable PostgreSQL appointments console with masked contact details."""
    render_page_header(
        "Appointments",
        "Search, filter, and inspect live PostgreSQL appliance repair visits with masked contacts.",
        breadcrumb="Workspace / Appointments",
        right_badges=[("Read-Safe Directory", "badge-blue")],
    )

    status = get_current_system_status()
    if not status["postgres"]["connected"]:
        st.error("PostgreSQL is unavailable. Start Docker Compose to view appointments.")
        return

    # Filter toolbar
    f_search, f_date, f_status, f_tech, f_app = st.columns([1.6, 1.15, 1.0, 1.1, 1.1])
    with f_date:
        filter_by_date = st.checkbox("Filter by date", value=True, key="appt_use_date")
        selected_date = (
            st.date_input(
                "Service Date",
                value=default_tomorrow_ist(),
                key="appt_service_date",
                label_visibility="collapsed",
            )
            if filter_by_date
            else None
        )

    # Single PostgreSQL fetch per render; filter options and table rows reuse this result.
    all_rows, tech_names, appliances, err = get_appointments_table(service_date=selected_date)
    if err:
        st.error(err)
        return

    with f_search:
        search_q = st.text_input(
            "Search customer, issue, or landmark",
            placeholder="e.g. Ananya, Refrigerator, Indiranagar",
            key="appt_search",
        )
    with f_status:
        status_options = ["All"] + [s.value for s in VisitStatus]
        status_choice = st.selectbox("Visit Status", options=status_options, key="appt_status")
    with f_tech:
        tech_options = ["All", *tech_names, "Unassigned"]
        tech_choice = st.selectbox("Technician", options=tech_options, key="appt_tech")
    with f_app:
        app_options = ["All", *appliances]
        app_choice = st.selectbox("Appliance", options=app_options, key="appt_appliance")

    rows = filter_appointments_rows(
        all_rows,
        status_filter=status_choice,
        technician_filter=tech_choice,
        appliance_filter=app_choice,
        search_query=search_q,
    )

    confirmed_cnt = sum(1 for r in rows if r["status"] == VisitStatus.CONFIRMED.value)
    pending_cnt = sum(1 for r in rows if r["status"] == VisitStatus.PENDING_CONFIRMATION.value)
    rescheduled_cnt = sum(
        1
        for r in rows
        if r["status"] in {VisitStatus.RESCHEDULED.value, VisitStatus.RESCHEDULE_REQUESTED.value}
    )
    cancelled_esc_cnt = sum(
        1
        for r in rows
        if r["status"] in {VisitStatus.CANCELLED.value, VisitStatus.ESCALATED.value}
    )

    render_kpi_row(
        [
            {
                "label": "Matching Visits",
                "value": len(rows),
                "sub": f"Of {len(all_rows)} loaded for scope",
                "accent": "blue",
            },
            {
                "label": "Confirmed",
                "value": confirmed_cnt,
                "sub": "Ready for technician dispatch",
                "accent": "green",
            },
            {
                "label": "Pending Confirmation",
                "value": pending_cnt,
                "sub": "Awaiting customer outreach",
                "accent": "amber",
            },
            {
                "label": "Rescheduled / Other",
                "value": rescheduled_cnt + cancelled_esc_cnt,
                "sub": f"{rescheduled_cnt} rescheduled · {cancelled_esc_cnt} cancelled/escalated",
                "accent": "slate",
            },
        ]
    )

    render_section_header(
        "Scheduled Visits Directory",
        f"Showing {len(rows)} matching record(s) from PostgreSQL",
    )

    if not rows:
        render_empty_state(
            "No Matching Appointments",
            "Adjust the service date, status, technician, appliance, or search query to "
            "inspect visits.",
        )
        return

    df = pd.DataFrame(rows)[
        [
            "visit_id",
            "customer",
            "phone",
            "appliance",
            "problem",
            "landmark",
            "appointment_date",
            "time_slot",
            "technician",
            "confirmation_state",
            "do_not_call",
        ]
    ]

    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            "visit_id": st.column_config.NumberColumn("ID", format="#%d", width="small"),
            "customer": st.column_config.TextColumn("Customer", width="small"),
            "phone": st.column_config.TextColumn("Contact", width="medium"),
            "appliance": st.column_config.TextColumn("Appliance", width="medium"),
            "problem": st.column_config.TextColumn("Repair Problem", width="medium"),
            "landmark": st.column_config.TextColumn("Landmark", width="medium"),
            "appointment_date": st.column_config.TextColumn("Date", width="small"),
            "time_slot": st.column_config.TextColumn("Time Slot", width="small"),
            "technician": st.column_config.TextColumn("Technician", width="small"),
            "confirmation_state": st.column_config.TextColumn("Status", width="small"),
            "do_not_call": st.column_config.CheckboxColumn("DNC", width="small"),
        },
    )

    # Non-destructive Row Detail Inspector
    with st.expander("Inspect Selected Visit Details", expanded=False):
        row_by_id = {int(r["visit_id"]): r for r in rows}
        selected_vid = st.selectbox(
            "Choose a visit to inspect full notes",
            options=list(row_by_id.keys()),
            format_func=lambda vid: (
                f"Visit #{vid} · {row_by_id[vid]['customer']} "
                f"({row_by_id[vid]['appliance']})"
            ),
            key="appt_detail_inspector_id",
        )
        detail = row_by_id[int(selected_vid)]
        status_pill = status_badge_html(detail["status"])
        dnc_pill = (
            status_badge_html("blocked", label="Do Not Call") if detail["do_not_call"] else ""
        )
        st.markdown(
            f"""
            <div class="shramii-card-elevated" style="margin-bottom:0;">
                <div style="display:flex;justify-content:space-between;align-items:center;
                            flex-wrap:wrap;gap:0.5rem;">
                    <div class="shramii-card-title" style="margin-bottom:0;">
                        Visit #{safe_html(detail['visit_id'])} · {safe_html(detail['customer'])}
                    </div>
                    <div>{status_pill} {dnc_pill}</div>
                </div>
                <div class="shramii-kv-grid">
                    <div class="shramii-kv-item">
                        <div class="shramii-kv-label">Contact &amp; Language</div>
                        <div class="shramii-kv-val">
                            {safe_html(detail['phone'])} ·
                            {safe_html(str(detail['language']).upper())}
                        </div>
                    </div>
                    <div class="shramii-kv-item">
                        <div class="shramii-kv-label">Assigned Technician &amp; Slot</div>
                        <div class="shramii-kv-val">
                            {safe_html(detail['technician'])} ·
                            {safe_html(detail['appointment_date'])}
                            ({safe_html(detail['time_slot'])})
                        </div>
                    </div>
                    <div class="shramii-kv-item">
                        <div class="shramii-kv-label">Appliance &amp; Repair Problem</div>
                        <div class="shramii-kv-val">
                            {safe_html(detail['appliance'])} — {safe_html(detail['problem'])}
                        </div>
                    </div>
                    <div class="shramii-kv-item">
                        <div class="shramii-kv-label">Landmark</div>
                        <div class="shramii-kv-val">{safe_html(detail['landmark'])}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        "To confirm, cancel, or reschedule a visit safely through PostgreSQL row locks and "
        "audit logging, use **Call Simulator** or **Human Review**."
    )
