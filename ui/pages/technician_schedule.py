"""Service-dispatch Technician Schedule console powered by DecisionService."""

from __future__ import annotations

import streamlit as st

from ui.components import (
    render_empty_state,
    render_kpi_row,
    render_page_header,
    render_section_header,
    status_badge_html,
)
from ui.data_access import (
    default_tomorrow_ist,
    get_current_system_status,
    get_technician_schedule,
)
from ui.styles import TOKENS, safe_html

_STATUS_ACCENT: dict[str, str] = {
    "confirmed": TOKENS["success"],
    "pending_confirmation": TOKENS["warning"],
    "rescheduled": TOKENS["accent_primary"],
    "reschedule_requested": TOKENS["warning"],
    "escalated": TOKENS["danger"],
    "available": TOKENS["accent_teal"],
}


def render_technician_schedule_page() -> None:
    """Render technician-grouped dispatch schedules, utilization, and open slots."""
    render_page_header(
        "Technician Schedule",
        "Deterministic technician allocations and open Asia/Kolkata dispatch windows.",
        breadcrumb="Workspace / Technician Schedule",
        right_badges=[("GiST Overlap Guard Active", "badge-teal")],
    )

    status = get_current_system_status()
    if not status["postgres"]["connected"]:
        st.error("PostgreSQL is unavailable. Cannot build technician schedule.")
        return

    c_date, _, c_refresh = st.columns([1.4, 3.6, 0.8])
    with c_date:
        service_date = st.date_input(
            "Service Date (Asia/Kolkata)",
            value=default_tomorrow_ist(),
            key="tech_schedule_service_date",
        )
    with c_refresh:
        st.markdown('<div style="height:1.68rem;"></div>', unsafe_allow_html=True)
        if st.button("Refresh", width="stretch", key="tech_sched_refresh"):
            st.rerun()

    schedule, err = get_technician_schedule(service_date)
    if err or schedule is None:
        st.error(err or "Unable to generate technician schedule.")
        return

    summary = schedule.summary
    render_kpi_row(
        [
            {"label": "Technicians", "value": summary.total_technicians, "accent": "blue"},
            {"label": "Booked Visits", "value": summary.total_booked_visits, "accent": "blue"},
            {"label": "Confirmed", "value": summary.confirmed_visits, "accent": "green"},
            {
                "label": "Pending Confirm",
                "value": summary.pending_confirmations,
                "accent": "amber",
            },
            {
                "label": "Available Slots",
                "value": summary.total_available_slots,
                "accent": "teal",
            },
            {
                "label": "Open Escalations",
                "value": summary.visits_requiring_human,
                "accent": "red" if summary.visits_requiring_human > 0 else "teal",
            },
        ]
    )

    if not schedule.technicians:
        render_empty_state(
            "No Technicians Found",
            "No technician records exist in PostgreSQL.",
        )
        return

    render_section_header(
        "Dispatch Board by Technician",
        f"Chronological service timeline for {service_date.isoformat()} (Asia/Kolkata)",
    )

    for group in schedule.technicians:
        booked_count = len(group.booked_visits)
        open_count = len(group.available_slots)
        total_slots = booked_count + open_count
        utilization = (booked_count / total_slots) if total_slots > 0 else 0.0
        util_pct = int(round(utilization * 100))
        active_badge = status_badge_html(
            "available" if group.is_active else "blocked",
            label="Active" if group.is_active else "Inactive",
        )

        st.markdown(
            f"""
            <div class="shramii-card-elevated" style="margin-bottom:0.45rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;
                            flex-wrap:wrap;gap:0.5rem;">
                    <div>
                        <span class="shramii-card-title" style="margin-bottom:0;">
                            {safe_html(group.technician_name)}
                        </span>
                        <span style="color:#94A3B8;font-size:0.82rem;margin-left:0.55rem;">
                            {safe_html(group.specialization)}
                        </span>
                    </div>
                    <div style="display:flex;gap:0.4rem;align-items:center;flex-wrap:wrap;">
                        {active_badge}
                        <span class="shramii-badge badge-blue">
                            {booked_count}/{total_slots} Booked ({util_pct}%)
                        </span>
                        <span class="shramii-badge badge-teal">
                            {open_count} Open
                        </span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(utilization)

        # Combine booked visits & available slots chronologically
        timeline: list[tuple[str, str, dict[str, str]]] = []
        for entry in group.booked_visits:
            timeline.append(
                (
                    entry.start_time.strftime("%H:%M"),
                    "booked",
                    {
                        "window": (
                            f"{entry.start_time.strftime('%H:%M')}–"
                            f"{entry.end_time.strftime('%H:%M')} IST"
                        ),
                        "title": f"Visit #{entry.visit_id} · {entry.customer_name}",
                        "appliance": entry.appliance_type,
                        "problem": entry.problem_description or "Issue pending",
                        "landmark": entry.address_landmark or entry.service_address,
                        "status": str(entry.visit_status),
                        "reason": entry.reason,
                    },
                )
            )
        for slot in group.available_slots:
            timeline.append(
                (
                    slot.start_time.strftime("%H:%M"),
                    "available",
                    {
                        "window": (
                            f"{slot.start_time.strftime('%H:%M')}–"
                            f"{slot.end_time.strftime('%H:%M')} IST"
                        ),
                        "title": f"Slot #{slot.slot_id} · Open Dispatch Window",
                        "appliance": group.specialization,
                        "problem": (
                            "Available for new bookings, rescheduling, or waiting-list "
                            "promotion."
                        ),
                        "landmark": "Unassigned",
                        "status": "available",
                        "reason": "",
                    },
                )
            )
        timeline.sort(key=lambda item: item[0])

        if not timeline:
            render_empty_state(
                "No Slots Scheduled",
                f"No dispatch slots exist for {group.technician_name} on "
                f"{service_date.isoformat()}.",
            )
        else:
            for _, kind, info in timeline:
                status_key = info["status"].lower()
                badge = status_badge_html(info["status"])
                accent = _STATUS_ACCENT.get(status_key, TOKENS["accent_primary"])
                item_cls = (
                    "shramii-slot-item shramii-slot-open"
                    if kind == "available"
                    else "shramii-slot-item"
                )
                if kind == "available":
                    meta_line = safe_html(info["problem"])
                else:
                    meta_line = (
                        f"<strong>{safe_html(info['appliance'])}</strong> — "
                        f"{safe_html(info['problem'])}<br/>"
                        "<span style='color:#64748B;'>"
                        f"Landmark: {safe_html(info['landmark'])}</span>"
                    )
                st.markdown(
                    f"""
                    <div class="{item_cls}" style="--slot-accent:{accent};">
                        <div class="shramii-slot-time">{safe_html(info['window'])}</div>
                        <div>
                            <div class="shramii-slot-title">{safe_html(info['title'])}</div>
                            <div class="shramii-slot-detail">{meta_line}</div>
                        </div>
                        <div>{badge}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown('<div style="height:0.45rem;"></div>', unsafe_allow_html=True)

    if schedule.unassigned_visits:
        render_section_header(
            "Unassigned & Historical Visits",
            "Cancelled, waiting-list, or released visits with slot history preserved",
        )
        for uv in schedule.unassigned_visits:
            badge = status_badge_html(str(uv.visit_status))
            st.markdown(
                f"""
                <div class="shramii-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <strong style="font-size:0.88rem;color:#F8FAFC;">
                            Visit #{uv.visit_id} · {safe_html(uv.customer_name)}
                        </strong>
                        {badge}
                    </div>
                    <div class="shramii-card-meta" style="margin-top:0.25rem;">
                        <strong>{safe_html(uv.appliance_type)}</strong> —
                        {safe_html(uv.problem_description or '—')}
                        <br/>{safe_html(uv.reason)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
