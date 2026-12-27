"""Human Review queue for MongoDB escalations and LangGraph interrupt resumption."""

from __future__ import annotations

from typing import Any

import streamlit as st
from pydantic import ValidationError

from database.enums import VisitStatus
from graph.state import HumanResolutionInput, HumanReviewStatus
from ui.components import (
    render_empty_state,
    render_kpi_row,
    render_page_header,
    render_section_header,
    status_badge_html,
    urgency_badge_html,
)
from ui.data_access import (
    get_current_system_status,
    get_human_review_queue,
    get_workflow_runner,
    mark_manual_escalation_resolved,
)
from ui.styles import safe_html

_AUTO_VISIT_STATUS_OPTION = "Auto (Keep / Restore Active Visit)"
_RESOLUTION_VISIT_STATUS_OPTIONS: list[str] = [
    _AUTO_VISIT_STATUS_OPTION,
    VisitStatus.CONFIRMED.value,
    VisitStatus.PENDING_CONFIRMATION.value,
    VisitStatus.RESCHEDULE_REQUESTED.value,
    VisitStatus.CANCELLED.value,
]


def _render_case_card(case: dict[str, Any], *, resolved: bool = False) -> None:
    """Render an individual escalation case card with structured detail & resolution workspace."""
    is_critical = str(case["urgency_level"]).lower() == "critical" or (
        str(case["escalation_category"]).upper() == "URGENT_SAFETY"
    )
    if resolved:
        card_cls = "shramii-card-resolved"
    elif is_critical:
        card_cls = "shramii-card-critical"
    else:
        card_cls = "shramii-card"

    urg_badge = urgency_badge_html(case["urgency_level"])
    cat_badge = status_badge_html(case["escalation_category"])
    rev_badge = status_badge_html(case["review_status"])

    if case["can_resume"]:
        thread_html = (
            f"<code>{safe_html(case['thread_id'])}</code> "
            '<span class="shramii-badge badge-blue">Paused · Resumable HITL</span>'
        )
    elif case["thread_id"]:
        thread_html = (
            f"<code>{safe_html(case['thread_id'])}</code> "
            '<span class="shramii-badge badge-slate">Thread Not Paused</span>'
        )
    else:
        thread_html = (
            '<span class="shramii-badge badge-slate">Manual Review Only (No Paused Thread)</span>'
        )

    orig_msg = str(case.get("original_customer_message") or "").strip()
    appliance_label = str(case.get("appliance_type") or "Unspecified Appliance").strip()
    quote_html = (
        f'<div class="shramii-quote">"{safe_html(orig_msg)}"</div>'
        if orig_msg and orig_msg != "—"
        else ""
    )

    resolution_html = ""
    if resolved and isinstance(case.get("human_resolution"), dict):
        res_info = case["human_resolution"]
        resolved_by_safe = safe_html(res_info.get("resolved_by", "operator"))
        res_cat_safe = safe_html(res_info.get("resolution_category", "manual"))
        res_note_safe = safe_html(res_info.get("reviewer_note", ""))
        resolution_html = (
            '<div class="shramii-kv-grid" style="margin-top:0.6rem;">'
            '  <div class="shramii-kv-item">'
            '    <div class="shramii-kv-label">Resolved By &amp; Category</div>'
            f'    <div class="shramii-kv-val"><code>{resolved_by_safe}</code>'
            f" · {res_cat_safe}</div>"
            "  </div>"
            '  <div class="shramii-kv-item">'
            '    <div class="shramii-kv-label">Recorded Resolution Note</div>'
            f'    <div class="shramii-kv-val">{res_note_safe}</div>'
            "  </div>"
            "</div>"
        )

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div style="display:flex;justify-content:space-between;align-items:center;
                        flex-wrap:wrap;gap:0.45rem;">
                <div>
                    <span class="shramii-card-title" style="font-size:0.98rem;">
                        {safe_html(case['customer_name'])}
                    </span>
                    <span style="color:#94A3B8;font-size:0.81rem;margin-left:0.45rem;">
                        Customer #{safe_html(case['customer_id'])} ·
                        Visit #{safe_html(case['visit_id'])} ·
                        Appliance: <strong>{safe_html(appliance_label)}</strong>
                    </span>
                </div>
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;align-items:center;">
                    {urg_badge} {cat_badge} {rev_badge}
                </div>
            </div>
            {quote_html}
            <div class="shramii-card-meta" style="margin-top:0.45rem;">
                <strong>Escalation Reason:</strong> {safe_html(case['reason'])}<br/>
                <strong>Recommended Action:</strong> {safe_html(case['recommended_action'])}<br/>
                <strong>Workflow Thread:</strong> {thread_html}
            </div>
            {resolution_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if case.get("extracted_details"):
        extracted = case["extracted_details"]
        safety_flags = extracted.get("safety_flags") or []
        flag_suffix = f" · Safety Flags: {', '.join(safety_flags)}" if safety_flags else ""
        with st.expander(
            f"Case Context & Extracted Details · {case['log_id'][:8]}{flag_suffix}",
            expanded=False,
        ):
            st.json(extracted)

    if not resolved and case["review_status"] == "pending":
        log_key = str(case["log_id"])
        with st.form(key=f"resolve_form_{log_key}"):
            st.markdown(
                f"""
                <div class="shramii-kv-grid" style="margin-top:0;margin-bottom:0.65rem;">
                    <div class="shramii-kv-item">
                        <div class="shramii-kv-label">Case Appliance</div>
                        <div class="shramii-kv-val">{safe_html(appliance_label)}</div>
                    </div>
                    <div class="shramii-kv-item">
                        <div class="shramii-kv-label">Original Customer Question / Message</div>
                        <div class="shramii-kv-val">{safe_html(orig_msg or '—')}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            r1, r2, r3, r4 = st.columns([1.0, 1.25, 1.0, 1.35])
            with r1:
                decision_status = st.selectbox(
                    "Resolution Status",
                    options=[
                        HumanReviewStatus.RESOLVED.value,
                        HumanReviewStatus.APPROVED.value,
                        HumanReviewStatus.REJECTED.value,
                    ],
                    key=f"res_status_{log_key}",
                )
            with r2:
                res_category = st.text_input(
                    "Resolution Category",
                    value=("safety_triaged" if is_critical else "manual_specialist_response"),
                    key=f"res_category_{log_key}",
                )
            with r3:
                reviewer_id = st.text_input(
                    "Reviewer ID",
                    value="ops_supervisor",
                    key=f"res_reviewer_{log_key}",
                )
            with r4:
                visit_status_choice = st.selectbox(
                    "PostgreSQL Visit Status",
                    options=_RESOLUTION_VISIT_STATUS_OPTIONS,
                    key=f"res_visit_status_{log_key}",
                )

            reviewer_note = st.text_area(
                "Reviewer Notes (Required)",
                value="",
                placeholder=(
                    "Enter the exact verified action taken, specialist response, or follow-up "
                    "for this case..."
                ),
                height=78,
                key=f"res_note_{log_key}",
            )

            btn_label = (
                "Validate & Resume Interrupted LangGraph Thread"
                if case["can_resume"]
                else "Record Manual Resolution"
            )
            submitted = st.form_submit_button(btn_label, type="primary")

        if submitted:
            cleaned_note = reviewer_note.strip()
            if not cleaned_note:
                st.error(
                    "Reviewer Notes are required. Please enter an explicit resolution note "
                    "matching this case before submitting."
                )
                return

            explicit_visit_status = (
                None
                if visit_status_choice == _AUTO_VISIT_STATUS_OPTION
                else VisitStatus(visit_status_choice)
            )
            try:
                resolution = HumanResolutionInput(
                    status=HumanReviewStatus(decision_status),
                    reviewer_note=cleaned_note,
                    resolution_category=res_category.strip(),
                    resolved_by=reviewer_id.strip() or "human_operator",
                    target_visit_status=explicit_visit_status,
                )
            except ValidationError as exc:
                st.error(f"Invalid resolution input: {exc.errors()[0]['msg']}")
                return

            if case["can_resume"] and case["thread_id"]:
                try:
                    with st.spinner("Resuming interrupted LangGraph thread..."):
                        resumed = get_workflow_runner().resume_human_review(
                            str(case["thread_id"]),
                            resolution,
                        )
                    st.success(
                        f"Thread `{resumed.thread_id}` resumed successfully "
                        f"(status: {resumed.human_review_status.value})."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to resume LangGraph thread: {exc}")
            else:
                ok, msg = mark_manual_escalation_resolved(
                    case["log_id"],
                    status=resolution.status.value,
                    reviewer_note=resolution.reviewer_note,
                    resolution_category=resolution.resolution_category,
                    resolved_by=resolution.resolved_by,
                    visit_id=case.get("visit_id"),
                    target_visit_status=resolution.target_visit_status,
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)


def render_human_review_page() -> None:
    """Render live MongoDB human escalations with genuine LangGraph Command(resume=...) support."""
    render_page_header(
        "Human Review Queue",
        "Case management for safety hazards, unsupported RAG questions, and scheduling conflicts.",
        breadcrumb="Supervision / Human Review",
        right_badges=[("LangGraph HITL Interrupt/Resume", "badge-amber")],
    )

    status = get_current_system_status()
    if not (status["mongodb"]["connected"] and status["mongodb"]["authenticated"]):
        st.warning(
            status["mongodb"].get("error")
            or "MongoDB is unavailable. Human escalation records cannot be loaded."
        )
        return

    cases, err = get_human_review_queue()
    if err:
        st.error(err)
        return

    pending_cases = [c for c in cases if c["review_status"] == "pending"]
    critical_cases = [c for c in pending_cases if str(c["urgency_level"]).lower() == "critical"]
    resumable_cases = [c for c in pending_cases if c["can_resume"]]
    manual_pending_cases = [c for c in pending_cases if not c["can_resume"]]
    resolved_cases = [c for c in cases if c["review_status"] != "pending"]

    render_kpi_row(
        [
            {
                "label": "Pending Escalations",
                "value": len(pending_cases),
                "sub": "Awaiting operator resolution",
                "accent": "red" if pending_cases else "green",
            },
            {
                "label": "Critical Safety Cases",
                "value": len(critical_cases),
                "sub": "Immediate hazard triage",
                "accent": "red" if critical_cases else "slate",
            },
            {
                "label": "Resumable Graph Threads",
                "value": len(resumable_cases),
                "sub": "Paused at LangGraph interrupt()",
                "accent": "blue",
            },
            {
                "label": "Resolved Cases",
                "value": len(resolved_cases),
                "sub": "Preserved in MongoDB history",
                "accent": "green",
            },
        ]
    )

    tab_pending, tab_resolved = st.tabs(
        [
            f"Pending Review ({len(pending_cases)})",
            f"Resolved History ({len(resolved_cases)})",
        ]
    )

    with tab_pending:
        if not pending_cases:
            render_empty_state(
                "No Pending Human Escalations",
                "All escalation cases are currently resolved. Trigger a burning smell, "
                "unsupported pricing query, or full-slot conflict in Call Simulator to test HITL.",
            )
        else:
            if resumable_cases:
                render_section_header(
                    "Resumable LangGraph HITL Threads",
                    "Submitting a resolution validates inputs and executes Command(resume=...)",
                    badge_html=status_badge_html(
                        "in_progress", label=f"{len(resumable_cases)} paused"
                    ),
                )
                for case in resumable_cases:
                    _render_case_card(case, resolved=False)

            if manual_pending_cases:
                render_section_header(
                    "Manual-Review-Only Cases",
                    "Escalation records without an active paused checkpoint thread",
                    badge_html=status_badge_html(
                        "pending", label=f"{len(manual_pending_cases)} manual"
                    ),
                )
                for case in manual_pending_cases:
                    _render_case_card(case, resolved=False)

    with tab_resolved:
        if not resolved_cases:
            render_empty_state(
                "No Resolved Escalations Yet",
                "Resolved cases remain auditable here after operators complete review.",
            )
        else:
            render_section_header(
                "Resolved Escalation Audit Log",
                "Historical cases preserved in MongoDB with operator decisions",
            )
            for case in resolved_cases:
                _render_case_card(case, resolved=True)
