"""Interactive Call Simulator page connected to the real LangGraph WorkflowRunner."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

import streamlit as st

from agents.llm_config import GroqConfigurationError
from agents.schemas.detail import DetailInputSource
from database.connection import to_business_tz
from graph.state import InteractionStatus, WorkflowRunResult
from services.call_service import get_call_transcript
from ui.components import (
    render_conversation_messages,
    render_empty_state,
    render_execution_strip,
    render_page_header,
    render_section_header,
    status_badge_html,
    urgency_badge_html,
)
from ui.data_access import (
    default_tomorrow_ist,
    get_callable_customers,
    get_current_system_status,
    get_workflow_runner,
)
from ui.styles import safe_html

_SPEECH_TRANSCRIPT_LABEL = "Speech Transcript (Text Input)"


def resolve_visit_service_date(selected_visit: dict[str, Any]) -> date:
    """Return the selected visit's authoritative `slot_date`, falling back to tomorrow IST."""
    raw_slot_date = selected_visit.get("slot_date")
    if isinstance(raw_slot_date, date):
        return raw_slot_date
    if isinstance(raw_slot_date, str) and raw_slot_date.strip():
        try:
            return date.fromisoformat(raw_slot_date.strip())
        except ValueError:
            pass
    return default_tomorrow_ist()


def _init_session_state() -> None:
    if "active_threads_by_visit" not in st.session_state:
        st.session_state["active_threads_by_visit"] = {}
    if "last_workflow_result" not in st.session_state:
        st.session_state["last_workflow_result"] = None
    if "active_sim_thread_id" not in st.session_state:
        st.session_state["active_sim_thread_id"] = None


def _store_result(visit_id: int, result: WorkflowRunResult) -> None:
    st.session_state["active_threads_by_visit"][visit_id] = result.thread_id
    st.session_state["active_sim_thread_id"] = result.thread_id
    st.session_state["last_workflow_result"] = result.model_dump(mode="json")


def _normalize_message_key(msg: dict[str, Any]) -> tuple[str, str]:
    """Build a canonical deduplication key `(speaker, content)` for transcript messages."""
    speaker = str(msg.get("speaker") or "").strip().lower()
    content = " ".join(str(msg.get("message_content") or "").split())
    return speaker, content


def _parse_message_timestamp(raw_ts: Any) -> datetime | None:
    """Parse datetime or ISO timestamp strings into Asia/Kolkata for chronological ordering."""
    if isinstance(raw_ts, datetime):
        return to_business_tz(raw_ts)
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            return to_business_tz(datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00")))
        except ValueError:
            return None
    return None


def _load_display_messages(thread_state: dict[str, Any]) -> list[dict[str, Any]]:
    """Load persisted MongoDB transcript + detail turns without duplicates across reruns."""
    call_session = thread_state.get("call_session") or {}
    doc_id = call_session.get("transcript_document_id")
    raw_messages: list[dict[str, Any]] = []

    if doc_id:
        try:
            doc = get_call_transcript(transcript_document_id=str(doc_id))
            if doc and doc.get("messages"):
                raw_messages = list(doc["messages"])
        except Exception:
            raw_messages = []

    if not raw_messages and call_session.get("messages"):
        raw_messages = list(call_session["messages"])

    # Preserve full chronological call transcript (including legitimate repeated customer turns),
    # while ignoring exact consecutive duplicate entries.
    messages: list[dict[str, Any]] = []
    call_seen_pairs: set[tuple[str, str]] = set()
    for msg in raw_messages:
        key = _normalize_message_key(msg)
        if messages and _normalize_message_key(messages[-1]) == key:
            prev_ts = _parse_message_timestamp(messages[-1].get("timestamp"))
            curr_ts = _parse_message_timestamp(msg.get("timestamp"))
            if prev_ts == curr_ts:
                continue
        call_seen_pairs.add(key)
        messages.append(msg)

    # Merge Detail Agent multi-turn history without duplicating messages already in call_transcripts
    # or repeating identical consecutive assistant prompts.
    detail_state = thread_state.get("detail_state") or {}
    detail_history = detail_state.get("history") or []
    detail_seen_pairs: set[tuple[str, str]] = set()
    for turn in detail_history:
        key = _normalize_message_key(turn)
        if key in call_seen_pairs:
            continue
        if key[0] == "agent" and key in detail_seen_pairs:
            continue
        detail_seen_pairs.add(key)
        messages.append(turn)

    # Order merged call + detail turns chronologically when timestamps are available,
    # preserving original insertion order for ties or untimestamped entries.
    indexed = list(enumerate(messages))
    if any(_parse_message_timestamp(m.get("timestamp")) is not None for _, m in indexed):
        fallback_dt = datetime.max.replace(tzinfo=to_business_tz(datetime(2000, 1, 1)).tzinfo)
        indexed.sort(
            key=lambda item: (
                0 if _parse_message_timestamp(item[1].get("timestamp")) is not None else 1,
                _parse_message_timestamp(item[1].get("timestamp")) or fallback_dt,
                item[0],
            )
        )
        messages = [m for _, m in indexed]

    # Append human resolution note once if the thread resumed from human review.
    human_res = thread_state.get("human_resolution")
    if isinstance(human_res, dict) and human_res.get("reviewer_note"):
        human_msg = {
            "speaker": "human_operator",
            "message_content": (
                f"[{human_res.get('status', 'resolved').upper()} · "
                f"{human_res.get('resolution_category', 'manual')}] "
                f"{human_res.get('reviewer_note')}"
            ),
            "timestamp": None,
        }
        human_key = _normalize_message_key(human_msg)
        if not any(_normalize_message_key(m) == human_key for m in messages):
            messages.append(human_msg)
    return messages


def render_call_simulator_page() -> None:
    """Render the interactive Call Simulator backed by WorkflowRunner and PostgresSaver."""
    _init_session_state()
    status = get_current_system_status()
    env = status["env"]
    groq_status = env.get("groq_status", "configured" if env["groq_configured"] else "disabled")

    render_page_header(
        "Call Simulator",
        "Voice AI operations workspace powered by the unified LangGraph multi-agent workflow.",
        breadcrumb="AI Operations / Call Simulator",
        right_badges=[
            (
                "PostgresSaver: Connection Verified"
                if status["postgres"]["connected"]
                else "PostgreSQL: Unavailable",
                "badge-teal" if status["postgres"]["connected"] else "badge-red",
            ),
            (
                f"Groq: Configured ({env['groq_model']})"
                if groq_status == "configured"
                else "Groq: Disabled",
                "badge-blue" if groq_status == "configured" else "badge-slate",
            ),
        ],
    )

    if not status["postgres"]["connected"]:
        st.error("PostgreSQL is unavailable. Start Docker Compose to run the Call Simulator.")
        return

    customers = get_callable_customers()
    if not customers:
        render_empty_state(
            "No Customer Appointments Found",
            "No customer appointments were returned from PostgreSQL. "
            "Seed the database to run outbound call simulations.",
        )
        return

    # Stable visit_id-keyed selector so live status transitions never reset selection on rerun.
    customers_by_visit_id: dict[int, dict[str, Any]] = {int(c["visit_id"]): c for c in customers}
    visit_ids = list(customers_by_visit_id.keys())

    def _format_visit_option(vid: int) -> str:
        c = customers_by_visit_id[vid]
        status_label = str(c["visit_status"]).replace("_", " ").title()
        return (
            f"Visit #{vid} · {c['customer_name']} ({c['masked_phone']}) · "
            f"{c['appliance_type']} · {status_label}"
        )

    sel_col, btn_start_col, btn_new_col = st.columns([3.4, 1.15, 1.05], vertical_alignment="bottom")
    with sel_col:
        visit_id = int(
            st.selectbox(
                "Customer & Scheduled Appointment",
                options=visit_ids,
                format_func=_format_visit_option,
                key="call_sim_customer_selector",
            )
        )

    selected = customers_by_visit_id[visit_id]
    customer_id = int(selected["customer_id"])

    runner = get_workflow_runner()
    active_thread_id: str | None = st.session_state["active_threads_by_visit"].get(visit_id)
    thread_state: dict[str, Any] = (
        runner.get_thread_state(active_thread_id) if active_thread_id else {}
    )

    with btn_start_col:
        start_disabled = active_thread_id is not None and bool(thread_state)
        if st.button(
            "Start Simulated Call",
            type="primary",
            disabled=start_disabled,
            width="stretch",
            key=f"start_call_btn_{visit_id}",
        ):
            new_tid = f"sim-{visit_id}-{uuid.uuid4().hex[:8]}"
            resolved_service_date = resolve_visit_service_date(selected)
            with st.spinner("Starting LangGraph workflow..."):
                res = runner.start_workflow(
                    customer_id=customer_id,
                    visit_id=visit_id,
                    thread_id=new_tid,
                    service_date=resolved_service_date,
                )
            _store_result(visit_id, res)
            st.rerun()

    with btn_new_col:
        if st.button(
            "New Call Thread",
            disabled=active_thread_id is None,
            width="stretch",
            key=f"new_call_btn_{visit_id}",
        ):
            st.session_state["active_threads_by_visit"].pop(visit_id, None)
            if st.session_state.get("active_sim_thread_id") == active_thread_id:
                st.session_state["active_sim_thread_id"] = None
            st.rerun()

    # Customer & Appointment Context Card (PostgreSQL visit_status is authoritative)
    dnc_badge = status_badge_html("blocked", label="DNC Active") if selected["do_not_call"] else ""
    visit_badge = status_badge_html(selected["visit_status"] or thread_state.get("visit_status"))
    lang_badge = (
        f'<span class="shramii-badge badge-slate">'
        f"{safe_html(selected['preferred_language'].upper())}</span>"
    )
    st.markdown(
        f"""
        <div class="shramii-card-elevated">
            <div style="display:flex;justify-content:space-between;align-items:center;
                        flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <span class="shramii-card-title" style="font-size:1.02rem;">
                        {safe_html(selected['customer_name'])}
                    </span>
                    <span style="color:#94A3B8;font-size:0.83rem;margin-left:0.55rem;">
                        {safe_html(selected['masked_phone'])} &nbsp;·&nbsp;
                        Visit #{safe_html(visit_id)}
                    </span>
                </div>
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;align-items:center;">
                    {lang_badge} {visit_badge} {dnc_badge}
                </div>
            </div>
            <div class="shramii-kv-grid" style="grid-template-columns:repeat(4,minmax(0,1fr));
                 margin-top:0.65rem;">
                <div class="shramii-kv-item">
                    <div class="shramii-kv-label">Appliance</div>
                    <div class="shramii-kv-val">{safe_html(selected['appliance_type'])}</div>
                </div>
                <div class="shramii-kv-item">
                    <div class="shramii-kv-label">Assigned Technician</div>
                    <div class="shramii-kv-val">{safe_html(selected['technician_name'])}</div>
                </div>
                <div class="shramii-kv-item">
                    <div class="shramii-kv-label">Service Slot</div>
                    <div class="shramii-kv-val">
                        {safe_html(selected['slot_date'] or 'Unassigned')} ·
                        {safe_html(selected['slot_window'])}
                    </div>
                </div>
                <div class="shramii-kv-item">
                    <div class="shramii-kv-label">Landmark / Thread</div>
                    <div class="shramii-kv-val">
                        {safe_html(selected['address_landmark'] or 'Pending')}
                        <span style="color:#64748B;"> · </span>
                        <code>{safe_html(active_thread_id or 'Not started')}</code>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Check whether the active thread is paused at Human Handoff or terminal
    snap = (
        runner.graph.get_state({"configurable": {"thread_id": active_thread_id}})
        if active_thread_id
        else None
    )
    is_interrupted = bool(snap and snap.next)
    current_status = thread_state.get("interaction_status", "")
    can_interact = bool(
        active_thread_id
        and thread_state
        and not is_interrupted
        and current_status
        not in {
            InteractionStatus.COMPLETED.value,
            InteractionStatus.BLOCKED.value,
        }
    )

    # Main 2-column conversational workspace
    left_col, right_col = st.columns([1.62, 1.0], gap="large")

    with left_col:
        conv_status_pill = (
            status_badge_html("awaiting_human_review", label="Paused for Human Review")
            if is_interrupted
            else (
                status_badge_html(current_status)
                if current_status
                else status_badge_html("unknown", label="Idle")
            )
        )
        render_section_header(
            "Conversation Transcript",
            "Live chronological transcript persisted across MongoDB and LangGraph checkpoints",
            badge_html=conv_status_pill,
        )

        if active_thread_id and thread_state:
            messages = _load_display_messages(thread_state)
            render_conversation_messages(messages)
        else:
            render_empty_state(
                "Ready to Start Outbound Call",
                f"Click Start Simulated Call above to initiate a LangGraph workflow thread for "
                f"{selected['customer_name']} ({selected['appliance_type']}).",
            )

        if is_interrupted:
            st.error(
                "Workflow paused at **Human Handoff (`interrupt`)**. Open the **Human Review** "
                "page to inspect the escalation payload and resume this exact thread."
            )
        elif current_status == InteractionStatus.BLOCKED.value:
            st.error(thread_state.get("final_response") or "Customer outreach is blocked.")
        elif current_status == InteractionStatus.COMPLETED.value:
            done_msg = (
                thread_state.get("decision_reason") or thread_state.get("final_response")
            )
            st.success(f"Workflow completed — {done_msg}")

        # Interactive IVR Keypad
        render_section_header(
            "Interactive IVR Keypad",
            "Deterministic keypad transitions routed through Calling Agent & CallService",
        )
        k1, k2, k3, k4, k5 = st.columns([1.06, 0.96, 1.24, 1.26, 0.94], gap="small")
        keypad_action: tuple[str, str] | None = None
        with k1:
            if st.button("1 · Confirm", disabled=not can_interact, width="stretch"):
                keypad_action = ("menu", "1")
        with k2:
            if st.button("2 · Cancel", disabled=not can_interact, width="stretch"):
                keypad_action = ("menu", "2")
        with k3:
            if st.button("3 · Reschedule", disabled=not can_interact, width="stretch"):
                keypad_action = ("menu", "3")
        with k4:
            if st.button("7 · Invalid Key", disabled=not can_interact, width="stretch"):
                keypad_action = ("menu", "7")
        with k5:
            if st.button("No Answer", disabled=not can_interact, width="stretch"):
                keypad_action = ("no_answer", "")

        if keypad_action is not None and active_thread_id is not None:
            action_kind, key_val = keypad_action
            try:
                with st.spinner("Running LangGraph transition..."):
                    if action_kind == "no_answer":
                        res = runner.simulate_no_answer(active_thread_id)
                    else:
                        res = runner.submit_menu_response(active_thread_id, key_val)
                _store_result(visit_id, res)
                st.rerun()
            except GroqConfigurationError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(f"Workflow interaction error: {exc}")

        # Reschedule alternative slot acceptance selector
        alt_slots = thread_state.get("alternative_slots") or []
        if can_interact and alt_slots:
            render_section_header(
                "Available Alternative Technician Slots",
                "Select a PostgreSQL-verified open slot to complete rescheduling",
            )
            slot_map = {
                (
                    f"Slot #{s['slot_id']} · {s['slot_date']} "
                    f"{str(s['start_time'])[:5]}–{str(s['end_time'])[:5]} IST · "
                    f"{s['technician_name']}"
                ): int(s["slot_id"])
                for s in alt_slots
            }
            sc1, sc2 = st.columns([3.1, 1.2], vertical_alignment="bottom")
            with sc1:
                chosen_slot_label = st.selectbox(
                    "Choose replacement slot",
                    options=list(slot_map.keys()),
                    label_visibility="collapsed",
                    key=f"alt_slot_select_{active_thread_id}",
                )
            with sc2:
                if st.button("Confirm Slot", type="primary", width="stretch"):
                    res = runner.accept_reschedule_slot(
                        active_thread_id,  # type: ignore[arg-type]
                        slot_map[chosen_slot_label],
                    )
                    _store_result(visit_id, res)
                    st.rerun()

        # Free-text Natural Language / Detail Collection Form
        render_section_header(
            "Customer Message Input",
            "Supports English, Hindi, and Hinglish text or pasted speech transcripts",
        )
        with st.form(key=f"customer_msg_form_{visit_id}", clear_on_submit=True):
            user_msg = st.text_input(
                "Customer reply",
                placeholder=(
                    "e.g. 'My washing machine is leaking near Panvel station, tomorrow 10 AM' "
                    "or 'How much does washing machine drainage repair cost?'"
                ),
                disabled=not can_interact,
            )
            fcol1, fcol2 = st.columns([2.2, 1.0], vertical_alignment="bottom")
            with fcol1:
                src_choice = st.radio(
                    "Input mode (text simulation)",
                    options=["Typed Text", _SPEECH_TRANSCRIPT_LABEL],
                    horizontal=True,
                    disabled=not can_interact,
                )
            with fcol2:
                send_clicked = st.form_submit_button(
                    "Send Message",
                    type="primary",
                    disabled=not can_interact,
                    width="stretch",
                )

        if send_clicked and user_msg.strip() and active_thread_id is not None:
            input_source = (
                DetailInputSource.SPEECH_TRANSCRIPT
                if src_choice == _SPEECH_TRANSCRIPT_LABEL
                else DetailInputSource.TYPED_TEXT
            )
            try:
                with st.spinner("Processing customer message through LangGraph..."):
                    res = runner.submit_customer_message(
                        active_thread_id,
                        user_msg.strip(),
                        input_source=input_source,
                    )
                _store_result(visit_id, res)
                st.rerun()
            except GroqConfigurationError as exc:
                st.warning(
                    f"Live Groq LLM call requires configuration: {exc} "
                    "Set GROQ_API_KEY in `.env` and restart Streamlit."
                )
            except Exception as exc:
                st.error(f"Could not process customer message: {exc}")

    with right_col:
        render_section_header(
            "Live Agent Telemetry",
            "Real-time LangGraph state, routing, and structured extractions",
        )
        if active_thread_id and thread_state:
            stage_badge = status_badge_html(thread_state.get("current_stage"))
            urg_badge = urgency_badge_html(thread_state.get("urgency_level", "low"))
            req_human = bool(thread_state.get("requires_human", False))
            human_badge = status_badge_html(
                "awaiting_human_review" if req_human else "resolved",
                label="Required" if req_human else "Not Required",
            )
            flow_html = render_execution_strip(thread_state.get("agent_execution_history") or [])

            st.markdown(
                f"""
                <div class="shramii-card">
                    <div class="shramii-card-title">Workflow Execution State</div>
                    <div class="shramii-kv-grid">
                        <div class="shramii-kv-item">
                            <div class="shramii-kv-label">Current Stage</div>
                            <div class="shramii-kv-val">{stage_badge}</div>
                        </div>
                        <div class="shramii-kv-item">
                            <div class="shramii-kv-label">Urgency Level</div>
                            <div class="shramii-kv-val">{urg_badge}</div>
                        </div>
                        <div class="shramii-kv-item">
                            <div class="shramii-kv-label">Next Action</div>
                            <div class="shramii-kv-val">
                                <code>{safe_html(thread_state.get('next_action', '—'))}</code>
                            </div>
                        </div>
                        <div class="shramii-kv-item">
                            <div class="shramii-kv-label">Human Handoff</div>
                            <div class="shramii-kv-val">{human_badge}</div>
                        </div>
                    </div>
                    <div style="margin-top:0.75rem;">
                        <div class="shramii-kv-label">Executed Agents Pipeline</div>
                        {flow_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            extracted = thread_state.get("extracted_details")
            if extracted:
                missing_list = thread_state.get("missing_fields") or []
                safety_list = extracted.get("safety_flags") or []
                st.markdown(
                    f"""
                    <div class="shramii-card">
                        <div class="shramii-card-title">Extracted Visit Details</div>
                        <div class="shramii-kv-grid">
                            <div class="shramii-kv-item" style="grid-column:1 / -1;">
                                <div class="shramii-kv-label">Appliance Problem</div>
                                <div class="shramii-kv-val">
                                    {safe_html(extracted.get('appliance_problem') or 'Pending')}
                                </div>
                            </div>
                            <div class="shramii-kv-item">
                                <div class="shramii-kv-label">Address Landmark</div>
                                <div class="shramii-kv-val">
                                    {safe_html(extracted.get('address_landmark') or 'Pending')}
                                </div>
                            </div>
                            <div class="shramii-kv-item">
                                <div class="shramii-kv-label">Preferred Time</div>
                                <div class="shramii-kv-val">
                                    {safe_html(extracted.get('preferred_time_text') or 'Pending')}
                                </div>
                            </div>
                            <div class="shramii-kv-item">
                                <div class="shramii-kv-label">Language</div>
                                <div class="shramii-kv-val">
                                    {safe_html(str(extracted.get('language') or '—').upper())}
                                </div>
                            </div>
                            <div class="shramii-kv-item">
                                <div class="shramii-kv-label">Missing Fields</div>
                                <div class="shramii-kv-val">
                                    {safe_html(', '.join(missing_list) if missing_list else 'None')}
                                </div>
                            </div>
                        </div>
                        <div class="shramii-card-meta" style="margin-top:0.55rem;">
                            <strong>Safety Flags:</strong>
                            {safe_html(', '.join(safety_list) if safety_list else 'None detected')}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander("View Raw Extracted JSON", expanded=False):
                    st.json(
                        {
                            "appliance_problem": extracted.get("appliance_problem"),
                            "address_landmark": extracted.get("address_landmark"),
                            "preferred_time_text": extracted.get("preferred_time_text"),
                            "language": extracted.get("language"),
                            "missing_fields": missing_list,
                            "safety_flags": safety_list,
                            "urgency_level": extracted.get("urgency_level"),
                        }
                    )

            sources = thread_state.get("retrieved_sources") or []
            if sources:
                rows_html: list[str] = []
                for src in sources:
                    score = float(src.get("relevance_score", 0.0))
                    rows_html.append(
                        f'<div class="shramii-status-row">'
                        f'  <span><code>{safe_html(src.get("source_file"))}</code> · '
                        f'{safe_html(src.get("section"))}</span>'
                        f'  <span class="shramii-badge badge-teal">{score:.2f}</span>'
                        f"</div>"
                    )
                st.markdown(
                    f"""
                    <div class="shramii-card">
                        <div class="shramii-card-title">RAG Knowledge Sources</div>
                        {''.join(rows_html)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if thread_state.get("decision_reason"):
                st.markdown(
                    f"""
                    <div class="shramii-card">
                        <div class="shramii-card-title">Decision Agent Reasoning</div>
                        <div class="shramii-card-meta">
                            {safe_html(thread_state['decision_reason'])}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if thread_state.get("replacement_visit_id"):
                rep_vid = thread_state["replacement_visit_id"]
                rep_cid = thread_state["replacement_customer_id"]
                st.success(
                    f"Waiting-list replacement created: Visit #{rep_vid} "
                    f"(Customer #{rep_cid}) — "
                    "status: pending confirmation (notification pending)."
                )
        else:
            render_empty_state(
                "No Active Thread Telemetry",
                "Start a simulated call to inspect live LangGraph routing, extracted details, "
                "RAG citations, and Decision Agent reasoning.",
            )
